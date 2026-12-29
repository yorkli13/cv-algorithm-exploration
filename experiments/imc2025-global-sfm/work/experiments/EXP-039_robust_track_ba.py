#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-039: Track-quality selection + robust outlier rejection / two-stage robust schedule on top of the
EXP-037 primary staged radial f+k BA (staged_fk_scaled_centered) for the ETs self-implemented Global SfM.

Reuses (read-only, in-memory import; no core/protected file modified):
  - ETs featureout keypoints.h5 / matches.h5 and recon_pinhole K (as EXP-033..038)
  - EXP-033 RA / EXP-034 TA / EXP-035 tracks, DLT triangulation, pinhole BA_fixedR/BA_jointR
  - EXP-036 SIMPLE_RADIAL model / validations; EXP-037 StagedRadialBAModel (+sqc parameterization,
    analytic sparse Jacobian, staged solver); EXP-038 pipeline/pool/selection helpers.
Pure CPU (4 threads), GT only for evaluation, no Kaggle, no core/protected file changes.

Variants (pre-registered in EXP-039_preregistration.json before any real-data computation):
  baseline_repro          : deterministic EXP-035/037 top-2000 tracks + EXP-037 primary sqc (reproduction)
  A1_quality_top2000      : GT-free quality gate (len>=3, triangulation RMS<=5px, parallax>=5deg) + baseline ranking top-2000
  A2_quality_all          : all quality-gated tracks (no 2000 cap; 2228/2017 on ETs)
  B1_outlier_reject       : baseline tracks; after S3 drop observations with residual >8px (2*f_scale) and tracks left with
                            <2 observations; keep 3D points/poses; re-run joint sqc BA (soft_l1 f_scale=4, cap 800)
  B2_tight_schedule       : baseline tracks; S3 soft_l1 f_scale=4 -> S4 joint soft_l1 f_scale=2 (all obs, no dropping)
  C1_quality_plus_outlier : A1 quality-gated top-2000 tracks + B1 outlier rejection + S4 joint BA
Optional (time permitting): 2-seed robustness check (EXP-038 seeds 101/202) of the best variant's seed-dependent form.

Outputs: EXP-039_preregistration.json, EXP-039_results.json, EXP-039_analysis.log,
         EXP-039_submission*.csv (report written separately); temp files in EXP-039_tmp cleaned.
"""
import os
import sys
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import time
import json
import csv
import math
import hashlib
import platform
import shutil
import traceback
import re
import importlib.util
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import cv2
import h5py
import scipy
import pycolmap

cv2.setNumThreads(4)
try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")
TMP_DIR = os.path.join(EXP_DIR, "EXP-039_tmp")
DATA_ROOT = os.path.join(ROOT, "data")
E37_PATH = os.path.join(EXP_DIR, "EXP-037_staged_radial_ba.py")
E38_PATH = os.path.join(EXP_DIR, "EXP-038_ba_repeatability.py")
E37_JSON_PATH = os.path.join(EXP_DIR, "EXP-037_results.json")
E38_JSON_PATH = os.path.join(EXP_DIR, "EXP-038_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-039_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-039_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-039_preregistration.json")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Read-only reuse of EXP-038 / EXP-037 / EXP-036 / EXP-035 / EXP-034 / EXP-033 implementations.
M38 = _load_module("exp038_ref_for_exp039", E38_PATH)
M37 = M38.M37
E33 = M38.E33
E34 = M38.E34
E35 = M38.E35
# Redirect in-memory temp dir attributes of imported modules so all temp writes stay under EXP-039_tmp.
M38.TMP_DIR = TMP_DIR
M37.TMP_DIR = TMP_DIR
if hasattr(M37, "M") and hasattr(M37.M, "TMP_DIR"):
    M37.M.TMP_DIR = TMP_DIR

# ---------------------------------------------------------------------------
# Fixed design constants (frozen before clean run)
# ---------------------------------------------------------------------------
SEED = 20261222
TRACK_CAP = 2000
Q_RMS_MAX_PX = 5.0          # track quality gate: initial triangulation RMS <= 5 px
Q_PAR_MIN_DEG = 5.0         # track quality gate: triangulation parallax >= 5 deg
OUTLIER_THR_PX = 8.0        # B1: drop observations with residual > 8 px (= 2 * f_scale 4 px)
OUTLIER_MIN_OBS_TRACK = 2   # B1: drop tracks left with fewer than 2 observations
TIGHT_F_SCALE_PX = 2.0      # B2: S4 soft_l1 f_scale
S3_CAP = 800
S4_CAP = 800
SEED_TIME_LIMIT_S = 240.0   # start 2-seed check only if elapsed wall below this
SEED_LIST = [101, 202]

# Reproduced EXP-037 primary reference (used for reporting; criteria use reproduced baseline values)
REF_EXP037 = {
    "score_percent": 51.42857142857142, "mAA_percent": 34.61538461538461, "clusterness_percent": 100.0,
    "abs_median": 0.02647394759844675, "abs_rms": 0.039124445667198006,
    "rel_median": 0.0065033303459573755, "rel_rms": 0.009415623689514483,
    "submission_file": "EXP-037_submission_primary_fk_sqc.csv",
    "nfev_comp0": 94, "nfev_comp1": 474, "status_comp0": 2, "status_comp1": 2,
    "cost_comp0": 8563.931006719873, "cost_comp1": 10864.001409651239,
}
COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}

PRIMARY_CFG = {k: v for k, v in dict(M38.PRIMARY_CFG).items() if k != "out_sub"}
PIN_CFG = {"k_mode": "none", "f_mode": "fixed", "param_mode": "direct", "reg_w_k": 0.0, "reg_w_s": 0.0}

STAGE_BASE = [
    {"name": "S1_intrinsics_only", "active": "intr", "cap": 60, "loss": "soft_l1", "f_scale": 4.0},
    {"name": "S2_pose_points_fixed_intrinsics", "active": "pose", "cap": 150, "loss": "soft_l1", "f_scale": 4.0},
    {"name": "S3_joint_all", "active": "all", "cap": S3_CAP, "loss": "soft_l1", "f_scale": 4.0},
]
STAGE_B1 = STAGE_BASE + [
    {"name": "S4_joint_all_after_outlier_reject", "active": "all", "cap": S4_CAP, "loss": "soft_l1", "f_scale": 4.0},
]
STAGE_B2 = STAGE_BASE + [
    {"name": "S4_joint_all_soft_l1_fs2", "active": "all", "cap": S4_CAP, "loss": "soft_l1", "f_scale": TIGHT_F_SCALE_PX},
]
FILTER_B1 = {
    "name": "B1_post_S3_obs_outlier_reject",
    "after_stage": "S3_joint_all",
    "thr_px": OUTLIER_THR_PX,
    "min_obs_per_track": OUTLIER_MIN_OBS_TRACK,
    "rule": "at the S3 solution compute per-observation pixel residual norm; drop observations with residual > 8.0 px (=2*f_scale of soft_l1 f_scale=4); drop tracks left with <2 observations; keep remaining poses, 3D points and intrinsics (no DLT re-triangulation); continue with S4 joint sqc BA on the cleaned observations",
}

VARIANTS = [
    {"tag": "A1_quality_top2000", "short": "A1", "category": "A_track_quality", "sel_mode": "quality_top2000",
     "seed": None, "stages_key": "base", "filter_key": None, "out_sub": "EXP-039_submission_A1_quality_top2000.csv",
     "label": "A1: GT-free track quality gate (len>=3, triangulation RMS<=5px, parallax>=5deg), then EXP-035/037 ranking top-2000"},
    {"tag": "A2_quality_all", "short": "A2", "category": "A_track_quality", "sel_mode": "quality_all",
     "seed": None, "stages_key": "base", "filter_key": None, "out_sub": "EXP-039_submission_A2_quality_all.csv",
     "label": "A2: all quality-gated tracks (len>=3, RMS<=5px, parallax>=5deg), no 2000 cap (all eligible)"},
    {"tag": "B1_outlier_reject", "short": "B1", "category": "B_robust_outlier", "sel_mode": "baseline_top2000",
     "seed": None, "stages_key": "B1", "filter_key": "B1", "out_sub": "EXP-039_submission_B1_outlier_reject.csv",
     "label": "B1: baseline tracks + post-S3 outlier rejection (>8px obs; tracks left <2 obs) + S4 joint sqc BA (f_scale=4)"},
    {"tag": "B2_tight_schedule", "short": "B2", "category": "B_robust_schedule", "sel_mode": "baseline_top2000",
     "seed": None, "stages_key": "B2", "filter_key": None, "out_sub": "EXP-039_submission_B2_tight_schedule.csv",
     "label": "B2: baseline tracks + two-stage robust schedule S3 soft_l1 f_scale=4 -> S4 joint soft_l1 f_scale=2 (no obs dropping)"},
    {"tag": "C1_quality_plus_outlier", "short": "C1", "category": "C_combination", "sel_mode": "quality_top2000",
     "seed": None, "stages_key": "B1", "filter_key": "B1", "out_sub": "EXP-039_submission_C1_quality_plus_outlier.csv",
     "label": "C1: A1 quality-gated top-2000 tracks + B1 post-S3 outlier rejection + S4 joint sqc BA"},
]
STAGES_BY_KEY = {"base": STAGE_BASE, "B1": STAGE_B1, "B2": STAGE_B2}
FILTERS_BY_KEY = {"B1": FILTER_B1}

PRE_REG = {
    "experiment_id": "EXP-039",
    "title": "Track-quality selection + robust outlier rejection / two-stage robust schedule on top of EXP-037 primary staged radial f+k BA (ETs)",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4, "NUMEXPR_NUM_THREADS": 4,
                "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, metric "
                 "scoring and eval-only diagnostics. GT never participates in track quality gating/ranking, triangulation, pinhole BA, "
                 "radial BA variables/residuals/loss/bounds/initialization/stopping, outlier rejection thresholds, scene labels or "
                 "submission generation (submission scene labels are the GT-free TA component ids cluster0/cluster1/outliers)."),
    "development_note": ("Thresholds were frozen before this clean run after GT-free inspection (EXP-039_probe.py, deleted) of the "
                         "ETs valid-track pool quality distributions and post-BA residual distributions: baseline top-2000 includes many "
                         "high initial triangulation-RMS tracks (q_rms 10-20 px: 417/2000 comp0, 868/2000 comp1), and ~0.4%/1.1% of final "
                         "observations have residual >8 px. GT was never used for those distributions or threshold choices."),
    "hypotheses": {
        "H0_baseline_reproduction": ("Deterministic top-2000 tracks + EXP-037 primary staged_fk_scaled_centered (per-image f+k sqc, "
                                     "S1 60 / S2 150 / S3 800, soft_l1 f_scale=4px, pinhole jointR warm start) must reproduce stored "
                                     "EXP-037: nfev 94/474 status=2, cost 8563.931/10864.001, metric 51.4286%/34.6154%/100%, overall "
                                     "absMed 0.026474 m / absRMS 0.039124 m / relMed 0.6503% / relRMS 0.9416%, identical submission sha256."),
        "H_A_track_quality": ("Baseline ranking prioritizes length and parallax and ignores triangulation RMS, letting weak tracks into "
                              "the BA. GT-free quality gate len>=3 & triangulation RMS<=5px & parallax>=5deg keeps 2228 (comp0) / 2017 "
                              "(comp1) tracks. A1 (gate + baseline ranking top-2000) and A2 (all eligible, no cap) should reduce outlier "
                              "observations and improve or preserve center errors/metric while converging; more high-quality tracks (A2, "
                              "~1.1x baseline) tests quantity vs quality. Risk: shorter tracks replace long tracks, which may reduce "
                              "constraints; negative results reported honestly."),
        "H_B1_outlier_rejection": ("After S3, observations with residual >8px (=2*f_scale) are clear outliers under soft_l1. Dropping "
                                   "them and tracks left with <2 observations (keeping current 3D points/poses), then re-running joint sqc "
                                   "BA (S4, soft_l1 f_scale=4, cap 800), should reduce outlier influence and improve metric/center or at "
                                   "least not degrade, removing only a small fraction of observations."),
        "H_B2_tight_schedule": ("Continuing from the S3 solution with a tighter robust scale soft_l1 f_scale=2 (S4 joint, all obs, cap "
                                "800) strongly downweights residuals >~2-4px. It may improve center/metric accuracy or may bias/over-"
                                "downweight legitimate moderate residuals and perform worse; reported honestly."),
        "H_C1_combination": ("Combining A1 quality-gated top-2000 tracks with B1 outlier rejection should stack the benefits if both "
                             "mechanisms help; pre-registered combination without post-hoc tuning."),
    },
    "fixed_design": {
        "reuse": ("read-only import of EXP-033..038 scripts (in-memory; no artifact written); ETs featureout keypoints/matches; "
                  "RA (EXP-033) / TA (EXP-034) / conflict-aware tracks + DLT triangulation (EXP-035) recomputed once and verified "
                  "against stored EXP-033/034/035 counts; per variant the pinhole BA_fixedR+BA_jointR and primary sqc radial BA are "
                  "recomputed on that variant's selected tracks; submission/metric via EXP-034 helpers and third_party/metric.py"),
        "primary_radial_config": PRIMARY_CFG,
        "stages": {"S1": ["intr", 60, "soft_l1", 4.0], "S2": ["pose", 150, "soft_l1", 4.0],
                   "S3": ["all", S3_CAP, "soft_l1", 4.0], "S4_B1": ["all", S4_CAP, "soft_l1", 4.0],
                   "S4_B2": ["all", S4_CAP, "soft_l1", TIGHT_F_SCALE_PX]},
        "r0_sq_note": ("sqc preconditioning scalar follows the exact EXP-037/038 compute_r0_sq code path (mean(yn^2 + r2^2) at each "
                       "variant's own pinhole jointR state; only a fixed preconditioning scalar, model/optimal solution unchanged); "
                       "true mean(r2) also recorded."),
        "selection_gate": {"min_length": 3, "triangulation_rms_max_px": Q_RMS_MAX_PX, "parallax_min_deg": Q_PAR_MIN_DEG,
                           "cap_per_component": TRACK_CAP,
                           "baseline_ranking": "(0 if len>=3 else 1, -length, -parallax_deg, rms_reproj_px, track_id)"},
        "selection_modes": {
            "baseline_top2000": "EXP-035/037 deterministic ranking top-2000 over all valid tracks",
            "quality_top2000": "quality gate then baseline ranking top-2000",
            "quality_all": "all quality-gated tracks (canonical track_id order, no cap)",
            "random_uniform_multiview_2000": "EXP-038 random seed rule: np.random.default_rng([seed,cid]).choice(pool_len>=3, 2000, replace=False), sorted indices (seed checks only)",
            "quality_gated_random_2000": "np.random.default_rng([seed,cid]).choice(quality_eligible, min(2000, n_eligible), replace=False), sorted indices (seed checks only)",
        },
        "B1_outlier_filter": FILTER_B1,
        "B2_schedule": "S1/S2/S3 identical to baseline then S4 joint all active, loss=soft_l1 f_scale=2.0 px, cap 800, no observation dropping",
        "variants": VARIANTS,
        "baseline_run": {"tag": "baseline_repro", "sel_mode": "baseline_top2000", "stages_key": "base", "filter_key": None,
                         "out_sub": "EXP-039_submission_baseline_repro.csv"},
    },
    "evaluation": {
        "center_error": "per GT scene Umeyama similarity alignment; overall 19 estimated images abs/rel median and RMS; per-scene abs/rel median/RMS; identical to EXP-035..038",
        "metric": "ETs-only third_party/metric.py::score via EXP-034 evaluate_submission_and_metric (harmonic, skip_top=2, to_dec=3), temporary filtered GT/threshold files in EXP-039_tmp (cleaned); GT-free labels; crosscheck breakdown",
        "per_variant": "per-component stage nfev/status/cap/success, cost (soft_l1 f_scale=4 and stage objective), obs median/RMS, track RMS, min depth, k/f ranges & bounds, corner radial scale, gauge errors, outlier filter counts/residuals, center errors, metric score/mAA/clusterness/A over 52, rotation median, timings",
    },
    "criteria": {
        "sanity": "static orientation unit test + pycolmap SIMPLE_RADIAL formula validation + synthetic radial BA + pinhole model equivalence (EXP-036/037 reused code) AND RA/TA/tracks pool reproduction vs stored EXP-033/034/035 AND every run's first-stage analytic sparse Jacobian FD check passed",
        "baseline_reproduction": "baseline_repro matches stored EXP-037 primary: nfev/status exact (94/474, status 2), cost <1e-6, k/f per node <1e-7, four overall center metrics <1e-6, metric score/mAA/clusterness <1e-6, submission CSV sha256 identical",
        "ba_converged": ("for a run both components ok_ba_converged=True: final stage success=True, status in {1,2,3,4}, nfev<cap, finite, "
                         "final stage cost decreases on its own dataset/objective, final soft_l1 f_scale=4 cost on the final dataset decreases "
                         "from pinhole jointR init, final obs RMS and track RMS decrease on the final dataset, all final depths >0, gauge/"
                         "root/root-rotation errors <1e-7/1e-9/1e-9, |k|<=1 and f/f0 in [0.5,1.5]; all_stages_success and intermediate cap "
                         "hits are reported separately"),
        "positive": ("sanity AND baseline_reproduction AND ba_converged AND clusterness==100% AND "
                     "(metric_score > EXP-037 51.4286% AND metric_mAA > EXP-037 34.6154% [1e-9 tol], OR "
                     "overall rel RMS < EXP-037 0.9416% AND metric not lower [score>=baseline & mAA>=baseline, 1e-9 tol])"),
        "best_variant_rule": ("among candidate variants A1,A2,B1,B2,C1 passing ba_converged with clusterness 100%, pick highest score, then "
                              "highest mAA, then lowest rel RMS, then lowest abs median; if none converged, same ranking over all candidates"),
        "overall_verdict": "positive iff the best variant satisfies positive; positives list reported; no post-hoc threshold changes",
        "seed_check_plan": ("time permitting (elapsed < 240 s before start): run best variant's seed-dependent form on EXP-038 seeds 101 and "
                            "202: B1/B2 -> EXP-038 random_uniform_multiview_2000 tracks + B stage; C1 -> quality_gated_random_2000 tracks + "
                            "B1 stage; A1 -> quality_gated_random_2000 tracks + baseline stages; A2 -> skipped (deterministic full eligible pool). "
                            "Descriptive comparison vs EXP-038 stored seed runs; does not change main verdict"),
    },
    "resource_budget": {"cpu_threads": 4, "target_total_wall_s": [240, 360], "gpu": "none", "kaggle_submission": False,
                        "seed_check_elapsed_limit_s": SEED_TIME_LIMIT_S},
}


# ---------------------------------------------------------------------------
# Logging / utils
# ---------------------------------------------------------------------------
LOG_LINES = []


def log(msg=""):
    s = str(msg)
    print(s, flush=True)
    LOG_LINES.append(s)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(M37.sanitize(obj), f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------------------
# Snapshot / integrity
# ---------------------------------------------------------------------------
BASE_PROTECTED = [
    "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
    "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]


def build_extra_readonly():
    out = []
    pat = re.compile(r"^EXP-03[3-8]_")
    for fn in sorted(os.listdir(EXP_DIR)):
        p = os.path.join(EXP_DIR, fn)
        if os.path.isfile(p) and pat.match(fn):
            out.append("work/experiments/" + fn)
    out.append("work/experiments/__pycache__")
    return out


def snapshot_targets(targets):
    snap = {}
    for rel in targets:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            files = [p]
        elif os.path.isdir(p):
            files = []
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames.sort()
                for fn in sorted(filenames):
                    files.append(os.path.join(dirpath, fn))
        else:
            snap[rel] = {"exists": False}
            continue
        for fp in files:
            st = os.stat(fp)
            snap[os.path.relpath(fp, ROOT).replace("\\", "/")] = {
                "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "sha256": sha256_file(fp)}
    return snap


def compare_snapshots(before, after):
    kb, ka = set(before.keys()), set(after.keys())
    changed = []
    for k in sorted(kb & ka):
        if before[k] != after[k]:
            fields = [f for f in ("size", "mtime_ns", "sha256") if before[k].get(f) != after[k].get(f)]
            changed.append({"path": k, "fields": fields})
    return {"n_files_before": len(kb), "n_files_after": len(ka), "added": sorted(ka - kb),
            "removed": sorted(kb - ka), "changed": changed,
            "all_unchanged": bool(ka == kb and not changed)}


# ---------------------------------------------------------------------------
# Track selection
# ---------------------------------------------------------------------------
def _sel_stats(pool, sel, cid, mode, seed, rule, cap):
    vt = pool["valid_tracks"]
    v3 = [r for r in vt if r["length"] >= 3]
    eligible = [r for r in v3 if r["rms_reproj_px"] <= Q_RMS_MAX_PX and r["parallax_deg"] >= Q_PAR_MIN_DEG]
    lens = [int(r["length"]) for r in sel]
    hist = defaultdict(int)
    for l in lens:
        hist[l] += 1
    rms = np.array([r["rms_reproj_px"] for r in sel], dtype=np.float64)
    par = np.array([r["parallax_deg"] for r in sel], dtype=np.float64)
    key_str = "|".join(",".join(f"{im}:{kpi}" for im, kpi in r["members"]) for r in sel)
    return {
        "sampling_mode": mode, "sampling_seed": (None if seed is None else int(seed)), "component_id": int(cid), "rule": rule,
        "n_pool_valid": int(len(vt)), "n_pool_multiview_len3plus": int(len(v3)),
        "n_pool_quality_eligible": int(len(eligible)),
        "n_selected_tracks": int(len(sel)),
        "n_selected_observations": int(sum(lens)),
        "n_selected_multiview_len3plus": int(sum(1 for r in sel if r["length"] >= 3)),
        "selected_length_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "selected_mean_length": float(np.mean(lens)) if lens else None,
        "selected_parallax_deg": E33.stats(par.tolist()),
        "selected_track_rms_reproj_px": E33.stats(rms.tolist()),
        "selected_initial_rms_ge10_count": int(np.sum(rms >= 10.0)),
        "selected_initial_rms_ge15_count": int(np.sum(rms >= 15.0)),
        "selected_parallax_lt5_count": int(np.sum(par < 5.0)),
        "selected_track_ids_sha256_16": hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16],
        "cap": int(cap),
    }


def select_tracks_039(pool, mode, seed, cid, cap=TRACK_CAP):
    vt = pool["valid_tracks"]
    v3 = [r for r in vt if r["length"] >= 3]
    eligible = [r for r in v3 if r["rms_reproj_px"] <= Q_RMS_MAX_PX and r["parallax_deg"] >= Q_PAR_MIN_DEG]
    if mode == "baseline_top2000":
        sel, _ = M38.select_tracks(pool, "deterministic_top2000", None, cid, cap=cap)
        rule = "EXP-035/037 deterministic sort (len>=3, -length, -parallax, rms, track_id) top 2000"
    elif mode == "quality_top2000":
        sel = sorted(eligible, key=lambda r: (0 if r["length"] >= 3 else 1, -r["length"], -r["parallax_deg"],
                                              r["rms_reproj_px"], r["track_id"]))[:cap]
        rule = "quality gate (len>=3, triangulation RMS<=5px, parallax>=5deg) then EXP-035/037 ranking top 2000"
    elif mode == "quality_all":
        sel = list(eligible)
        rule = "all quality-gated tracks (len>=3, RMS<=5px, parallax>=5deg), canonical track_id order, no cap"
    elif mode == "random_uniform_multiview_2000":
        sel, _ = M38.select_tracks(pool, "random_uniform_multiview_2000", seed, cid, cap=cap)
        rule = "EXP-038 random rule: rng([seed,cid]).choice(valid len>=3 pool, 2000, replace=False), sorted indices"
    elif mode == "quality_gated_random_2000":
        rng = np.random.default_rng([int(seed), int(cid)])
        n_take = min(cap, len(eligible))
        idx = np.sort(rng.choice(len(eligible), size=n_take, replace=False))
        sel = [eligible[i] for i in idx]
        rule = "rng([seed,cid]).choice(quality-gated eligible pool, min(2000, n_eligible), replace=False), sorted indices"
    else:
        raise ValueError(mode)
    return sel, _sel_stats(pool, sel, cid, mode, seed, rule, cap)


# ---------------------------------------------------------------------------
# Pinhole init per selected subset
# ---------------------------------------------------------------------------
def compact_pinhole_info(info):
    return {
        "success": bool(info["success"]), "status": int(info["status"]), "nfev": int(info["nfev"]),
        "cost_initial": float(info["cost_initial_computed"]), "cost_final": float(info["cost_final_computed"]),
        "obs_median_after_px": float(info["reproj_after"]["obs"]["median_px"]),
        "obs_rms_after_px": float(info["reproj_after"]["obs"]["rms_px"]),
        "track_rms_after_px": float(info["reproj_after"]["track_rms"]["rms_px"]),
        "min_depth_after": float(info["min_depth_after"]), "time_opt_s": float(info["time_opt_s"]),
    }


def build_pinhole_context(base, pipe, selected):
    pinhole = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        root_idx = comp["root_idx"]
        sel = selected[cid]
        obs = E35.build_obs_arrays(comp, sel, base["kps"], base["Kinfo"])
        C0 = np.stack([pipe["centers_base"][nm] for nm in nodes], axis=0)
        R0 = np.stack([pipe["ra"]["rotations"][nm] for nm in nodes], axis=0)
        rF = E35.run_ba_fixed_r(comp, sel, obs, C0, R0, root_idx)
        rJ = E35.run_ba_joint_r(comp, sel, obs, rF["C"], rF["X"], R0, root_idx)
        pinhole[cid] = {
            "comp": comp, "sel": sel, "obs": obs, "rF": rF, "rJ": rJ,
            "f_nodes": np.array([base["Kinfo"][nm]["f"] for nm in nodes], dtype=np.float64),
            "gauge_fixed": (rF["model"].gauge_node, rF["model"].gauge_axis, rF["model"].gauge_value),
            "C_init_nodes": C0, "R_init_nodes": R0,
        }
    return pinhole


def make_init_state_jointR(pc):
    n = len(pc["comp"]["nodes"])
    return {"C": pc["rJ"]["C"].copy(), "R": pc["rJ"]["R"].copy(), "X": pc["rJ"]["X"].copy(),
            "k": np.zeros(n, dtype=np.float64), "f": pc["f_nodes"].copy()}


# ---------------------------------------------------------------------------
# Radial BA execution (same StagedRadialBAModel / sqc / analytic Jacobian as EXP-037)
# ---------------------------------------------------------------------------
def eval_state_on(pc, state, cfg_eval, r0_sq, f_scales=(4.0,)):
    comp = pc["comp"]
    m = M37.build_model(cfg_eval, state, pc, pc["obs"], pc["f_nodes"], comp["root_idx"], pc["gauge_fixed"], r0_sq)
    x = m.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err, z = m.obs_errors_px(x)
    r = m.data_residual(x)
    stats = E35.reproj_stats(err, pc["obs"][0], state["X"].shape[0])
    costs = {f"{float(fs):g}": float(E33.robust_cost_soft_l1(r, fs)) for fs in f_scales}
    return {"err": err, "z": z, "stats": stats, "costs": costs}


def apply_obs_filter(pc, state, err, thr_px, min_obs, kps, Kinfo):
    comp = pc["comp"]
    sel = pc["sel"]
    obs = pc["obs"]
    obs_point = obs[0]
    P = len(sel)
    m = int(len(err))
    keep_obs = np.asarray(err <= thr_px, dtype=bool)
    lens = np.array([len(tr["members"]) for tr in sel], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    new_sel = []
    keep_track_idx = []
    track_rem = np.zeros(P, dtype=np.int64)
    for p, tr in enumerate(sel):
        a, b = int(offs[p]), int(offs[p + 1])
        loc = keep_obs[a:b]
        rem = int(loc.sum())
        track_rem[p] = rem
        if rem >= min_obs:
            new_members = [(im, int(kpi)) for (im, kpi), kp in zip(tr["members"], loc) if kp]
            ntr = dict(tr)
            ntr["length_orig"] = int(tr.get("length_orig", tr["length"]))
            ntr["length"] = int(len(new_members))
            ntr["members"] = new_members
            new_sel.append(ntr)
            keep_track_idx.append(p)
    keep_track_idx = np.asarray(keep_track_idx, dtype=np.int64)
    tr_keep = track_rem >= min_obs
    keep_obs2 = keep_obs & tr_keep[obs_point]
    new_obs = E35.build_obs_arrays(comp, new_sel, kps, Kinfo)
    old_to_new = np.full(P, -1, dtype=np.int64)
    old_to_new[keep_track_idx] = np.arange(len(keep_track_idx), dtype=np.int64)
    checks = {
        "n_obs_equal": bool(len(new_obs[0]) == int(keep_obs2.sum())),
        "obs_px_equal": bool(np.array_equal(new_obs[2], obs[2][keep_obs2])),
        "obs_node_equal": bool(np.array_equal(new_obs[1], obs[1][keep_obs2])),
        "obs_point_remap_equal": bool(np.array_equal(new_obs[0], old_to_new[obs_point[keep_obs2]])),
    }
    if not all(checks.values()):
        raise RuntimeError(f"observation filter consistency check failed: {checks}")
    dropped_err = err[~keep_obs2]
    kept_err = err[keep_obs2]
    dropped_per_track = np.bincount(obs_point[~keep_obs], minlength=P)
    info = {
        "after_stage": None, "thr_px": float(thr_px), "min_obs_per_track": int(min_obs),
        "n_obs_before": m, "n_obs_after": int(keep_obs2.sum()),
        "n_obs_dropped_total": int((~keep_obs2).sum()),
        "n_obs_dropped_over_thr": int((~keep_obs).sum()),
        "n_obs_dropped_with_short_tracks": int((keep_obs & (~tr_keep[obs_point])).sum()),
        "frac_obs_dropped": float((~keep_obs2).mean()),
        "n_tracks_before": int(P), "n_tracks_after": int(len(new_sel)),
        "n_tracks_dropped_lt_min_obs": int(P - len(new_sel)),
        "n_tracks_with_any_obs_over_thr": int((dropped_per_track > 0).sum()),
        "max_dropped_obs_in_one_track": int(dropped_per_track.max()) if P else 0,
        "dropped_obs_residual_px": E33.stats(dropped_err.tolist()),
        "kept_obs_residual_px": E33.stats(kept_err.tolist()),
        "consistency_checks": checks,
    }
    new_pc = dict(pc)
    new_pc["sel"] = new_sel
    new_pc["obs"] = new_obs
    new_state = {"C": state["C"].copy(), "R": state["R"].copy(), "X": state["X"][keep_track_idx].copy(),
                 "k": state["k"].copy(), "f": state["f"].copy()}
    return new_pc, new_state, info, keep_track_idx


def run_radial_variant(cfg, pc, init_state, r0_sq, nodes, Kinfo, stages, filter_spec=None, kps=None):
    t_var0 = time.perf_counter()
    comp = pc["comp"]
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    root = int(root_idx)
    orig_pc = pc
    cur_pc = pc
    state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in init_state.items()}
    history = []
    filter_infos = []
    jac_first = None
    X_before_filter = None
    keep_track_idx = None
    ev_init_orig_pin = eval_state_on(orig_pc, init_state, PIN_CFG, 0.0, (4.0,))

    for stg in stages:
        obs = cur_pc["obs"]
        obs_point = obs[0]
        model = M37.build_model(cfg, state, cur_pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq)
        x_base = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
        akind = stg["active"]
        if akind == "intr":
            active = model.intr_cols.copy()
        elif akind == "pose":
            active = np.arange(model.intr_offset, dtype=np.int64)
        elif akind == "all":
            active = np.arange(model.n_params, dtype=np.int64)
        else:
            raise ValueError(akind)
        if jac_first is None:
            jac_first = M37.directional_jacobian_check(model, x_base, seed=SEED + 303, n_random=4)
        fs = float(stg["f_scale"])
        loss = stg["loss"]
        r0v = model.data_residual(x_base)
        err0, z0 = model.obs_errors_px(x_base)
        cost0_stage = float(E33.robust_cost_soft_l1(r0v, fs))
        cost0_fs4 = float(E33.robust_cost_soft_l1(r0v, 4.0))
        stats0 = E35.reproj_stats(err0, obs_point, state["X"].shape[0])
        x_new, rinfo = M37.solve_subset(model, x_base, active, int(stg["cap"]), loss, fs)
        C, X, R_cur, delta, k_vec, f_vec, s_vec = model.unpack(x_new)
        R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
        state = {"C": C, "R": R_fin, "X": X, "k": k_vec, "f": f_vec}
        ev1 = eval_state_on(cur_pc, state, cfg, r0_sq, (fs, 4.0))
        err1, z1 = ev1["err"], ev1["z"]
        stats1 = ev1["stats"]
        cost1_stage = ev1["costs"][f"{fs:g}"]
        cost1_fs4 = ev1["costs"]["4"]
        g, a, gval = gauge_fixed
        rec = {
            "stage": stg["name"], "active": akind, "n_active": int(active.size), "max_nfev": int(stg["cap"]),
            "loss": loss, "f_scale_px": fs, "n_tracks": int(len(cur_pc["sel"])), "n_obs": int(len(obs_point)),
            "n_params": int(model.n_params), "n_center_free_params": int(model.n_center_free),
            "n_point_params": int(3 * model.P), "n_rot_free_params": int(3 * model.n_rot_free),
            "n_intr_free_params": int(model.n_intr_free), "n_k_free_params": int(model.n_k_free),
            "n_f_free_params": int(model.n_f_free),
            "success": bool(rinfo["success"]), "status": int(rinfo["status"]), "message": rinfo["message"],
            "nfev": int(rinfo["nfev"]), "njev": int(rinfo["njev"]), "optimality": float(rinfo["optimality"]),
            "time_s": float(rinfo["time_s"]), "scipy_cost": float(rinfo["cost"]),
            "data_cost_before": float(cost0_stage), "data_cost_after": float(cost1_stage),
            "data_cost_before_fs4": float(cost0_fs4), "data_cost_after_fs4": float(cost1_fs4),
            "obs_median_before_px": float(stats0["obs"]["median_px"]), "obs_median_after_px": float(stats1["obs"]["median_px"]),
            "obs_rms_before_px": float(stats0["obs"]["rms_px"]), "obs_rms_after_px": float(stats1["obs"]["rms_px"]),
            "track_rms_before_px": float(stats0["track_rms"]["rms_px"]), "track_rms_after_px": float(stats1["track_rms"]["rms_px"]),
            "min_depth_after": float(np.min(z1)), "all_depths_positive_after": bool(np.all(z1 > 1e-9)),
            "k_min": float(np.min(k_vec)), "k_max": float(np.max(k_vec)), "k_max_abs": float(np.max(np.abs(k_vec))),
            "f_ratio_min": float(np.min(f_vec / f_nodes)), "f_ratio_max": float(np.max(f_vec / f_nodes)),
            "gauge_coord_abs_err": float(abs(C[g, a] - gval)),
            "root_center_max_abs": float(np.max(np.abs(C[root]))),
            "root_rotation_change_deg": float(E33.geodesic_deg(R_fin[root].T @ model.R0[root])),
            "jacobian_check": (jac_first if stg["name"] == stages[0]["name"] else None),
        }
        history.append(rec)
        if filter_spec is not None and filter_spec["after_stage"] == stg["name"]:
            X_before_filter = state["X"].copy()
            new_pc, new_state, finfo, kti = apply_obs_filter(cur_pc, state, err1, float(filter_spec["thr_px"]),
                                                             int(filter_spec["min_obs_per_track"]), kps, Kinfo)
            finfo["after_stage"] = stg["name"]
            finfo["rule"] = filter_spec["rule"]
            filter_infos.append(finfo)
            cur_pc = new_pc
            state = new_state
            keep_track_idx = kti

    final_stage = history[-1]
    final_fs = float(final_stage["f_scale_px"])
    final_pc = cur_pc
    ev_final = eval_state_on(final_pc, state, cfg, r0_sq, (final_fs, 4.0))
    if keep_track_idx is not None:
        X_init_final = init_state["X"][keep_track_idx].copy()
    else:
        X_init_final = init_state["X"].copy()
    init_state_final = {"C": init_state["C"].copy(), "R": init_state["R"].copy(), "X": X_init_final,
                        "k": init_state["k"].copy(), "f": init_state["f"].copy()}
    ev_init_final = eval_state_on(final_pc, init_state_final, PIN_CFG, 0.0, (final_fs, 4.0))

    full_obs_final = None
    if keep_track_idx is not None:
        X_full = X_before_filter.copy()
        X_full[keep_track_idx] = state["X"]
        state_full = {"C": state["C"], "R": state["R"], "X": X_full, "k": state["k"], "f": state["f"]}
        ev_full = eval_state_on(orig_pc, state_full, cfg, r0_sq, (4.0,))
        full_obs_final = {"reproj": ev_full["stats"], "cost_fs4": ev_full["costs"]["4"]}

    C_f, X_f, R_f, k_vec, f_vec = state["C"], state["X"], state["R"], state["k"], state["f"]
    g, a, gval = gauge_fixed
    fr = f_vec / f_nodes
    k_stats = E33.stats(k_vec.tolist())
    k_per_node = {nodes[i]: float(k_vec[i]) for i in range(len(nodes))}
    f_ratio_per_node = {nodes[i]: float(fr[i]) for i in range(len(nodes))}
    k_bound_hit = [nodes[i] for i in range(len(nodes)) if abs(abs(k_vec[i]) - M37.K_BOUND) <= 1e-6]
    f_bound_hit = [nodes[i] for i in range(len(nodes))
                   if (fr[i] <= 1.0 - M37.DF_BOUND + 1e-6 or fr[i] >= 1.0 + M37.DF_BOUND - 1e-6)]
    corner = M37.f_ratio_corner_scale(f_vec, k_vec, nodes, Kinfo)
    disp = np.linalg.norm(C_f - init_state["C"], axis=1)
    rot_change = np.array([E33.geodesic_deg(R_f[i].T @ init_state["R"][i]) for i in range(len(nodes))])
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", R_f, R_f) - np.eye(3)[None])))
    finite_ok = bool(np.all(np.isfinite(C_f)) and np.all(np.isfinite(X_f)) and np.all(np.isfinite(R_f))
                     and np.all(np.isfinite(k_vec)) and np.all(np.isfinite(f_vec)))
    conv_final = bool(final_stage["success"] and final_stage["nfev"] < final_stage["max_nfev"]
                      and final_stage["status"] in (1, 2, 3, 4))
    all_stages_success = bool(all(h["success"] and h["status"] in (1, 2, 3, 4) for h in history))
    any_stage_cap_hit = bool(any(h["nfev"] >= h["max_nfev"] for h in history))
    constraints_ok = bool(np.all(np.abs(k_vec) <= M37.K_BOUND + 1e-9) and np.all(fr >= 1.0 - M37.DF_BOUND - 1e-9)
                          and np.all(fr <= 1.0 + M37.DF_BOUND + 1e-9))
    depth_ok = bool(np.all(ev_final["z"] > 1e-9))
    gauge_ok = bool(abs(C_f[g, a] - gval) < 1e-7 and np.max(np.abs(C_f[root])) < 1e-9
                    and float(E33.geodesic_deg(R_f[root].T @ init_state["R"][root])) < 1e-9)
    cost_init_final_fs4 = ev_init_final["costs"]["4"]
    cost_final_fs4 = ev_final["costs"]["4"]
    cost_init_final_obj = ev_init_final["costs"][f"{final_fs:g}"]
    cost_final_obj = ev_final["costs"][f"{final_fs:g}"]
    overall_cost_fs4_decreased = bool(cost_final_fs4 < cost_init_final_fs4)
    final_stage_cost_decreased = bool(final_stage["data_cost_after"] < final_stage["data_cost_before"])
    reproj_improved = bool(ev_final["stats"]["obs"]["rms_px"] < ev_init_final["stats"]["obs"]["rms_px"]
                           and ev_final["stats"]["track_rms"]["rms_px"] < ev_init_final["stats"]["track_rms"]["rms_px"])
    ok_ba_converged = bool(conv_final and finite_ok and final_stage_cost_decreased and overall_cost_fs4_decreased
                           and reproj_improved and depth_ok and gauge_ok and constraints_ok)
    strict_converged_all_stages = bool(ok_ba_converged and all_stages_success and not any_stage_cap_hit)

    info = {
        "method": cfg["name"], "k_mode": cfg["k_mode"], "f_mode": cfg["f_mode"], "param_mode": cfg["param_mode"],
        "loss": final_stage["loss"], "final_f_scale_px": final_fs,
        "reg_w_k": cfg.get("reg_w_k", 0.0), "reg_w_s": cfg.get("reg_w_s", 0.0), "r0_sq": float(r0_sq),
        "init": "pinhole_jointR",
        "n_points": int(len(final_pc["sel"])), "n_obs": int(len(final_pc["obs"][0])),
        "n_points_original": int(len(orig_pc["sel"])), "n_obs_original": int(len(orig_pc["obs"][0])),
        "n_params": int(history[-1]["n_params"]), "n_center_free_params": int(history[-1]["n_center_free_params"]),
        "n_point_params": int(history[-1]["n_point_params"]), "n_rot_free_params": int(history[-1]["n_rot_free_params"]),
        "n_intr_free_params": int(history[-1]["n_intr_free_params"]), "n_k_free_params": int(history[-1]["n_k_free_params"]),
        "n_f_free_params": int(history[-1]["n_f_free_params"]),
        "gauge": {"root_idx": root, "root_node": nodes[root], "gauge_node_idx": int(g), "gauge_node": nodes[g],
                  "gauge_axis": int(a), "gauge_value_initial": float(gval), "gauge_value_after": float(C_f[g, a]),
                  "gauge_coord_abs_err": float(abs(C_f[g, a] - gval)), "root_center_max_abs": float(np.max(np.abs(C_f[root]))),
                  "root_rotation_change_deg": float(E33.geodesic_deg(R_f[root].T @ init_state["R"][root]))},
        "jacobian_check": jac_first, "stages": history, "filters": filter_infos,
        "final_stage": final_stage["stage"], "final_stage_success": bool(final_stage["success"]),
        "final_stage_status": int(final_stage["status"]), "final_stage_nfev": int(final_stage["nfev"]),
        "final_stage_max_nfev": int(final_stage["max_nfev"]),
        "final_stage_iteration_cap_hit": bool(final_stage["nfev"] >= final_stage["max_nfev"]),
        "all_stages_success": all_stages_success, "any_stage_cap_hit": any_stage_cap_hit, "converged_final": conv_final,
        "cost_initial_final_dataset_fs4": float(cost_init_final_fs4), "cost_final_final_dataset_fs4": float(cost_final_fs4),
        "cost_initial_final_dataset_final_objective": float(cost_init_final_obj),
        "cost_final_final_dataset_final_objective": float(cost_final_obj),
        "cost_initial_original_dataset_fs4": float(ev_init_orig_pin["costs"]["4"]),
        "cost_decreased_fs4_from_init": overall_cost_fs4_decreased,
        "final_stage_cost_decreased": final_stage_cost_decreased,
        "reproj_before": ev_init_final["stats"], "reproj_after": ev_final["stats"],
        "reproj_before_original_dataset": ev_init_orig_pin["stats"],
        "reproj_improved_from_init": reproj_improved,
        "full_obs_final_after_filter": full_obs_final,
        "min_depth_before": float(np.min(ev_init_final["z"])), "min_depth_after": float(np.min(ev_final["z"])),
        "all_depths_positive_after": depth_ok, "constraints_ok": constraints_ok, "finite_ok": finite_ok, "gauge_ok": gauge_ok,
        "k_stats": k_stats, "k_max_abs": float(np.max(np.abs(k_vec))), "k_per_node": k_per_node,
        "k_bound_hit_count": len(k_bound_hit), "k_at_bound_nodes": k_bound_hit, "shared_k_value": None,
        "f_ratio_stats": E33.stats(fr.tolist()), "f_ratio_per_node": f_ratio_per_node,
        "f_final_stats": E33.stats(f_vec.tolist()),
        "f_bound_hit_count": len(f_bound_hit), "f_at_bound_nodes": f_bound_hit,
        "corner_radial_scale_1_plus_k_r2": corner,
        "center_disp_vs_variant_init_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_disp_vs_variant_init_max": float(np.max(disp)),
        "rotation_change_vs_variant_init_nonroot_deg": E33.stats(rot_change[[i for i in range(len(nodes)) if i != root]].tolist()),
        "rotation_matrix_orthogonality_err": ortho_err,
        "time_opt_s": float(sum(h["time_s"] for h in history)),
        "time_variant_total_s": float(time.perf_counter() - t_var0),
        "ok_ba_converged": ok_ba_converged,
        "strict_converged_all_stages": strict_converged_all_stages,
    }
    return {"state": state, "info": info, "final_pc": final_pc}


# ---------------------------------------------------------------------------
# Evaluation helpers (GT eval only)
# ---------------------------------------------------------------------------
def center_summary_039(ev):
    ov = ev["overall"]
    per = {}
    for sc, d in ev["per_scene"].items():
        if "umeyama_center_err_abs" not in d:
            per[sc] = {"n_estimated": d.get("n_estimated"), "note": d.get("note")}
            continue
        per[sc] = {
            "n_estimated": d["n_estimated"], "n_gt_in_scene": d.get("n_gt_in_scene"),
            "abs_median": d["umeyama_center_err_abs"]["median"], "abs_rms": d["umeyama_center_err_abs_rms"],
            "rel_median": d["umeyama_center_err_rel_median"], "rel_rms": d["umeyama_center_err_rel_rms"],
            "horn_mAA": d.get("metric_style_horn", {}).get("mAA"),
            "horn_hits": d.get("metric_style_horn", {}).get("hits_by_threshold"),
            "umeyama_hits": d.get("threshold_hits_umeyama"),
        }
    return {
        "n_estimated": ov["n_estimated"],
        "abs_median": ov["abs_err"]["median"], "abs_rms": ov["abs_err_rms"],
        "abs_min": ov["abs_err"]["min"], "abs_max": ov["abs_err"]["max"],
        "rel_median": ov["rel_err_median"], "rel_rms": ov["rel_err_rms"],
        "rel_min": ov["rel_err"]["min"], "rel_max": ov["rel_err"]["max"],
        "per_scene": per,
    }


def metric_summary_039(met):
    b = met["breakdown"]
    per = {}
    for pg in b["per_gt_scene"]:
        sel = pg["selected"]
        per[pg["gt_scene"]] = {
            "user_scene": sel["user_scene"], "n_common": sel["n_common"], "mAA": sel["mAA"],
            "hits_beyond_to_dec": sel["hits_beyond_to_dec"], "hits_by_threshold": sel["hits_by_threshold"],
        }
    return {
        "score_percent": met["metric_score_percent"], "mAA_percent": b["mAA_percent"],
        "clusterness_percent": b["clusterness_percent"],
        "A_over_52": [int(b["numerator_hits_beyond_to_dec"]), int(b["mAA_denominator"])],
        "per_gt_scene": per,
        "crosscheck_breakdown_vs_metric_score": met["crosscheck_breakdown_vs_metric_score"],
        "crosscheck_abs_diff_percent": met["crosscheck_abs_diff_percent"],
    }


def evaluate_states_039(base, scene_map, states_by_comp, nodes_by_comp, tag, out_sub_path):
    centers = {nm: None for nm in base["names"]}
    rotations = {nm: None for nm in base["names"]}
    for cid, st in states_by_comp.items():
        for i, nm in enumerate(nodes_by_comp[cid]):
            centers[nm] = np.asarray(st["C"][i], dtype=np.float64).copy()
            rotations[nm] = np.asarray(st["R"][i], dtype=np.float64).copy()
    ev = E34.evaluate_centers(centers, base["labels"], base["names"], base["ths"], base["imc_metric"], base["scene_order"])
    met = E34.evaluate_submission_and_metric(tag, centers, scene_map, {"rotations": rotations},
                                             base["names"], base["tmp_gt"], base["tmp_th"], base["imc_metric"], out_sub_path)
    rot_eval = E33.eval_global_rotations(rotations, base["labels"], base["scene_order"])
    return {"centers": centers, "rotations": rotations, "centers_eval": ev, "metric": met, "rotation_eval": rot_eval,
            "submission_path": out_sub_path, "submission_sha256": sha256_file(out_sub_path)}


# ---------------------------------------------------------------------------
# One full variant run (selection -> pinhole BA -> radial BA -> eval)
# ---------------------------------------------------------------------------
def run_variant_flow(tag, category, label, sel_mode, seed, stages, filter_spec, out_sub_name, base, pipe):
    t0 = time.perf_counter()
    timings = {}
    t = time.perf_counter()
    selected = {}
    sel_stats = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        sel, sst = select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
        selected[cid] = sel
        sel_stats[f"comp{cid}"] = sst
    timings["selection_s"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    pinhole = build_pinhole_context(base, pipe, selected)
    timings["pinhole_ba_s"] = float(time.perf_counter() - t)
    pin_summary = {f"comp{cid}": {"fixedR": compact_pinhole_info(pinhole[cid]["rF"]["info"]),
                                  "jointR": compact_pinhole_info(pinhole[cid]["rJ"]["info"])} for cid in sorted(pinhole)}

    t = time.perf_counter()
    states = {}
    ba_infos = {}
    r0_info = {}
    for cid in sorted(pinhole):
        pc = pinhole[cid]
        nodes = pc["comp"]["nodes"]
        init_state = make_init_state_jointR(pc)
        r0_used, mean_r2_true = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
        rr = run_radial_variant(PRIMARY_CFG, pc, init_state, r0_used, nodes, base["Kinfo"], stages,
                                filter_spec=filter_spec, kps=base["kps"])
        states[cid] = rr["state"]
        ba_infos[f"comp{cid}"] = rr["info"]
        r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": float(mean_r2_true),
                                 "r0_source": "pinhole_jointR via EXP-037 compute_r0_sq code path"}
    timings["radial_ba_s"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    out_sub = os.path.join(EXP_DIR, out_sub_name) if out_sub_name else os.path.join(TMP_DIR, f"sub_{tag}.csv")
    ev = evaluate_states_039(base, pipe["scene_map"], states, {cid: pinhole[cid]["comp"]["nodes"] for cid in pinhole}, tag, out_sub)
    timings["eval_s"] = float(time.perf_counter() - t)
    timings["total_s"] = float(time.perf_counter() - t0)
    rec = {
        "tag": tag, "category": category, "label": label, "sel_mode": sel_mode,
        "seed": (None if seed is None else int(seed)),
        "config": PRIMARY_CFG, "stages_spec": stages, "filter_spec": filter_spec,
        "selection": sel_stats, "r0_sq": r0_info, "pinhole_ba_summary": pin_summary,
        "ba": ba_infos,
        "centers_summary": center_summary_039(ev["centers_eval"]),
        "metric_summary": metric_summary_039(ev["metric"]),
        "centers_eval": ev["centers_eval"], "metric": ev["metric"], "rotation_eval": ev["rotation_eval"],
        "rotation_global_median_deg": float(ev["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]),
        "submission_file": os.path.basename(out_sub), "submission_sha256": ev["submission_sha256"],
        "timings_s": timings,
    }
    return rec


def log_run(rec):
    log(f"\n--- {rec['tag']} [{rec['category']}] {rec['label']} ---")
    for cid in (0, 1):
        sk = f"comp{cid}"
        ss = rec["selection"][sk]
        log(f"  [{sk}] selection: mode={ss['sampling_mode']} seed={ss['sampling_seed']} pool_valid={ss['n_pool_valid']} pool_len>=3={ss['n_pool_multiview_len3plus']} quality_eligible={ss['n_pool_quality_eligible']} -> selected={ss['n_selected_tracks']} tracks / {ss['n_selected_observations']} obs (mean len {ss['selected_mean_length']:.3f}; len hist {ss['selected_length_hist']}; rms med/p90/max={ss['selected_track_rms_reproj_px']['median']:.3f}/{ss['selected_track_rms_reproj_px']['p90']:.3f}/{ss['selected_track_rms_reproj_px']['max']:.3f}px; rms>=10: {ss['selected_initial_rms_ge10_count']}, >=15: {ss['selected_initial_rms_ge15_count']}; parallax med={ss['selected_parallax_deg']['median']:.2f}deg min={ss['selected_parallax_deg']['min']:.2f}; ids_sha16={ss['selected_track_ids_sha256_16']})")
        ps = rec["pinhole_ba_summary"][sk]
        log(f"  [{sk}] pinhole fixedR nfev={ps['fixedR']['nfev']} status={ps['fixedR']['status']} cost {ps['fixedR']['cost_initial']:.3f}->{ps['fixedR']['cost_final']:.3f} | jointR nfev={ps['jointR']['nfev']} status={ps['jointR']['status']} cost {ps['jointR']['cost_initial']:.3f}->{ps['jointR']['cost_final']:.3f}")
        info = rec["ba"][sk]
        log(f"  [{sk}] radial: final_stage={info['final_stage']} success={info['final_stage_success']} status={info['final_stage_status']} nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} cap_hit={info['final_stage_iteration_cap_hit']} all_stages_success={info['all_stages_success']} any_stage_cap_hit={info['any_stage_cap_hit']} ok_ba_converged={info['ok_ba_converged']} strict_all_stages={info['strict_converged_all_stages']}")
        for h in info["stages"]:
            log(f"      [{h['stage']}] tracks={h['n_tracks']} obs={h['n_obs']} active={h['active']} n={h['n_active']} cap={h['max_nfev']} loss={h['loss']} fs={h['f_scale_px']}: success={h['success']} status={h['status']} nfev={h['nfev']} cost(fs={h['f_scale_px']:g}) {h['data_cost_before']:.4f}->{h['data_cost_after']:.4f} cost(fs=4) {h['data_cost_before_fs4']:.4f}->{h['data_cost_after_fs4']:.4f} | obs med {h['obs_median_before_px']:.4f}->{h['obs_median_after_px']:.4f} rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} | track rms {h['track_rms_before_px']:.4f}->{h['track_rms_after_px']:.4f} px | k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] t={h['time_s']:.2f}s" + (f" jac_fd_maxrel={h['jacobian_check']['max_rel_err']:.2e} passed={h['jacobian_check']['passed']}" if h.get("jacobian_check") else ""))
        for fi in info["filters"]:
            log(f"      [FILTER after {fi['after_stage']}] thr={fi['thr_px']}px min_obs/track={fi['min_obs_per_track']}: obs {fi['n_obs_before']}->{fi['n_obs_after']} (dropped {fi['n_obs_dropped_total']}: >thr {fi['n_obs_dropped_over_thr']}, short-track leftovers {fi['n_obs_dropped_with_short_tracks']}; frac {fi['frac_obs_dropped']*100:.3f}%) | tracks {fi['n_tracks_before']}->{fi['n_tracks_after']} (dropped <min_obs {fi['n_tracks_dropped_lt_min_obs']}; tracks with any obs>thr {fi['n_tracks_with_any_obs_over_thr']}) | dropped obs residual px med/mean/max={fi['dropped_obs_residual_px']['median']:.3f}/{fi['dropped_obs_residual_px']['mean']:.3f}/{fi['dropped_obs_residual_px']['max']:.3f} | kept obs med/rms approx max={fi['kept_obs_residual_px']['max']:.3f}")
        rb, ra = info["reproj_before"], info["reproj_after"]
        log(f"      final dataset ({info['n_points']} tracks/{info['n_obs']} obs): cost_fs4 {info['cost_initial_final_dataset_fs4']:.4f}->{info['cost_final_final_dataset_fs4']:.4f} (decreased={info['cost_decreased_fs4_from_init']}) cost_final_obj(fs={info['final_f_scale_px']:g}) {info['cost_initial_final_dataset_final_objective']:.4f}->{info['cost_final_final_dataset_final_objective']:.4f} | obs med {rb['obs']['median_px']:.4f}->{ra['obs']['median_px']:.4f} rms {rb['obs']['rms_px']:.4f}->{ra['obs']['rms_px']:.4f} p90 {ra['obs']['p90_px']:.4f} max {ra['obs']['max_px']:.3f} | track rms med {rb['track_rms']['median_px']:.4f}->{ra['track_rms']['median_px']:.4f} rms {rb['track_rms']['rms_px']:.4f}->{ra['track_rms']['rms_px']:.4f} | improved={info['reproj_improved_from_init']}")
        if info.get("full_obs_final_after_filter") is not None:
            fo = info["full_obs_final_after_filter"]
            log(f"      full original-obs final eval (kept X + S3 X for dropped tracks): n_obs={fo['reproj']['obs']['n_obs']} obs med/rms={fo['reproj']['obs']['median_px']:.4f}/{fo['reproj']['obs']['rms_px']:.4f}px track rms={fo['reproj']['track_rms']['rms_px']:.4f}px cost_fs4={fo['cost_fs4']:.4f}")
        ks, frs = info["k_stats"], info["f_ratio_stats"]
        log(f"      params: k min/med/max={ks['min']:+.5f}/{ks['median']:+.5f}/{ks['max']:+.5f} max|k|={info['k_max_abs']:.5f} k_bound_hits={info['k_bound_hit_count']} | f_ratio=[{frs['min']:.5f},{frs['max']:.5f}] f_bound_hits={info['f_bound_hit_count']} | corner_scale=[{info['corner_radial_scale_1_plus_k_r2']['min']:.4f},{info['corner_radial_scale_1_plus_k_r2']['max']:.4f}] | minDepth={info['min_depth_after']:.4f} | gauge_err={info['gauge']['gauge_coord_abs_err']:.1e} root_err={info['gauge']['root_center_max_abs']:.1e} rootrot={info['gauge']['root_rotation_change_deg']:.1e} | depths_ok={info['all_depths_positive_after']} bounds_ok={info['constraints_ok']} gauge_ok={info['gauge_ok']} finite_ok={info['finite_ok']} | opt_time={info['time_opt_s']:.2f}s")
    cs = rec["centers_summary"]; ms = rec["metric_summary"]
    log(f"  EVAL {rec['tag']}: absMed={cs['abs_median']:.6f} absRMS={cs['abs_rms']:.6f} relMed={cs['rel_median']*100:.4f}% relRMS={cs['rel_rms']*100:.4f}% | score={ms['score_percent']:.4f}% mAA={ms['mAA_percent']:.4f}% cluster={ms['clusterness_percent']:.1f}% A={ms['A_over_52'][0]}/{ms['A_over_52'][1]} | rot_med={rec['rotation_global_median_deg']:.3f}deg | sub_sha={rec['submission_sha256'][:16]}.. | time={rec['timings_s']['total_s']:.2f}s (pinhole {rec['timings_s']['pinhole_ba_s']:.2f}, radial {rec['timings_s']['radial_ba_s']:.2f})")
    for sc, d in cs["per_scene"].items():
        if "abs_median" in d:
            log(f"      [{sc}] absMed={d['abs_median']:.5f} relMed={d['rel_median']*100:.4f}% relRMS={d['rel_rms']*100:.4f}% Horn mAA={d['horn_mAA']} hits={d['horn_hits']} Umeyama hits={d['umeyama_hits']}")
    for pg, d in ms["per_gt_scene"].items():
        log(f"      metric[{pg}] -> {d['user_scene']}: mAA={d['mAA']*100:.2f}% beyond={d['hits_beyond_to_dec']} hits={d['hits_by_threshold']}")


# ---------------------------------------------------------------------------
# Baseline reproduction / criteria
# ---------------------------------------------------------------------------
def baseline_reproduction_check(rec, r37):
    v = r37["variants"]["staged_fk_scaled_centered"]
    checks = {}
    comp_ok = True
    for cid in (0, 1):
        info = rec["ba"][f"comp{cid}"]
        ref = v["ba"][f"comp{cid}"]
        cost_diff = abs(info["cost_final_final_dataset_fs4"] - float(ref["cost_final_data"]))
        kdiff = max(abs(info["k_per_node"][nm] - float(ref["k_per_node"][nm])) for nm in ref["k_per_node"])
        fdiff = max(abs(info["f_ratio_per_node"][nm] - float(ref["f_ratio_per_node"][nm])) for nm in ref["f_ratio_per_node"])
        nfev_ok = bool(info["final_stage_nfev"] == ref["final_stage_nfev"])
        status_ok = bool(info["final_stage_status"] == ref["final_stage_status"])
        ok_c = bool(nfev_ok and status_ok and cost_diff < 1e-6 and kdiff < 1e-7 and fdiff < 1e-7)
        checks[f"comp{cid}"] = {
            "ok": ok_c, "nfev_now_vs_stored": [info["final_stage_nfev"], ref["final_stage_nfev"]],
            "status_now_vs_stored": [info["final_stage_status"], ref["final_stage_status"]],
            "cost_now_vs_stored": [info["cost_final_final_dataset_fs4"], float(ref["cost_final_data"])],
            "cost_abs_diff": float(cost_diff), "max_abs_k_diff": float(kdiff), "max_abs_f_ratio_diff": float(fdiff),
        }
        comp_ok = comp_ok and ok_c
    ov = rec["centers_eval"]["overall"]
    ref_ov = v["centers_eval"]["overall"]
    cnow = {"abs_median": ov["abs_err"]["median"], "abs_rms": ov["abs_err_rms"],
            "rel_median": ov["rel_err_median"], "rel_rms": ov["rel_err_rms"]}
    cref = {"abs_median": ref_ov["abs_err"]["median"], "abs_rms": ref_ov["abs_err_rms"],
            "rel_median": ref_ov["rel_err_median"], "rel_rms": ref_ov["rel_err_rms"]}
    cdiffs = {k: abs(float(cnow[k]) - float(cref[k])) for k in cnow}
    center_ok = bool(max(cdiffs.values()) < 1e-6)
    met = rec["metric"]
    ref_met = v["metric"]
    m_now = [met["metric_score_percent"], met["breakdown"]["mAA_percent"], met["breakdown"]["clusterness_percent"]]
    m_ref = [float(ref_met["metric_score_percent"]), float(ref_met["breakdown"]["mAA_percent"]), float(ref_met["breakdown"]["clusterness_percent"])]
    mdiffs = [abs(a - b) for a, b in zip(m_now, m_ref)]
    metric_ok = bool(max(mdiffs) < 1e-6)
    ref_sub_path = os.path.join(EXP_DIR, v["submission_file"])
    ref_sha = sha256_file(ref_sub_path)
    sha_ok = bool(rec["submission_sha256"] == ref_sha)
    passed = bool(comp_ok and center_ok and metric_ok and sha_ok)
    return {
        "passed": passed, "components": checks,
        "center_now": cnow, "center_stored": cref, "center_abs_diffs": cdiffs, "center_ok": center_ok,
        "metric_now": m_now, "metric_stored": m_ref, "metric_abs_diffs": mdiffs, "metric_ok": metric_ok,
        "submission_sha_now": rec["submission_sha256"], "submission_sha_exp037": ref_sha, "submission_sha_equal": sha_ok,
    }


def criteria_for_variant(rec, base_rec, sanity_ok, baseline_ok):
    ov = rec["centers_eval"]["overall"]
    base_ov = base_rec["centers_eval"]["overall"]
    met = rec["metric"]
    base_met = base_rec["metric"]
    metrics4 = {}
    for k, v, bv in (("abs_median", ov["abs_err"]["median"], base_ov["abs_err"]["median"]),
                     ("abs_rms", ov["abs_err_rms"], base_ov["abs_err_rms"]),
                     ("rel_median", ov["rel_err_median"], base_ov["rel_err_median"]),
                     ("rel_rms", ov["rel_err_rms"], base_ov["rel_err_rms"])):
        metrics4[k] = {"method": float(v), "baseline": float(bv), "diff": float(v - bv),
                       "reduction": float(1.0 - v / bv), "improved": bool(v < bv - 1e-12)}
    score = float(met["metric_score_percent"])
    maa = float(met["breakdown"]["mAA_percent"])
    cluster = float(met["breakdown"]["clusterness_percent"])
    base_score = float(base_met["metric_score_percent"])
    base_maa = float(base_met["breakdown"]["mAA_percent"])
    metric_strict_up = bool(score > base_score + 1e-9 and maa > base_maa + 1e-9)
    metric_not_lower = bool(score >= base_score - 1e-9 and maa >= base_maa - 1e-9)
    rel_rms_improved = bool(ov["rel_err_rms"] < base_ov["rel_err_rms"] - 1e-12)
    conv_comp = {ck: bool(rec["ba"][ck]["ok_ba_converged"]) for ck in ("comp0", "comp1")}
    strict_comp = {ck: bool(rec["ba"][ck]["strict_converged_all_stages"]) for ck in ("comp0", "comp1")}
    ba_converged = bool(all(conv_comp.values()))
    strict_all_stages = bool(all(strict_comp.values()))
    scene_detail = {}
    for sc, ms in rec["centers_eval"]["per_scene"].items():
        bs = base_rec["centers_eval"]["per_scene"].get(sc, {})
        if "umeyama_center_err_abs" not in ms or "umeyama_center_err_abs" not in bs:
            continue
        rel_ratio = float(ms["umeyama_center_err_rel_median"] / bs["umeyama_center_err_rel_median"])
        abs_ratio = float(ms["umeyama_center_err_abs"]["median"] / bs["umeyama_center_err_abs"]["median"])
        scene_detail[sc] = {
            "rel_median_ratio_vs_baseline": rel_ratio, "abs_median_ratio_vs_baseline": abs_ratio,
            "rel_median_reduction": 1.0 - rel_ratio, "abs_median_reduction": 1.0 - abs_ratio,
            "guard_ratio_le_1p25": bool(rel_ratio <= 1.25),
            "method_abs_median": float(ms["umeyama_center_err_abs"]["median"]),
            "method_rel_median": float(ms["umeyama_center_err_rel_median"]),
            "method_rel_rms": float(ms["umeyama_center_err_rel_rms"]),
        }
    per_scene_metric = {}
    bs_m = base_rec["metric"]["breakdown"]["per_gt_scene"]
    base_pg = {pg["gt_scene"]: pg["selected"] for pg in bs_m}
    for pg in met["breakdown"]["per_gt_scene"]:
        gs = pg["gt_scene"]; sel = pg["selected"]; bsel = base_pg.get(gs, {})
        per_scene_metric[gs] = {
            "user_scene": sel["user_scene"], "mAA": sel["mAA"], "baseline_mAA": bsel.get("mAA"),
            "hits_beyond_to_dec": sel["hits_beyond_to_dec"], "baseline_hits_beyond_to_dec": bsel.get("hits_beyond_to_dec"),
            "hits_by_threshold": sel["hits_by_threshold"],
        }
    positive = bool(sanity_ok and baseline_ok and ba_converged and cluster >= 100.0 - 1e-9
                    and (metric_strict_up or (rel_rms_improved and metric_not_lower)))
    any_imp = bool(any(x["improved"] for x in metrics4.values()) or metric_strict_up)
    status = "positive" if positive else ("partial" if (ba_converged and any_imp) else "negative")
    return {
        "sanity_ok": bool(sanity_ok), "baseline_reproduction_ok": bool(baseline_ok),
        "ba_converged": ba_converged, "ba_converged_components": conv_comp,
        "strict_converged_all_stages": strict_all_stages, "strict_components": strict_comp,
        "center_metrics": metrics4,
        "any_center_metric_improved": bool(any(x["improved"] for x in metrics4.values())),
        "all4_center_metrics_improved": bool(all(x["improved"] for x in metrics4.values())),
        "scene_detail": scene_detail,
        "metric_score_percent": score, "metric_mAA_percent": maa, "metric_clusterness_percent": cluster,
        "A_over_52": [int(met["breakdown"]["numerator_hits_beyond_to_dec"]), int(met["breakdown"]["mAA_denominator"])],
        "delta_score_pp_vs_exp037": float(score - base_score), "delta_mAA_pp_vs_exp037": float(maa - base_maa),
        "metric_strictly_up": metric_strict_up, "metric_not_lower": metric_not_lower,
        "rel_rms_improved": rel_rms_improved,
        "delta_vs_colmap_pinhole_score_pp": float(score - COLMAP_PINHOLE_REF["score_percent"]),
        "delta_vs_colmap_pinhole_mAA_pp": float(maa - COLMAP_PINHOLE_REF["mAA_percent"]),
        "gap_to_colmap_simple_radial_score_pp": float(COLMAP_RADIAL_REF["score_percent"] - score),
        "gap_to_colmap_simple_radial_mAA_pp": float(COLMAP_RADIAL_REF["mAA_percent"] - maa),
        "per_scene_metric": per_scene_metric,
        "positive": positive, "verdict": status,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    if os.path.isdir(TMP_DIR):
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # Pre-registration written BEFORE any real data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    e37_sha = sha256_file(E37_PATH)
    e38_sha = sha256_file(E38_PATH)
    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                      "size": int(os.stat(exp_log_path).st_size)}
    extra_readonly = build_extra_readonly()
    snap_targets = BASE_PROTECTED + extra_readonly
    snap_before = snapshot_targets(snap_targets)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-039: Track-quality selection + robust outlier rejection / two-stage robust schedule on EXP-037 primary sqc radial BA (ETs)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: EXP-037={e37_sha[:16]}.. EXP-038={e38_sha[:16]}.. | pre-registration sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-039", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start,
                 "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": {"EXP-037": e37_sha, "EXP-038": e38_sha},
                 "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
                 "pre_registration": PRE_REG, "variants_fixed_order": [v["tag"] for v in VARIANTS]},
        "sanity": {}, "flow_reproduction": {}, "runs": {}, "baseline_reproduction": {},
        "criteria": {}, "seed_check": {}, "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity: orientation unit test / pycolmap SIMPLE_RADIAL validation / synthetic radial BA / pinhole equivalence")
    t0 = time.perf_counter()
    unit_or = M37.orientation_unit_test_037()
    formula = M37.M.pycolmap_simple_radial_validation()
    syn_rad = M37.M.synthetic_radial_ba_sanity()
    equiv = M37.M.pinhole_model_equivalence_check()
    static_ok = bool(unit_or["passed"] and formula["passed"] and syn_rad["passed"] and equiv["passed"])
    res["sanity"] = {"orientation_h5_unit_test": unit_or, "simple_radial_pycolmap_validation": formula,
                     "synthetic_radial_ba_reuse": syn_rad, "radial_model_pinhole_equivalence_reuse": equiv,
                     "static_sanity_passed": static_ok}
    log(f"  orientation={unit_or['passed']} | pycolmap SIMPLE_RADIAL max_diff={formula['max_abs_diff_px']:.2e}px passed={formula['passed']} | synthetic radial BA={syn_rad['passed']} | pinhole equiv={equiv['passed']} -> static_ok={static_ok}")
    timings["static_sanity_s"] = float(time.perf_counter() - t0)

    # ---------------- 1. static data + RA/TA/tracks pool reproduction ----------------
    log("\n[1] ETs data load + EXP-033 RA / EXP-034 TA / EXP-035 tracks & triangulation pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    r34 = base["r34"]
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']}")
    for cid in (0, 1):
        ps = pipe["pools"][cid]["stats"]
        tr = ps["triangulation"]
        vt = [r for r in pipe["pools"][cid]["valid_tracks"] if r["length"] >= 3]
        elig = [r for r in vt if r["rms_reproj_px"] <= Q_RMS_MAX_PX and r["parallax_deg"] >= Q_PAR_MIN_DEG]
        log(f"  comp{cid}: nodes={ps['n_nodes']} edges={ps['n_edges']} tracks>=2={ps['n_tracks_ge2']} conflicts={ps['n_conflicts_discarded']} valid_points={tr['n_valid_points']} len>=3={tr['n_valid_multiview_len3plus']} quality_eligible(rms<=5px & par>=5deg)={len(elig)}")
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r37 = json.load(open(E37_JSON_PATH, "r", encoding="utf-8"))
    r38 = json.load(open(E38_JSON_PATH, "r", encoding="utf-8"))

    # ---------------- 2. baseline reproduction ----------------
    log("\n[2] Baseline reproduction: deterministic EXP-035/037 top-2000 + EXP-037 primary staged_fk_scaled_centered")
    rec0 = run_variant_flow("baseline_repro", "baseline_reproduction",
                            "baseline reproduction: EXP-035/037 deterministic top-2000 + EXP-037 primary sqc",
                            "baseline_top2000", None, STAGE_BASE, None, "EXP-039_submission_baseline_repro.csv", base, pipe)
    log_run(rec0)
    brep = baseline_reproduction_check(rec0, r37)
    res["runs"]["baseline_repro"] = rec0
    res["baseline_reproduction"] = brep
    log(f"  baseline reproduction check vs stored EXP-037: passed={brep['passed']} | comp0 nfev={brep['components']['comp0']['nfev_now_vs_stored']} status={brep['components']['comp0']['status_now_vs_stored']} cost_diff={brep['components']['comp0']['cost_abs_diff']:.2e} kdiff={brep['components']['comp0']['max_abs_k_diff']:.2e} | comp1 nfev={brep['components']['comp1']['nfev_now_vs_stored']} status={brep['components']['comp1']['status_now_vs_stored']} cost_diff={brep['components']['comp1']['cost_abs_diff']:.2e} kdiff={brep['components']['comp1']['max_abs_k_diff']:.2e}")
    log(f"    center diffs vs stored: {brep['center_abs_diffs']} ok={brep['center_ok']} | metric diffs: {brep['metric_abs_diffs']} ok={brep['metric_ok']} | submission sha equal={brep['submission_sha_equal']} ({brep['submission_sha_now'][:16]}.. vs {brep['submission_sha_exp037'][:16]}..)")

    # ---------------- 3. main variants ----------------
    log("\n[3] Main variants (A quality selection / B robust outlier & schedule / C combination)")
    for v in VARIANTS:
        stages = STAGES_BY_KEY[v["stages_key"]]
        fspec = FILTERS_BY_KEY.get(v["filter_key"]) if v["filter_key"] else None
        rec = run_variant_flow(v["tag"], v["category"], v["label"], v["sel_mode"], v["seed"], stages, fspec, v["out_sub"], base, pipe)
        log_run(rec)
        res["runs"][v["tag"]] = rec
        timings[f"run_{v['tag']}_s"] = float(rec["timings_s"]["total_s"])

    # ---------------- 4. criteria ----------------
    log("\n[4] Pre-registered criteria (vs reproduced EXP-037 primary; COLMAP refs from log)")
    all_runs_for_jac = ["baseline_repro"] + [v["tag"] for v in VARIANTS]
    jac_all_ok = bool(all(res["runs"][t]["ba"][ck]["jacobian_check"]["passed"]
                          for t in all_runs_for_jac for ck in ("comp0", "comp1")))
    sanity_ok = bool(static_ok and flow_repro_ok and jac_all_ok)
    res["criteria"]["sanity_ok"] = sanity_ok
    res["criteria"]["sanity_detail"] = {"static_sanity": static_ok, "flow_reproduction": flow_repro_ok,
                                        "all_runs_jacobian_fd_passed": jac_all_ok}
    baseline_ok = bool(brep["passed"])
    res["criteria"]["baseline_reproduction_ok"] = baseline_ok
    base_rec = res["runs"]["baseline_repro"]
    per_var = {}
    for v in VARIANTS:
        tag = v["tag"]
        cr = criteria_for_variant(res["runs"][tag], base_rec, sanity_ok, baseline_ok)
        cr["category"] = v["category"]
        cr["label"] = v["label"]
        per_var[tag] = cr
        log(f"  [{tag}] ba_converged={cr['ba_converged']} (comp0/1={cr['ba_converged_components']}) strict_all_stages={cr['strict_converged_all_stages']} | center: absMed {cr['center_metrics']['abs_median']['reduction']*100:+.2f}% absRMS {cr['center_metrics']['abs_rms']['reduction']*100:+.2f}% relMed {cr['center_metrics']['rel_median']['reduction']*100:+.2f}% relRMS {cr['center_metrics']['rel_rms']['reduction']*100:+.2f}% | metric score={cr['metric_score_percent']:.4f}% mAA={cr['metric_mAA_percent']:.4f}% cluster={cr['metric_clusterness_percent']:.1f}% A={cr['A_over_52']} dScore={cr['delta_score_pp_vs_exp037']:+.4f}pp dmAA={cr['delta_mAA_pp_vs_exp037']:+.4f}pp | metric_strict_up={cr['metric_strictly_up']} relRMS_improved={cr['rel_rms_improved']} metric_not_lower={cr['metric_not_lower']} -> positive={cr['positive']} verdict={cr['verdict']}")
        for sc, sd in cr["scene_detail"].items():
            log(f"      [{sc}] relMed ratio={sd['rel_median_ratio_vs_baseline']:.3f} absMed ratio={sd['abs_median_ratio_vs_baseline']:.3f} guard<=1.25={sd['guard_ratio_le_1p25']} | method absMed={sd['method_abs_median']:.5f} relMed={sd['method_rel_median']*100:.4f}% relRMS={sd['method_rel_rms']*100:.4f}%")
    cand_tags = [v["tag"] for v in VARIANTS]
    conv_pool = [t for t in cand_tags if per_var[t]["ba_converged"] and per_var[t]["metric_clusterness_percent"] >= 100.0 - 1e-9]
    pool = conv_pool if conv_pool else cand_tags
    best_tag = sorted(pool, key=lambda t: (-per_var[t]["metric_score_percent"], -per_var[t]["metric_mAA_percent"],
                                           per_var[t]["center_metrics"]["rel_rms"]["method"],
                                           per_var[t]["center_metrics"]["abs_median"]["method"]))[0]
    positives = [t for t in cand_tags if per_var[t]["positive"]]
    overall_positive = bool(per_var[best_tag]["positive"])
    res["criteria"].update({
        "per_variant": per_var, "candidate_tags": cand_tags, "converged_clusterness_pool": conv_pool,
        "best_variant": best_tag, "best_variant_rule": PRE_REG["criteria"]["best_variant_rule"],
        "positive_variants": positives, "overall_positive": overall_positive,
        "overall_verdict": ("positive" if overall_positive else "negative"),
        "baseline_ref_reproduced": {
            "score_percent": base_rec["metric"]["metric_score_percent"],
            "mAA_percent": base_rec["metric"]["breakdown"]["mAA_percent"],
            "clusterness_percent": base_rec["metric"]["breakdown"]["clusterness_percent"],
            "abs_median": base_rec["centers_eval"]["overall"]["abs_err"]["median"],
            "abs_rms": base_rec["centers_eval"]["overall"]["abs_err_rms"],
            "rel_median": base_rec["centers_eval"]["overall"]["rel_err_median"],
            "rel_rms": base_rec["centers_eval"]["overall"]["rel_err_rms"]},
        "exp037_stored_ref": REF_EXP037, "colmap_pinhole_ref": COLMAP_PINHOLE_REF, "colmap_simple_radial_ref": COLMAP_RADIAL_REF,
    })
    log(f"  best_variant={best_tag} (pool={pool}); positives={positives}; overall_verdict={res['criteria']['overall_verdict']}")

    # ---------------- 5. optional 2-seed robustness check ----------------
    log("\n[5] Optional 2-seed robustness check (descriptive; does not change main verdict)")
    elapsed = time.perf_counter() - t_script0
    seed_plan = None
    seed_skip_reason = None
    best_short = [v["short"] for v in VARIANTS if v["tag"] == best_tag][0]
    if best_tag in ("B1_outlier_reject", "B2_tight_schedule"):
        seed_plan = {"sel_mode": "random_uniform_multiview_2000", "stages_key": ("B1" if best_tag.startswith("B1") else "B2"),
                     "filter_key": ("B1" if best_tag.startswith("B1") else None), "short": best_short}
    elif best_tag == "C1_quality_plus_outlier":
        seed_plan = {"sel_mode": "quality_gated_random_2000", "stages_key": "B1", "filter_key": "B1", "short": best_short}
    elif best_tag == "A1_quality_top2000":
        seed_plan = {"sel_mode": "quality_gated_random_2000", "stages_key": "base", "filter_key": None, "short": best_short}
    elif best_tag == "A2_quality_all":
        seed_skip_reason = "best_variant_is_deterministic_full_eligible_pool_no_stochastic_component"
    if seed_plan is not None and elapsed > SEED_TIME_LIMIT_S:
        seed_skip_reason = f"elapsed_{elapsed:.1f}s_exceeds_seed_check_limit_{SEED_TIME_LIMIT_S:.0f}s"
        seed_plan = None
    seed_res = {"performed": False, "skip_reason": seed_skip_reason, "plan": seed_plan, "runs": {}, "comparison_vs_exp038": {}}
    if seed_plan is not None:
        seed_res["performed"] = True
        seed_res["rule"] = ("best variant seed-dependent form: B1/B2 -> EXP-038 random_uniform_multiview_2000 tracks + best B stage; "
                            "C1 -> quality_gated_random_2000 tracks + B1 stage; A1 -> quality_gated_random_2000 tracks + baseline stages")
        stages_s = STAGES_BY_KEY[seed_plan["stages_key"]]
        fspec_s = FILTERS_BY_KEY.get(seed_plan["filter_key"]) if seed_plan["filter_key"] else None
        for sd in SEED_LIST:
            tag = f"seed_{sd}_{seed_plan['short']}"
            out_sub = f"EXP-039_submission_seed{sd}_{seed_plan['short']}.csv"
            rec = run_variant_flow(tag, "seed_robustness_best_variant",
                                   f"seed robustness check of best variant {best_tag} on EXP-038 seed_{sd} rule ({seed_plan['sel_mode']})",
                                   seed_plan["sel_mode"], sd, stages_s, fspec_s, out_sub, base, pipe)
            log_run(rec)
            seed_res["runs"][tag] = rec
            ref38 = r38["runs"][f"seed_{sd}"]
            ref_ba = ref38["ba"]
            cmp = {
                "exp038_baseline": {"score_percent": float(ref38["metric"]["score_percent"]),
                                    "mAA_percent": float(ref38["metric"]["mAA_percent"]),
                                    "clusterness_percent": float(ref38["metric"]["clusterness_percent"]),
                                    "abs_median": float(ref38["centers_eval"]["abs_median"]),
                                    "rel_rms": float(ref38["centers_eval"]["rel_rms"]),
                                    "comp0_final_nfev": int(ref_ba["comp0"]["final_stage_nfev"]),
                                    "comp0_status": int(ref_ba["comp0"]["final_stage_status"]),
                                    "comp0_ok": bool(ref_ba["comp0"]["ok_ba_converged"]),
                                    "comp1_final_nfev": int(ref_ba["comp1"]["final_stage_nfev"]),
                                    "comp1_status": int(ref_ba["comp1"]["final_stage_status"]),
                                    "comp1_ok": bool(ref_ba["comp1"]["ok_ba_converged"])},
                "this_run": {"score_percent": float(rec["metric_summary"]["score_percent"]),
                             "mAA_percent": float(rec["metric_summary"]["mAA_percent"]),
                             "clusterness_percent": float(rec["metric_summary"]["clusterness_percent"]),
                             "abs_median": float(rec["centers_summary"]["abs_median"]),
                             "rel_rms": float(rec["centers_summary"]["rel_rms"]),
                             "comp0_final_nfev": int(rec["ba"]["comp0"]["final_stage_nfev"]),
                             "comp0_status": int(rec["ba"]["comp0"]["final_stage_status"]),
                             "comp0_ok": bool(rec["ba"]["comp0"]["ok_ba_converged"]),
                             "comp0_all_stages_success": bool(rec["ba"]["comp0"]["all_stages_success"]),
                             "comp1_final_nfev": int(rec["ba"]["comp1"]["final_stage_nfev"]),
                             "comp1_status": int(rec["ba"]["comp1"]["final_stage_status"]),
                             "comp1_ok": bool(rec["ba"]["comp1"]["ok_ba_converged"]),
                             "comp1_all_stages_success": bool(rec["ba"]["comp1"]["all_stages_success"])},
            }
            cmp["delta_score_pp"] = cmp["this_run"]["score_percent"] - cmp["exp038_baseline"]["score_percent"]
            cmp["delta_mAA_pp"] = cmp["this_run"]["mAA_percent"] - cmp["exp038_baseline"]["mAA_percent"]
            cmp["delta_rel_rms_pp"] = (cmp["this_run"]["rel_rms"] - cmp["exp038_baseline"]["rel_rms"]) * 100.0
            cmp["delta_abs_median_m"] = cmp["this_run"]["abs_median"] - cmp["exp038_baseline"]["abs_median"]
            seed_res["comparison_vs_exp038"][tag] = cmp
            log(f"  seed comparison [{tag}] vs EXP-038 seed_{sd}: score {cmp['exp038_baseline']['score_percent']:.4f}%->{cmp['this_run']['score_percent']:.4f}% ({cmp['delta_score_pp']:+.4f}pp), mAA {cmp['exp038_baseline']['mAA_percent']:.4f}%->{cmp['this_run']['mAA_percent']:.4f}% ({cmp['delta_mAA_pp']:+.4f}pp), relRMS {cmp['exp038_baseline']['rel_rms']*100:.4f}%->{cmp['this_run']['rel_rms']*100:.4f}% ({cmp['delta_rel_rms_pp']:+.4f}pp), absMed {cmp['exp038_baseline']['abs_median']:.5f}->{cmp['this_run']['abs_median']:.5f} m ({cmp['delta_abs_median_m']:+.5f}); comp0 ok {cmp['exp038_baseline']['comp0_ok']}->{cmp['this_run']['comp0_ok']}, comp1 ok {cmp['exp038_baseline']['comp1_ok']}->{cmp['this_run']['comp1_ok']}")
    else:
        log(f"  seed check skipped: {seed_skip_reason}")
    res["seed_check"] = seed_res

    # ---------------- 6. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-039_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
    if os.path.isdir(TMP_DIR):
        for dirpath, dirnames, filenames in os.walk(TMP_DIR):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    cleanup["removed_bytes"] += int(os.path.getsize(fp))
                    cleanup["removed_files"].append(os.path.relpath(fp, ROOT).replace("\\", "/"))
                    os.remove(fp)
                except Exception as ex:
                    cleanup.setdefault("errors", []).append(str(ex))
        try:
            shutil.rmtree(TMP_DIR, ignore_errors=True)
            cleanup["tmp_dir_removed"] = not os.path.exists(TMP_DIR)
        except Exception as ex:
            cleanup.setdefault("errors", []).append(str(ex))
    timings["cleanup_s"] = float(time.perf_counter() - t_clean0)
    res["cleanup"] = cleanup

    snap_after = snapshot_targets(snap_targets)
    integrity_all = compare_snapshots(snap_before, snap_after)
    base_prefixes = [t.replace("\\", "/").rstrip("/") + "/" for t in BASE_PROTECTED if os.path.isdir(os.path.join(ROOT, t))]
    base_set = set(BASE_PROTECTED)

    def _is_prot(k):
        return bool(k in base_set or any(k.startswith(pref) for pref in base_prefixes))

    snap_before_prot = {k: v for k, v in snap_before.items() if _is_prot(k)}
    snap_after_prot = {k: v for k, v in snap_after.items() if _is_prot(k)}
    integrity_prot = compare_snapshots(snap_before_prot, snap_after_prot)
    exp_log_after_script = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                            "size": int(os.stat(exp_log_path).st_size)}
    res["integrity"] = {
        "protected_targets": BASE_PROTECTED, "extra_readonly_targets": extra_readonly,
        "protected_snapshot_compare": integrity_prot, "all_targets_snapshot_compare": integrity_all,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after_script),
        "experiment_log_before": exp_log_before, "experiment_log_after_script": exp_log_after_script,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change); EXP-033..038 artifacts and __pycache__ are extra read-only checks.",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["ok"] = True

    log("\n[6] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033..038 artifacts and __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {res['integrity']['experiment_log_untouched_by_script']}")
    log("\n[7] Done. Results JSON: work/experiments/EXP-039_results.json")

    write_json(OUT_JSON, res)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        try:
            log("FATAL EXCEPTION:\n" + tb)
            with open(OUT_LOG, "w", encoding="utf-8") as f:
                f.write("\n".join(LOG_LINES) + "\n")
        except Exception:
            pass
        raise
