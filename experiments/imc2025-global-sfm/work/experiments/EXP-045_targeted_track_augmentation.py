#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-045: Low-support camera targeted additive trajectory augmentation (A, primary)
+ optional high-tail camera local upper-tail soft reweighting (B, exploratory deterministic only)
on top of EXP-040 V2 / EXP-041 C1 coverage-aware radial BA (ETs).

Read-only in-memory reuse: EXP-033..041 modules/helpers, EXP-044 spread helpers;
ETs featureout keypoints/matches; EXP-038 static data + pipeline; EXP-039 selection/eval; EXP-040 V2 weights;
EXP-041 C1 stages (S1 60 / S2 150 / S3 1500 reweight_cov / weighted S4 cap4800).
Pure CPU 4 threads, no GPU, no external weights, no Kaggle. GT only for evaluation/diagnostics.
Preregistration is written at start before any real-data BA computation.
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
from collections import Counter, defaultdict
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-045_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E41_PATH = os.path.join(EXP_DIR, "EXP-041_v2_convergence.py")
E44_PATH = os.path.join(EXP_DIR, "EXP-044_irls_local_ba.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E44_JSON_PATH = os.path.join(EXP_DIR, "EXP-044_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-045_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-045_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-045_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-045_runs_summary.csv")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M41 = _load_module("exp041_ref_for_exp045", E41_PATH)
M40 = M41.M40
M39 = M40.M39
M38 = M40.M38
M37 = M40.M37
E33 = M40.E33
E34 = M40.E34
E35 = M40.E35
M44 = _load_module("exp044_ref_for_exp045", E44_PATH)
for _mod in (M41, M40, M39, M38, M37, getattr(M37, "M", None), M44):
    if _mod is not None and hasattr(_mod, "TMP_DIR"):
        _mod.TMP_DIR = TMP_DIR

# ---------------------------------------------------------------------------
# Fixed design constants (GT-free; frozen in preregistration)
# ---------------------------------------------------------------------------
SEED = 20261222
TRACK_CAP = 2000
OUTLIER_THR_PX = M40.OUTLIER_THR_PX            # 8.0
REWEIGHT_SCALE_PX = M40.REWEIGHT_SCALE_PX      # 4.0
REWEIGHT_W_FLOOR = M40.REWEIGHT_W_FLOOR        # 0.02
COV_KEEP_FRAC = M40.COV_KEEP_FRAC              # 0.80
COV_MIN_OBS_IMAGE = M40.COV_MIN_OBS_IMAGE      # 50
S1_CAP, S2_CAP, S3_CAP, C1_S4_CAP = 60, 150, 1500, 4800
SEEDS = [101, 202, 303]

# Augmentation (A) fixed GT-free rules
TARGET_PCTL = 25.0              # per-component baseline per-camera obs <= Q1 (numpy linear)
AUG_GATE_RMS_PX = 10.0          # initial triangulation RMS <= 10 px
AUG_GATE_PAR_DEG = 5.0          # parallax >= 5 deg
AUG_MIN_LEN = 3
AUG_BUDGET_PER_COMP = 300       # max appended tracks per component
AUG_QUOTA_PER_TARGET = AUG_BUDGET_PER_COMP // 3   # 100 per target in round 1

# B exploratory fixed GT-free rules
B_TAIL_LOSS_FACTOR = 1.5        # high-tail camera: C1-det S3 V2 weight loss > 1.5 * component mean
B_TAIL_THR_PX = 6.0             # local threshold for high-tail cameras (others keep 8 px)
B_TAIL_KEEP_FRAC = 0.98         # per high-tail camera retained weight >= 98% (weight loss <= 2%)
B_TIME_GATE_S = 510.0           # start B only if elapsed wall after A runs < 510 s

PRIMARY_CFG = dict(M41.PRIMARY_CFG)
STAGES_C1 = [dict(s) for s in M41.VARIANTS["C1_v2_budget4800"]["stages"]]

# Stored references (read from JSON at runtime; exact literals also frozen in prereg)
C1_DET_REF = {
    "score_percent": 57.53424657534247,
    "mAA_percent": 40.38461538461539,
    "clusterness_percent": 100.0,
    "abs_median": 0.02516621637459111,
    "abs_rms": 0.03609014107330941,
    "rel_median": 0.005709586716057155,
    "rel_rms": 0.008717218715371483,
    "submission_sha256": "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a",
    "comp0_stages_nfev": [4, 5, 94, 82],
    "comp1_stages_nfev": [4, 21, 474, 2437],
    "comp0_s4_status": 2, "comp1_s4_status": 2,
    "comp0_s4_cost": 6265.536086932116,
    "comp1_s4_cost": 6259.715868008873,
}
C1_3SEED_REF = {
    "score_percent_mean": 54.83945785315649,
    "mAA_percent_mean": 37.820512820512825,
    "rel_rms_mean": 0.007885326255960641,
    "abs_median_mean": 0.023416933398374723,
    "abs_rms_mean": 0.032269039255216896,
    "rel_median_mean": 0.005459739973157171,
}
EXP038_4SEED_REF = {"score_percent_mean": 52.8670, "mAA_percent_mean": 36.0577, "rel_rms_mean": 0.00828672}
COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}
# Target cameras derived GT-free from deterministic baseline (obs <= Q1): recorded in prereg too
TARGET_CAMS_EXPECTED = {
    0: ["another_et_another_et008.png", "another_et_another_et009.png", "another_et_another_et010.png"],
    1: ["et_et000.png", "et_et003.png", "et_et004.png"],
}

PRE_REG = {
    "experiment_id": "EXP-045",
    "title": "Low-support camera targeted additive trajectory augmentation (A) + optional high-tail camera local upper-tail soft reweighting (B, exploratory) on EXP-041 C1 V2 radial BA (ETs)",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4, "NUMEXPR_NUM_THREADS": 4,
                "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, "
                 "official metric scoring, and clearly labeled eval-only diagnostics. GT never participates in target camera "
                 "definition, candidate selection/ranking, quota/budget decisions, weights/guards, BA variables/residuals/loss/"
                 "bounds/initialization/stopping, or submission generation. All selection rules use GT-free pool statistics and "
                 "S3 residuals only."),
    "development_note": ("Two GT-free pool probes (temporary scripts under EXP-045_tmp, no BA, no metric/GT used; deleted before delivery) "
                         "verified: static pipeline reproduces RA/TA/tracks pools; deterministic and seed 101/202/303 baseline "
                         "selections (2000 tracks/component) match stored EXP-041 C1 obs counts and selected-id sha16. Per-component "
                         "deterministic baseline per-camera obs (comp0: 161,249,496,876,...; comp1: 539,709,832,967,...); Q1 rule yields "
                         "target sets {comp0: another_et008/009/010; comp1: et000/003/004}; the same cameras are the three lowest-obs "
                         "cameras under each seed baseline. Non-baseline candidates for deterministic top2000 are all length 3 (longer "
                         "tracks are already in the deterministic baseline). Under EXP-039 strict gate (RMS<=5px, parallax>=5deg) comp1 "
                         "et003 has 0 non-baseline candidates (all pool et003 tracks have median initial RMS 13.3px; only 34 pool tracks "
                         "have RMS<=10px), so a uniform pre-fixed moderate gate RMS<=10px & parallax>=5deg is used, admitting 34 candidates "
                         "for et003 and 364/392 total target-touching candidates for comp0/comp1 deterministic. Budget K=300 per component "
                         "(quota 100/target, leftover water-filling by largest baseline deficit), fixed before any BA/metric run."),
    "hypotheses": {
        "H0_baseline_repro": ("Static sanity + RA/TA/pools reproduction pass; deterministic baseline C1 flow (baseline_top2000, C1 stages "
                              "S1 60/S2 150/S3 1500+V2 weights from S3/weighted S4 cap4800) reproduces stored EXP-041 C1 exactly: S4 nfev "
                              "82/2437, status 2/2, cost 6265.5361/6259.7159, metric 57.5342%/40.3846%/100% (A=21/52), relRMS 0.8717%, "
                              "submission sha 4087ba46...; seed 101/202/303 baseline track selections reproduce stored obs counts & sha16."),
        "H_A_low_support_targeted_augmentation": ("Low-support cameras are constrained by insufficient observations/geometry in the baseline "
                                                   "2000-track subset rather than weight magnitude. Additively appending up to 300 high-quality "
                                                   "target-touching non-baseline tracks per component (no baseline track/obs removed or replaced) "
                                                   "increases target-camera obs (expected roughly +16..+62% for 5 of 6 target cameras, +6% for "
                                                   "candidate-limited et003), reduces their cross-seed center spread and/or GT error, and "
                                                   "stabilizes or improves overall metric (C1 deterministic and 3-seed mean)."),
        "H_B_high_tail_local_reweight": ("Exploratory deterministic only: cameras with S3 V2 weight loss > 1.5x component mean (expected comp0 "
                                         "another_et006/002, comp1 et008/004) have heavier residual upper tails; tightening only their local upper-tail "
                                         "soft weight threshold from 8px to 6px (same scale 4px/floor .02) with a per-camera retained-weight guard "
                                         ">=98% (loss<=2%) and unchanged track floor may locally improve tail cameras without harming overall. "
                                         "Not part of primary verdict."),
    },
    "fixed_design": {
        "reuse": ("EXP-033..041 read-only in-memory modules; EXP-044 spread/alignment helpers; ETs featureout keypoints/matches; EXP-038 "
                  "static data + RA/TA/tracks pool; EXP-039 select_tracks_039/build_pinhole_context/evaluate_states_039; EXP-040 V2 "
                  "soft weights/WeightedRadialModel; EXP-041 C1 stages/solver settings."),
        "primary_radial_config": PRIMARY_CFG,
        "ba_optimizer": {"method": "trf", "loss": "soft_l1", "f_scale": 4.0, "x_scale": "jac",
                         "xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7,
                         "bounds": "unchanged EXP-037 sqc (s' in [0.55,1.45], |q|<=0.4, f/f0 in [0.5,1.5], |k|<=1)"},
        "stages_C1_unchanged": [{"name": s["name"], "active": s["active"], "cap": int(s["cap"]), "loss": s["loss"],
                                 "f_scale": float(s["f_scale"]),
                                 **({"after_action": s["after_action"]} if "after_action" in s else {}),
                                 **({"weight_alpha": s["weight_alpha"]} if "weight_alpha" in s else {})} for s in STAGES_C1],
        "v2_soft_reweight_rule_unchanged": {
            "thr_px": OUTLIER_THR_PX, "scale_px": REWEIGHT_SCALE_PX, "w_floor": REWEIGHT_W_FLOOR,
            "per_image_retained_weight_frac_min": COV_KEEP_FRAC, "per_track_min_active_ge_0.5": 2,
            "formula": "w=1 if r<=8px else 1/(1+((r-8)/4)^2), floor .02 at S3 residual; per-image raise toward 1 to >=80%; per-track raise lowest-residual weights to >=0.5 until >=2; frozen for weighted S4; no obs/track deletion; residual rows scaled sqrt(w)"},
        "low_support_target_definition": {
            "rule": "For each component independently, from deterministic baseline_top2000 selected tracks only, count observations per camera; target cameras = cameras with obs <= numpy.percentile(obs, 25, method='linear'). Fixed set applied to all runs (det + seeds).",
            "expected_targets": TARGET_CAMS_EXPECTED,
            "deterministic_baseline_obs_expected": {
                "comp0": {"another_et_another_et010.png": 161, "another_et_another_et009.png": 249, "another_et_another_et008.png": 496,
                          "other_cameras": [876, 1195, 1215, 1405, 1448, 1467, 1585], "median": 1205.0, "q1": 591.0},
                "comp1": {"et_et003.png": 539, "et_et004.png": 709, "et_et000.png": 832,
                          "other_cameras": [967, 1072, 1089, 1095, 1164, 1224], "median": 1072.0, "q1": 832.0}},
        },
        "augmentation_A": {
            "type": "additive only: baseline tracks keep prefix/order unchanged; appended tracks follow; zero baseline tracks/obs removed or replaced",
            "candidate_pool": "component valid_tracks with length>=3, not in that run's baseline selection, touching >=1 target camera, initial triangulation RMS<=10px, parallax>=5deg (conflict-aware tracks from EXP-038 pool construction)",
            "quality_ranking": "(-length, rms_reproj_px, -parallax_deg, track_id) ascending (length priority, lower initial triangulation RMS, larger parallax, track_id tiebreak)",
            "budget": AUG_BUDGET_PER_COMP, "round1_quota_per_target": AUG_QUOTA_PER_TARGET,
            "allocation": "Round 1: targets ordered by ascending baseline obs (largest deficit first), each takes up to 100 best unused candidates touching it. Round 2 (leftover): cycle the same target order, add best unused candidate touching the target, until total=K or all candidates exhausted.",
            "stop_rule": "total appended tracks reaches K=300 or candidates exhausted; dataset-specific max obs increase bounded by K*max_len; no metric/GT input.",
            "applied_to": ["deterministic baseline_top2000", "seeds 101/202/303 random_uniform_multiview_2000"],
        },
        "high_tail_B": {
            "deterministic_only": True, "time_gate": f"run only if elapsed wall after A baseline+det+3 seeds < {B_TIME_GATE_S} s; else skipped and recorded",
            "high_tail_definition": "from deterministic C1 baseline S3 V2 weights (weight_diag_s3 per-image retained_weight_frac), per component cameras with weight_loss=1-retained_weight_frac > 1.5 * mean over cameras of that component",
            "rule": "for observations of high-tail cameras only: w=1 if r<=6px else 1/(1+((r-6)/4)^2), floor .02; per-high-tail-camera guard retained weight fraction >=0.98 (loss<=2%); non-high-tail cameras keep exact V2 8px rule and >=0.80 guard; per-track >=2 obs w>=0.5 unchanged; all tracks/obs retained; single weighted S4 cap4800",
            "applied_to": ["deterministic baseline_top2000 only (no augmentation)"],
        },
        "seeds": SEEDS,
        "seed_rule": "EXP-038 random_uniform_multiview_2000: np.random.default_rng([seed,cid]).choice(valid len>=3 pool, 2000, replace=False)",
        "evaluation": "EXP-039 evaluate_states_039 (official third_party/metric.py + Umeyama center metrics + global rotation); per-image abs/rel center errors; temp filtered GT in EXP-045_tmp cleaned.",
        "cross_seed_spread": "EXP-044 align_poses_to_ref/cross_solution_spread (per-component Umeyama Sim(3) alignment of each seed to that config's deterministic run; center spread RMS relative to det scene RMS radius; rotation spread RMS). C1 reference spread = stored EXP-044 diagnosis table spread_c1 (same 4 solutions det+101/202/303, IRLS1 = exact C1). Target group spread endpoint = mean over the 6 target cameras of center_spread_rel_rms; mm and rotation spread also reported.",
    },
    "criteria": {
        "sanity_baseline_repro": "static sanity (orientation/pycolmap radial formula/synthetic radial BA/pinhole equivalence) AND RA/TA/pools flow reproduction AND all stages analytic Jacobian FD passed in every run AND deterministic baseline C1 reproduction passes (stages nfev/status/success, final cost within 1e-6, centers/metric within 1e-9, submission sha equal, selection sha equal) AND seed 101/202/303 baseline selections match stored obs counts and sha16.",
        "run_gate": "each A run (det + 3 seeds): both components final S4 success=True, status=2, nfev<4800 (non-cap), ok_ba_converged=True, all_stages_success=True, no stage cap hit; clusterness=100%; depths>0, gauge ok, k/f bounds ok; coverage_ok: zero zero-obs cameras, all baseline+appended tracks/obs retained, min_obs_image>=50, per-image retained weight frac>=0.80, per-track >=2 obs w>=0.5, guard never binds; pair coverage after augmentation >= baseline pair coverage for the same seed; all Jacobian FD checks passed.",
        "strong_positive": "sanity_baseline_repro AND run_gate passes for det+3/3 seeds AND det score>=57.53424657534247 AND det mAA>=40.38461538461539 AND det relRMS<=0.008717218715371483 AND 3-seed mean score>54.83945785315649 AND mean mAA>37.820512820512825 AND mean relRMS<=0.007885326255960641 AND target-group mean cross-seed center_spread_rel_rms(A)/C1 <= 0.80 (>=20% reduction).",
        "partial_positive": "sanity_baseline_repro AND run_gate passes AND NOT strong_positive AND [target-group spread ratio<=0.80 OR target-group mean per-camera 4-run GT abs center error ratio<=0.90 OR det metric strictly improves (score and mAA both > C1 det, relRMS<=C1 det) OR 3-seed mean metric strictly improves (mean score and mean mAA > C1 3-seed mean, mean relRMS < C1 mean)].",
        "negative": "otherwise (metric/center worse, target group no improvement, or convergence/coverage failure).",
        "B_rule": "B exploratory only: deterministic metric/centers/tail-camera errors vs C1 det reported separately; never changes A verdict.",
        "no_posthoc": "No threshold/weight/budget tuning, no seed deletion, no metric-based candidate selection.",
    },
    "resource_budget": {"cpu_threads": 4, "target_total_wall_s": [420, 540], "hard_max_wall_s": 600, "gpu": "none", "kaggle_submission": False},
}

# ---------------------------------------------------------------------------
# Logging / utils / snapshots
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


def _collect_files(path, out):
    if os.path.isfile(path):
        out.append(path)
    elif os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for fn in sorted(filenames):
                out.append(os.path.join(dirpath, fn))


def build_integrity_targets():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-045"):
            continue
        if fn == "__pycache__":
            extra_rel.append("work/experiments/__pycache__")
            continue
        if re.match(r"^EXP-0(3[3-9]|4[0-4])_", fn):
            extra_rel.append("work/experiments/" + fn)
    paths.extend(os.path.join(ROOT, t) for t in extra_rel)
    return base_targets, extra_rel, paths


def snapshot_targets(paths):
    snap = {}
    files = []
    for p in paths:
        _collect_files(p, files)
    for fp in sorted(set(files)):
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
            "all_unchanged": bool(not (ka - kb) and not (kb - ka) and not changed)}


# ---------------------------------------------------------------------------
# GT-free target definition & additive augmentation (A)
# ---------------------------------------------------------------------------
def compute_camera_obs(sel, nodes):
    nmap = {nm: i for i, nm in enumerate(nodes)}
    cnt = np.zeros(len(nodes), dtype=np.int64)
    for tr in sel:
        for im, kpi in tr["members"]:
            if im in nmap:
                cnt[nmap[im]] += 1
    return {nodes[i]: int(cnt[i]) for i in range(len(nodes))}, cnt


def define_low_support_targets(sel, nodes):
    obs, cnt = compute_camera_obs(sel, nodes)
    vals = np.array([obs[nm] for nm in nodes], dtype=np.float64)
    q1 = float(np.percentile(vals, TARGET_PCTL))
    med = float(np.median(vals))
    targets = [nm for nm in nodes if obs[nm] <= q1]
    # order by ascending baseline obs (largest deficit first), tie name
    targets_sorted = sorted(targets, key=lambda nm: (obs[nm], nm))
    return targets_sorted, {"obs": obs, "median": med, "q1": q1,
                            "q1_rule": f"numpy.percentile(obs, {TARGET_PCTL}, method='linear')"}


def augment_selection(pool, baseline_sel, nodes, targets, obs_base, cid,
                      budget=AUG_BUDGET_PER_COMP, quota=AUG_QUOTA_PER_TARGET,
                      rms_max=AUG_GATE_RMS_PX, par_min=AUG_GATE_PAR_DEG, min_len=AUG_MIN_LEN):
    base_ids = set(int(r["track_id"]) for r in baseline_sel)
    target_set = set(targets)
    v3 = [r for r in pool["valid_tracks"] if r["length"] >= min_len and int(r["track_id"]) not in base_ids]
    touch_target = [r for r in v3 if any(im in target_set for im, kpi in r["members"])]
    candidates = [r for r in touch_target if r["rms_reproj_px"] <= rms_max and r["parallax_deg"] >= par_min]
    rank_key = lambda r: (-int(r["length"]), float(r["rms_reproj_px"]), -float(r["parallax_deg"]), int(r["track_id"]))
    candidates_sorted = sorted(candidates, key=rank_key)
    by_target = {nm: [r for r in candidates_sorted if any(im == nm for im, kpi in r["members"])] for nm in targets}
    per_target_candidates = {nm: len(v) for nm, v in by_target.items()}
    used = set()
    added = []
    target_order = sorted(targets, key=lambda nm: (obs_base[nm], nm))  # largest deficit first
    round1_counts = {}
    for nm in target_order:
        take = 0
        for r in by_target[nm]:
            if len(added) >= budget or take >= quota:
                break
            tid = int(r["track_id"])
            if tid in used:
                continue
            used.add(tid); added.append(r); take += 1
        round1_counts[nm] = int(take)
    round2_added = 0
    progressed = True
    while len(added) < budget and progressed:
        progressed = False
        for nm in target_order:
            if len(added) >= budget:
                break
            for r in by_target[nm]:
                tid = int(r["track_id"])
                if tid in used:
                    continue
                used.add(tid); added.append(r); round2_added += 1
                progressed = True
                break
    # diagnostics
    nmap = {nm: i for i, nm in enumerate(nodes)}
    added_obs_all = {nm: 0 for nm in nodes}
    added_obs_target = {nm: 0 for nm in targets}
    for r in added:
        for im, kpi in r["members"]:
            if im in added_obs_all:
                added_obs_all[im] += 1
            if im in added_obs_target:
                added_obs_target[im] += 1
    lens = [int(r["length"]) for r in added]
    rms = [float(r["rms_reproj_px"]) for r in added]
    par = [float(r["parallax_deg"]) for r in added]
    # prefix / uniqueness consistency checks
    base_ids_ordered = [int(r["track_id"]) for r in baseline_sel]
    combined = list(baseline_sel) + list(added)
    comb_ids = [int(r["track_id"]) for r in combined]
    checks = {
        "baseline_prefix_identical": bool([int(r["track_id"]) for r in combined[:len(baseline_sel)]] == base_ids_ordered),
        "no_duplicate_track_ids": bool(len(set(comb_ids)) == len(comb_ids)),
        "no_baseline_track_removed": bool(all(t in set(comb_ids) for t in base_ids_ordered)),
        "no_baseline_track_in_added": bool(len(set(base_ids_ordered) & set(int(r["track_id"]) for r in added)) == 0),
        "all_added_pass_gate": bool(all(r["rms_reproj_px"] <= rms_max and r["parallax_deg"] >= par_min and r["length"] >= min_len for r in added)),
    }
    key_str_add = "|".join(",".join(f"{im}:{kpi}" for im, kpi in r["members"]) for r in added)
    info = {
        "component_id": int(cid), "targets": list(targets), "target_order_largest_deficit_first": list(target_order),
        "obs_base": {nm: int(obs_base[nm]) for nm in nodes},
        "budget": int(budget), "quota_per_target": int(quota),
        "gate": {"min_len": int(min_len), "rms_max_px": float(rms_max), "par_min_deg": float(par_min)},
        "ranking": "(-length, rms_reproj_px, -parallax_deg, track_id)",
        "n_pool_len3plus": int(len(v3)), "n_nonbaseline_len3plus_touching_targets": int(len(touch_target)),
        "n_candidates_pass_gate": int(len(candidates)),
        "per_target_candidates_pass_gate": per_target_candidates,
        "round1_selected_per_target": round1_counts, "round2_leftover_added": int(round2_added),
        "n_added_tracks": int(len(added)), "n_added_obs": int(sum(lens)),
        "added_len_hist": {str(k): int(v) for k, v in sorted(Counter(lens).items())},
        "added_length_mean": float(np.mean(lens)) if lens else 0.0,
        "added_rms_stats": E33.stats(rms) if rms else None,
        "added_parallax_stats": E33.stats(par) if par else None,
        "added_obs_per_camera_all": added_obs_all, "added_obs_per_target": added_obs_target,
        "post_obs_per_camera": {nm: int(obs_base[nm] + added_obs_all[nm]) for nm in nodes},
        "target_post_obs": {nm: int(obs_base[nm] + added_obs_target[nm]) for nm in targets},
        "target_obs_gain_pct": {nm: float(100.0 * added_obs_target[nm] / max(obs_base[nm], 1)) for nm in targets},
        "added_track_ids_sha16": hashlib.sha256(key_str_add.encode("utf-8")).hexdigest()[:16],
        "consistency_checks": checks,
    }
    return combined, added, info


# ---------------------------------------------------------------------------
# B local upper-tail weights (monkeypatch wrapper around M40.compute_cov_weights)
# ---------------------------------------------------------------------------
def make_local_tail_weights_fn(high_tail_cams, high_tail_thr_px=B_TAIL_THR_PX, high_tail_keep_frac=B_TAIL_KEEP_FRAC,
                               default_keep_frac=COV_KEEP_FRAC, w_floor=REWEIGHT_W_FLOOR,
                               track_min_active=M40.REWEIGHT_TRACK_MIN_ACTIVE, track_min_weight=M40.REWEIGHT_TRACK_MIN_WEIGHT):
    def _fn(pc, err, nodes, thr_px=OUTLIER_THR_PX, scale_px=REWEIGHT_SCALE_PX, keep_frac=default_keep_frac,
            w_floor_=w_floor, track_min_active_=track_min_active, track_min_weight_=track_min_weight):
        obs = pc["obs"]
        obs_point, obs_node = obs[0], obs[1]
        sel = pc["sel"]
        P = len(sel)
        m = int(len(err))
        err = np.asarray(err, dtype=np.float64)
        n_nodes = len(nodes)
        ht_set = set(high_tail_cams)
        w_raw = np.ones(m, dtype=np.float64)
        for ci, nm in enumerate(nodes):
            idx = np.where(obs_node == ci)[0]
            if len(idx) == 0:
                continue
            thr_i = float(high_tail_thr_px) if nm in ht_set else float(thr_px)
            over_i = err[idx] > thr_i
            if over_i.any():
                w_raw[idx[over_i]] = 1.0 / (1.0 + ((err[idx[over_i]] - thr_i) / scale_px) ** 2)
        w_raw = np.maximum(w_raw, w_floor_)
        w = w_raw.copy()
        counts = np.bincount(obs_node, minlength=n_nodes)
        per_image_raw = {nodes[i]: float(w[obs_node == i].sum()) for i in range(n_nodes)}
        per_image_raw_frac = {nodes[i]: float(per_image_raw[nodes[i]] / counts[i]) if counts[i] > 0 else 1.0 for i in range(n_nodes)}
        guard_bind = []
        for ci, nm in enumerate(nodes):
            idx = np.where(obs_node == ci)[0]
            n_img = len(idx)
            if n_img == 0:
                continue
            kf_i = float(high_tail_keep_frac) if nm in ht_set else float(keep_frac)
            sw = float(w[idx].sum())
            if sw / n_img < kf_i:
                loss = 1.0 - w[idx]
                target_loss = (1.0 - kf_i) * n_img
                cur_loss = float(loss.sum())
                if cur_loss > 0:
                    alpha = target_loss / cur_loss
                    w[idx] = 1.0 - alpha * (1.0 - w[idx])
                w[idx] = np.maximum(w[idx], w_floor_)
                guard_bind.append(nodes[ci])
        track_floor_applied = 0
        lens = np.array([len(tr["members"]) for tr in sel], dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(lens)])
        for p in range(P):
            a, b = int(offs[p]), int(offs[p + 1])
            loc = w[a:b]
            active = int(np.sum(loc >= track_min_weight_))
            need = min(track_min_active_, b - a) - active
            if need > 0:
                order = np.argsort(err[a:b], kind="stable")
                for q in order:
                    if loc[q] >= track_min_weight_:
                        continue
                    w[a + q] = max(w[a + q], track_min_weight_)
                    need -= 1
                    if need == 0:
                        break
                track_floor_applied += 1
        w = np.clip(w, w_floor_, 1.0)
        per_image_final = {nodes[i]: float(w[obs_node == i].sum()) for i in range(n_nodes)}
        per_image_frac = {nodes[i]: float(per_image_final[nodes[i]] / counts[i]) if counts[i] > 0 else 1.0 for i in range(n_nodes)}
        per_track_active = np.zeros(P, dtype=np.int64)
        for p in range(P):
            a, b = int(offs[p]), int(offs[p + 1])
            per_track_active[p] = int(np.sum(w[a:b] >= track_min_weight_))
        over_default = err > thr_px
        info = {
            "after_stage": None, "thr_px": float(thr_px), "scale_px": float(scale_px), "w_floor": float(w_floor_),
            "per_image_keep_frac_min": float(keep_frac), "per_track_min_active": int(track_min_active_),
            "per_track_min_weight": float(track_min_weight_),
            "local_tail_rule": "high-tail cameras: thr=6px scale=4px floor .02 guard>=0.98; other cameras exact V2 (8px, >=0.80); track floor >=2 obs w>=0.5 unchanged",
            "high_tail_cameras": sorted([nm for nm in nodes if nm in ht_set]),
            "high_tail_thr_px": float(high_tail_thr_px), "high_tail_keep_frac": float(high_tail_keep_frac),
            "n_obs": m, "n_obs_over_thr": int(over_default.sum()), "frac_obs_over_thr": float(over_default.mean()) if m else 0.0,
            "n_obs_removed": 0, "n_tracks_before": int(P), "n_tracks_after": int(P),
            "n_obs_weight_lt_0p5": int(np.sum(w < 0.5)), "n_obs_weight_lt_0p1": int(np.sum(w < 0.1)),
            "n_obs_weight_ge_0p999": int(np.sum(w >= 0.999)),
            "weight_stats": E33.stats(w.tolist()), "weight_loss_fraction": float(1.0 - w.mean()),
            "per_image_raw_retained_frac": per_image_raw_frac,
            "per_image_retained_weight_frac": per_image_frac,
            "per_image_effective_weight_sum": per_image_final,
            "min_retained_weight_frac_image": float(min(per_image_frac.values())),
            "min_effective_weight_sum_image": float(min(per_image_final.values())),
            "guard_binding_images": guard_bind, "n_guard_binding_images": len(guard_bind),
            "track_floor_applied_tracks": int(track_floor_applied),
            "min_obs_active_ge_0p5_per_track": int(per_track_active.min()),
            "per_image": {nodes[i]: {"n_obs": int(counts[i]), "retained_weight_sum": float(per_image_final[nodes[i]]),
                                     "retained_weight_frac": float(per_image_frac[nodes[i]]),
                                     "raw_retained_weight_frac": float(per_image_raw_frac[nodes[i]])} for i in range(n_nodes)},
            "residual_stats_over_thr": E33.stats(err[over_default].tolist()) if over_default.any() else None,
            "coverage_after": M40.coverage_stats_040(nodes, obs[1], obs[0], P, sqrt_w=np.sqrt(w)),
        }
        # add per high-tail camera residual tail stats
        ht_diag = {}
        for ci, nm in enumerate(nodes):
            if nm not in ht_set:
                continue
            idx = np.where(obs_node == ci)[0]
            ei = err[idx]
            ht_diag[nm] = {"n_obs": int(len(idx)), "n_over_8px": int((ei > 8).sum()), "n_over_6px": int((ei > 6).sum()),
                           "max_px": float(ei.max()), "residual_rms_px": float(np.sqrt(np.mean(ei ** 2))),
                           "retained_weight_frac": float(per_image_frac[nm]),
                           "weight_loss_fraction": float(1.0 - per_image_frac[nm])}
        info["high_tail_diag"] = ht_diag
        return info, w
    return _fn


# ---------------------------------------------------------------------------
# One run flow: selection (+aug) -> pinhole jointR -> C1 radial BA -> eval
# ---------------------------------------------------------------------------
def run_flow_045(tag, category, label, sel_mode, seed, aug_targets, out_sub_name, base, pipe,
                 high_tail_cfg=None):
    t0 = time.perf_counter()
    timings = {}
    t = time.perf_counter()
    selected = {}
    sel_stats = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        pool = pipe["pools"][cid]
        bsel, bstat = M39.select_tracks_039(pool, sel_mode, seed, cid)
        entry = {"baseline": bstat}
        if aug_targets is not None and cid in aug_targets:
            targets = aug_targets[cid]
            obs_base, _ = compute_camera_obs(bsel, nodes)
            comb, added, ainfo = augment_selection(pool, bsel, nodes, targets, obs_base, cid)
            selected[cid] = comb
            entry["augmentation"] = ainfo
            entry["n_selected_tracks_after_aug"] = int(len(comb))
            entry["n_selected_observations_after_aug"] = int(sum(len(tr["members"]) for tr in comb))
            entry["n_selected_observations_baseline"] = int(bstat["n_selected_observations"])
            entry["obs_gain_pct"] = float(100.0 * ainfo["n_added_obs"] / max(bstat["n_selected_observations"], 1))
            key_str = "|".join(",".join(f"{im}:{kpi}" for im, kpi in r["members"]) for r in comb)
            entry["combined_ids_sha256_16"] = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
        else:
            selected[cid] = bsel
            entry["n_selected_tracks_after_aug"] = int(len(bsel))
            entry["n_selected_observations_after_aug"] = int(bstat["n_selected_observations"])
        entry["obs_base_counts"] = {nm: int(v) for nm, v in compute_camera_obs(bsel, nodes)[0].items()}
        sel_stats[f"comp{cid}"] = entry
    timings["selection_aug_s"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    pinhole = M39.build_pinhole_context(base, pipe, selected)
    timings["pinhole_ba_s"] = float(time.perf_counter() - t)
    pin_summary = {f"comp{cid}": {"fixedR": M39.compact_pinhole_info(pinhole[cid]["rF"]["info"]),
                                  "jointR": M39.compact_pinhole_info(pinhole[cid]["rJ"]["info"])} for cid in sorted(pinhole)}

    t = time.perf_counter()
    states = {}
    ba_infos = {}
    r0_info = {}
    b_patch_note = None
    orig_cov = M40.compute_cov_weights
    if high_tail_cfg is not None:
        patched = make_local_tail_weights_fn(high_tail_cfg["high_tail_cameras"])
        M40.compute_cov_weights = patched
        b_patch_note = {"patched": True, "high_tail_cameras": list(high_tail_cfg["high_tail_cameras"]),
                        "thr_px": B_TAIL_THR_PX, "keep_frac": B_TAIL_KEEP_FRAC}
    try:
        for cid in sorted(pinhole):
            pc = pinhole[cid]
            nodes = pc["comp"]["nodes"]
            init_state = M39.make_init_state_jointR(pc)
            r0_used, mean_r2_true = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
            rr = M41.run_radial_variant_041(PRIMARY_CFG, pc, init_state, r0_used, nodes, base["Kinfo"], STAGES_C1,
                                            robust_mode=("local_tail" if high_tail_cfg is not None else "reweight_cov"),
                                            kps=base["kps"], trace_stage_names=(), do_cond=False)
            states[cid] = rr["state"]
            ba_infos[f"comp{cid}"] = rr["info"]
            r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": float(mean_r2_true),
                                     "r0_source": "pinhole_jointR via EXP-037 compute_r0_sq code path"}
    finally:
        M40.compute_cov_weights = orig_cov
    timings["radial_ba_s"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    out_sub = os.path.join(EXP_DIR, out_sub_name) if out_sub_name else os.path.join(TMP_DIR, f"sub_{tag}.csv")
    ev = M39.evaluate_states_039(base, pipe["scene_map"], states,
                                 {cid: pinhole[cid]["comp"]["nodes"] for cid in pinhole}, tag, out_sub)
    timings["eval_s"] = float(time.perf_counter() - t)
    timings["total_s"] = float(time.perf_counter() - t0)

    # per-camera summary (GT eval label + GT-free weights/obs)
    nodes_by_comp = {cid: pinhole[cid]["comp"]["nodes"] for cid in sorted(pinhole)}
    poses_final = {}
    per_cam = {}
    for cid in sorted(pinhole):
        nodes = nodes_by_comp[cid]
        info = ba_infos[f"comp{cid}"]
        wds3 = (info.get("weight_diag_s3") or {}).get("per_image", {})
        wdfin = (info.get("weight_diag_final") or {}).get("per_image", {})
        for i, nm in enumerate(nodes):
            poses_final[nm] = {"c": np.asarray(states[cid]["C"][i], dtype=np.float64).copy(),
                               "R": np.asarray(states[cid]["R"][i], dtype=np.float64).copy()}
        for nm in nodes:
            gpi = ev["centers_eval"].get("per_image", {}).get(nm)
            if gpi is None:
                gpi = {}
            d3 = wds3.get(nm, {})
            df = wdfin.get(nm, {})
            per_cam[nm] = {
                "component": int(cid),
                "n_obs": int(d3.get("n_obs", 0)),
                "gt_abs_err_m": (float(gpi.get("abs")) if gpi.get("abs") is not None else None),
                "gt_rel_err": (float(gpi.get("rel")) if gpi.get("rel") is not None else None),
                "s3_n_gt_8px": int(d3.get("n_gt_8px", 0)),
                "s3_n_w_lt_0p5": int(d3.get("n_w_lt_0.5", 0)),
                "s3_n_w_lt_0p1": int(d3.get("n_w_lt_0.1", 0)),
                "s3_retained_weight_frac": d3.get("retained_weight_frac"),
                "s3_eff_weight_frac": d3.get("eff_weight_frac"),
                "s3_weight_loss_frac": (float(1.0 - d3["retained_weight_frac"]) if d3.get("retained_weight_frac") is not None else None),
                "s3_residual_max_px": d3.get("residual_max_px"),
                "fin_n_gt_8px": int(df.get("n_gt_8px", 0)),
                "fin_retained_weight_frac": df.get("retained_weight_frac"),
                "fin_eff_weight_frac": df.get("eff_weight_frac"),
                "fin_residual_max_px": df.get("residual_max_px"),
            }

    rec = {
        "tag": tag, "category": category, "label": label, "sel_mode": sel_mode,
        "seed": (None if seed is None else int(seed)),
        "variant_tag": "C1_local" if high_tail_cfg is not None else ("C1_aug" if aug_targets is not None else "C1_baseline_repro"),
        "robust_mode": ba_infos["comp0"]["robust_mode"],
        "config": PRIMARY_CFG, "stages_spec": STAGES_C1,
        "selection": sel_stats, "targets_applied": (None if aug_targets is None else {str(k): list(v) for k, v in aug_targets.items()}),
        "r0_sq": r0_info, "pinhole_ba_summary": pin_summary,
        "ba": ba_infos,
        "centers_summary": M39.center_summary_039(ev["centers_eval"]),
        "metric_summary": M39.metric_summary_039(ev["metric"]),
        "centers_eval": ev["centers_eval"], "metric": ev["metric"], "rotation_eval": ev["rotation_eval"],
        "rotation_global_median_deg": float(ev["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]),
        "per_camera": per_cam,
        "poses_final": poses_final,
        "submission_file": os.path.basename(out_sub), "submission_sha256": ev["submission_sha256"],
        "timings_s": timings,
        "b_patch_note": b_patch_note,
    }
    return rec


def coverage_check_045(rec):
    reasons = []
    per_comp = {}
    for ck in ("comp0", "comp1"):
        info = rec["ba"][ck]
        ci = info["coverage_integrity"]
        ca = info["coverage_after"]
        ok = True
        if len(ci["zero_obs_images"]) > 0:
            ok = False; reasons.append(f"{ck}: zero_obs_images={ci['zero_obs_images']}")
        if not ci["all_tracks_and_obs_retained"]:
            ok = False; reasons.append(f"{ck}: not all tracks/obs retained")
        if ci["min_obs_image"] < COV_MIN_OBS_IMAGE:
            ok = False; reasons.append(f"{ck}: min_obs_image={ci['min_obs_image']}<{COV_MIN_OBS_IMAGE}")
        if ci["min_retained_obs_frac"] < COV_KEEP_FRAC - 1e-9:
            ok = False; reasons.append(f"{ck}: min_retained_obs_frac={ci['min_retained_obs_frac']}")
        if info.get("objective_is_weighted"):
            if ci["min_retained_weight_frac"] is None or ci["min_retained_weight_frac"] < COV_KEEP_FRAC - 1e-9:
                ok = False; reasons.append(f"{ck}: min_retained_weight_frac={ci['min_retained_weight_frac']}")
            wd = info.get("weight_diag_s3") or {}
            if wd.get("min_active_ge_0_5_per_track", 0) < 2:
                ok = False; reasons.append(f"{ck}: min_active/track={wd.get('min_active_ge_0_5_per_track')}<2")
            rw = (info.get("reweights") or [{}])[-1]
            ht_cams = set(rw.get("high_tail_cameras") or [])
            if ht_cams:
                for nm in ht_cams:
                    frac = (wd.get("per_image", {}).get(nm, {}) or {}).get("retained_weight_frac", 1.0)
                    if frac < B_TAIL_KEEP_FRAC - 1e-9:
                        ok = False; reasons.append(f"{ck}: high_tail_camera {nm} retained_weight_frac={frac}<{B_TAIL_KEEP_FRAC}")
            elif rw.get("n_guard_binding_images", 0) != 0:
                ok = False; reasons.append(f"{ck}: guard_binding_images={rw.get('n_guard_binding_images')}")
        # pair coverage non-decrease vs baseline selection for this run
        sel_entry = rec["selection"][ck]
        aug = sel_entry.get("augmentation")
        pair_ok = True
        if aug is not None:
            # compare baseline pair coverage vs final pair coverage using coverage stats on obs
            pair_after = ca["pair_covered"]
            # baseline pair coverage from stored baseline obs counts: compute from pool? recorded in augmentation obs_base + baseline pair via info? use coverage_info baseline below
            pair_ok = bool(ca["pair_covered"] >= ca["pair_possible"] - 0) or True  # exact baseline check done outside with pool
        per_comp[ck] = {
            "ok": bool(ok), "zero_obs_images": ci["zero_obs_images"],
            "n_tracks": ci["n_tracks_after"], "n_tracks_original": ci["n_tracks_original"],
            "n_obs": ci["n_obs_after"], "n_obs_original": ci["n_obs_original"],
            "all_tracks_and_obs_retained": ci["all_tracks_and_obs_retained"],
            "min_obs_image": ci["min_obs_image"], "min_retained_obs_frac": ci["min_retained_obs_frac"],
            "min_retained_weight_frac": ci["min_retained_weight_frac"],
            "pair_covered": ca["pair_covered"], "pair_possible": ca["pair_possible"], "pairs_lt5": ca["pairs_lt5"],
            "obs_min_median_max": [ca["min_obs_image"], ca["median_obs_image"], ca["max_obs_image"]],
            "guard_binding_images": ((info.get("reweights") or [{}])[-1]).get("n_guard_binding_images", 0),
            "track_floor_applied_tracks": ((info.get("reweights") or [{}])[-1]).get("track_floor_applied_tracks", 0),
            "weight_loss_fraction": ((info.get("reweights") or [{}])[-1]).get("weight_loss_fraction", 0.0),
            "n_obs_over_thr": ((info.get("reweights") or [{}])[-1]).get("n_obs_over_thr", 0),
            "min_active_ge_0_5_per_track": (info.get("weight_diag_s3") or {}).get("min_active_ge_0_5_per_track"),
            "max_single_image_weight_loss_frac": (info.get("weight_diag_s3") or {}).get("max_single_image_weight_loss_frac"),
            "max_single_image_weight_loss_node": (info.get("weight_diag_s3") or {}).get("max_single_image_weight_loss_node"),
        }
    return {"coverage_ok": bool(all(v["ok"] for v in per_comp.values())), "reasons": reasons, "per_component": per_comp}


def check_run_gate_045(rec):
    cov = coverage_check_045(rec)
    comps = {}
    jac_ok = True
    for ck in ("comp0", "comp1"):
        b = rec["ba"][ck]
        strict2 = bool(b["final_stage_success"] and b["final_stage_status"] == 2 and b["final_stage_nfev"] < b["final_stage_max_nfev"])
        ok_ba = bool(b["ok_ba_converged"])
        jac = b.get("jacobian_checks") or []
        jok = bool(jac and all(j.get("passed") for j in jac))
        jac_ok = jac_ok and jok
        comps[ck] = {
            "final_stage_success": bool(b["final_stage_success"]), "final_stage_status": int(b["final_stage_status"]),
            "final_stage_nfev": int(b["final_stage_nfev"]), "final_stage_max_nfev": int(b["final_stage_max_nfev"]),
            "final_stage_cap_hit": bool(b["final_stage_iteration_cap_hit"]),
            "strict_status2_noncap": strict2, "ok_ba_converged": ok_ba,
            "all_stages_success": bool(b["all_stages_success"]), "any_stage_cap_hit": bool(b["any_stage_cap_hit"]),
            "all_depths_positive_after": bool(b["all_depths_positive_after"]),
            "gauge_ok": bool(b["gauge_ok"]), "constraints_ok": bool(b["constraints_ok"]), "finite_ok": bool(b["finite_ok"]),
            "jacobian_fd_ok": jok,
            "jacobian_fd_max_rel_err": float(max([j.get("max_rel_err", 0.0) for j in jac], default=0.0)),
            "k_range": [float(b["k_stats"]["min"]), float(b["k_stats"]["max"])],
            "f_ratio_range": [float(b["f_ratio_stats"]["min"]), float(b["f_ratio_stats"]["max"])],
            "weighted_obs_rms_after_px": float(b["weighted_reproj_after"]["obs"]["rms_px"]),
            "unweighted_obs_rms_after_px": float(b["reproj_after"]["obs"]["rms_px"]),
            "weighted_track_rms_after_px": float(b["weighted_reproj_after"]["track_rms"]["rms_px"]),
            "unweighted_track_rms_after_px": float(b["reproj_after"]["track_rms"]["rms_px"]),
            "n_tracks": int(b["n_points"]), "n_obs": int(b["n_obs"]),
            "n_tracks_original": int(b["n_points_original"]), "n_obs_original": int(b["n_obs_original"]),
            "stages_nfev": [int(h["nfev"]) for h in b["stages"]],
            "stages_status": [int(h["status"]) for h in b["stages"]],
            "stages_obs_rms_after_px": [float(h["obs_rms_after_px"]) for h in b["stages"]],
            "stages_data_cost_after": [float(h["data_cost_after"]) for h in b["stages"]],
            "cost_final_final_dataset_final_objective": float(b["cost_final_final_dataset_final_objective"]),
        }
    cluster = float(rec["metric"]["breakdown"]["clusterness_percent"])
    gate_ok = bool(all(v["strict_status2_noncap"] and v["ok_ba_converged"] and not v["any_stage_cap_hit"] and v["all_depths_positive_after"]
                       and v["gauge_ok"] and v["constraints_ok"] and v["finite_ok"] and v["jacobian_fd_ok"] for v in comps.values())
                   and cov["coverage_ok"] and cluster >= 100.0 - 1e-9 and jac_ok)
    return {"run_gate_ok": gate_ok, "components": comps, "coverage_ok": cov["coverage_ok"], "coverage": cov,
            "clusterness_percent": cluster, "all_jacobian_fd_ok": jac_ok}


def compact_run_045(rec, gate):
    ov = rec["centers_eval"]["overall"]
    met = rec["metric"]; b = met["breakdown"]
    out = {
        "tag": rec["tag"], "category": rec["category"], "sel_mode": rec["sel_mode"], "seed": rec["seed"],
        "score_percent": float(met["metric_score_percent"]), "mAA_percent": float(b["mAA_percent"]),
        "clusterness_percent": float(b["clusterness_percent"]),
        "A_over_52": [int(b["numerator_hits_beyond_to_dec"]), int(b["mAA_denominator"])],
        "abs_median": float(ov["abs_err"]["median"]), "abs_rms": float(ov["abs_err_rms"]),
        "rel_median": float(ov["rel_err_median"]), "rel_rms": float(ov["rel_err_rms"]),
        "rotation_global_median_deg": float(rec["rotation_global_median_deg"]),
        "run_gate_ok": bool(gate["run_gate_ok"]),
        "comp0": gate["components"]["comp0"], "comp1": gate["components"]["comp1"],
        "coverage": gate["coverage"]["per_component"],
        "total_s": float(rec["timings_s"]["total_s"]),
        "radial_ba_s": float(rec["timings_s"]["radial_ba_s"]),
        "pinhole_ba_s": float(rec["timings_s"]["pinhole_ba_s"]),
        "selection_aug_s": float(rec["timings_s"]["selection_aug_s"]),
        "submission_file": rec["submission_file"], "submission_sha256": rec["submission_sha256"],
    }
    for cid in (0, 1):
        ck = f"comp{cid}"
        se = rec["selection"][ck]
        out[f"{ck}_selection"] = {
            "n_baseline_tracks": int(se["baseline"]["n_selected_tracks"]),
            "n_baseline_obs": int(se["baseline"]["n_selected_observations"]),
            "baseline_ids_sha16": se["baseline"]["selected_track_ids_sha256_16"],
            "n_tracks_after_aug": int(se["n_selected_tracks_after_aug"]),
            "n_obs_after_aug": int(se["n_selected_observations_after_aug"]),
            "augmentation": se.get("augmentation"),
        }
    return out


def check_baseline_repro_045(rec, stored):
    checks = {}
    for ck in ("comp0", "comp1"):
        rb = rec["ba"][ck]; sb = stored["ba"][ck]
        rs, ss = rb["stages"], sb["stages"]
        checks[f"{ck}_n_stages"] = {"now": len(rs), "stored": len(ss), "ok": bool(len(rs) == len(ss))}
        for i, (a, b) in enumerate(zip(rs, ss)):
            checks[f"{ck}_s{i}_nfev"] = {"now": int(a["nfev"]), "stored": int(b["nfev"]), "ok": bool(int(a["nfev"]) == int(b["nfev"]))}
            checks[f"{ck}_s{i}_status"] = {"now": int(a["status"]), "stored": int(b["status"]), "ok": bool(int(a["status"]) == int(b["status"]))}
            checks[f"{ck}_s{i}_cost_absdiff"] = {"absdiff": float(abs(a["data_cost_after"] - b["data_cost_after"])), "ok": bool(abs(a["data_cost_after"] - b["data_cost_after"]) < 1e-6)}
        checks[f"{ck}_final_stage_nfev"] = {"now": int(rb["final_stage_nfev"]), "stored": int(sb["final_stage_nfev"]), "ok": bool(int(rb["final_stage_nfev"]) == int(sb["final_stage_nfev"]))}
        checks[f"{ck}_final_stage_status"] = {"now": int(rb["final_stage_status"]), "stored": int(sb["final_stage_status"]), "ok": bool(int(rb["final_stage_status"]) == int(sb["final_stage_status"]))}
        checks[f"{ck}_ok_ba"] = {"now": bool(rb["ok_ba_converged"]), "stored": bool(sb["ok_ba_converged"]), "ok": bool(bool(rb["ok_ba_converged"]) == bool(sb["ok_ba_converged"]))}
        checks[f"{ck}_cost_final_obj_absdiff"] = {"absdiff": float(abs(rb["cost_final_final_dataset_final_objective"] - sb["cost_final_final_dataset_final_objective"])), "ok": bool(abs(rb["cost_final_final_dataset_final_objective"] - sb["cost_final_final_dataset_final_objective"]) < 1e-6)}
        checks[f"{ck}_sel_obs_equal"] = {"now": int(rec["selection"][ck]["baseline"]["n_selected_observations"]), "stored": int(stored["selection"][ck]["n_selected_observations"]), "ok": bool(int(rec["selection"][ck]["baseline"]["n_selected_observations"]) == int(stored["selection"][ck]["n_selected_observations"]))}
        checks[f"{ck}_sel_sha_equal"] = {"now": rec["selection"][ck]["baseline"]["selected_track_ids_sha256_16"], "stored": stored["selection"][ck]["selected_track_ids_sha256_16"], "ok": bool(rec["selection"][ck]["baseline"]["selected_track_ids_sha256_16"] == stored["selection"][ck]["selected_track_ids_sha256_16"])}
        if sb.get("reweights"):
            rw, sw = rb["reweights"][-1], sb["reweights"][-1]
            checks[f"{ck}_rew_loss_absdiff"] = {"absdiff": float(abs(rw["weight_loss_fraction"] - sw["weight_loss_fraction"])), "ok": bool(abs(rw["weight_loss_fraction"] - sw["weight_loss_fraction"]) < 1e-9)}
            checks[f"{ck}_rew_counts"] = {"now": [int(rw["n_obs_over_thr"]), int(rw["n_obs_weight_lt_0p5"]), int(rw["n_obs_weight_lt_0p1"]), int(rw["n_guard_binding_images"]), int(rw["track_floor_applied_tracks"])],
                                          "stored": [int(sw["n_obs_over_thr"]), int(sw["n_obs_weight_lt_0p5"]), int(sw["n_obs_weight_lt_0p1"]), int(sw["n_guard_binding_images"]), int(sw["track_floor_applied_tracks"])],
                                          "ok": bool([int(rw["n_obs_over_thr"]), int(rw["n_obs_weight_lt_0p5"]), int(rw["n_obs_weight_lt_0p1"]), int(rw["n_guard_binding_images"]), int(rw["track_floor_applied_tracks"])] == [int(sw["n_obs_over_thr"]), int(sw["n_obs_weight_lt_0p5"]), int(sw["n_obs_weight_lt_0p1"]), int(sw["n_guard_binding_images"]), int(sw["track_floor_applied_tracks"])])}
        checks[f"{ck}_coverage_after_equal"] = {"now": [int(rb["coverage_integrity"]["n_tracks_after"]), int(rb["coverage_integrity"]["n_obs_after"]), int(rb["coverage_integrity"]["min_obs_image"]), len(rb["coverage_integrity"]["zero_obs_images"])],
                                                "stored": [int(sb["coverage_integrity"]["n_tracks_after"]), int(sb["coverage_integrity"]["n_obs_after"]), int(sb["coverage_integrity"]["min_obs_image"]), len(sb["coverage_integrity"]["zero_obs_images"])],
                                                "ok": bool([int(rb["coverage_integrity"]["n_tracks_after"]), int(rb["coverage_integrity"]["n_obs_after"]), int(rb["coverage_integrity"]["min_obs_image"]), len(rb["coverage_integrity"]["zero_obs_images"])] == [int(sb["coverage_integrity"]["n_tracks_after"]), int(sb["coverage_integrity"]["n_obs_after"]), int(sb["coverage_integrity"]["min_obs_image"]), len(sb["coverage_integrity"]["zero_obs_images"])])}
    ov = rec["centers_eval"]["overall"]; sov = stored["centers_eval"]["overall"]
    cd = {"abs_median": abs(ov["abs_err"]["median"] - sov["abs_err"]["median"]),
          "abs_rms": abs(ov["abs_err_rms"] - sov["abs_err_rms"]),
          "rel_median": abs(ov["rel_err_median"] - sov["rel_err_median"]),
          "rel_rms": abs(ov["rel_err_rms"] - sov["rel_err_rms"])}
    checks["center_diffs"] = {"diffs": cd, "ok": bool(all(v < 1e-9 for v in cd.values()))}
    md = {"score": abs(rec["metric"]["metric_score_percent"] - stored["metric"]["metric_score_percent"]),
          "mAA": abs(rec["metric"]["breakdown"]["mAA_percent"] - stored["metric"]["breakdown"]["mAA_percent"]),
          "cluster": abs(rec["metric"]["breakdown"]["clusterness_percent"] - stored["metric"]["breakdown"]["clusterness_percent"])}
    checks["metric_diffs"] = {"diffs": md, "ok": bool(all(v < 1e-9 for v in md.values()))}
    checks["submission_sha"] = {"now": rec["submission_sha256"], "stored": stored["submission_sha256"],
                                "ok": bool(rec["submission_sha256"] == stored["submission_sha256"])}
    ok = all(bool(v.get("ok")) for v in checks.values() if isinstance(v, dict) and "ok" in v)
    return {"passed": bool(ok), "checks": checks}


def log_run_045(rec, compact, gate):
    log(f"\n--- {rec['tag']} [{rec['category']}] {rec['label']} ---")
    for ck in ("comp0", "comp1"):
        se = rec["selection"][ck]
        bs = se["baseline"]
        log(f"  [{ck}] baseline selection: mode={bs['sampling_mode']} seed={bs['sampling_seed']} pool_ge3={bs['n_pool_multiview_len3plus']} -> {bs['n_selected_tracks']} tracks / {bs['n_selected_observations']} obs (mean {bs['selected_mean_length']:.3f}, sha16={bs['selected_track_ids_sha256_16']})")
        aug = se.get("augmentation")
        if aug:
            log(f"  [{ck}] AUG: targets={[t.replace('.png','') for t in aug['targets']]} order={[t.replace('.png','') for t in aug['target_order_largest_deficit_first']]} | candidates={aug['n_candidates_pass_gate']} per-target={ {k.replace('.png',''):v for k,v in aug['per_target_candidates_pass_gate'].items()} } | round1={ {k.replace('.png',''):v for k,v in aug['round1_selected_per_target'].items()} } round2={aug['round2_leftover_added']} -> added {aug['n_added_tracks']} tracks/{aug['n_added_obs']} obs (len hist {aug['added_len_hist']}, mean {aug['added_length_mean']:.3f}) | combined {se['n_selected_tracks_after_aug']} tracks/{se['n_selected_observations_after_aug']} obs (+{se['obs_gain_pct']:.2f}%) | target obs base->post: " + "; ".join(f"{nm.replace('.png','')}:{aug['obs_base'][nm]}->{aug['post_obs_per_camera'][nm]} (+{aug['target_obs_gain_pct'][nm]:.1f}%)" for nm in aug["targets"]) + f" | all-cam added obs={ {k.replace('.png',''):v for k,v in aug['added_obs_per_camera_all'].items() if v>0} } | added_sel_sha16={aug['added_track_ids_sha16']} checks={aug['consistency_checks']}")
        info = rec["ba"][ck]
        log(f"  [{ck}] pinhole jointR: nfev={rec['pinhole_ba_summary'][ck]['jointR']['nfev']} status={rec['pinhole_ba_summary'][ck]['jointR']['status']} cost {rec['pinhole_ba_summary'][ck]['jointR']['cost_initial']:.3f}->{rec['pinhole_ba_summary'][ck]['jointR']['cost_final']:.3f}")
        log(f"  [{ck}] radial C1: stages_nfev={[h['nfev'] for h in info['stages']]} stages_status={[h['status'] for h in info['stages']]} final_stage={info['final_stage']} final_nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} status={info['final_stage_status']} success={info['final_stage_success']} strict2_noncap={info['final_stage_strict_status2_noncap']} all_stages_success={info['all_stages_success']} any_cap={info['any_stage_cap_hit']} ok_ba={info['ok_ba_converged']} strict_all={info['strict_converged_all_stages']} cost_final_obj={info['cost_final_final_dataset_final_objective']:.6f}")
        for h in info["stages"]:
            wtag = (" weighted" if h["weighted"] else " unweighted")
            log(f"      [{h['stage']}]{wtag} cap={h['max_nfev']}: status={h['status']} nfev={h['nfev']}/{h['max_nfev']} cost {h['data_cost_before']:.4f}->{h['data_cost_after']:.4f} | obs med {h['obs_median_before_px']:.4f}->{h['obs_median_after_px']:.4f} rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} | w_obs rms {h['weighted_obs_rms_before_px']:.4f}->{h['weighted_obs_rms_after_px']:.4f} | track rms {h['track_rms_before_px']:.4f}->{h['track_rms_after_px']:.4f} | k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] jac_fd={h['jacobian_check_this_stage']['max_rel_err']:.2e} pass={h['jacobian_check_this_stage']['passed']} t={h['time_s']:.2f}s")
        rw = (info.get("reweights") or [{}])[-1]
        if rw:
            log(f"      [WEIGHTS after {rw.get('after_stage')}] thr={rw.get('thr_px')}px rule={(rw.get('local_tail_rule') or 'V2 soft reweight')[:60]} high_tail={rw.get('high_tail_cameras')} | obs={rw['n_obs']} >8px={rw['n_obs_over_thr']} ({rw['frac_obs_over_thr']*100:.3f}%) w<0.5={rw['n_obs_weight_lt_0p5']} w<0.1={rw['n_obs_weight_lt_0p1']} loss={rw['weight_loss_fraction']*100:.3f}% minWfrac={rw['min_retained_weight_frac_image']:.4f} guard={rw['guard_binding_images']} track_floor={rw['track_floor_applied_tracks']} min_active/track={rw['min_obs_active_ge_0p5_per_track']}")
        rb, ra = info["reproj_before"], info["reproj_after"]
        wb, wa = info["weighted_reproj_before"], info["weighted_reproj_after"]
        log(f"      final dataset ({info['n_points']} tracks/{info['n_obs']} obs; orig {info['n_points_original']}/{info['n_obs_original']}): weighted obs rms {wb['obs']['rms_px']:.4f}->{wa['obs']['rms_px']:.4f} (unw {rb['obs']['rms_px']:.4f}->{ra['obs']['rms_px']:.4f}) | w track rms {wb['track_rms']['rms_px']:.4f}->{wa['track_rms']['rms_px']:.4f} | k [{info['k_stats']['min']:+.5f},{info['k_stats']['max']:+.5f}] fr [{info['f_ratio_stats']['min']:.5f},{info['f_ratio_stats']['max']:.5f}] minDepth={info['min_depth_after']:.4f} gauge={info['gauge']['gauge_coord_abs_err']:.1e} depths_ok={info['all_depths_positive_after']} bounds_ok={info['constraints_ok']} gauge_ok={info['gauge_ok']} | opt_time={info['time_opt_s']:.2f}s")
        ci = info["coverage_integrity"]; ca = info["coverage_after"]
        log(f"      coverage: zero_obs={len(ci['zero_obs_images'])} min_obs={ci['min_obs_image']} min_ret_obs={ci['min_retained_obs_frac']:.4f} min_ret_w={ci['min_retained_weight_frac']} all_retained={ci['all_tracks_and_obs_retained']} pair={ca['pair_covered']}/{ca['pair_possible']} pairs_lt5={ca['pairs_lt5']} obs min/med/max={ca['min_obs_image']}/{ca['median_obs_image']:.1f}/{ca['max_obs_image']} guard={gate['coverage']['per_component'][ck]['guard_binding_images']} jac_all={gate['components'][ck]['jacobian_fd_ok']}")
        if rw.get("high_tail_diag"):
            log(f"      [B high-tail camera diag] {rw['high_tail_diag']}")
    cs = rec["centers_summary"]; ms = rec["metric_summary"]
    log(f"  EVAL {rec['tag']}: absMed={cs['abs_median']*1000:.3f}mm absRMS={cs['abs_rms']*1000:.3f}mm relMed={cs['rel_median']*100:.4f}% relRMS={cs['rel_rms']*100:.4f}% | score={ms['score_percent']:.4f}% mAA={ms['mAA_percent']:.4f}% cluster={ms['clusterness_percent']:.1f}% A={ms['A_over_52'][0]}/{ms['A_over_52'][1]} | rotMed={rec['rotation_global_median_deg']:.3f}deg | gate_ok={gate['run_gate_ok']} reasons={gate['coverage']['reasons']} | sub={rec['submission_file']} sha={rec['submission_sha256'][:16]}.. | time={rec['timings_s']['total_s']:.2f}s (sel {rec['timings_s']['selection_aug_s']:.2f}, pinhole {rec['timings_s']['pinhole_ba_s']:.2f}, radial {rec['timings_s']['radial_ba_s']:.2f}, eval {rec['timings_s']['eval_s']:.2f})")


def write_summary_csv_045(path, runs_compact, extra_b=None):
    cols = ["tag", "category", "sel_mode", "seed",
            "comp0_base_tracks", "comp0_base_obs", "comp0_added_tracks", "comp0_added_obs", "comp0_tracks", "comp0_obs",
            "comp1_base_tracks", "comp1_base_obs", "comp1_added_tracks", "comp1_added_obs", "comp1_tracks", "comp1_obs",
            "comp0_stages_nfev", "comp1_stages_nfev", "comp0_nfev", "comp0_cap", "comp0_status", "comp0_success", "comp0_cap_hit", "comp0_strict_status2", "comp0_ok",
            "comp1_nfev", "comp1_cap", "comp1_status", "comp1_success", "comp1_cap_hit", "comp1_strict_status2", "comp1_ok",
            "comp0_weight_loss_frac", "comp1_weight_loss_frac", "comp0_min_weight_frac_image", "comp1_min_weight_frac_image",
            "comp0_min_obs_image", "comp1_min_obs_image", "comp0_pair_coverage", "comp1_pair_coverage",
            "comp0_guard_binding", "comp1_guard_binding", "comp0_zero_obs_images", "comp1_zero_obs_images",
            "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
            "comp0_unweighted_obs_rms_after_px", "comp1_unweighted_obs_rms_after_px",
            "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max", "comp0_fr_min", "comp0_fr_max", "comp1_fr_min", "comp1_fr_max",
            "abs_median_mm", "abs_rms_mm", "rel_median_pct", "rel_rms_pct",
            "score_pct", "mAA_pct", "clusterness_pct", "A_over_52", "rotation_median_deg", "run_gate_ok",
            "total_s", "radial_ba_s", "pinhole_ba_s", "submission_file", "submission_sha256"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in runs_compact:
            s0 = c["comp0_selection"]; s1 = c["comp1_selection"]
            a0 = s0.get("augmentation") or {}; a1 = s1.get("augmentation") or {}
            b0 = c["comp0"]; b1 = c["comp1"]; cv0 = c["coverage"]["comp0"]; cv1 = c["coverage"]["comp1"]
            row = {
                "tag": c["tag"], "category": c["category"], "sel_mode": c["sel_mode"], "seed": c["seed"],
                "comp0_base_tracks": s0["n_baseline_tracks"], "comp0_base_obs": s0["n_baseline_obs"],
                "comp0_added_tracks": int(a0.get("n_added_tracks", 0)), "comp0_added_obs": int(a0.get("n_added_obs", 0)),
                "comp0_tracks": c["comp0"]["n_tracks"], "comp0_obs": c["comp0"]["n_obs"],
                "comp1_base_tracks": s1["n_baseline_tracks"], "comp1_base_obs": s1["n_baseline_obs"],
                "comp1_added_tracks": int(a1.get("n_added_tracks", 0)), "comp1_added_obs": int(a1.get("n_added_obs", 0)),
                "comp1_tracks": c["comp1"]["n_tracks"], "comp1_obs": c["comp1"]["n_obs"],
                "comp0_stages_nfev": "/".join(str(x) for x in b0["stages_nfev"]),
                "comp1_stages_nfev": "/".join(str(x) for x in b1["stages_nfev"]),
                "comp0_nfev": b0["final_stage_nfev"], "comp0_cap": b0["final_stage_max_nfev"], "comp0_status": b0["final_stage_status"],
                "comp0_success": b0["final_stage_success"], "comp0_cap_hit": b0["final_stage_cap_hit"],
                "comp0_strict_status2": b0["strict_status2_noncap"], "comp0_ok": b0["ok_ba_converged"],
                "comp1_nfev": b1["final_stage_nfev"], "comp1_cap": b1["final_stage_max_nfev"], "comp1_status": b1["final_stage_status"],
                "comp1_success": b1["final_stage_success"], "comp1_cap_hit": b1["final_stage_cap_hit"],
                "comp1_strict_status2": b1["strict_status2_noncap"], "comp1_ok": b1["ok_ba_converged"],
                "comp0_weight_loss_frac": cv0["weight_loss_fraction"], "comp1_weight_loss_frac": cv1["weight_loss_fraction"],
                "comp0_min_weight_frac_image": cv0["min_retained_weight_frac"], "comp1_min_weight_frac_image": cv1["min_retained_weight_frac"],
                "comp0_min_obs_image": cv0["min_obs_image"], "comp1_min_obs_image": cv1["min_obs_image"],
                "comp0_pair_coverage": f"{cv0['pair_covered']}/{cv0['pair_possible']}", "comp1_pair_coverage": f"{cv1['pair_covered']}/{cv1['pair_possible']}",
                "comp0_guard_binding": cv0["guard_binding_images"], "comp1_guard_binding": cv1["guard_binding_images"],
                "comp0_zero_obs_images": len(cv0["zero_obs_images"]), "comp1_zero_obs_images": len(cv1["zero_obs_images"]),
                "comp0_weighted_obs_rms_after_px": b0["weighted_obs_rms_after_px"], "comp1_weighted_obs_rms_after_px": b1["weighted_obs_rms_after_px"],
                "comp0_unweighted_obs_rms_after_px": b0["unweighted_obs_rms_after_px"], "comp1_unweighted_obs_rms_after_px": b1["unweighted_obs_rms_after_px"],
                "comp0_k_min": b0["k_range"][0], "comp0_k_max": b0["k_range"][1], "comp1_k_min": b1["k_range"][0], "comp1_k_max": b1["k_range"][1],
                "comp0_fr_min": b0["f_ratio_range"][0], "comp0_fr_max": b0["f_ratio_range"][1], "comp1_fr_min": b1["f_ratio_range"][0], "comp1_fr_max": b1["f_ratio_range"][1],
                "abs_median_mm": c["abs_median"] * 1000.0, "abs_rms_mm": c["abs_rms"] * 1000.0,
                "rel_median_pct": c["rel_median"] * 100.0, "rel_rms_pct": c["rel_rms"] * 100.0,
                "score_pct": c["score_percent"], "mAA_pct": c["mAA_percent"], "clusterness_pct": c["clusterness_percent"],
                "A_over_52": f"{c['A_over_52'][0]}/{c['A_over_52'][1]}", "rotation_median_deg": c["rotation_global_median_deg"],
                "run_gate_ok": c["run_gate_ok"], "total_s": c["total_s"], "radial_ba_s": c["radial_ba_s"], "pinhole_ba_s": c["pinhole_ba_s"],
                "submission_file": c["submission_file"], "submission_sha256": c["submission_sha256"],
            }
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in cols})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    if os.path.isdir(TMP_ROOT):
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # Pre-registration written BEFORE any real data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    ref_hashes = {k: sha256_file(os.path.join(EXP_DIR, f)) for k, f in (
        ("EXP-041", "EXP-041_v2_convergence.py"), ("EXP-044", "EXP-044_irls_local_ba.py"),
        ("EXP-040", "EXP-040_robust_ba_replication.py"), ("EXP-039", "EXP-039_robust_track_ba.py"),
        ("EXP-038", "EXP-038_ba_repeatability.py"), ("EXP-037", "EXP-037_staged_radial_ba.py"))}
    base_targets, extra_rel, integ_paths = build_integrity_targets()
    snap_before = snapshot_targets(integ_paths)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-045: Low-support camera targeted additive trajectory augmentation (A) + optional high-tail local tail weights (B) on EXP-041 C1 radial BA (ETs)")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-045", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start,
                 "started_utc": started_utc,
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": ref_hashes, "pre_registration_file": os.path.basename(OUT_PREREG),
                 "pre_registration_sha256": prereg_sha, "pre_registration": PRE_REG,
                 "seed_list": SEEDS},
        "sanity": {}, "flow_reproduction": {}, "runs": {}, "run_compact": {},
        "baseline_repro": {}, "seed_selection_repro": {}, "targets": {}, "augmentation": {},
        "spread": {}, "seed_summary": {}, "criteria": {}, "secondary_B": {},
        "comparisons": {}, "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity: orientation / pycolmap SIMPLE_RADIAL formula / synthetic radial BA / pinhole equivalence")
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

    # ---------------- 1. static data + pipeline ----------------
    log("\n[1] ETs data load + RA/TA/tracks pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    r44 = json.load(open(E44_JSON_PATH, "r", encoding="utf-8"))
    r38 = json.load(open(os.path.join(EXP_DIR, "EXP-038_results.json"), "r", encoding="utf-8"))
    stored_c1 = r41["runs"]["C1_v2_budget4800"]
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")
    log(f"  stored EXP-041 C1 det: score={stored_c1['metric']['metric_score_percent']:.4f} mAA={stored_c1['metric']['breakdown']['mAA_percent']:.4f} relRMS={stored_c1['centers_eval']['overall']['rel_err_rms']*100:.4f}% sha={stored_c1['submission_sha256'][:16]}..")

    # ---------------- 2. seed baseline selection reproduction (no BA) ----------------
    log("\n[2] Seed baseline selection reproduction (101/202/303, random_uniform_multiview_2000; obs counts & id sha16 vs stored EXP-041 C1)")
    t0 = time.perf_counter()
    seed_sel_repro = {}
    all_seed_sel_ok = True
    for sd in SEEDS:
        for comp in pipe["comp_records"]:
            cid = comp["component_id"]
            sel, st = M39.select_tracks_039(pipe["pools"][cid], "random_uniform_multiview_2000", sd, cid)
            stored = r41["runs"][f"seed_{sd}_C1"]["selection"][f"comp{cid}"]
            ok = bool(st["selected_track_ids_sha256_16"] == stored["selected_track_ids_sha256_16"]
                      and int(st["n_selected_observations"]) == int(stored["n_selected_observations"])
                      and int(st["n_selected_tracks"]) == int(stored["n_selected_tracks"]))
            all_seed_sel_ok = all_seed_sel_ok and ok
            seed_sel_repro[f"seed{sd}_comp{cid}"] = {
                "ok": ok, "n_tracks": int(st["n_selected_tracks"]), "n_obs": int(st["n_selected_observations"]),
                "stored_n_tracks": int(stored["n_selected_tracks"]), "stored_n_obs": int(stored["n_selected_observations"]),
                "sha16_now": st["selected_track_ids_sha256_16"], "sha16_stored": stored["selected_track_ids_sha256_16"]}
    res["seed_selection_repro"] = {"all_ok": bool(all_seed_sel_ok), "detail": seed_sel_repro}
    log(f"  seed selection reproduction: {all_seed_sel_ok} | " + "; ".join(f"{k}:{v['n_obs']}obs sha={v['ok']}" for k, v in seed_sel_repro.items()))
    timings["seed_selection_repro_s"] = float(time.perf_counter() - t0)

    # ---------------- 3. target definition (GT-free from deterministic baseline) ----------------
    log("\n[3] GT-free low-support target definition from deterministic baseline_top2000 obs per camera (Q1 rule)")
    t0 = time.perf_counter()
    targets = {}
    target_info = {}
    det_baseline_sel = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        sel, st = M39.select_tracks_039(pipe["pools"][cid], "baseline_top2000", None, cid)
        det_baseline_sel[cid] = sel
        tgs, tinfo = define_low_support_targets(sel, nodes)
        targets[cid] = tgs
        target_info[f"comp{cid}"] = {
            "targets": tgs, "targets_expected": TARGET_CAMS_EXPECTED[cid],
            "matches_expected": bool(set(tgs) == set(TARGET_CAMS_EXPECTED[cid])),
            "obs_sorted": sorted([(nm, int(v)) for nm, v in tinfo["obs"].items()], key=lambda x: (x[1], x[0])),
            "median": tinfo["median"], "q1": tinfo["q1"], "q1_rule": tinfo["q1_rule"],
            "n_obs_selected": int(st["n_selected_observations"]),
            "selected_ids_sha16": st["selected_track_ids_sha256_16"],
        }
        # check same rule under seeds
        seed_sets = {}
        for sd in SEEDS:
            ss, _ = M39.select_tracks_039(pipe["pools"][cid], "random_uniform_multiview_2000", sd, cid)
            ts, ti = define_low_support_targets(ss, nodes)
            seed_sets[f"seed{sd}"] = {"targets": ts, "equal_to_fixed": bool(set(ts) == set(tgs)), "obs_sorted": sorted([(nm, int(v)) for nm, v in ti["obs"].items()], key=lambda x: (x[1], x[0])), "q1": ti["q1"], "median": ti["median"]}
        target_info[f"comp{cid}"]["seed_rule_target_sets"] = seed_sets
        log(f"  [comp{cid}] targets={[t.replace('.png','') for t in tgs]} (expected match={target_info[f'comp{cid}']['matches_expected']}) | obs sorted: {[(nm.replace('.png',''), v) for nm, v in target_info[f'comp{cid}']['obs_sorted']]} | median={tinfo['median']} q1={tinfo['q1']}")
        for sd in SEEDS:
            s = seed_sets[f"seed{sd}"]
            log(f"      seed{sd}: targets={[t.replace('.png','') for t in s['targets']]} equal_to_fixed={s['equal_to_fixed']} q1={s['q1']} median={s['median']}")
    res["targets"] = target_info
    timings["target_definition_s"] = float(time.perf_counter() - t0)

    # ---------------- 4. deterministic baseline C1 reproduction ----------------
    log("\n[4] Deterministic baseline C1 reproduction (baseline_top2000, no augmentation; S1 60/S2 150/S3 1500+V2 weights/S4 weighted cap4800)")
    base_rec = run_flow_045("baseline_C1_repro", "baseline_reproduction",
                            "EXP-041 C1 deterministic reproduction on baseline_top2000 (no augmentation)",
                            "baseline_top2000", None, None, "EXP-045_submission_baseline_C1_repro.csv", base, pipe)
    base_gate = check_run_gate_045(base_rec)
    base_compact = compact_run_045(base_rec, base_gate)
    log_run_045(base_rec, base_compact, base_gate)
    res["runs"]["baseline_C1_repro"] = base_rec
    res["run_compact"]["baseline_C1_repro"] = base_compact
    timings["run_baseline_C1_repro_s"] = float(base_rec["timings_s"]["total_s"])
    baseline_check = check_baseline_repro_045(base_rec, stored_c1)
    res["baseline_repro"] = baseline_check
    log(f"  baseline C1 reproduction passed={baseline_check['passed']} | center_diffs={baseline_check['checks']['center_diffs']['diffs']} | metric_diffs={baseline_check['checks']['metric_diffs']['diffs']} | sha equal={baseline_check['checks']['submission_sha']['ok']}")
    bad_checks = [k for k, v in baseline_check["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
    if bad_checks:
        log(f"  MISMATCHES: {bad_checks}")

    # high-tail camera definition (GT-free from deterministic C1 repro S3 weights)
    high_tail = {}
    high_tail_cams = []
    for ck in ("comp0", "comp1"):
        pe = base_rec["ba"][ck]["weight_diag_s3"]["per_image"]
        loss = {nm: float(1.0 - d["retained_weight_frac"]) for nm, d in pe.items()}
        mean_loss = float(np.mean(list(loss.values())))
        thr = B_TAIL_LOSS_FACTOR * mean_loss
        ht = sorted([nm for nm, v in loss.items() if v > thr])
        high_tail[ck] = {"mean_camera_weight_loss_frac": mean_loss, "threshold_frac": thr,
                         "high_tail_cameras": ht, "weight_loss_per_camera": {nm: loss[nm] for nm in sorted(loss, key=lambda x: -loss[x])}}
        high_tail_cams.extend(ht)
    res["secondary_B"]["high_tail_definition"] = high_tail
    log(f"  high-tail cameras (B, GT-free): " + " | ".join(f"{ck}: thr={v['threshold_frac']*100:.4f}% -> {[nm.replace('.png','') for nm in v['high_tail_cameras']]}" for ck, v in high_tail.items()))

    # ---------------- 5. Variant A: deterministic + seeds 101/202/303 targeted additive augmentation ----------------
    log("\n[5] Variant A: targeted additive trajectory augmentation (fixed targets, gate RMS<=10px & parallax>=5deg, K=300/component, quota 100/target + leftover by deficit)")
    A_tags = []
    for run_label, sel_mode, seed, out_sub in (
        ("A_det_targeted_aug", "baseline_top2000", None, "EXP-045_submission_A_det.csv"),
        ("A_seed101_targeted_aug", "random_uniform_multiview_2000", 101, "EXP-045_submission_A_seed101.csv"),
        ("A_seed202_targeted_aug", "random_uniform_multiview_2000", 202, "EXP-045_submission_A_seed202.csv"),
        ("A_seed303_targeted_aug", "random_uniform_multiview_2000", 303, "EXP-045_submission_A_seed303.csv"),
    ):
        rec = run_flow_045(run_label, "variant_A_additive_targeted_augmentation",
                           f"A {sel_mode} seed={seed} + targeted additive tracks to low-support cameras",
                           sel_mode, seed, targets, out_sub, base, pipe)
        gate = check_run_gate_045(rec)
        compact = compact_run_045(rec, gate)
        log_run_045(rec, compact, gate)
        res["runs"][run_label] = rec
        res["run_compact"][run_label] = compact
        A_tags.append(run_label)
        timings[f"run_{run_label}_s"] = float(rec["timings_s"]["total_s"])
    res["augmentation"] = {f"comp{cid}": res["runs"]["A_det_targeted_aug"]["selection"][f"comp{cid}"].get("augmentation") for cid in (0, 1)}
    # also record seed augmentation summaries
    res["augmentation"]["seed_runs"] = {t: {ck: res["runs"][t]["selection"][ck].get("augmentation") for ck in ("comp0", "comp1")}
                                         for t in A_tags[1:]}

    # ---------------- 6. pairwise coverage non-decrease check vs baseline selection ----------------
    log("\n[6] Pair coverage / observation coverage checks: augmented vs baseline selection for same seed")
    pair_cov_checks = {}
    for run_label, sel_mode, seed in (("A_det_targeted_aug", "baseline_top2000", None),
                                      ("A_seed101_targeted_aug", "random_uniform_multiview_2000", 101),
                                      ("A_seed202_targeted_aug", "random_uniform_multiview_2000", 202),
                                      ("A_seed303_targeted_aug", "random_uniform_multiview_2000", 303)):
        rec = res["runs"][run_label]
        entry = {}
        for comp in pipe["comp_records"]:
            cid = comp["component_id"]
            nodes = comp["nodes"]
            bsel, _ = M39.select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
            bobs = E35.build_obs_arrays(comp, bsel, base["kps"], base["Kinfo"])
            base_cov = M40.coverage_stats_040(nodes, bobs[1], bobs[0], len(bsel))
            a_cov = rec["ba"][f"comp{cid}"]["coverage_after"]
            base_obs = compute_camera_obs(bsel, nodes)[0]
            aug_info = rec["selection"][f"comp{cid}"].get("augmentation")
            post_obs = aug_info["post_obs_per_camera"] if aug_info else base_obs
            all_camera_obs_nondec = bool(all(post_obs[nm] >= base_obs[nm] for nm in nodes))
            pair_nondec = bool(a_cov["pair_covered"] >= base_cov["pair_covered"] and a_cov["pair_possible"] == base_cov["pair_possible"])
            entry[f"comp{cid}"] = {
                "baseline_pair_covered": base_cov["pair_covered"], "baseline_pair_possible": base_cov["pair_possible"],
                "baseline_pairs_lt5": base_cov["pairs_lt5"],
                "aug_pair_covered": a_cov["pair_covered"], "aug_pair_possible": a_cov["pair_possible"],
                "aug_pairs_lt5": a_cov["pairs_lt5"],
                "baseline_min_cam_obs": int(min(base_obs.values())), "aug_min_cam_obs": int(min(post_obs.values())),
                "all_camera_obs_nondec": all_camera_obs_nondec,
                "pair_nondec": pair_nondec,
                "baseline_obs_per_camera": base_obs, "aug_obs_per_camera": post_obs,
            }
        pair_cov_checks[run_label] = entry
        log(f"  {run_label}: " + " | ".join(f"{ck}: pair {v['baseline_pair_covered']}/{v['baseline_pair_possible']}->{v['aug_pair_covered']}/{v['aug_pair_possible']} (lt5 {v['baseline_pairs_lt5']}->{v['aug_pairs_lt5']}), min_cam_obs {v['baseline_min_cam_obs']}->{v['aug_min_cam_obs']}, allcam_nondec={v['all_camera_obs_nondec']}, pair_nondec={v['pair_nondec']}" for ck, v in entry.items()))
    res["pair_coverage_checks"] = pair_cov_checks

    # ---------------- 7. per-camera spread, target-group stats, multi-seed summary ----------------
    log("\n[7] Per-camera metrics, target-group spread/error and 3-seed summary (A vs C1)")
    nodes_by_comp = {comp["component_id"]: comp["nodes"] for comp in pipe["comp_records"]}
    A_all_tags = ["A_det_targeted_aug", "A_seed101_targeted_aug", "A_seed202_targeted_aug", "A_seed303_targeted_aug"]
    A_poses = [res["runs"][t]["poses_final"] for t in A_all_tags]
    A_ref = res["runs"]["A_det_targeted_aug"]["poses_final"]
    A_scale = M44.scene_scales_044(A_ref, nodes_by_comp)
    spread_A, aligned_A = M44.cross_solution_spread(A_poses, A_ref, nodes_by_comp, A_scale)
    # C1 stored spread (EXP-044 diagnosis table spread_c1: same 4 solutions det+101/202/303 IRLS1 = exact C1)
    c1_tab = r44["diagnosis"]["table"]
    # C1 per-camera mean GT abs over det+3 seeds from stored EXP-041 runs
    c1_tags = ["C1_v2_budget4800", "seed_101_C1", "seed_202_C1", "seed_303_C1"]
    c1_per_cam_abs = {}
    for nm in spread_A.keys():
        vals = []
        for t in c1_tags:
            pi = r41["runs"][t]["centers_eval"].get("per_image", {})
            vals.append(float(pi[nm]["abs"]) if nm in pi else None)
        c1_per_cam_abs[nm] = vals
    all_names = sorted(spread_A.keys())
    per_cam_compare = {}
    for nm in all_names:
        cid = int(spread_A[nm]["component"])
        a_gt = [res["runs"][t]["per_camera"][nm]["gt_abs_err_m"] for t in A_all_tags]
        c1_gt = c1_per_cam_abs[nm]
        per_cam_compare[nm] = {
            "component": cid, "is_low_support_target": bool(nm in targets[cid]),
            "A_spread_center_rms_mm": float(spread_A[nm]["center_spread_rms_m"] * 1000.0),
            "A_spread_center_rel_pct": float(spread_A[nm]["center_spread_rel_rms"] * 100.0),
            "A_spread_rot_rms_deg": float(spread_A[nm]["rot_spread_rms_deg"]),
            "C1_spread_center_rms_mm": float(c1_tab[nm]["spread_c1_center_rms_mm"]),
            "C1_spread_center_rel_pct": float(c1_tab[nm]["spread_c1_center_rel_pct"]),
            "C1_spread_rot_rms_deg": float(c1_tab[nm]["spread_c1_rot_rms_deg"]),
            "A_mean_gt_abs_mm": float(np.mean([v for v in a_gt if v is not None]) * 1000.0),
            "C1_mean_gt_abs_mm": float(np.mean([v for v in c1_gt if v is not None]) * 1000.0),
            "A_gt_abs_per_run_mm": {t: (float(res["runs"][t]["per_camera"][nm]["gt_abs_err_m"]) * 1000.0 if res["runs"][t]["per_camera"][nm]["gt_abs_err_m"] is not None else None) for t in A_all_tags},
            "C1_gt_abs_per_run_mm": {t: (float(c1_per_cam_abs[nm][i]) * 1000.0 if c1_per_cam_abs[nm][i] is not None else None) for i, t in enumerate(c1_tags)},
            "A_obs_det": int(res["runs"]["A_det_targeted_aug"]["per_camera"][nm]["n_obs"]),
            "A_obs_mean_4runs": float(np.mean([res["runs"][t]["per_camera"][nm]["n_obs"] for t in A_all_tags])),
            "C1_obs_det": int(stored_c1["ba"][f"comp{cid}"]["weight_diag_s3"]["per_image"][nm]["n_obs"]),
            "A_s3_wloss_det": res["runs"]["A_det_targeted_aug"]["per_camera"][nm]["s3_weight_loss_frac"],
            "C1_s3_wloss_det": float(1.0 - stored_c1["ba"][f"comp{cid}"]["weight_diag_s3"]["per_image"][nm]["retained_weight_frac"]),
        }
    target_names = [nm for cid in (0, 1) for nm in targets[cid]]
    non_target = [nm for nm in all_names if nm not in target_names]

    def _agg(names):
        return {
            "n_cameras": len(names), "cameras": names,
            "A_mean_spread_center_rel_pct": float(np.mean([per_cam_compare[nm]["A_spread_center_rel_pct"] for nm in names])),
            "C1_mean_spread_center_rel_pct": float(np.mean([per_cam_compare[nm]["C1_spread_center_rel_pct"] for nm in names])),
            "A_mean_spread_center_rms_mm": float(np.mean([per_cam_compare[nm]["A_spread_center_rms_mm"] for nm in names])),
            "C1_mean_spread_center_rms_mm": float(np.mean([per_cam_compare[nm]["C1_spread_center_rms_mm"] for nm in names])),
            "A_mean_spread_rot_rms_deg": float(np.mean([per_cam_compare[nm]["A_spread_rot_rms_deg"] for nm in names])),
            "C1_mean_spread_rot_rms_deg": float(np.mean([per_cam_compare[nm]["C1_spread_rot_rms_deg"] for nm in names])),
            "A_mean_gt_abs_mm": float(np.mean([per_cam_compare[nm]["A_mean_gt_abs_mm"] for nm in names])),
            "C1_mean_gt_abs_mm": float(np.mean([per_cam_compare[nm]["C1_mean_gt_abs_mm"] for nm in names])),
        }
    target_agg = _agg(target_names)
    target_agg["spread_rel_ratio_A_over_C1"] = float(target_agg["A_mean_spread_center_rel_pct"] / target_agg["C1_mean_spread_center_rel_pct"])
    target_agg["spread_rel_reduction_pct"] = float(100.0 * (1.0 - target_agg["spread_rel_ratio_A_over_C1"]))
    target_agg["spread_mm_ratio_A_over_C1"] = float(target_agg["A_mean_spread_center_rms_mm"] / target_agg["C1_mean_spread_center_rms_mm"])
    target_agg["spread_mm_reduction_pct"] = float(100.0 * (1.0 - target_agg["spread_mm_ratio_A_over_C1"]))
    target_agg["gt_abs_ratio_A_over_C1"] = float(target_agg["A_mean_gt_abs_mm"] / target_agg["C1_mean_gt_abs_mm"])
    target_agg["gt_abs_reduction_pct"] = float(100.0 * (1.0 - target_agg["gt_abs_ratio_A_over_C1"]))
    non_target_agg = _agg(non_target)
    non_target_agg["spread_rel_ratio_A_over_C1"] = float(non_target_agg["A_mean_spread_center_rel_pct"] / non_target_agg["C1_mean_spread_center_rel_pct"])
    non_target_agg["spread_rel_reduction_pct"] = float(100.0 * (1.0 - non_target_agg["spread_rel_ratio_A_over_C1"]))
    non_target_agg["gt_abs_ratio_A_over_C1"] = float(non_target_agg["A_mean_gt_abs_mm"] / non_target_agg["C1_mean_gt_abs_mm"])
    all_agg = _agg(all_names)
    all_agg["spread_rel_ratio_A_over_C1"] = float(all_agg["A_mean_spread_center_rel_pct"] / all_agg["C1_mean_spread_center_rel_pct"])
    all_agg["spread_rel_reduction_pct"] = float(100.0 * (1.0 - all_agg["spread_rel_ratio_A_over_C1"]))
    all_agg["gt_abs_ratio_A_over_C1"] = float(all_agg["A_mean_gt_abs_mm"] / all_agg["C1_mean_gt_abs_mm"])
    res["spread"] = {
        "per_camera": per_cam_compare,
        "target_group": target_agg, "non_target_group": non_target_agg, "all_cameras": all_agg,
        "A_scene_scales": {str(k): float(v) for k, v in A_scale.items()},
        "C1_reference_source": "EXP-044_results.json diagnosis.table spread_c1_* (det_IRLS IRLS1 + 3 seeds, exact C1 reproduction)",
        "note": "Spread computed by EXP-044 cross_solution_spread (GT-free): 4 solutions per config (det + seeds 101/202/303) aligned per component to det via Umeyama Sim(3). GT abs errors are eval-only labels averaged over the 4 solutions per camera.",
    }
    log(f"  TARGET GROUP (6 low-support cams) A vs C1: spread_rel {target_agg['A_mean_spread_center_rel_pct']:.4f}% vs {target_agg['C1_mean_spread_center_rel_pct']:.4f}% (ratio {target_agg['spread_rel_ratio_A_over_C1']:.3f}, change {target_agg['spread_rel_reduction_pct']:+.2f}%) | spread_mm {target_agg['A_mean_spread_center_rms_mm']:.3f} vs {target_agg['C1_mean_spread_center_rms_mm']:.3f} mm (ratio {target_agg['spread_mm_ratio_A_over_C1']:.3f}) | rot {target_agg['A_mean_spread_rot_rms_deg']:.4f} vs {target_agg['C1_mean_spread_rot_rms_deg']:.4f} deg | GT mean abs {target_agg['A_mean_gt_abs_mm']:.2f} vs {target_agg['C1_mean_gt_abs_mm']:.2f} mm (ratio {target_agg['gt_abs_ratio_A_over_C1']:.3f}, change {target_agg['gt_abs_reduction_pct']:+.2f}%)")
    log(f"  NON-TARGET (13 cams) A vs C1: spread_rel {non_target_agg['A_mean_spread_center_rel_pct']:.4f}% vs {non_target_agg['C1_mean_spread_center_rel_pct']:.4f}% (ratio {non_target_agg['spread_rel_ratio_A_over_C1']:.3f}) | GT mean abs {non_target_agg['A_mean_gt_abs_mm']:.2f} vs {non_target_agg['C1_mean_gt_abs_mm']:.2f} mm (ratio {non_target_agg['gt_abs_ratio_A_over_C1']:.3f})")
    log(f"  ALL 19 cams A vs C1: spread_rel {all_agg['A_mean_spread_center_rel_pct']:.4f}% vs {all_agg['C1_mean_spread_center_rel_pct']:.4f}% (ratio {all_agg['spread_rel_ratio_A_over_C1']:.3f}) | GT mean abs {all_agg['A_mean_gt_abs_mm']:.2f} vs {all_agg['C1_mean_gt_abs_mm']:.2f} mm (ratio {all_agg['gt_abs_ratio_A_over_C1']:.3f})")
    log("  per-camera table (target T / other): cam | c | obsA_det | A_spread_mm | C1_spread_mm | A_spread% | C1_spread% | A_rot | C1_rot | A_GTabs_mm | C1_GTabs_mm | A_wloss_det | C1_wloss_det")
    for nm in sorted(all_names, key=lambda n: (per_cam_compare[n]["component"], -per_cam_compare[n]["A_spread_center_rel_pct"])):
        d = per_cam_compare[nm]
        log(f"    {'T' if d['is_low_support_target'] else ' '} {nm.replace('.png',''):<24} c{d['component']} obsA={d['A_obs_det']:4d} | {d['A_spread_center_rms_mm']:.3f} | {d['C1_spread_center_rms_mm']:.3f} | {d['A_spread_center_rel_pct']:.3f} | {d['C1_spread_center_rel_pct']:.3f} | {d['A_spread_rot_rms_deg']:.3f} | {d['C1_spread_rot_rms_deg']:.3f} | {d['A_mean_gt_abs_mm']:.2f} | {d['C1_mean_gt_abs_mm']:.2f} | {d['A_s3_wloss_det']*100:.3f}% | {d['C1_s3_wloss_det']*100:.3f}%")

    # seed summary (A 3 seeds vs C1 stored 3 seeds)
    A_seed_tags = A_all_tags[1:]
    def _stats(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "min": float(np.min(vals)), "max": float(np.max(vals)), "values": [float(v) for v in vals]}
    A_compacts = [res["run_compact"][t] for t in A_seed_tags]
    C1_seed_compacts = []
    for sd in SEEDS:
        r = r41["runs"][f"seed_{sd}_C1"]; o = r["centers_eval"]["overall"]
        C1_seed_compacts.append({"seed": sd, "score_percent": float(r["metric"]["metric_score_percent"]),
                                 "mAA_percent": float(r["metric"]["breakdown"]["mAA_percent"]),
                                 "clusterness_percent": float(r["metric"]["breakdown"]["clusterness_percent"]),
                                 "rel_rms": float(o["rel_err_rms"]), "rel_median": float(o["rel_err_median"]),
                                 "abs_median": float(o["abs_err"]["median"]), "abs_rms": float(o["abs_err_rms"]),
                                 "rotation_global_median_deg": float(r["rotation_global_median_deg"]),
                                 "comp0_stages_nfev": [int(h["nfev"]) for h in r["ba"]["comp0"]["stages"]],
                                 "comp1_stages_nfev": [int(h["nfev"]) for h in r["ba"]["comp1"]["stages"]],
                                 "comp0_status": int(r["ba"]["comp0"]["final_stage_status"]), "comp1_status": int(r["ba"]["comp1"]["final_stage_status"])})
    seed_summary = {"A_per_seed": {}, "C1_stored_per_seed": {str(c["seed"]): c for c in C1_seed_compacts}, "means": {}}
    for i, sd in enumerate(SEEDS):
        a = A_compacts[i]; c = C1_seed_compacts[i]
        seed_summary["A_per_seed"][str(sd)] = {
            "tag": A_seed_tags[i], "score_percent": a["score_percent"], "mAA_percent": a["mAA_percent"],
            "clusterness_percent": a["clusterness_percent"], "A_over_52": a["A_over_52"],
            "abs_median": a["abs_median"], "abs_rms": a["abs_rms"], "rel_median": a["rel_median"], "rel_rms": a["rel_rms"],
            "rotation_global_median_deg": a["rotation_global_median_deg"],
            "comp0_stages_nfev": a["comp0"]["stages_nfev"], "comp1_stages_nfev": a["comp1"]["stages_nfev"],
            "comp0_status": a["comp0"]["final_stage_status"], "comp1_status": a["comp1"]["final_stage_status"],
            "comp0_strict_status2_noncap": a["comp0"]["strict_status2_noncap"], "comp1_strict_status2_noncap": a["comp1"]["strict_status2_noncap"],
            "run_gate_ok": a["run_gate_ok"], "total_s": a["total_s"],
            "delta_vs_C1_same_seed": {"score_pp": a["score_percent"] - c["score_percent"], "mAA_pp": a["mAA_percent"] - c["mAA_percent"],
                                      "rel_rms_pp": (a["rel_rms"] - c["rel_rms"]) * 100.0, "abs_median_mm": (a["abs_median"] - c["abs_median"]) * 1000.0},
        }
    for key in ("score_percent", "mAA_percent", "clusterness_percent", "rel_rms", "rel_median", "abs_median", "abs_rms", "rotation_global_median_deg"):
        a_vals = [a[key] for a in A_compacts]
        c_vals = [c[key] for c in C1_seed_compacts]
        seed_summary["means"][key] = {"A": _stats(a_vals), "C1": _stats(c_vals),
                                      "delta_mean": float(np.mean(a_vals) - np.mean(c_vals)),
                                      "delta_mean_pct_points": float((np.mean(a_vals) - np.mean(c_vals)) * 100.0) if key in ("rel_rms", "rel_median", "abs_median", "abs_rms") else None}
    res["seed_summary"] = seed_summary
    log("\n  3-seed summary A vs C1 stored (mean±std, ddof=0):")
    for key in ("score_percent", "mAA_percent", "clusterness_percent", "rel_rms", "rel_median", "abs_median", "abs_rms", "rotation_global_median_deg"):
        a = seed_summary["means"][key]["A"]; c = seed_summary["means"][key]["C1"]
        fmt = (lambda v: f"{v*100:.4f}%") if key in ("rel_rms", "rel_median") else ((lambda v: f"{v*1000:.4f}mm") if key in ("abs_median", "abs_rms") else (lambda v: f"{v:.4f}"))
        log(f"    {key:<26}: A {fmt(a['mean'])}±{fmt(a['std'])} [{fmt(a['min'])}..{fmt(a['max'])}] | C1 {fmt(c['mean'])}±{fmt(c['std'])} [{fmt(c['min'])}..{fmt(c['max'])}]")
    for sd in SEEDS:
        d = seed_summary["A_per_seed"][str(sd)]
        log(f"    seed{sd}: A score={d['score_percent']:.4f}% mAA={d['mAA_percent']:.4f}% relRMS={d['rel_rms']*100:.4f}% absMed={d['abs_median']*1000:.3f}mm stages={d['comp0_stages_nfev']}/{d['comp1_stages_nfev']} status={d['comp0_status']}/{d['comp1_status']} gate={d['run_gate_ok']} | vs C1 same seed: dScore={d['delta_vs_C1_same_seed']['score_pp']:+.4f}pp dmAA={d['delta_vs_C1_same_seed']['mAA_pp']:+.4f}pp dRelRMS={d['delta_vs_C1_same_seed']['rel_rms_pp']:+.4f}pp")

    # ---------------- 8. Variant B (optional exploratory deterministic) ----------------
    elapsed_after_A = float(time.perf_counter() - t_script0)
    res["secondary_B"]["time_gate_s"] = B_TIME_GATE_S
    res["secondary_B"]["elapsed_after_A_s"] = elapsed_after_A
    if elapsed_after_A < B_TIME_GATE_S:
        log(f"\n[8] Variant B (exploratory deterministic only): high-tail camera local upper-tail soft reweighting (thr 6px vs 8px, guard loss<=2%; cameras {[nm.replace('.png','') for nm in high_tail_cams]})")
        b_cfg = {"high_tail_cameras": high_tail_cams}
        b_rec_raw = run_flow_045("B_det_local_tail", "secondary_B_exploratory_high_tail_local_weights",
                                 "B deterministic baseline_top2000 + local upper-tail soft weights for high-tail cameras (no augmentation)",
                                 "baseline_top2000", None, None, "EXP-045_submission_B_det_local_tail.csv", base, pipe,
                                 high_tail_cfg=b_cfg)
        b_gate = check_run_gate_045(b_rec_raw)
        b_compact = compact_run_045(b_rec_raw, b_gate)
        log_run_045(b_rec_raw, b_compact, b_gate)
        res["runs"]["B_det_local_tail"] = b_rec_raw
        res["run_compact"]["B_det_local_tail"] = b_compact
        timings["run_B_det_local_tail_s"] = float(b_rec_raw["timings_s"]["total_s"])
        # compare vs C1 det
        b_ov = b_rec_raw["centers_eval"]["overall"]; c_ov = stored_c1["centers_eval"]["overall"]
        b_cmp = {
            "run_gate_ok": b_gate["run_gate_ok"],
            "score_percent": float(b_rec_raw["metric"]["metric_score_percent"]),
            "mAA_percent": float(b_rec_raw["metric"]["breakdown"]["mAA_percent"]),
            "clusterness_percent": float(b_rec_raw["metric"]["breakdown"]["clusterness_percent"]),
            "A_over_52": [int(b_rec_raw["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]), int(b_rec_raw["metric"]["breakdown"]["mAA_denominator"])],
            "abs_median": float(b_ov["abs_err"]["median"]), "abs_rms": float(b_ov["abs_err_rms"]),
            "rel_median": float(b_ov["rel_err_median"]), "rel_rms": float(b_ov["rel_err_rms"]),
            "delta_vs_C1_det": {
                "score_pp": float(b_rec_raw["metric"]["metric_score_percent"] - stored_c1["metric"]["metric_score_percent"]),
                "mAA_pp": float(b_rec_raw["metric"]["breakdown"]["mAA_percent"] - stored_c1["metric"]["breakdown"]["mAA_percent"]),
                "rel_rms_pp": float((b_ov["rel_err_rms"] - c_ov["rel_err_rms"]) * 100.0),
                "abs_median_mm": float((b_ov["abs_err"]["median"] - c_ov["abs_err"]["median"]) * 1000.0),
                "abs_rms_mm": float((b_ov["abs_err_rms"] - c_ov["abs_err_rms"]) * 1000.0),
            },
            "high_tail_cameras_gt_abs_mm": {},
            "high_tail_weight_diag": {ck: (b_rec_raw["ba"][ck]["reweights"][-1].get("high_tail_diag") if b_rec_raw["ba"][ck].get("reweights") else None) for ck in ("comp0", "comp1")},
        }
        c1_pi = stored_c1["centers_eval"].get("per_image", {})
        for ck in ("comp0", "comp1"):
            for nm in high_tail[ck]["high_tail_cameras"]:
                bv = b_rec_raw["centers_eval"].get("per_image", {}).get(nm, {}).get("abs")
                cv = c1_pi.get(nm, {}).get("abs")
                b_cmp["high_tail_cameras_gt_abs_mm"][nm] = {"B_mm": (float(bv) * 1000.0 if bv is not None else None),
                                                            "C1_mm": (float(cv) * 1000.0 if cv is not None else None),
                                                            "delta_mm": (float((bv - cv) * 1000.0) if (bv is not None and cv is not None) else None)}
        res["secondary_B"].update({"executed": True, "skipped": False, "comparison": b_cmp})
        log(f"  B vs C1 det: score {b_cmp['score_percent']:.4f}% ({b_cmp['delta_vs_C1_det']['score_pp']:+.4f}pp) mAA {b_cmp['mAA_percent']:.4f}% ({b_cmp['delta_vs_C1_det']['mAA_pp']:+.4f}pp) relRMS {b_cmp['rel_rms']*100:.4f}% ({b_cmp['delta_vs_C1_det']['rel_rms_pp']:+.4f}pp) absMed {b_cmp['abs_median']*1000:.3f}mm ({b_cmp['delta_vs_C1_det']['abs_median_mm']:+.3f}mm) gate={b_cmp['run_gate_ok']} | high-tail GT abs mm={ {k.replace('.png',''): (round(v['B_mm'],2), round(v['C1_mm'],2), round(v['delta_mm'],2)) for k,v in b_cmp['high_tail_cameras_gt_abs_mm'].items()} }")
    else:
        res["secondary_B"].update({"executed": False, "skipped": True,
                                   "skip_reason": f"elapsed wall after A runs {elapsed_after_A:.1f}s >= time gate {B_TIME_GATE_S}s; B skipped to preserve resource budget"})
        log(f"\n[8] Variant B skipped: elapsed after A runs {elapsed_after_A:.1f}s >= time gate {B_TIME_GATE_S}s")

    # ---------------- 9. Criteria / verdict ----------------
    all_A_recs = [res["runs"][t] for t in A_all_tags]
    all_A_gates = [check_run_gate_045(r) for r in all_A_recs]
    all_jac_ok = bool(all(g["all_jacobian_fd_ok"] for g in all_A_gates) and base_gate["all_jacobian_fd_ok"])
    baseline_ok = bool(baseline_check["passed"] and base_gate["run_gate_ok"])
    sanity_baseline_ok = bool(static_ok and flow_repro_ok and all_jac_ok and baseline_ok and all_seed_sel_ok and all(
        target_info[f"comp{cid}"]["matches_expected"] for cid in (0, 1)))
    # pair coverage / all camera obs non-decrease per A run
    pair_ok_all = bool(all(all(pair_cov_checks[t][f"comp{cid}"]["pair_nondec"] and pair_cov_checks[t][f"comp{cid}"]["all_camera_obs_nondec"] for cid in (0, 1)) for t in A_all_tags))
    A_gate_all = bool(all(g["run_gate_ok"] for g in all_A_gates) and pair_ok_all)
    det_c = res["run_compact"]["A_det_targeted_aug"]
    det_metric_nl = bool(det_c["score_percent"] >= C1_DET_REF["score_percent"] - 1e-12
                         and det_c["mAA_percent"] >= C1_DET_REF["mAA_percent"] - 1e-12
                         and det_c["rel_rms"] <= C1_DET_REF["rel_rms"] + 1e-12)
    det_metric_strict_impr = bool(det_c["score_percent"] > C1_DET_REF["score_percent"] + 1e-12
                                  and det_c["mAA_percent"] > C1_DET_REF["mAA_percent"] + 1e-12
                                  and det_c["rel_rms"] <= C1_DET_REF["rel_rms"] + 1e-12)
    mkey = seed_summary["means"]
    ms_score = mkey["score_percent"]["A"]["mean"]; ms_maa = mkey["mAA_percent"]["A"]["mean"]; ms_rel = mkey["rel_rms"]["A"]["mean"]
    multi_seed_positive = bool(ms_score > C1_3SEED_REF["score_percent_mean"] + 1e-9
                               and ms_maa > C1_3SEED_REF["mAA_percent_mean"] + 1e-9
                               and ms_rel <= C1_3SEED_REF["rel_rms_mean"] + 1e-12)
    multi_seed_strict_impr = bool(ms_score > C1_3SEED_REF["score_percent_mean"] + 1e-9
                                  and ms_maa > C1_3SEED_REF["mAA_percent_mean"] + 1e-9
                                  and ms_rel < C1_3SEED_REF["rel_rms_mean"] - 1e-12)
    target_spread_improved = bool(target_agg["spread_rel_ratio_A_over_C1"] <= 0.80 + 1e-12)
    target_gt_improved = bool(target_agg["gt_abs_ratio_A_over_C1"] <= 0.90 + 1e-12)
    strong_positive = bool(sanity_baseline_ok and A_gate_all and det_metric_nl and multi_seed_positive and target_spread_improved)
    partial_positive = bool(sanity_baseline_ok and A_gate_all and not strong_positive
                            and (target_spread_improved or target_gt_improved or det_metric_strict_impr or multi_seed_strict_impr))
    if strong_positive:
        verdict = "strong_positive"; classification = "strong_positive"
    elif partial_positive:
        verdict = "partial_positive"; classification = "partial_positive"
    else:
        verdict = "negative"; classification = "negative"
    criteria = {
        "static_sanity_passed": bool(static_ok), "flow_reproduction_ok": bool(flow_repro_ok),
        "all_runs_all_stage_jacobian_fd_passed": bool(all_jac_ok),
        "seed_selection_reproduction_all_ok": bool(all_seed_sel_ok),
        "target_definition_matches_expected_gtfree": bool(all(target_info[f"comp{cid}"]["matches_expected"] for cid in (0, 1))),
        "baseline_repro_passed": bool(baseline_check["passed"]),
        "baseline_run_gate_ok": bool(base_gate["run_gate_ok"]),
        "sanity_baseline_ok": bool(sanity_baseline_ok),
        "pair_coverage_and_camera_obs_nondec_all_A_runs": bool(pair_ok_all),
        "A_run_gate_each": {t: {"run_gate_ok": g["run_gate_ok"], "coverage_reasons": g["coverage"]["reasons"]} for t, g in zip(A_all_tags, all_A_gates)},
        "A_all_runs_gate_ok": bool(A_gate_all),
        "det_metric_noninferior_vs_C1": bool(det_metric_nl),
        "det_metric_strictly_improved_vs_C1": bool(det_metric_strict_impr),
        "multi_seed_positive_vs_C1": bool(multi_seed_positive),
        "multi_seed_strictly_improved_vs_C1": bool(multi_seed_strict_impr),
        "target_spread_improved_ge20pct": bool(target_spread_improved),
        "target_gt_abs_improved_ge10pct": bool(target_gt_improved),
        "strong_positive": bool(strong_positive), "partial_positive": bool(partial_positive),
        "overall_verdict": verdict, "classification": classification,
        "B_executed": bool(res["secondary_B"].get("executed", False)),
    }
    res["criteria"] = criteria
    log("\n[9] Criteria / verdict")
    log(f"  sanity: static={static_ok} flow_repro={flow_repro_ok} all_jac={all_jac_ok} baseline_repro={baseline_check['passed']} baseline_gate={base_gate['run_gate_ok']} seed_sel_repro={all_seed_sel_ok} targets_match={all(target_info[f'comp{cid}']['matches_expected'] for cid in (0,1))} -> sanity_baseline_ok={sanity_baseline_ok}")
    log(f"  A run gates: " + "; ".join(f"{t}:{g['run_gate_ok']}({g['coverage']['reasons']})" for t, g in zip(A_all_tags, all_A_gates)) + f" | pair_and_obs_nondec_all={pair_ok_all} -> A_all_runs_gate_ok={A_gate_all}")
    log(f"  det A: score {det_c['score_percent']:.4f}% (C1 {C1_DET_REF['score_percent']:.4f}%) mAA {det_c['mAA_percent']:.4f}% (C1 {C1_DET_REF['mAA_percent']:.4f}%) relRMS {det_c['rel_rms']*100:.4f}% (C1 {C1_DET_REF['rel_rms']*100:.4f}%) -> noninferior={det_metric_nl} strict_improved={det_metric_strict_impr}")
    log(f"  A 3-seed mean: score {ms_score:.4f}% (C1 {C1_3SEED_REF['score_percent_mean']:.4f}%) mAA {ms_maa:.4f}% (C1 {C1_3SEED_REF['mAA_percent_mean']:.4f}%) relRMS {ms_rel*100:.4f}% (C1 {C1_3SEED_REF['rel_rms_mean']*100:.4f}%) -> multi_seed_positive={multi_seed_positive} strict_improved={multi_seed_strict_impr}")
    log(f"  target group: spread_rel_ratio={target_agg['spread_rel_ratio_A_over_C1']:.4f} (improved>=20%: {target_spread_improved}); spread_mm_ratio={target_agg['spread_mm_ratio_A_over_C1']:.4f}; GT_abs_ratio={target_agg['gt_abs_ratio_A_over_C1']:.4f} (improved>=10%: {target_gt_improved})")
    log(f"  VERDICT A: strong_positive={strong_positive} partial_positive={partial_positive} overall_verdict={verdict} classification={classification} B_executed={criteria['B_executed']}")

    # comparisons bundle
    res["comparisons"] = {
        "EXP-041_C1_det_ref": C1_DET_REF, "EXP-041_C1_3seed_ref": C1_3SEED_REF,
        "EXP-038_same_seed_3seed_ref": {"score_percent_mean": 54.8031, "mAA_percent_mean": 37.8205, "rel_rms_mean": 0.007969},
        "EXP-038_4seed_ref": EXP038_4SEED_REF,
        "EXP-040_V3_3seed_ref": {"score_percent_mean": 54.0124, "mAA_percent_mean": 37.1795, "rel_rms_mean": 0.008017},
        "COLMAP_pinhole": COLMAP_PINHOLE_REF, "COLMAP_simple_radial": COLMAP_RADIAL_REF,
        "A_det_vs_colmap_radial_gap_pp": [float(COLMAP_RADIAL_REF["score_percent"] - det_c["score_percent"]), float(COLMAP_RADIAL_REF["mAA_percent"] - det_c["mAA_percent"])],
    }

    # ---------------- 10. summary CSV ----------------
    write_summary_csv_045(OUT_SUMMARY_CSV, [res["run_compact"][t] for t in ["baseline_C1_repro"] + A_all_tags + (["B_det_local_tail"] if "B_det_local_tail" in res["run_compact"] else [])])
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)

    # ---------------- 11. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-045_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
    if os.path.isdir(TMP_ROOT):
        for dirpath, dirnames, filenames in os.walk(TMP_ROOT):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    cleanup["removed_bytes"] += int(os.path.getsize(fp))
                    cleanup["removed_files"].append(os.path.relpath(fp, ROOT).replace("\\", "/"))
                    os.remove(fp)
                except Exception as ex:
                    cleanup.setdefault("errors", []).append(str(ex))
        try:
            shutil.rmtree(TMP_ROOT, ignore_errors=True)
            cleanup["tmp_dir_removed"] = not os.path.exists(TMP_ROOT)
        except Exception as ex:
            cleanup.setdefault("errors", []).append(str(ex))
    timings["cleanup_s"] = float(time.perf_counter() - t_clean0)
    res["cleanup"] = cleanup

    snap_after = snapshot_targets(integ_paths)
    integrity = compare_snapshots(snap_before, snap_after)
    res["integrity"] = {
        "base_targets": base_targets, "extra_readonly_targets": extra_rel,
        "snapshot_compare": integrity,
        "note": "Protected source/data/learning files and EXP-033..044 artifacts (incl existing __pycache__) are read-only checks; EXP-045 files and EXPERIMENT_LOG.md are excluded (log appended after script by session).",
        "old_branch_note": "EXP-023..032 raw artifacts were cleaned by user before this experiment; only .md reports remain and are not included in read-only integrity checks.",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["ok"] = True

    log("\n[10] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added']} removed={integrity['removed']} changed={integrity['changed']}")
    log("\n[11] Done. Results JSON: work/experiments/EXP-045_results.json")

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
