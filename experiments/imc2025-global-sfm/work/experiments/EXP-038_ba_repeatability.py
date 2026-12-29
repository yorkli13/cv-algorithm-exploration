#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-038: Repeatability, track-sampling stability, initialization and data-volume sensitivity
of the EXP-037 primary staged radial f+k BA (staged_fk_scaled_centered) on ETs.

Reuses (read-only, no modification):
  - ETs featureout keypoints.h5 / matches.h5 and recon_pinhole K (same as EXP-033..037)
  - EXP-033 RA / EXP-034 TA / EXP-035 tracks, DLT triangulation, pinhole BA / EXP-036 radial model
  - EXP-037 script (imported as a module): StagedRadialBAModel, build_model, run_variant, VARIANTS,
    r0_sq computation code path, eval helpers
Pure CPU (4 threads), GT only for evaluation, no Kaggle, no core/protected file changes.

Design (pre-registered in EXP-038_preregistration.json before any real data computation):
  1) Baseline reproduction: deterministic EXP-035 top-2000 tracks per component, pinhole fixedR/jointR,
     EXP-037 primary staged per-image f+k sqc BA, eval/metric -> compare vs stored EXP-037 results.
  2) Sampling/randomness repeatability: 4 independent seeds [101, 202, 303, 404]; per seed/component
     uniform random 2000 valid multi-view tracks (length>=3, same triangulation gates) without replacement
     via np.random.default_rng([seed, cid]); complete flow RA/TA/tracks/triangulation/pinhole BA/radial BA/metric.
  3) Sensitivity on seed 101:
       - initialization: EXP-037 defined cold variant (sq, pinhole fixedR) and matched primary sqc with
         pinhole fixedR init (r0^2 computed at its own fixedR init state);
       - data volume: all valid multi-view tracks (full pool 3733/3696 per component, 1.87x tracks).
  4) Pre-registered positive criteria for repeatability; init/data-volume reported honestly.

Outputs: EXP-038_preregistration.json, EXP-038_results.json, EXP-038_analysis.log,
         EXP-038_runs_summary.csv (report written separately); temp files in EXP-038_tmp cleaned.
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
TMP_DIR = os.path.join(EXP_DIR, "EXP-038_tmp")
DATA_ROOT = os.path.join(ROOT, "data")
E33_PATH = os.path.join(EXP_DIR, "EXP-033_rotation_averaging.py")
E34_PATH = os.path.join(EXP_DIR, "EXP-034_global_translation_averaging.py")
E35_PATH = os.path.join(EXP_DIR, "EXP-035_triangulation_ba.py")
E36_PATH = os.path.join(EXP_DIR, "EXP-036_radial_ba.py")
E37_PATH = os.path.join(EXP_DIR, "EXP-037_staged_radial_ba.py")
E33_JSON_PATH = os.path.join(EXP_DIR, "EXP-033_results.json")
E34_JSON_PATH = os.path.join(EXP_DIR, "EXP-034_results.json")
E35_JSON_PATH = os.path.join(EXP_DIR, "EXP-035_results.json")
E37_JSON_PATH = os.path.join(EXP_DIR, "EXP-037_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-038_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-038_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-038_preregistration.json")
OUT_CSV = os.path.join(EXP_DIR, "EXP-038_runs_summary.csv")

SEEDS = [101, 202, 303, 404]
TRACKS_PER_COMPONENT = 2000
COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Read-only reuse of EXP-037 implementation (import has no side effects; main is __main__ guarded).
M37 = _load_module("exp037_ref_for_exp038", E37_PATH)
E33 = M37.E33
E34 = M37.E34
E35 = M37.E35

PRIMARY_CFG = {k: v for k, v in dict(M37.VARIANTS[0]).items() if k != "out_sub"}
COLD_DEFINED_CFG = {k: v for k, v in dict(M37.VARIANTS[5]).items() if k != "out_sub"}
COLD_MATCHED_CFG = dict(PRIMARY_CFG)
COLD_MATCHED_CFG.update({
    "name": "staged_fk_scaled_centered_cold_fixedR_matched",
    "short": "primary_fk_sqc_cold_fixedR",
    "label": "matched initialization check: primary sqc per-image f+k with pinhole fixedR init (C,X from BA_fixedR, RA rotations, k=0; r0^2 at own fixedR init state)",
    "role": "init_cold_matched",
    "init": "pinhole_fixedR",
    "r0_mode": "mean_r2_own_init",
})

# ---------------------------------------------------------------------------
# Pre-registration (written to EXP-038_preregistration.json before any real data computation)
# ---------------------------------------------------------------------------
PRE_REG = {
    "experiment_id": "EXP-038",
    "title": "Repeatability, track-sampling stability, initialization and data-volume sensitivity of the EXP-037 primary staged radial f+k BA (ETs)",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4,
                "NUMEXPR_NUM_THREADS": 4, "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, "
                 "metric scoring and eval-only diagnostics (center errors, Horn metric, rotation diagnostics). GT never participates "
                 "in RA/TA, track building, triangulation, track sampling, pinhole BA, radial BA variables/residuals/loss/bounds/"
                 "initialization/regularization/stopping, scene labels or submission generation."),
    "reuse": {
        "features_matches": "work/featureout/ETs/{keypoints.h5,matches.h5} (canonical key1>key2 orientation swap), recon_pinhole K, 22 images",
        "pipeline": "EXP-033 Stage A+B RA + EXP-034 Stage C TA + EXP-035 conflict-aware tracks / DLT triangulation / pinhole BA_fixedR+BA_jointR + EXP-037 primary staged radial BA (imported read-only from EXP-037 script)",
        "notes": "EXP-037 artifacts are treated as read-only and snapshotted before/after this script; no EXP-037 file is written by EXP-038."
    },
    "hypotheses": {
        "H1_baseline_reproduction": ("Running the full deterministic pipeline with the EXP-035 top-2000 track selection (sort key: length>=3 first, "
                                    "-length, -parallax, rms, track_id) and the EXP-037 primary config must reproduce EXP-037 stored results "
                                    "(nfev/status 94/474 status 2, costs ~8563.931/10864.001, metric 51.43%/34.62%/100%, rel median 0.6503%, "
                                    "rel RMS 0.9416%) up to numerical tolerance."),
        "H2_sampling_stability": ("The deterministic EXP-037 selection is quality-biased (longer, higher-parallax tracks). Uniform random 2000-track "
                                  "samples from the same valid multi-view pool (length>=3, identical triangulation gates) across 4 independent seeds "
                                  "should still converge on both components and keep the primary scheme above the COLMAP pinhole reference "
                                  "(42.42%/26.92%) with clusterness 100% and mean rel RMS < 1.2%; modest seed-to-seed spread in cost/center/metric "
                                  "is expected from observation-subset differences. Prediction: all seeds converge (status=2) and the repeatability "
                                  "positive criteria are met; if a seed fails convergence or drops below COLMAP pinhole it is reported honestly."),
        "H3_initialization_sensitivity": ("On seed 101, compare warm pinhole jointR start (primary sqc) against cold pinhole fixedR starts: "
                                          "(a) EXP-037 defined cold variant staged_fk_scaled_uncentered_cold_fixedR (sq, fixedR init) and "
                                          "(b) matched primary sqc with fixedR init. EXP-037 showed (a) converged (165/436 evals) and reached "
                                          "49.28%/32.69%; prediction: (a) converges and passes metric thresholds; (b) matched sqc cold start may converge "
                                          "or be slower / hit the 800 cap, which would indicate initialization-path sensitivity of the centered "
                                          "preconditioner; both outcomes are reported as-is."),
        "H4_data_volume_sensitivity": ("On seed 101, expanding from 2000 random tracks/component to all valid multi-view tracks "
                                       "(3733 comp0 / 3696 comp1, 1.87x tracks, ~1.53x/1.59x observations; maximum available under the same "
                                       "length>=3 validity rule) should preserve convergence and metric > COLMAP pinhole, and improve or saturate "
                                       "center/metric accuracy; runtime is kept within the experiment budget."),
    },
    "fixed_design": {
        "primary_config": PRIMARY_CFG,
        "pinhole_init_config": "EXP-035 BA_fixedR (centers+points, RA rotations, max_nfev=50) followed by BA_jointR initialized from fixedR (adds non-root rotations, max_nfev=50); reused verbatim per sampled subset",
        "sampling_pool": ("per component: all tracks from the EXP-035 conflict-aware union-find + DLT triangulation that pass the same validity gates "
                          "(min length 2, positive depth all views, track RMS reprojection < 20 px, max pairwise parallax >= 2 deg); "
                          "sampling frame = valid multi-view tracks with length >= 3 in canonical track_id order (comp0 pool 3733, comp1 pool 3696); "
                          "track filtering/statistics rules identical to EXP-035/EXP-037"),
        "sampling_rules": {
            "baseline_deterministic_top2000": "sort valid tracks by (0 if length>=3 else 1, -length, -parallax_deg, rms_reproj_px, track_id), take first 2000 (identical to EXP-035/EXP-037)",
            "random_uniform_multiview_2000": "rng = np.random.default_rng([int(seed), int(component_id)]); rng.choice(len(pool_len3plus), size=min(2000, pool), replace=False); sorted indices; selected tracks kept in ascending track_id order",
            "all_valid_multiview": "all valid tracks with length>=3 in canonical track_id order (full available pool: comp0 3733, comp1 3696; no random subset)",
        },
        "random_seeds": SEEDS,
        "runs": [
            {"tag": "baseline_repro", "category": "baseline_reproduction", "sampling_mode": "deterministic_top2000", "seed": None,
             "variant": "staged_fk_scaled_centered (primary sqc)", "init": "pinhole_jointR"},
            *[{"tag": f"seed_{s}", "category": "repeatability_random_seed", "sampling_mode": "random_uniform_multiview_2000", "seed": s,
               "variant": "staged_fk_scaled_centered (primary sqc)", "init": "pinhole_jointR"} for s in SEEDS],
            {"tag": "init_cold_sq_fixedR_seed101", "category": "init_sensitivity", "sampling_mode": "random_uniform_multiview_2000", "seed": 101,
             "variant": "staged_fk_scaled_uncentered_cold_fixedR (EXP-037 defined cold variant, sq)", "init": "pinhole_fixedR"},
            {"tag": "init_cold_sqc_fixedR_seed101", "category": "init_sensitivity", "sampling_mode": "random_uniform_multiview_2000", "seed": 101,
             "variant": "staged_fk_scaled_centered_cold_fixedR_matched (primary sqc, cold fixedR init)", "init": "pinhole_fixedR"},
            {"tag": "data_all_multiview_seed101", "category": "data_volume_sensitivity", "sampling_mode": "all_valid_multiview", "seed": 101,
             "variant": "staged_fk_scaled_centered (primary sqc)", "init": "pinhole_jointR"},
        ],
        "r0_sq_note": ("sqc preconditioning scalar r0^2 follows the exact EXP-037 compute_r0_sq code path (built from the pinhole jointR state for warm "
                       "primary; applied at the variant's own init state for matched cold sqc). Note: the EXP-037 function computes mean(yn^2 + r2^2) "
                       "rather than literal mean(r2); it is only a fixed preconditioning scalar, so the model and optimal solution are unchanged. "
                       "The original value/code path is preserved verbatim for exact reproducibility; true mean(r2) is also recorded."),
        "primary_variant": {"k_mode": "per_image", "f_mode": "per_image", "param_mode": "sqc", "init": "pinhole_jointR",
                            "r0_mode": "mean_r2", "reg_w_k": 0.0, "reg_w_s": 0.0, "loss": "soft_l1", "f_scale": 4.0,
                            "stages": [["S1_intrinsics_only", "intr", 60], ["S2_pose_points_fixed_intrinsics", "pose", 150],
                                       ["S3_joint_all", "all", 800]],
                            "optimizer": "scipy least_squares trf, soft_l1 f_scale=4px, x_scale='jac', xtol=ftol=gtol=1e-7, analytic sparse CSR Jacobian"},
    },
    "evaluation": {
        "center_error": "per GT scene Umeyama similarity alignment of estimated centers; overall 19 estimated non-outlier images: abs median, abs RMS, rel median, rel RMS; per-scene abs/rel median/RMS; identical to EXP-035/036/037",
        "metric": "ETs-only third_party/metric.py::score (harmonic, inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3) via temporary filtered GT/threshold files in EXP-038_tmp (cleaned) + explicit breakdown crosscheck; submission labels GT-free cluster0/cluster1/outliers, t=-R c",
        "per_run_record": "status/success/nfev/cap, data robust cost init->final, obs reproj median/RMS, track RMS, min depth, k and f/f0 ranges, gauge errors, per-scene/overall center errors, metric score/mAA/clusterness and A/52, global rotation error median, wall timings",
    },
    "criteria": {
        "baseline_reproduction": ("RA/TA/tracks pool reproduce stored EXP-033/034/035 values; baseline pinhole fixedR/jointR and primary sqc "
                                  "reproduce stored EXP-037/EXP-035 results: nfev/status exact, costs/k/f/centers/metric within tolerances "
                                  "(cost <1e-6, k/f <1e-7, overall center metrics <1e-7, metric score/mAA/clusterness <1e-6), submission CSV sha256 equal if bit-identical."),
        "R1_all_seed_converged": "for every random seed in [101,202,303,404], both components ok_ba_converged=True (final stage success=True, status in {1,2,3,4}, nfev<800 not cap-truncated, finite, data robust cost decreases, obs RMS and track RMS decrease, depths positive, gauge/root/root-rotation errors ok, bounds ok)",
        "R2_metric": "all random seeds clusterness==100% AND (all seeds score>42.42% AND mAA>26.92% [COLMAP pinhole refs, 1e-9 tol], OR mean-1*sample_std > 42.42% AND mean-1*sample_std > 26.92%)",
        "R3_center": "mean over random seeds of overall rel RMS < 1.2% AND no_seed_collapse: every seed n_estimated==19, score>42.42%, mAA>26.92%, rel RMS<1.5%",
        "repeatability_positive": "baseline_reproduction AND R1_all_seed_converged AND R2_metric AND R3_center; also report mean/median/min/max/std/range; if not met, report honestly without adjusting criteria",
        "init_sensitivity": "seed 101: each cold variant (defined cold sq fixedR and matched cold sqc fixedR) is init_robust if both components converge (ok_ba_converged) AND clusterness==100% AND score>42.42% AND mAA>26.92%; report deltas vs warm seed_101; init_sensitivity_pass = both cold variants init_robust (partial reported if only one)",
        "data_volume_sensitivity": "all valid multiview tracks on seed 101 reference: data_volume_ok = both components converge AND clusterness==100% AND score>42.42% AND mAA>26.92% AND rel RMS<=1.2%; deltas vs seed_101 2000-track run reported (improvement/saturation/degradation)",
    },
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
# Snapshot / integrity (same protocol as EXP-037)
# ---------------------------------------------------------------------------
BASE_PROTECTED = [
    "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
    "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]
EXTRA_READONLY = [
    "work/experiments/EXP-033_rotation_averaging.py",
    "work/experiments/EXP-033_results.json",
    "work/experiments/EXP-033_report.md",
    "work/experiments/EXP-033_pairs.csv",
    "work/experiments/EXP-033_preregistration.json",
    "work/experiments/EXP-033_analysis.log",
    "work/experiments/EXP-034_global_translation_averaging.py",
    "work/experiments/EXP-034_results.json",
    "work/experiments/EXP-034_report.md",
    "work/experiments/EXP-034_pairs.csv",
    "work/experiments/EXP-034_preregistration.json",
    "work/experiments/EXP-034_analysis.log",
    "work/experiments/EXP-034_submission.csv",
    "work/experiments/EXP-034_submission_linear.csv",
    "work/experiments/EXP-035_triangulation_ba.py",
    "work/experiments/EXP-035_preregistration.json",
    "work/experiments/EXP-035_results.json",
    "work/experiments/EXP-035_analysis.log",
    "work/experiments/EXP-035_tracks_summary.csv",
    "work/experiments/EXP-035_submission.csv",
    "work/experiments/EXP-035_submission_jointR.csv",
    "work/experiments/EXP-035_submission_baseline.csv",
    "work/experiments/EXP-035_report.md",
    "work/experiments/EXP-036_radial_ba.py",
    "work/experiments/EXP-036_preregistration.json",
    "work/experiments/EXP-036_results.json",
    "work/experiments/EXP-036_analysis.log",
    "work/experiments/EXP-036_submission.csv",
    "work/experiments/EXP-036_submission_pinhole_jointR.csv",
    "work/experiments/EXP-036_submission_pinhole_fixedR.csv",
    "work/experiments/EXP-036_submission_baseline.csv",
    "work/experiments/EXP-036_submission_shared_k.csv",
    "work/experiments/EXP-036_submission_fk.csv",
    "work/experiments/EXP-036_submission_cold_fixedR.csv",
    "work/experiments/EXP-036_posthoc_diag.py",
    "work/experiments/EXP-036_posthoc_convergence.json",
    "work/experiments/EXP-036_posthoc_analysis.log",
    "work/experiments/EXP-036_report.md",
    "work/experiments/EXP-037_staged_radial_ba.py",
    "work/experiments/EXP-037_preregistration.json",
    "work/experiments/EXP-037_results.json",
    "work/experiments/EXP-037_analysis.log",
    "work/experiments/EXP-037_report.md",
    "work/experiments/EXP-037_submission_baseline_TA_repro.csv",
    "work/experiments/EXP-037_submission_exp036_main_repro.csv",
    "work/experiments/EXP-037_submission_fk_sqc_huber.csv",
    "work/experiments/EXP-037_submission_fk_sqc_reg20.csv",
    "work/experiments/EXP-037_submission_fk_sq_cold_fixedR.csv",
    "work/experiments/EXP-037_submission_fk_sq_uncentered.csv",
    "work/experiments/EXP-037_submission_pinhole_jointR_repro.csv",
    "work/experiments/EXP-037_submission_primary_fk_sqc.csv",
    "work/experiments/EXP-037_submission_sharedk_perimagef.csv",
    "work/experiments/EXP-037_submission_staged_k.csv",
    "work/experiments/__pycache__",
]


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
# Static data loading + reference results
# ---------------------------------------------------------------------------
def prepare_static():
    labels, _ = E33.load_labels("ETs")
    spec = E33.DS_SPECS["ETs"]
    kp_path = os.path.join(spec["feature_dir"], "keypoints.h5")
    mt_path = os.path.join(spec["feature_dir"], "matches.h5")
    names, kps = E33.load_keypoints_h5(kp_path)
    raw, mstats = E33.load_matches_h5(mt_path, apply_orientation=True)
    db_cams = E33.read_db_cameras("ETs")
    db_dims = {nm: (db_cams[nm]["width"], db_cams[nm]["height"]) for nm in db_cams}
    rec_cams, _ = E33.load_ets_recon_cameras("ETs", db_cams)
    Kinfo, Ksumm = E33.build_k_variant("ETs", "recon_pinhole", names, db_cams, db_dims, rec_cams=rec_cams)
    kp_norm = E33.normalise_keypoints(kps, Kinfo, names)
    raw_validation = E33.validate_raw_matches(raw, kps, db_dims)
    if not raw_validation["all_indices_in_range"]:
        raise RuntimeError("raw match validation failed")
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import metric as imc_metric
    ths = E33.load_thresholds("ETs")
    scene_order = spec["scene_order"]

    os.makedirs(TMP_DIR, exist_ok=True)
    tmp_gt = os.path.join(TMP_DIR, "gt_ETs.csv")
    tmp_th = os.path.join(TMP_DIR, "th_ETs.csv")
    with open(os.path.join(DATA_ROOT, "train_labels.csv"), newline="", encoding="utf-8") as fi, \
            open(tmp_gt, "w", newline="", encoding="utf-8") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        for row in rd:
            if row["dataset"] == "ETs":
                wr.writerow(row)
    with open(os.path.join(DATA_ROOT, "train_thresholds.csv"), newline="", encoding="utf-8") as fi, \
            open(tmp_th, "w", newline="", encoding="utf-8") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        for row in rd:
            if row["dataset"] == "ETs":
                wr.writerow(row)
    r33 = json.load(open(E33_JSON_PATH, "r", encoding="utf-8"))
    r34 = json.load(open(E34_JSON_PATH, "r", encoding="utf-8"))
    r35 = json.load(open(E35_JSON_PATH, "r", encoding="utf-8"))
    r37 = json.load(open(E37_JSON_PATH, "r", encoding="utf-8"))
    return {
        "labels": labels, "names": names, "kps": kps, "raw": raw, "mstats": mstats,
        "Kinfo": Kinfo, "Ksumm": Ksumm, "kp_norm": kp_norm, "raw_validation": raw_validation,
        "kp_path": kp_path, "mt_path": mt_path, "imc_metric": imc_metric, "ths": ths,
        "scene_order": scene_order, "tmp_gt": tmp_gt, "tmp_th": tmp_th,
        "r33": r33, "r34": r34, "r35": r35, "r37": r37,
    }


# ---------------------------------------------------------------------------
# Track building + DLT triangulation returning the full valid-track pool
# (logic copied verbatim from EXP-035 build_tracks_and_triangulate, selection split out)
# ---------------------------------------------------------------------------
def build_tracks_pool(comp, raw, kps, kp_norm, Kinfo, ra_rotations, centers_init, cid):
    t_start = time.perf_counter()
    raw_edges = comp["edges"]
    edges_sorted = sorted(raw_edges, key=lambda e: (-int(e["nvalid"]), str(e["a"]), str(e["b"])))
    parent = {}
    imgsets = {}
    members = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_rows = 0
    n_merges = 0
    n_already = 0
    n_conflicts = 0
    n_edge_missing = 0
    for e in edges_sorted:
        a, b = e["a"], e["b"]
        if a < b:
            arr = raw.get((a, b))
        else:
            arr0 = raw.get((b, a))
            arr = arr0[:, ::-1] if arr0 is not None else None
        if arr is None:
            n_edge_missing += 1
            continue
        n_rows += int(arr.shape[0])
        for ia, ib in arr:
            oa = (a, int(ia))
            ob = (b, int(ib))
            if oa not in parent:
                parent[oa] = oa
                imgsets[oa] = {a}
                members[oa] = [oa]
            if ob not in parent:
                parent[ob] = ob
                imgsets[ob] = {b}
                members[ob] = [ob]
            ra_, rb_ = find(oa), find(ob)
            if ra_ == rb_:
                n_already += 1
                continue
            if imgsets[ra_] & imgsets[rb_]:
                n_conflicts += 1
                continue
            if len(members[ra_]) < len(members[rb_]):
                ra_, rb_ = rb_, ra_
            parent[rb_] = ra_
            imgsets[ra_] |= imgsets[rb_]
            members[ra_].extend(members.pop(rb_))
            imgsets.pop(rb_)
            n_merges += 1
    roots = set(find(x) for x in parent)
    all_tracks = []
    len_hist_all = defaultdict(int)
    for r in roots:
        mem = members[r]
        len_hist_all[len(mem)] += 1
        if len(mem) >= E35.MIN_TRACK_LEN:
            key = tuple(sorted(mem))
            all_tracks.append((key, mem))
    all_tracks.sort(key=lambda x: x[0])
    n_tracks_ge2 = len(all_tracks)
    n_tracks_len_hist = {str(k): int(v) for k, v in sorted(len_hist_all.items())}

    nodes = list(comp["nodes"])
    R = {nm: np.asarray(ra_rotations[nm], dtype=np.float64) for nm in nodes}
    C = {nm: np.asarray(centers_init[nm], dtype=np.float64) for nm in nodes}
    P_norm = {nm: np.hstack([R[nm], (-R[nm] @ C[nm])[:, None]]) for nm in nodes}

    valid_tracks = []
    reject_depth = 0
    reject_rms = 0
    reject_parallax = 0
    reject_svd = 0
    all_len_hist_valid = defaultdict(int)
    all_obs_rms = []
    all_par = []
    all_min_depth = []
    for tid, (key, mem) in enumerate(all_tracks):
        L = len(mem)
        A = np.empty((2 * L, 4), dtype=np.float64)
        for k, (im, kpi) in enumerate(mem):
            x, y = kp_norm[im][kpi]
            P = P_norm[im]
            A[2 * k] = x * P[2] - P[0]
            A[2 * k + 1] = y * P[2] - P[1]
        try:
            _, _, Vt = np.linalg.svd(A, full_matrices=False)
        except Exception:
            reject_svd += 1
            continue
        Xh = Vt[-1]
        if abs(Xh[3]) < 1e-15 or not np.all(np.isfinite(Xh)):
            reject_svd += 1
            continue
        X = Xh[:3] / Xh[3]
        if not np.all(np.isfinite(X)):
            reject_svd += 1
            continue
        depths = np.empty(L, dtype=np.float64)
        errs = np.empty(L, dtype=np.float64)
        rays = np.empty((L, 3), dtype=np.float64)
        for k, (im, kpi) in enumerate(mem):
            Xc = R[im] @ (X - C[im])
            z = float(Xc[2])
            depths[k] = z
            f = Kinfo[im]["f"]; cx = Kinfo[im]["cx"]; cy = Kinfo[im]["cy"]
            u_true, v_true = kps[im][kpi]
            if z > 1e-12:
                u_pred = f * Xc[0] / z + cx
                v_pred = f * Xc[1] / z + cy
                errs[k] = math.hypot(u_pred - u_true, v_pred - v_true)
            else:
                errs[k] = 1e6
            v = X - C[im]
            nv = float(np.linalg.norm(v))
            rays[k] = v / nv if nv > 1e-12 else v
        min_depth = float(np.min(depths))
        if min_depth <= E35.DEPTH_MIN:
            reject_depth += 1
            continue
        rms = float(np.sqrt(np.mean(errs * errs)))
        if rms >= E35.REPROJ_RMS_MAX_PX:
            reject_rms += 1
            continue
        cosm = rays @ rays.T
        iu = np.triu_indices(L, 1)
        par = float(np.degrees(np.max(np.arccos(np.clip(cosm[iu], -1.0, 1.0))))) if L > 1 else 0.0
        if par < E35.PARALLAX_MIN_DEG:
            reject_parallax += 1
            continue
        all_obs_rms.extend(errs.tolist())
        all_par.append(par)
        all_min_depth.append(min_depth)
        all_len_hist_valid[L] += 1
        valid_tracks.append({
            "track_id": tid, "length": L, "members": [(im, int(kpi)) for im, kpi in mem],
            "X": X, "rms_reproj_px": rms, "med_reproj_px": float(np.median(errs)),
            "max_reproj_px": float(np.max(errs)), "parallax_deg": par, "min_depth": min_depth,
        })
    n_valid_multiview = int(sum(1 for r in valid_tracks if r["length"] >= 3))
    stats = {
        "component_id": int(cid),
        "n_nodes": len(nodes), "n_edges": len(raw_edges), "edges_missing_in_raw": int(n_edge_missing),
        "n_match_rows_processed": int(n_rows),
        "n_unique_keypoint_observations": int(len(parent)),
        "n_merges": int(n_merges), "n_already_same_track": int(n_already),
        "n_conflicts_discarded": int(n_conflicts),
        "n_tracks_total_incl_len1": int(len(roots)),
        "n_tracks_ge2": int(n_tracks_ge2),
        "track_length_hist_all": n_tracks_len_hist,
        "triangulation": {
            "n_tracks_tested": int(n_tracks_ge2),
            "reject_svd_or_nonfinite": int(reject_svd),
            "reject_nonpositive_depth": int(reject_depth),
            "reject_rms_ge_threshold": int(reject_rms),
            "reject_parallax_lt_threshold": int(reject_parallax),
            "n_valid_points": int(len(valid_tracks)),
            "n_valid_multiview_len3plus": int(n_valid_multiview),
            "valid_length_hist": {str(k): int(v) for k, v in sorted(all_len_hist_valid.items())},
            "valid_obs_reproj_px": E33.stats(all_obs_rms),
            "valid_parallax_deg": E33.stats(all_par),
            "valid_min_depth": E33.stats(all_min_depth),
        },
        "time_s": float(time.perf_counter() - t_start),
    }
    return {"valid_tracks": valid_tracks, "stats": stats}


def select_tracks(pool, mode, seed, cid, cap=TRACKS_PER_COMPONENT):
    """Sample/select tracks from the valid pool (canonical track_id order)."""
    vt = pool["valid_tracks"]
    v3 = [r for r in vt if r["length"] >= 3]
    if mode == "deterministic_top2000":
        sel = sorted(vt, key=lambda r: (
            0 if r["length"] >= 3 else 1, -r["length"], -r["parallax_deg"], r["rms_reproj_px"], r["track_id"]))[:cap]
        rule = "deterministic sort (len>=3, -length, -parallax, rms, track_id) top 2000 (EXP-035/037)"
    elif mode == "random_uniform_multiview_2000":
        rng = np.random.default_rng([int(seed), int(cid)])
        n_take = min(cap, len(v3))
        idx = np.sort(rng.choice(len(v3), size=n_take, replace=False))
        sel = [v3[i] for i in idx]
        rule = "np.random.default_rng([seed, cid]).choice(len(pool_len3plus), 2000, replace=False), sorted indices, track_id order"
    elif mode == "all_valid_multiview":
        sel = list(v3)
        rule = "all valid multi-view tracks (length>=3) in canonical track_id order"
    else:
        raise ValueError(mode)
    sel_len_hist = defaultdict(int)
    for r in sel:
        sel_len_hist[r["length"]] += 1
    key_str = "|".join(",".join(f"{im}:{kpi}" for im, kpi in r["members"]) for r in sel)
    stats = {
        "sampling_mode": mode, "sampling_seed": (None if seed is None else int(seed)),
        "component_id": int(cid), "rule": rule,
        "n_pool_valid": int(len(vt)), "n_pool_multiview_len3plus": int(len(v3)),
        "n_selected_tracks": int(len(sel)),
        "n_selected_multiview_len3plus": int(sum(1 for r in sel if r["length"] >= 3)),
        "n_selected_observations": int(sum(r["length"] for r in sel)),
        "selected_length_hist": {str(k): int(v) for k, v in sorted(sel_len_hist.items())},
        "selected_mean_length": float(np.mean([r["length"] for r in sel])),
        "selected_parallax_deg": E33.stats([r["parallax_deg"] for r in sel]),
        "selected_track_rms_reproj_px": E33.stats([r["rms_reproj_px"] for r in sel]),
        "selected_track_ids_sha256_16": hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16],
        "selected_track_id_min_max": [int(sel[0]["track_id"]), int(sel[-1]["track_id"])],
    }
    return sel, stats


# ---------------------------------------------------------------------------
# Full pipeline per run: RA / TA / tracks+triangulation (deterministic, verified) -> sampling
# ---------------------------------------------------------------------------
def run_pipeline_datasets(base):
    t0 = time.perf_counter()
    labels = base["labels"]; names = base["names"]; raw = base["raw"]; kps = base["kps"]
    Kinfo = base["Kinfo"]; kp_norm = base["kp_norm"]; spec = E33.DS_SPECS["ETs"]
    pair_rows, edges, a_summ, a_dt = E33.stage_a_run("ETs", "recon_pinhole", kp_norm, Kinfo, raw, labels)
    rel_edges = [e for e in edges if e["reliable"]]
    ra = E33.rotation_averaging(names, rel_edges, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
    eval_global = E33.eval_global_rotations(ra["rotations"], labels, spec["scene_order"])
    ra_med = float(eval_global["overall_per_scene_aligned"]["errors_deg"]["median"])
    stored_rots = base["r33"]["stage_b"]["ETs_primary"]["rotations_root_gauge"]
    stored_med = float(base["r37"]["ra_ta_reproduction"]["ra_median_err_deg"])
    max_rot_diff = 0.0
    for nm, R in ra["rotations"].items():
        if R is not None and stored_rots.get(nm) is not None:
            max_rot_diff = max(max_rot_diff, float(np.max(np.abs(R - np.asarray(stored_rots[nm], dtype=np.float64)))))
    ra_ok = bool(abs(ra_med - stored_med) < 0.05 and max_rot_diff < 1e-6)

    keep_edges = [e for e in rel_edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < 5.0]
    node_list = sorted(ra["rotations"].keys())
    comps = E33.connected_components(node_list, keep_edges)
    centers_base = {nm: None for nm in names}
    scene_map = {}
    comp_records = []
    for cid, comp in enumerate(comps):
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        active_nodes = set(comp)
        active_edges = [e for e in keep_edges if e["a"] in comp_set and e["b"] in comp_set]
        while len(active_nodes) >= 3:
            deg = {nm: 0 for nm in active_nodes}
            for e in active_edges:
                deg[e["a"]] += 1; deg[e["b"]] += 1
            remove = {nm for nm, dd in deg.items() if dd <= 1}
            if not remove:
                break
            active_nodes -= remove
            active_edges = [e for e in active_edges if e["a"] in active_nodes and e["b"] in active_nodes]
        if len(active_nodes) < 3 or not active_edges:
            continue
        nodes = sorted(active_nodes)
        specs, d_list, w_list = [], [], []
        for e in active_edges:
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]
            nd = float(np.linalg.norm(d)); d = d / nd if nd > 1e-12 else d
            specs.append({"a": e["a"], "b": e["b"], "weight": float(e["weight"]),
                          "nvalid": int(e["nvalid"]), "edge": e})
            d_list.append(d); w_list.append(float(e["weight"]))
        d_arr = np.stack(d_list, axis=0); w_raw = np.asarray(w_list, dtype=np.float64)
        lin = E34.ta_linear_component(nodes, specs, d_arr, w_raw)
        nl = E34.ta_nonlinear_component(nodes, specs, d_arr, lin["w_norm"], lin["C"], lin["root"])
        for i, nm in enumerate(nodes):
            centers_base[nm] = nl["C"][i].copy(); scene_map[nm] = f"cluster{cid}"
        comp_records.append({
            "component_id": cid, "nodes": nodes, "root": lin["root"],
            "root_idx": int(lin["n_idx"][lin["root"]]),
            "edges": [{"a": sp["a"], "b": sp["b"], "nvalid": int(sp["nvalid"]),
                       "weight": float(sp["weight"]), "t_ab": sp["edge"]["t_ab"]} for sp in specs]})
    images_with_centers = sorted([nm for nm in names if centers_base.get(nm) is not None])
    stored_nl_centers = base["r34"]["stage_c"]["nonlinear"]["centers_root_gauge"]
    max_center_diff = max(float(np.max(np.abs(centers_base[nm] - np.asarray(stored_nl_centers[nm], dtype=np.float64))))
                          for nm in images_with_centers)
    stored_scene_map = base["r34"]["stage_c"]["scene_map_gt_free"]
    scene_map_ok = bool(all(scene_map.get(nm, "outliers") == stored_scene_map.get(nm) for nm in names))
    ta_ok = bool(max_center_diff < 1e-6 and scene_map_ok)

    pools = {}
    pool_checks = {}
    pools_ok = True
    for comp in comp_records:
        cid = comp["component_id"]
        pool = build_tracks_pool(comp, raw, kps, kp_norm, Kinfo, ra["rotations"], centers_base, cid)
        pools[cid] = pool
        st_now = pool["stats"]; st_ref = base["r35"]["tracks_triangulation"]["components"][f"comp{cid}"]
        pairs = [
            ("n_conflicts_discarded", st_now["n_conflicts_discarded"], st_ref["n_conflicts_discarded"]),
            ("n_tracks_ge2", st_now["n_tracks_ge2"], st_ref["n_tracks_ge2"]),
            ("n_valid_points", st_now["triangulation"]["n_valid_points"], st_ref["triangulation"]["n_valid_points"]),
            ("n_valid_multiview_len3plus", st_now["triangulation"]["n_valid_multiview_len3plus"], st_ref["triangulation"]["n_valid_multiview_len3plus"]),
            ("valid_length_hist", st_now["triangulation"]["valid_length_hist"], st_ref["triangulation"]["valid_length_hist"]),
        ]
        ok_c = all(a == b for _, a, b in pairs)
        pool_checks[f"comp{cid}"] = {"ok": bool(ok_c), "now_vs_stored": {k: [a, b] for k, a, b in pairs}}
        if not ok_c:
            pools_ok = False
    if not (ra_ok and ta_ok and pools_ok):
        raise RuntimeError(f"RA/TA/tracks/static reproduction failed: ra_ok={ra_ok} ta_ok={ta_ok} pools_ok={pools_ok}")
    repro = {
        "ra_ok": ra_ok, "ra_median_err_deg": ra_med, "ra_median_diff_vs_exp037_deg": float(abs(ra_med - stored_med)),
        "ra_rot_max_abs_diff_vs_exp033": float(max_rot_diff),
        "ta_ok": ta_ok, "ta_centers_max_abs_diff_vs_exp034": float(max_center_diff),
        "scene_map_equal": scene_map_ok, "pools_ok": pools_ok, "pool_checks": pool_checks,
        "stage_c_keep_edges": len(keep_edges),
        "component_nodes": {str(c["component_id"]): c["nodes"] for c in comp_records},
        "component_n_edges": {str(c["component_id"]): len(c["edges"]) for c in comp_records},
        "time_ra_ta_tracks_triangulation_s": float(time.perf_counter() - t0),
    }
    return {"ra": ra, "centers_base": centers_base, "scene_map": scene_map, "comp_records": comp_records,
            "pools": pools, "repro": repro}


# ---------------------------------------------------------------------------
# r0^2 helper: exact EXP-037 compute_r0_sq code path (mean(fw[13]^2 + fw[14]^2))
# ---------------------------------------------------------------------------
def compute_r0_exp037_code(pc, ref_state, Kinfo):
    cfg_pin = {"k_mode": "none", "f_mode": "fixed", "param_mode": "direct", "reg_w_k": 0.0, "reg_w_s": 0.0}
    m = M37.build_model(cfg_pin, ref_state, pc, pc["obs"], pc["f_nodes"], pc["comp"]["root_idx"], pc["gauge_fixed"], 0.0)
    x = m.initial_x(ref_state["X"], k_init=ref_state["k"], f_init=ref_state["f"])
    fw = m._forward(x)
    r0_used = float(np.mean(fw[13] ** 2 + fw[14] ** 2))  # verbatim EXP-037 compute_r0_sq formula
    mean_r2_true = float(np.mean(fw[14]))
    return r0_used, mean_r2_true


def compact_ba_info(info):
    return {
        "success": info["success"], "status": info["status"], "nfev": info["nfev"],
        "cost_initial": info["cost_initial_computed"], "cost_final": info["cost_final_computed"],
        "cost_decreased": info["cost_decreased"],
        "obs_median_after_px": info["reproj_after"]["obs"]["median_px"],
        "obs_rms_after_px": info["reproj_after"]["obs"]["rms_px"],
        "track_rms_after_px": info["reproj_after"]["track_rms"]["rms_px"],
        "min_depth_after": info["min_depth_after"], "all_depths_positive_after": info["all_depths_positive_after"],
        "gauge_coord_abs_err": info["gauge"]["gauge_coord_abs_err"],
        "root_center_max_abs": info["gauge"]["root_center_max_abs"],
        "root_rotation_change_deg": info["gauge"].get("root_rotation_change_deg", 0.0),
        "time_opt_s": info["time_opt_s"], "ok": info["ok"],
    }


def center_summary(ev):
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


def metric_summary(met):
    b = met["breakdown"]
    per = {}
    for pg in b["per_gt_scene"]:
        sel = pg["selected"]
        per[pg["gt_scene"]] = {
            "user_scene": sel["user_scene"], "n_common": sel["n_common"],
            "mAA": sel["mAA"], "hits_beyond_to_dec": sel["hits_beyond_to_dec"],
            "hits_by_threshold": sel["hits_by_threshold"],
        }
    return {
        "score_percent": met["metric_score_percent"], "mAA_percent": b["mAA_percent"],
        "clusterness_percent": b["clusterness_percent"],
        "A_over_52": [int(b["numerator_hits_beyond_to_dec"]), int(b["mAA_denominator"])],
        "per_gt_scene": per,
        "crosscheck_breakdown_vs_metric_score": met["crosscheck_breakdown_vs_metric_score"],
        "crosscheck_abs_diff_percent": met["crosscheck_abs_diff_percent"],
    }


def evaluate_states(base, scene_map, states_by_comp, nodes_by_comp, tag, kind, eval_full=False):
    centers = {nm: None for nm in base["names"]}
    rotations = {nm: None for nm in base["names"]}
    for cid, st in states_by_comp.items():
        for i, nm in enumerate(nodes_by_comp[cid]):
            centers[nm] = np.asarray(st["C"][i], dtype=np.float64).copy()
            rotations[nm] = np.asarray(st["R"][i], dtype=np.float64).copy()
    ev = E34.evaluate_centers(centers, base["labels"], base["names"], base["ths"], base["imc_metric"], base["scene_order"])
    out_sub = os.path.join(TMP_DIR, f"sub_{tag}_{kind}.csv")
    met = E34.evaluate_submission_and_metric(f"{tag}_{kind}", centers, scene_map, {"rotations": rotations},
                                             base["names"], base["tmp_gt"], base["tmp_th"], base["imc_metric"], out_sub)
    rot_eval = E33.eval_global_rotations(rotations, base["labels"], base["scene_order"])
    rot_med = float(rot_eval["overall_per_scene_aligned"]["errors_deg"]["median"])
    out = {
        "centers_summary": center_summary(ev), "metric_summary": metric_summary(met),
        "rotation_global_median_deg": rot_med,
        "submission_file": os.path.basename(out_sub), "submission_sha256": sha256_file(out_sub),
    }
    if eval_full:
        out["centers_eval_full"] = ev
        out["metric_full"] = met
        out["rotation_eval_full"] = rot_eval
    return out


# ---------------------------------------------------------------------------
# Run one complete flow
# ---------------------------------------------------------------------------
def run_flow(base, tag, category, sampling_mode, seed, variant_cfg, r0_source, eval_full=False):
    t_run0 = time.perf_counter()
    timings = {}
    pipe = run_pipeline_datasets(base)
    timings["ra_ta_tracks_triangulation_s"] = pipe["repro"]["time_ra_ta_tracks_triangulation_s"]
    comp_records = pipe["comp_records"]
    pools = pipe["pools"]
    ra = pipe["ra"]; centers_base = pipe["centers_base"]

    t = time.perf_counter()
    selected = {}; sel_stats = {}
    for comp in comp_records:
        cid = comp["component_id"]
        sel, sst = select_tracks(pools[cid], sampling_mode, seed, cid)
        selected[cid] = sel
        sel_stats[f"comp{cid}"] = sst
    timings["selection_s"] = float(time.perf_counter() - t)

    # pinhole fixedR + jointR on the same sampled subset
    t = time.perf_counter()
    pinhole = {}
    pinhole_summary = {}
    for comp in comp_records:
        cid = comp["component_id"]; nodes = comp["nodes"]; root_idx = comp["root_idx"]
        sel = selected[cid]
        obs = E35.build_obs_arrays(comp, sel, base["kps"], base["Kinfo"])
        C0 = np.stack([centers_base[nm] for nm in nodes], axis=0)
        R0 = np.stack([ra["rotations"][nm] for nm in nodes], axis=0)
        rF = E35.run_ba_fixed_r(comp, sel, obs, C0, R0, root_idx)
        rJ = E35.run_ba_joint_r(comp, sel, obs, rF["C"], rF["X"], R0, root_idx)
        pc = {"comp": comp, "sel": sel, "obs": obs, "rF": rF, "rJ": rJ,
              "f_nodes": np.array([base["Kinfo"][nm]["f"] for nm in nodes], dtype=np.float64),
              "gauge_fixed": (rF["model"].gauge_node, rF["model"].gauge_axis, rF["model"].gauge_value),
              "C_init_nodes": C0, "R_init_nodes": R0}
        pinhole[cid] = pc
        pinhole_summary[f"comp{cid}"] = {"fixedR": compact_ba_info(rF["info"]),
                                         "jointR": compact_ba_info(rJ["info"])}
    timings["pinhole_ba_s"] = float(time.perf_counter() - t)
    nodes_by_comp = {cid: pinhole[cid]["comp"]["nodes"] for cid in pinhole}

    # pinhole jointR evaluation (context / reproduction)
    t = time.perf_counter()
    pin_states = {cid: {"C": pinhole[cid]["rJ"]["C"], "R": pinhole[cid]["rJ"]["R"]} for cid in pinhole}
    pin_eval = evaluate_states(base, pipe["scene_map"], pin_states, nodes_by_comp, tag, "pinhole_jointR", eval_full=eval_full)
    timings["pinhole_eval_s"] = float(time.perf_counter() - t)

    # radial BA variant
    t = time.perf_counter()
    states = {}; ba_infos = {}; r0_info = {}
    for cid in sorted(pinhole):
        pc = pinhole[cid]; nodes = pc["comp"]["nodes"]; n = len(nodes)
        if variant_cfg["init"] == "pinhole_jointR":
            init_state = {"C": pc["rJ"]["C"].copy(), "R": pc["rJ"]["R"].copy(), "X": pc["rJ"]["X"].copy(),
                          "k": np.zeros(n, dtype=np.float64), "f": pc["f_nodes"].copy()}
        elif variant_cfg["init"] == "pinhole_fixedR":
            init_state = {"C": pc["rF"]["C"].copy(), "R": pc["R_init_nodes"].copy(), "X": pc["rF"]["X"].copy(),
                          "k": np.zeros(n, dtype=np.float64), "f": pc["f_nodes"].copy()}
        else:
            raise ValueError(variant_cfg["init"])
        if r0_source == "jointR_exp037_code":
            ref_state = {"C": pc["rJ"]["C"], "R": pc["rJ"]["R"], "X": pc["rJ"]["X"],
                         "k": np.zeros(n, dtype=np.float64), "f": pc["f_nodes"]}
            r0_used, mean_r2_true = compute_r0_exp037_code(pc, ref_state, base["Kinfo"])
        elif r0_source == "own_init_exp037_code":
            r0_used, mean_r2_true = compute_r0_exp037_code(pc, init_state, base["Kinfo"])
        elif r0_source == "none":
            r0_used, mean_r2_true = 0.0, None
        else:
            raise ValueError(r0_source)
        rr = M37.run_variant(variant_cfg, pc, init_state, r0_used, nodes, base["Kinfo"])
        states[cid] = rr["state"]
        ba_infos[f"comp{cid}"] = rr["info"]
        r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": mean_r2_true,
                                 "r0_source": r0_source}
    timings["radial_ba_s"] = float(time.perf_counter() - t)

    # primary radial evaluation
    t = time.perf_counter()
    ev = evaluate_states(base, pipe["scene_map"], states, nodes_by_comp, tag, "radial", eval_full=eval_full)
    timings["radial_eval_s"] = float(time.perf_counter() - t)
    timings["total_s"] = float(time.perf_counter() - t_run0)

    run = {
        "tag": tag, "category": category, "sampling_mode": sampling_mode,
        "seed": (None if seed is None else int(seed)),
        "variant_name": variant_cfg["name"], "variant_label": variant_cfg["label"],
        "config": variant_cfg, "init": variant_cfg["init"], "param_mode": variant_cfg["param_mode"],
        "loss": variant_cfg["loss"], "f_scale_px": variant_cfg["f_scale"],
        "dataset_reproduction": pipe["repro"],
        "selection": sel_stats,
        "r0_sq": r0_info,
        "pinhole_ba_summary": pinhole_summary,
        "pinhole_jointR_eval": pin_eval,
        "ba": ba_infos,
        "centers_eval": ev["centers_summary"],
        "metric": ev["metric_summary"],
        "rotation_global_median_deg": ev["rotation_global_median_deg"],
        "submission_sha256_radial": ev["submission_sha256"],
        "timings_s": timings,
    }
    if eval_full:
        run["centers_eval_full"] = ev.get("centers_eval_full")
        run["metric_full"] = ev.get("metric_full")
        run["rotation_eval_full"] = ev.get("rotation_eval_full")
    # compact per-run summary for CSV / stats
    run["summary"] = make_summary(run)
    return run


def make_summary(run):
    s = {
        "run_tag": run["tag"], "category": run["category"], "sampling_mode": run["sampling_mode"],
        "sampling_seed": run["seed"], "variant": run["variant_name"], "init": run["init"],
        "param_mode": run["param_mode"], "loss": run["loss"],
    }
    for cid in (0, 1):
        ck = f"comp{cid}"
        sel = run["selection"][ck]
        info = run["ba"][ck]
        pin = run["pinhole_ba_summary"][ck]
        p = f"comp{cid}_"
        s[p + "n_tracks"] = info["n_points"]
        s[p + "n_obs"] = info["n_obs"]
        s[p + "selected_n_tracks"] = sel["n_selected_tracks"]
        s[p + "selected_n_obs"] = sel["n_selected_observations"]
        s[p + "selected_mean_length"] = sel["selected_mean_length"]
        s[p + "selected_track_ids_sha16"] = sel["selected_track_ids_sha256_16"]
        s[p + "r0_sq_used"] = run["r0_sq"][ck]["r0_sq_used"]
        s[p + "true_mean_r2"] = run["r0_sq"][ck]["true_mean_r2"]
        s[p + "pinhole_fixedR_nfev"] = pin["fixedR"]["nfev"]
        s[p + "pinhole_fixedR_status"] = pin["fixedR"]["status"]
        s[p + "pinhole_fixedR_cost_final"] = pin["fixedR"]["cost_final"]
        s[p + "pinhole_jointR_nfev"] = pin["jointR"]["nfev"]
        s[p + "pinhole_jointR_status"] = pin["jointR"]["status"]
        s[p + "pinhole_jointR_cost_final"] = pin["jointR"]["cost_final"]
        s[p + "status"] = info["final_stage_status"]
        s[p + "success"] = info["final_stage_success"]
        s[p + "nfev"] = info["final_stage_nfev"]
        s[p + "max_nfev"] = info["final_stage_max_nfev"]
        s[p + "cap_hit"] = info["final_stage_iteration_cap_hit"]
        s[p + "all_stages_success"] = info["all_stages_success"]
        s[p + "converged"] = info["ok_ba_converged"]
        s[p + "stage_nfevs"] = "/".join(str(h["nfev"]) for h in info["stages"])
        s[p + "stage_statuses"] = "/".join(str(h["status"]) for h in info["stages"])
        s[p + "cost_initial"] = info["cost_initial_variant"]
        s[p + "cost_final"] = info["cost_final_data"]
        s[p + "obs_median_before_px"] = info["reproj_before"]["obs"]["median_px"]
        s[p + "obs_median_after_px"] = info["reproj_after"]["obs"]["median_px"]
        s[p + "obs_rms_before_px"] = info["reproj_before"]["obs"]["rms_px"]
        s[p + "obs_rms_after_px"] = info["reproj_after"]["obs"]["rms_px"]
        s[p + "track_rms_before_px"] = info["reproj_before"]["track_rms"]["rms_px"]
        s[p + "track_rms_after_px"] = info["reproj_after"]["track_rms"]["rms_px"]
        s[p + "min_depth_after"] = info["min_depth_after"]
        s[p + "k_min"] = info["k_stats"]["min"]
        s[p + "k_max"] = info["k_stats"]["max"]
        s[p + "k_median"] = info["k_stats"]["median"]
        s[p + "k_max_abs"] = info["k_max_abs"]
        s[p + "f_ratio_min"] = info["f_ratio_stats"]["min"]
        s[p + "f_ratio_max"] = info["f_ratio_stats"]["max"]
        s[p + "corner_scale_min"] = info["corner_radial_scale_1_plus_k_r2"]["min"]
        s[p + "corner_scale_max"] = info["corner_radial_scale_1_plus_k_r2"]["max"]
        s[p + "k_bound_hits"] = info["k_bound_hit_count"]
        s[p + "f_bound_hits"] = info["f_bound_hit_count"]
        s[p + "gauge_coord_abs_err"] = info["gauge"]["gauge_coord_abs_err"]
        s[p + "root_center_max_abs"] = info["gauge"]["root_center_max_abs"]
        s[p + "root_rotation_change_deg"] = info["gauge"]["root_rotation_change_deg"]
        s[p + "time_opt_s"] = info["time_opt_s"]
    s["both_converged"] = bool(run["ba"]["comp0"]["ok_ba_converged"] and run["ba"]["comp1"]["ok_ba_converged"])
    ce = run["centers_eval"]; met = run["metric"]
    s["n_estimated"] = ce["n_estimated"]
    s["overall_abs_median_m"] = ce["abs_median"]
    s["overall_abs_rms_m"] = ce["abs_rms"]
    s["overall_rel_median_pct"] = ce["rel_median"] * 100.0
    s["overall_rel_rms_pct"] = ce["rel_rms"] * 100.0
    for sc in ("another_ET", "ET"):
        d = ce["per_scene"].get(sc, {})
        pre = f"scene_{sc}_"
        s[pre + "abs_median_m"] = d.get("abs_median")
        s[pre + "abs_rms_m"] = d.get("abs_rms")
        s[pre + "rel_median_pct"] = (d.get("rel_median") * 100.0) if d.get("rel_median") is not None else None
        s[pre + "rel_rms_pct"] = (d.get("rel_rms") * 100.0) if d.get("rel_rms") is not None else None
        s[pre + "horn_mAA_pct"] = (d.get("horn_mAA") * 100.0) if d.get("horn_mAA") is not None else None
        s[pre + "horn_hits"] = json.dumps(d.get("horn_hits"), separators=(",", ":"))
    s["metric_score_pct"] = met["score_percent"]
    s["metric_mAA_pct"] = met["mAA_percent"]
    s["metric_clusterness_pct"] = met["clusterness_percent"]
    s["metric_A_over_52"] = f"{met['A_over_52'][0]}/{met['A_over_52'][1]}"
    s["metric_ET_hits"] = json.dumps(met["per_gt_scene"].get("ET", {}).get("hits_by_threshold"), separators=(",", ":"))
    s["metric_another_ET_hits"] = json.dumps(met["per_gt_scene"].get("another_ET", {}).get("hits_by_threshold"), separators=(",", ":"))
    s["metric_delta_score_vs_colmap_pinhole_pp"] = met["score_percent"] - COLMAP_PINHOLE_REF["score_percent"]
    s["metric_delta_mAA_vs_colmap_pinhole_pp"] = met["mAA_percent"] - COLMAP_PINHOLE_REF["mAA_percent"]
    s["rotation_global_median_deg"] = run["rotation_global_median_deg"]
    pin_ev = run["pinhole_jointR_eval"]
    s["pinhole_jointR_metric_score_pct"] = pin_ev["metric_summary"]["score_percent"]
    s["pinhole_jointR_metric_mAA_pct"] = pin_ev["metric_summary"]["mAA_percent"]
    s["pinhole_jointR_rel_rms_pct"] = pin_ev["centers_summary"]["rel_rms"] * 100.0
    s["time_total_s"] = run["timings_s"]["total_s"]
    s["time_ra_ta_tracks_s"] = run["timings_s"]["ra_ta_tracks_triangulation_s"]
    s["time_pinhole_ba_s"] = run["timings_s"]["pinhole_ba_s"]
    s["time_radial_ba_s"] = run["timings_s"]["radial_ba_s"]
    s["time_eval_s"] = run["timings_s"]["pinhole_eval_s"] + run["timings_s"]["radial_eval_s"]
    return s


CSV_COLUMNS = [
    "run_tag", "category", "sampling_mode", "sampling_seed", "variant", "init", "param_mode", "loss",
    "comp0_n_tracks", "comp0_n_obs", "comp1_n_tracks", "comp1_n_obs",
    "comp0_selected_n_tracks", "comp0_selected_n_obs", "comp0_selected_mean_length", "comp0_selected_track_ids_sha16",
    "comp1_selected_n_tracks", "comp1_selected_n_obs", "comp1_selected_mean_length", "comp1_selected_track_ids_sha16",
    "comp0_r0_sq_used", "comp0_true_mean_r2", "comp1_r0_sq_used", "comp1_true_mean_r2",
    "comp0_pinhole_fixedR_nfev", "comp0_pinhole_fixedR_status", "comp0_pinhole_fixedR_cost_final",
    "comp0_pinhole_jointR_nfev", "comp0_pinhole_jointR_status", "comp0_pinhole_jointR_cost_final",
    "comp1_pinhole_fixedR_nfev", "comp1_pinhole_fixedR_status", "comp1_pinhole_fixedR_cost_final",
    "comp1_pinhole_jointR_nfev", "comp1_pinhole_jointR_status", "comp1_pinhole_jointR_cost_final",
    "comp0_status", "comp0_success", "comp0_nfev", "comp0_max_nfev", "comp0_cap_hit", "comp0_all_stages_success",
    "comp0_converged", "comp0_stage_nfevs", "comp0_stage_statuses", "comp0_cost_initial", "comp0_cost_final",
    "comp0_obs_median_before_px", "comp0_obs_median_after_px", "comp0_obs_rms_before_px", "comp0_obs_rms_after_px",
    "comp0_track_rms_before_px", "comp0_track_rms_after_px", "comp0_min_depth_after",
    "comp0_k_min", "comp0_k_max", "comp0_k_median", "comp0_k_max_abs", "comp0_f_ratio_min", "comp0_f_ratio_max",
    "comp0_corner_scale_min", "comp0_corner_scale_max", "comp0_k_bound_hits", "comp0_f_bound_hits",
    "comp0_gauge_coord_abs_err", "comp0_root_center_max_abs", "comp0_root_rotation_change_deg", "comp0_time_opt_s",
    "comp1_status", "comp1_success", "comp1_nfev", "comp1_max_nfev", "comp1_cap_hit", "comp1_all_stages_success",
    "comp1_converged", "comp1_stage_nfevs", "comp1_stage_statuses", "comp1_cost_initial", "comp1_cost_final",
    "comp1_obs_median_before_px", "comp1_obs_median_after_px", "comp1_obs_rms_before_px", "comp1_obs_rms_after_px",
    "comp1_track_rms_before_px", "comp1_track_rms_after_px", "comp1_min_depth_after",
    "comp1_k_min", "comp1_k_max", "comp1_k_median", "comp1_k_max_abs", "comp1_f_ratio_min", "comp1_f_ratio_max",
    "comp1_corner_scale_min", "comp1_corner_scale_max", "comp1_k_bound_hits", "comp1_f_bound_hits",
    "comp1_gauge_coord_abs_err", "comp1_root_center_max_abs", "comp1_root_rotation_change_deg", "comp1_time_opt_s",
    "both_converged", "n_estimated",
    "overall_abs_median_m", "overall_abs_rms_m", "overall_rel_median_pct", "overall_rel_rms_pct",
    "scene_another_ET_abs_median_m", "scene_another_ET_abs_rms_m", "scene_another_ET_rel_median_pct",
    "scene_another_ET_rel_rms_pct", "scene_another_ET_horn_mAA_pct", "scene_another_ET_horn_hits",
    "scene_ET_abs_median_m", "scene_ET_abs_rms_m", "scene_ET_rel_median_pct", "scene_ET_rel_rms_pct",
    "scene_ET_horn_mAA_pct", "scene_ET_horn_hits",
    "metric_score_pct", "metric_mAA_pct", "metric_clusterness_pct", "metric_A_over_52",
    "metric_ET_hits", "metric_another_ET_hits",
    "metric_delta_score_vs_colmap_pinhole_pp", "metric_delta_mAA_vs_colmap_pinhole_pp",
    "rotation_global_median_deg",
    "pinhole_jointR_metric_score_pct", "pinhole_jointR_metric_mAA_pct", "pinhole_jointR_rel_rms_pct",
    "time_total_s", "time_ra_ta_tracks_s", "time_pinhole_ba_s", "time_radial_ba_s", "time_eval_s",
]


def csv_val(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "True" if bool(v) else "False"
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(float(v)):
            return ""
        return f"{float(v):.10g}"
    return str(v)


# ---------------------------------------------------------------------------
# Baseline reproduction check vs EXP-037 / EXP-035 stored results
# ---------------------------------------------------------------------------
def baseline_reproduction_check(run, base):
    r37 = base["r37"]; r35 = base["r35"]
    ref = r37["variants"]["staged_fk_scaled_centered"]
    ref_pin = r37["pinhole_reproduction"]
    out = {"checks": {}, "passed": True}

    def rec(name, ok, detail):
        out["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            out["passed"] = False

    # 1) RA/TA/tracks pool reproduction (computed in every flow)
    dr = run["dataset_reproduction"]
    rec("ra_ta_tracks_pools_reproduced",
        dr["ra_ok"] and dr["ta_ok"] and dr["pools_ok"],
        {"ra_median_err_deg": dr["ra_median_err_deg"], "ra_median_diff_vs_exp037_deg": dr["ra_median_diff_vs_exp037_deg"],
         "ra_rot_max_abs_diff_vs_exp033": dr["ra_rot_max_abs_diff_vs_exp033"],
         "ta_centers_max_abs_diff_vs_exp034": dr["ta_centers_max_abs_diff_vs_exp034"],
         "scene_map_equal": dr["scene_map_equal"], "pools_ok": dr["pools_ok"]})

    # 2) baseline selection stats vs EXP-037 stored
    sel_ok = True; sel_detail = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        now = run["selection"][ck]
        stored_pairs = r37["tracks_reproduction"]["detail"][ck]["now_vs_stored"]
        ref_sel = {k: v[1] for k, v in stored_pairs.items()}
        ok_c = bool(now["n_selected_tracks"] == ref_sel["n_selected_tracks"]
                    and now["n_selected_observations"] == ref_sel["n_selected_observations"]
                    and now["selected_length_hist"] == ref_sel["selected_length_hist"])
        sel_detail[ck] = {"ok": ok_c, "n_selected_now": now["n_selected_tracks"],
                          "n_obs_now": now["n_selected_observations"],
                          "length_hist_now": now["selected_length_hist"],
                          "n_selected_stored": ref_sel["n_selected_tracks"],
                          "n_obs_stored": ref_sel["n_selected_observations"],
                          "length_hist_stored": ref_sel["selected_length_hist"]}
        sel_ok = sel_ok and ok_c
    rec("baseline_track_selection_reproduced", sel_ok, sel_detail)

    # 3) primary radial BA per component vs EXP-037 stored variant
    for cid in (0, 1):
        ck = f"comp{cid}"
        now = run["ba"][ck]; rf = ref["ba"][ck]
        cost_diff = abs(now["cost_final_data"] - float(rf["cost_final_data"]))
        cost0_diff = abs(now["cost_initial_variant"] - float(rf["cost_initial_variant"]))
        k_diff = max(abs(now["k_per_node"][nm] - float(rf["k_per_node"][nm])) for nm in now["k_per_node"])
        fr_diff = max(abs(now["f_ratio_per_node"][nm] - float(rf["f_ratio_per_node"][nm])) for nm in now["f_ratio_per_node"])
        obsmed_diff = abs(now["reproj_after"]["obs"]["median_px"] - rf["reproj_after"]["obs"]["median_px"])
        obsrms_diff = abs(now["reproj_after"]["obs"]["rms_px"] - rf["reproj_after"]["obs"]["rms_px"])
        trrms_diff = abs(now["reproj_after"]["track_rms"]["rms_px"] - rf["reproj_after"]["track_rms"]["rms_px"])
        mind_diff = abs(now["min_depth_after"] - float(rf["min_depth_after"]))
        nfev_now = [h["nfev"] for h in now["stages"]]
        nfev_ref = [h["nfev"] for h in rf["stages"]]
        ok_c = bool(now["final_stage_nfev"] == rf["final_stage_nfev"]
                    and now["final_stage_status"] == rf["final_stage_status"]
                    and now["final_stage_success"] == rf["final_stage_success"]
                    and now["all_stages_success"] == rf["all_stages_success"]
                    and nfev_now == nfev_ref
                    and cost_diff < 1e-6 and cost0_diff < 1e-6 and k_diff < 1e-7 and fr_diff < 1e-7
                    and obsmed_diff < 1e-6 and obsrms_diff < 1e-6 and trrms_diff < 1e-6 and mind_diff < 1e-6)
        rec(f"baseline_primary_BA_{ck}", ok_c,
            {"nfev_now_vs_stored": [now["final_stage_nfev"], rf["final_stage_nfev"]],
             "status_now_vs_stored": [now["final_stage_status"], rf["final_stage_status"]],
             "success_now_vs_stored": [now["final_stage_success"], rf["final_stage_success"]],
             "all_stage_nfev_now_vs_stored": [nfev_now, nfev_ref],
             "cost_final_now_vs_stored": [now["cost_final_data"], rf["cost_final_data"]], "cost_abs_diff": cost_diff,
             "cost_initial_abs_diff": cost0_diff, "k_max_abs_diff": float(k_diff), "f_ratio_max_abs_diff": float(fr_diff),
             "obs_median_abs_diff_px": float(obsmed_diff), "obs_rms_abs_diff_px": float(obsrms_diff),
             "track_rms_abs_diff_px": float(trrms_diff), "min_depth_abs_diff": float(mind_diff)})

    # 4) primary centers / metric vs EXP-037 stored
    ce = run["centers_eval"]; ce_ref = ref["centers_eval"]["overall"]
    d_abs_med = abs(ce["abs_median"] - ce_ref["abs_err"]["median"])
    d_abs_rms = abs(ce["abs_rms"] - ce_ref["abs_err_rms"])
    d_rel_med = abs(ce["rel_median"] - ce_ref["rel_err_median"])
    d_rel_rms = abs(ce["rel_rms"] - ce_ref["rel_err_rms"])
    per_scene_diff = {}
    for sc in base["scene_order"]:
        a = ce["per_scene"][sc]; b = ref["centers_eval"]["per_scene"][sc]
        per_scene_diff[sc] = {
            "abs_median": abs(a["abs_median"] - b["umeyama_center_err_abs"]["median"]),
            "abs_rms": abs(a["abs_rms"] - b["umeyama_center_err_abs_rms"]),
            "rel_median": abs(a["rel_median"] - b["umeyama_center_err_rel_median"]),
            "rel_rms": abs(a["rel_rms"] - b["umeyama_center_err_rel_rms"]),
        }
    # per-image
    ref_pi = ref["centers_eval"]["per_image"]
    max_pi_abs_diff = 0.0; max_pi_rel_diff = 0.0
    if "centers_eval_full" in run and run["centers_eval_full"] is not None:
        for nm, d in run["centers_eval_full"]["per_image"].items():
            max_pi_abs_diff = max(max_pi_abs_diff, abs(d["abs"] - ref_pi[nm]["abs"]))
            max_pi_rel_diff = max(max_pi_rel_diff, abs(d["rel"] - ref_pi[nm]["rel"]))
    # root-gauge rounded centers are covered by the submission CSV sha256 comparison below
    met = run["metric"]; met_ref = ref["metric"]
    d_score = abs(met["score_percent"] - float(met_ref["metric_score_percent"]))
    d_maa = abs(met["mAA_percent"] - float(met_ref["breakdown"]["mAA_percent"]))
    d_clu = abs(met["clusterness_percent"] - float(met_ref["breakdown"]["clusterness_percent"]))
    hits_now = {sc: met["per_gt_scene"][sc]["hits_by_threshold"] for sc in met["per_gt_scene"]}
    hits_ref = {pg["gt_scene"]: pg["selected"]["hits_by_threshold"] for pg in met_ref["breakdown"]["per_gt_scene"]}
    sub_ref_sha = sha256_file(os.path.join(EXP_DIR, "EXP-037_submission_primary_fk_sqc.csv"))
    sub_equal = bool(run["submission_sha256_radial"] == sub_ref_sha)
    center_ok = bool(max(d_abs_med, d_abs_rms, d_rel_med, d_rel_rms) < 1e-7
                     and all(max(v.values()) < 1e-7 for v in per_scene_diff.values())
                     and max_pi_abs_diff < 1e-7 and max_pi_rel_diff < 1e-9)
    metric_ok = bool(d_score < 1e-6 and d_maa < 1e-6 and d_clu < 1e-6
                     and met["A_over_52"] == [int(met_ref["breakdown"]["numerator_hits_beyond_to_dec"]), int(met_ref["breakdown"]["mAA_denominator"])]
                     and hits_now == hits_ref)
    rec("baseline_primary_centers", center_ok,
        {"abs_median_abs_diff": d_abs_med, "abs_rms_abs_diff": d_abs_rms,
         "rel_median_abs_diff": d_rel_med, "rel_rms_abs_diff": d_rel_rms,
         "per_scene_max_abs_diffs": per_scene_diff,
         "per_image_max_abs_diff_m": max_pi_abs_diff, "per_image_max_rel_diff": max_pi_rel_diff})
    rec("baseline_primary_metric", metric_ok,
        {"score_now_vs_stored": [met["score_percent"], float(met_ref["metric_score_percent"])],
         "mAA_now_vs_stored": [met["mAA_percent"], float(met_ref["breakdown"]["mAA_percent"])],
         "clusterness_now_vs_stored": [met["clusterness_percent"], float(met_ref["breakdown"]["clusterness_percent"])],
         "score_abs_diff": d_score, "mAA_abs_diff": d_maa, "clusterness_abs_diff": d_clu,
         "A_now_vs_stored": [met["A_over_52"], [int(met_ref["breakdown"]["numerator_hits_beyond_to_dec"]), int(met_ref["breakdown"]["mAA_denominator"])]],
         "hits_now": hits_now, "hits_stored": hits_ref})
    out["submission_sha256_now"] = run["submission_sha256_radial"]
    out["submission_sha256_exp037"] = sub_ref_sha
    out["submission_csv_sha256_equal"] = sub_equal

    # 5) pinhole fixedR/jointR reproduction vs EXP-035 stored + EXP-037 stored pinhole metric/centers
    pin_checks = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        for mkey, rkey in (("fixedR", "BA_fixedR"), ("jointR", "BA_jointR")):
            now = run["pinhole_ba_summary"][ck][mkey]
            rf_ba = r35["ba"][rkey][ck]
            cost_diff = abs(now["cost_final"] - float(rf_ba["cost_final_computed"]))
            ok_c = bool(now["nfev"] == rf_ba["nfev"] and now["status"] == rf_ba["status"]
                        and now["success"] == rf_ba["success"] and cost_diff < 1e-6)
            pin_checks[f"{rkey}_{ck}"] = {"ok": ok_c, "nfev_now_vs_stored": [now["nfev"], rf_ba["nfev"]],
                                          "status_now_vs_stored": [now["status"], rf_ba["status"]],
                                          "cost_now_vs_stored": [now["cost_final"], rf_ba["cost_final_computed"]],
                                          "cost_abs_diff": cost_diff}
    # pinhole jointR centers & metric vs EXP-037 stored pinhole_reproduction
    pin_fc = run["pinhole_jointR_eval"]["centers_summary"]
    ref_pin_fc = ref_pin["centers_eval"]["overall"]
    pin_d_c = {
        "abs_median": abs(pin_fc["abs_median"] - ref_pin_fc["abs_err"]["median"]),
        "abs_rms": abs(pin_fc["abs_rms"] - ref_pin_fc["abs_err_rms"]),
        "rel_median": abs(pin_fc["rel_median"] - ref_pin_fc["rel_err_median"]),
        "rel_rms": abs(pin_fc["rel_rms"] - ref_pin_fc["rel_err_rms"]),
    }
    pin_ms = run["pinhole_jointR_eval"]["metric_summary"]
    pin_d_m = {
        "score": abs(pin_ms["score_percent"] - float(ref_pin["metric_score_percent"])),
        "mAA": abs(pin_ms["mAA_percent"] - float(ref_pin["metric_mAA_percent"])),
        "clusterness": abs(pin_ms["clusterness_percent"] - float(ref_pin["metric_clusterness_percent"])),
    }
    pin_eval_ok = bool(max(pin_d_c.values()) < 1e-7 and max(pin_d_m.values()) < 1e-6)
    # submission hash for pinhole jointR baseline vs EXP-037 stored pinhole submission
    pin_sub_ref = sha256_file(os.path.join(EXP_DIR, "EXP-037_submission_pinhole_jointR_repro.csv"))
    pin_sub_equal = bool(run["pinhole_jointR_eval"]["submission_sha256"] == pin_sub_ref)
    rec("baseline_pinhole_BA_reproduced", all(v["ok"] for v in pin_checks.values()), pin_checks)
    rec("baseline_pinhole_jointR_eval_reproduced", pin_eval_ok,
        {"center_abs_diffs": pin_d_c, "metric_abs_diffs": pin_d_m,
         "submission_csv_sha256_equal": pin_sub_equal,
         "pinhole_jointR_metric_now_vs_stored": [pin_ms["score_percent"], float(ref_pin["metric_score_percent"]),
                                                pin_ms["mAA_percent"], float(ref_pin["metric_mAA_percent"])]})
    out["pinhole_submission_csv_sha256_equal"] = pin_sub_equal
    out["baseline_pinhole_jointR_centers_eval_overall"] = {
        "abs_median": pin_fc["abs_median"], "abs_rms": pin_fc["abs_rms"],
        "rel_median": pin_fc["rel_median"], "rel_rms": pin_fc["rel_rms"]}
    return out


# ---------------------------------------------------------------------------
# Aggregation / criteria
# ---------------------------------------------------------------------------
def agg_stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    return {
        "n": n,
        "mean": float(a.mean()),
        "std_ddof1": float(a.std(ddof=1)) if n > 1 else 0.0,
        "std_ddof0": float(a.std(ddof=0)),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "range": float(a.max() - a.min()),
    }


def evaluate_criteria(base, runs):
    r37 = base["r37"]; ref = r37["variants"]["staged_fk_scaled_centered"]
    base_repro = baseline_reproduction_check(runs["baseline_repro"], base)
    seed_runs = [(s, runs[f"seed_{s}"]) for s in SEEDS]
    seed_summaries = [r["summary"] for _, r in seed_runs]

    metric_keys = ["metric_score_pct", "metric_mAA_pct", "metric_clusterness_pct",
                   "overall_abs_median_m", "overall_abs_rms_m", "overall_rel_median_pct", "overall_rel_rms_pct",
                   "scene_another_ET_abs_median_m", "scene_another_ET_rel_median_pct", "scene_another_ET_rel_rms_pct",
                   "scene_ET_abs_median_m", "scene_ET_rel_median_pct", "scene_ET_rel_rms_pct",
                   "comp0_cost_final", "comp1_cost_final", "comp0_obs_median_after_px", "comp0_obs_rms_after_px",
                   "comp1_obs_median_after_px", "comp1_obs_rms_after_px", "comp0_track_rms_after_px", "comp1_track_rms_after_px",
                   "comp0_nfev", "comp1_nfev", "time_total_s", "time_radial_ba_s",
                   "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max",
                   "comp0_f_ratio_min", "comp0_f_ratio_max", "comp1_f_ratio_min", "comp1_f_ratio_max",
                   "comp0_corner_scale_min", "comp0_corner_scale_max", "comp1_corner_scale_min", "comp1_corner_scale_max",
                   "comp0_min_depth_after", "comp1_min_depth_after"]
    agg = {k: agg_stats([s[k] for s in seed_summaries]) for k in metric_keys}

    # R1 convergence
    conv_detail = {}
    r1 = True
    for s, r in seed_runs:
        c0 = r["ba"]["comp0"]; c1 = r["ba"]["comp1"]
        ok = bool(c0["ok_ba_converged"] and c1["ok_ba_converged"])
        conv_detail[f"seed_{s}"] = {
            "ok": ok,
            "comp0": {"ok": c0["ok_ba_converged"], "status": c0["final_stage_status"], "nfev": c0["final_stage_nfev"],
                      "max_nfev": c0["final_stage_max_nfev"], "cap_hit": c0["final_stage_iteration_cap_hit"],
                      "all_stages_success": c0["all_stages_success"]},
            "comp1": {"ok": c1["ok_ba_converged"], "status": c1["final_stage_status"], "nfev": c1["final_stage_nfev"],
                      "max_nfev": c1["final_stage_max_nfev"], "cap_hit": c1["final_stage_iteration_cap_hit"],
                      "all_stages_success": c1["all_stages_success"]},
        }
        r1 = r1 and ok

    # R2 metric
    all_cluster_100 = all(bool(abs(s["metric_clusterness_pct"] - 100.0) < 1e-9) for s in seed_summaries)
    all_seeds_above = all(bool(s["metric_score_pct"] > COLMAP_PINHOLE_REF["score_percent"] + 1e-9
                               and s["metric_mAA_pct"] > COLMAP_PINHOLE_REF["mAA_percent"] + 1e-9) for s in seed_summaries)
    mean_minus_std_score = agg["metric_score_pct"]["mean"] - agg["metric_score_pct"]["std_ddof1"]
    mean_minus_std_maa = agg["metric_mAA_pct"]["mean"] - agg["metric_mAA_pct"]["std_ddof1"]
    mean_minus_std_above = bool(mean_minus_std_score > COLMAP_PINHOLE_REF["score_percent"] + 1e-9
                                and mean_minus_std_maa > COLMAP_PINHOLE_REF["mAA_percent"] + 1e-9)
    r2 = bool(all_cluster_100 and (all_seeds_above or mean_minus_std_above))

    # R3 center
    no_seed_collapse = True
    collapse_detail = {}
    for s, sm in zip(SEEDS, seed_summaries):
        ok_s = bool(sm["n_estimated"] == 19 and sm["both_converged"]
                    and sm["metric_score_pct"] > COLMAP_PINHOLE_REF["score_percent"] + 1e-9
                    and sm["metric_mAA_pct"] > COLMAP_PINHOLE_REF["mAA_percent"] + 1e-9
                    and sm["overall_rel_rms_pct"] < 1.5)
        collapse_detail[f"seed_{s}"] = {"no_collapse": ok_s, "n_estimated": sm["n_estimated"],
                                        "overall_rel_rms_pct": sm["overall_rel_rms_pct"],
                                        "metric_score_pct": sm["metric_score_pct"],
                                        "metric_mAA_pct": sm["metric_mAA_pct"]}
        no_seed_collapse = no_seed_collapse and ok_s
    mean_rel_rms_lt_1p2 = bool(agg["overall_rel_rms_pct"]["mean"] < 1.2)
    r3 = bool(mean_rel_rms_lt_1p2 and no_seed_collapse)

    repeatability_positive = bool(base_repro["passed"] and r1 and r2 and r3)
    verdict = "positive" if repeatability_positive else "negative"

    # curated baseline reference summary (informational)
    bsum = runs["baseline_repro"]["summary"]
    baseline_vs_seed_mean = {}
    for k in ("metric_score_pct", "metric_mAA_pct", "overall_abs_median_m", "overall_abs_rms_m",
              "overall_rel_median_pct", "overall_rel_rms_pct"):
        baseline_vs_seed_mean[k] = {
            "baseline_curated_2000": bsum[k],
            "seed_mean": agg[k]["mean"], "seed_median": agg[k]["median"],
            "delta_baseline_minus_seed_mean": bsum[k] - agg[k]["mean"],
        }

    # init sensitivity (seed 101)
    warm = runs["seed_101"]
    init_res = {}
    for tag, cfg_note in (("init_cold_sq_fixedR_seed101", "EXP-037 defined cold variant staged_fk_scaled_uncentered_cold_fixedR (sq, pinhole fixedR init)"),
                          ("init_cold_sqc_fixedR_seed101", "matched primary sqc with pinhole fixedR init, r0^2 at own fixedR init state")):
        rr = runs[tag]; sm = rr["summary"]
        robust = bool(sm["both_converged"] and abs(sm["metric_clusterness_pct"] - 100.0) < 1e-9
                      and sm["metric_score_pct"] > COLMAP_PINHOLE_REF["score_percent"] + 1e-9
                      and sm["metric_mAA_pct"] > COLMAP_PINHOLE_REF["mAA_percent"] + 1e-9)
        init_res[tag] = {
            "note": cfg_note, "variant": rr["variant_name"], "init": rr["init"], "param_mode": rr["param_mode"],
            "both_converged": sm["both_converged"],
            "comp0": {"status": sm["comp0_status"], "nfev": sm["comp0_nfev"], "converged": sm["comp0_converged"],
                      "cost_initial": sm["comp0_cost_initial"], "cost_final": sm["comp0_cost_final"]},
            "comp1": {"status": sm["comp1_status"], "nfev": sm["comp1_nfev"], "converged": sm["comp1_converged"],
                      "cost_initial": sm["comp1_cost_initial"], "cost_final": sm["comp1_cost_final"]},
            "metric_score_pct": sm["metric_score_pct"], "metric_mAA_pct": sm["metric_mAA_pct"],
            "metric_clusterness_pct": sm["metric_clusterness_pct"], "A_over_52": sm["metric_A_over_52"],
            "overall_abs_median_m": sm["overall_abs_median_m"], "overall_abs_rms_m": sm["overall_abs_rms_m"],
            "overall_rel_median_pct": sm["overall_rel_median_pct"], "overall_rel_rms_pct": sm["overall_rel_rms_pct"],
            "scene_another_ET_rel_median_pct": sm["scene_another_ET_rel_median_pct"],
            "scene_ET_rel_median_pct": sm["scene_ET_rel_median_pct"],
            "delta_vs_warm_seed101": {
                "score_pp": sm["metric_score_pct"] - warm["summary"]["metric_score_pct"],
                "mAA_pp": sm["metric_mAA_pct"] - warm["summary"]["metric_mAA_pct"],
                "rel_rms_pct_delta": sm["overall_rel_rms_pct"] - warm["summary"]["overall_rel_rms_pct"],
                "rel_median_pct_delta": sm["overall_rel_median_pct"] - warm["summary"]["overall_rel_median_pct"],
            },
            "init_robust": robust,
        }
    init_sensitivity_pass = bool(all(v["init_robust"] for v in init_res.values()))
    init_sensitivity_partial = bool(any(v["init_robust"] for v in init_res.values()) and not init_sensitivity_pass)

    # data volume sensitivity (seed 101 reference)
    dv = runs["data_all_multiview_seed101"]; dsm = dv["summary"]
    data_volume_ok = bool(dsm["both_converged"] and abs(dsm["metric_clusterness_pct"] - 100.0) < 1e-9
                          and dsm["metric_score_pct"] > COLMAP_PINHOLE_REF["score_percent"] + 1e-9
                          and dsm["metric_mAA_pct"] > COLMAP_PINHOLE_REF["mAA_percent"] + 1e-9
                          and dsm["overall_rel_rms_pct"] <= 1.2)
    data_volume_res = {
        "tag": dv["tag"], "sampling_mode": dv["sampling_mode"],
        "n_tracks_comp0": dsm["comp0_n_tracks"], "n_tracks_comp1": dsm["comp1_n_tracks"],
        "n_obs_comp0": dsm["comp0_n_obs"], "n_obs_comp1": dsm["comp1_n_obs"],
        "tracks_ratio_comp0_vs_2000": dsm["comp0_n_tracks"] / 2000.0,
        "tracks_ratio_comp1_vs_2000": dsm["comp1_n_tracks"] / 2000.0,
        "obs_ratio_comp0_vs_seed101": dsm["comp0_n_obs"] / warm["summary"]["comp0_n_obs"],
        "obs_ratio_comp1_vs_seed101": dsm["comp1_n_obs"] / warm["summary"]["comp1_n_obs"],
        "both_converged": dsm["both_converged"],
        "comp0": {"status": dsm["comp0_status"], "nfev": dsm["comp0_nfev"], "converged": dsm["comp0_converged"],
                  "cost_initial": dsm["comp0_cost_initial"], "cost_final": dsm["comp0_cost_final"],
                  "obs_median_after_px": dsm["comp0_obs_median_after_px"], "obs_rms_after_px": dsm["comp0_obs_rms_after_px"],
                  "track_rms_after_px": dsm["comp0_track_rms_after_px"], "time_opt_s": dsm["comp0_time_opt_s"]},
        "comp1": {"status": dsm["comp1_status"], "nfev": dsm["comp1_nfev"], "converged": dsm["comp1_converged"],
                  "cost_initial": dsm["comp1_cost_initial"], "cost_final": dsm["comp1_cost_final"],
                  "obs_median_after_px": dsm["comp1_obs_median_after_px"], "obs_rms_after_px": dsm["comp1_obs_rms_after_px"],
                  "track_rms_after_px": dsm["comp1_track_rms_after_px"], "time_opt_s": dsm["comp1_time_opt_s"]},
        "metric_score_pct": dsm["metric_score_pct"], "metric_mAA_pct": dsm["metric_mAA_pct"],
        "metric_clusterness_pct": dsm["metric_clusterness_pct"], "A_over_52": dsm["metric_A_over_52"],
        "overall_abs_median_m": dsm["overall_abs_median_m"], "overall_abs_rms_m": dsm["overall_abs_rms_m"],
        "overall_rel_median_pct": dsm["overall_rel_median_pct"], "overall_rel_rms_pct": dsm["overall_rel_rms_pct"],
        "scene_another_ET_rel_median_pct": dsm["scene_another_ET_rel_median_pct"],
        "scene_ET_rel_median_pct": dsm["scene_ET_rel_median_pct"],
        "delta_vs_seed101_2000": {
            "score_pp": dsm["metric_score_pct"] - warm["summary"]["metric_score_pct"],
            "mAA_pp": dsm["metric_mAA_pct"] - warm["summary"]["metric_mAA_pct"],
            "abs_median_m_delta": dsm["overall_abs_median_m"] - warm["summary"]["overall_abs_median_m"],
            "abs_rms_m_delta": dsm["overall_abs_rms_m"] - warm["summary"]["overall_abs_rms_m"],
            "rel_median_pct_delta": dsm["overall_rel_median_pct"] - warm["summary"]["overall_rel_median_pct"],
            "rel_rms_pct_delta": dsm["overall_rel_rms_pct"] - warm["summary"]["overall_rel_rms_pct"],
            "time_s_delta": dsm["time_total_s"] - warm["summary"]["time_total_s"],
        },
        "data_volume_ok": data_volume_ok,
    }

    crit = {
        "baseline_reproduction": base_repro,
        "baseline_reproduction_passed": bool(base_repro["passed"]),
        "repeatability": {
            "seeds": SEEDS,
            "per_seed_convergence": conv_detail,
            "per_seed_metrics": {f"seed_{s}": {k: sm[k] for k in (
                "both_converged", "comp0_status", "comp0_nfev", "comp1_status", "comp1_nfev",
                "comp0_cost_final", "comp1_cost_final", "comp0_obs_median_after_px", "comp0_obs_rms_after_px",
                "comp1_obs_median_after_px", "comp1_obs_rms_after_px", "comp0_track_rms_after_px", "comp1_track_rms_after_px",
                "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max",
                "comp0_f_ratio_min", "comp0_f_ratio_max", "comp1_f_ratio_min", "comp1_f_ratio_max",
                "comp0_corner_scale_min", "comp0_corner_scale_max", "comp1_corner_scale_min", "comp1_corner_scale_max",
                "overall_abs_median_m", "overall_abs_rms_m", "overall_rel_median_pct", "overall_rel_rms_pct",
                "scene_another_ET_abs_median_m", "scene_another_ET_abs_rms_m", "scene_another_ET_rel_median_pct", "scene_another_ET_rel_rms_pct",
                "scene_ET_abs_median_m", "scene_ET_abs_rms_m", "scene_ET_rel_median_pct", "scene_ET_rel_rms_pct",
                "metric_score_pct", "metric_mAA_pct", "metric_clusterness_pct", "metric_A_over_52",
                "time_total_s", "time_radial_ba_s", "time_pinhole_ba_s")}
                for s, sm in zip(SEEDS, seed_summaries)},
            "aggregate_mean_std_min_max_median": agg,
            "R1_all_seed_converged": bool(r1),
            "R2_metric": {
                "all_seeds_clusterness_100": bool(all_cluster_100),
                "all_seeds_above_colmap_pinhole": bool(all_seeds_above),
                "mean_minus_std_score_pp": float(mean_minus_std_score),
                "mean_minus_std_mAA_pp": float(mean_minus_std_maa),
                "mean_minus_std_clearly_above_colmap_pinhole": bool(mean_minus_std_above),
                "colmap_pinhole_ref": COLMAP_PINHOLE_REF,
                "R2_ok": bool(r2),
            },
            "R3_center": {
                "mean_overall_rel_rms_pct": agg["overall_rel_rms_pct"]["mean"],
                "mean_overall_rel_rms_lt_1p2": bool(mean_rel_rms_lt_1p2),
                "no_seed_collapse": bool(no_seed_collapse),
                "per_seed_no_collapse": collapse_detail,
                "R3_ok": bool(r3),
            },
            "baseline_curated_vs_seed_mean": baseline_vs_seed_mean,
            "repeatability_positive": bool(repeatability_positive),
            "verdict": verdict,
        },
        "init_sensitivity": {
            "seed": 101, "warm_reference": {
                "tag": "seed_101", "metric_score_pct": warm["summary"]["metric_score_pct"],
                "metric_mAA_pct": warm["summary"]["metric_mAA_pct"],
                "overall_rel_median_pct": warm["summary"]["overall_rel_median_pct"],
                "overall_rel_rms_pct": warm["summary"]["overall_rel_rms_pct"],
                "overall_abs_median_m": warm["summary"]["overall_abs_median_m"],
                "overall_abs_rms_m": warm["summary"]["overall_abs_rms_m"]},
            "cold_variants": init_res,
            "init_sensitivity_pass": init_sensitivity_pass,
            "init_sensitivity_partial": init_sensitivity_partial,
        },
        "data_volume_sensitivity": data_volume_res,
    }
    return crit


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # pre-registration written BEFORE any real data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    e33_sha = sha256_file(E33_PATH); e34_sha = sha256_file(E34_PATH)
    e35_sha = sha256_file(E35_PATH); e36_sha = sha256_file(E36_PATH); e37_sha = sha256_file(E37_PATH)
    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                      "size": int(os.stat(exp_log_path).st_size)}
    snap_targets = BASE_PROTECTED + EXTRA_READONLY
    snap_before = snapshot_targets(snap_targets)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-038: Repeatability / sampling stability / init & data-volume sensitivity of EXP-037 primary staged radial f+k BA (ETs)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} NUMEXPR={os.environ.get('NUMEXPR_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: EXP-033={e33_sha[:16]}.. EXP-034={e34_sha[:16]}.. EXP-035={e35_sha[:16]}.. EXP-036={e36_sha[:16]}.. EXP-037={e37_sha[:16]}..")
    log(f"pre-registration: {os.path.relpath(OUT_PREREG, ROOT)} sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-038", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start,
                 "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                 "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                                 "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": {"EXP-033": e33_sha, "EXP-034": e34_sha, "EXP-035": e35_sha,
                                        "EXP-036": e36_sha, "EXP-037": e37_sha},
                 "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
                 "pre_registration": PRE_REG},
        "static_data": {}, "runs": {}, "baseline_reproduction": {}, "criteria": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 0. static data ----------------
    log("\n[0] Static ETs data loading (featureout keypoints/matches, recon_pinhole K) + temporary filtered GT/threshold files")
    t0 = time.perf_counter()
    base = prepare_static()
    timings["static_load_s"] = float(time.perf_counter() - t0)
    res["static_data"] = {
        "n_images": len(base["names"]), "n_keypoints": int(sum(len(v) for v in base["kps"].values())),
        "match_stats": {k: base["mstats"][k] for k in ("n_stored_pairs", "n_key1_gt_key2", "total_matches")},
        "raw_validation": base["raw_validation"],
        "kp_sha256": sha256_file(base["kp_path"]), "matches_sha256": sha256_file(base["mt_path"]),
        "K_recon_pinhole_summary": base["Ksumm"],
        "Kinfo": {nm: {"width": base["Kinfo"][nm]["width"], "height": base["Kinfo"][nm]["height"],
                       "f": base["Kinfo"][nm]["f"], "cx": base["Kinfo"][nm]["cx"], "cy": base["Kinfo"][nm]["cy"],
                       "source": base["Kinfo"][nm]["source"]} for nm in base["names"]},
    }
    log(f"  ETs images={len(base['names'])} keypoints={res['static_data']['n_keypoints']} stored_pairs={base['mstats']['n_stored_pairs']} key1>key2={base['mstats']['n_key1_gt_key2']} raw_matches={base['mstats']['total_matches']}")
    log(f"  recon_pinhole K: primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']} models={base['Ksumm']['models']} f_range={base['Ksumm']['f_range_px']}")
    log(f"  source hashes: keypoints={res['static_data']['kp_sha256'][:16]}.. matches={res['static_data']['matches_sha256'][:16]}..")

    # ---------------- 1. baseline reproduction ----------------
    log("\n[1] Baseline reproduction: deterministic EXP-035 top-2000 tracks + EXP-037 primary staged fk sqc (warm pinhole jointR)")
    t0 = time.perf_counter()
    run0 = run_flow(base, "baseline_repro", "baseline_reproduction", "deterministic_top2000", None,
                    PRIMARY_CFG, "jointR_exp037_code", eval_full=True)
    res["runs"]["baseline_repro"] = run0
    timings["run_baseline_repro_s"] = float(time.perf_counter() - t0)
    log_run_brief(run0)
    base_check = baseline_reproduction_check(run0, base)
    res["baseline_reproduction"] = base_check
    log(f"  baseline reproduction vs stored EXP-037: passed={base_check['passed']} | submission_sha256_equal={base_check['submission_csv_sha256_equal']} pinhole_submission_sha256_equal={base_check['pinhole_submission_csv_sha256_equal']}")
    for name, chk in base_check["checks"].items():
        if not chk["ok"]:
            log(f"    FAILED CHECK {name}: {json.dumps(M37.sanitize(chk['detail']))[:800]}")
    log(f"  submission sha256 now={base_check['submission_sha256_now'][:16]}.. exp037={base_check['submission_sha256_exp037'][:16]}..")

    # ---------------- 2. random-seed repeatability ----------------
    log("\n[2] Sampling/randomness repeatability: 4 independent seeds, uniform random 2000 valid multiview tracks/component, full flow")
    for seed in SEEDS:
        tag = f"seed_{seed}"
        log(f"\n  --- {tag}: random seed {seed} (rng=default_rng([{seed}, comp_id]), 2000 tracks from len>=3 valid pool) ---")
        t0 = time.perf_counter()
        rr = run_flow(base, tag, "repeatability_random_seed", "random_uniform_multiview_2000", seed,
                      PRIMARY_CFG, "jointR_exp037_code", eval_full=False)
        res["runs"][tag] = rr
        timings[f"run_{tag}_s"] = float(time.perf_counter() - t0)
        log_run_brief(rr)

    # ---------------- 3. initialization sensitivity on seed 101 ----------------
    log("\n[3] Initialization sensitivity on seed 101: warm jointR primary vs cold fixedR (EXP-037 defined sq + matched sqc)")
    for tag, cfg, r0src, note in (
            ("init_cold_sq_fixedR_seed101", COLD_DEFINED_CFG, "none", "EXP-037 defined cold variant sq + pinhole fixedR init"),
            ("init_cold_sqc_fixedR_seed101", COLD_MATCHED_CFG, "own_init_exp037_code", "matched primary sqc + pinhole fixedR init (r0^2 at own fixedR init state)")):
        log(f"\n  --- {tag}: {note} ---")
        t0 = time.perf_counter()
        rr = run_flow(base, tag, "init_sensitivity", "random_uniform_multiview_2000", 101,
                      cfg, r0src, eval_full=False)
        res["runs"][tag] = rr
        timings[f"run_{tag}_s"] = float(time.perf_counter() - t0)
        log_run_brief(rr)

    # ---------------- 4. data volume sensitivity on seed 101 ----------------
    log("\n[4] Data volume sensitivity on seed 101: all valid multi-view tracks (length>=3 full pool 3733/3696) + primary sqc warm jointR")
    t0 = time.perf_counter()
    rr = run_flow(base, "data_all_multiview_seed101", "data_volume_sensitivity", "all_valid_multiview", 101,
                  PRIMARY_CFG, "jointR_exp037_code", eval_full=True)
    res["runs"]["data_all_multiview_seed101"] = rr
    timings["run_data_all_multiview_seed101_s"] = float(time.perf_counter() - t0)
    log_run_brief(rr)

    # ---------------- 5. criteria ----------------
    log("\n[5] Pre-registered criteria")
    crit = evaluate_criteria(base, res["runs"])
    res["criteria"] = crit
    rep = crit["repeatability"]
    log(f"  baseline_reproduction_passed={crit['baseline_reproduction_passed']}")
    log(f"  repeatability: R1_all_seed_converged={rep['R1_all_seed_converged']} R2_metric_ok={rep['R2_metric']['R2_ok']} R3_center_ok={rep['R3_center']['R3_ok']} -> repeatability_positive={rep['repeatability_positive']} verdict={rep['verdict']}")
    log(f"    R2 detail: all_cluster_100={rep['R2_metric']['all_seeds_clusterness_100']} all_seeds_above_colmap_pinhole={rep['R2_metric']['all_seeds_above_colmap_pinhole']} mean-std score={rep['R2_metric']['mean_minus_std_score_pp']:.4f} mAA={rep['R2_metric']['mean_minus_std_mAA_pp']:.4f} clearly_above={rep['R2_metric']['mean_minus_std_clearly_above_colmap_pinhole']}")
    log(f"    R3 detail: mean rel RMS={rep['R3_center']['mean_overall_rel_rms_pct']:.4f}% (<1.2%={rep['R3_center']['mean_overall_rel_rms_lt_1p2']}) no_seed_collapse={rep['R3_center']['no_seed_collapse']}")
    agg = rep["aggregate_mean_std_min_max_median"]
    log("  Seed aggregate (mean ± std_ddof1 | median | min..max | range):")
    for k in ("metric_score_pct", "metric_mAA_pct", "metric_clusterness_pct", "overall_abs_median_m", "overall_abs_rms_m",
              "overall_rel_median_pct", "overall_rel_rms_pct", "scene_another_ET_rel_median_pct", "scene_ET_rel_median_pct",
              "comp0_cost_final", "comp1_cost_final", "comp0_nfev", "comp1_nfev", "comp0_obs_median_after_px", "comp1_obs_median_after_px",
              "comp0_obs_rms_after_px", "comp1_obs_rms_after_px", "time_total_s"):
        a = agg[k]
        log(f"    {k}: {a['mean']:.6g} ± {a['std_ddof1']:.6g} | med {a['median']:.6g} | [{a['min']:.6g}, {a['max']:.6g}] | range {a['range']:.6g}")
    log(f"  init sensitivity: pass={crit['init_sensitivity']['init_sensitivity_pass']} partial={crit['init_sensitivity']['init_sensitivity_partial']}")
    for tag, v in crit["init_sensitivity"]["cold_variants"].items():
        log(f"    {tag}: variant={v['variant']} init={v['init']} converged={v['both_converged']} comp0(status={v['comp0']['status']},nfev={v['comp0']['nfev']},conv={v['comp0']['converged']}) comp1(status={v['comp1']['status']},nfev={v['comp1']['nfev']},conv={v['comp1']['converged']}) metric={v['metric_score_pct']:.4f}/{v['metric_mAA_pct']:.4f}/{v['metric_clusterness_pct']:.1f} relMed={v['overall_rel_median_pct']:.4f}% relRMS={v['overall_rel_rms_pct']:.4f}% relRMSdelta={v['delta_vs_warm_seed101']['rel_rms_pct_delta']:+.4f}pp score_delta={v['delta_vs_warm_seed101']['score_pp']:+.4f}pp init_robust={v['init_robust']}")
    dv = crit["data_volume_sensitivity"]
    log(f"  data volume: ok={dv['data_volume_ok']} tracks={dv['n_tracks_comp0']}/{dv['n_tracks_comp1']} obs={dv['n_obs_comp0']}/{dv['n_obs_comp1']} (x{dv['obs_ratio_comp0_vs_seed101']:.2f}/{dv['obs_ratio_comp1_vs_seed101']:.2f} obs) converged={dv['both_converged']} comp0(status={dv['comp0']['status']},nfev={dv['comp0']['nfev']},cost={dv['comp0']['cost_final']:.3f}) comp1(status={dv['comp1']['status']},nfev={dv['comp1']['nfev']},cost={dv['comp1']['cost_final']:.3f}) metric={dv['metric_score_pct']:.4f}/{dv['metric_mAA_pct']:.4f}/{dv['metric_clusterness_pct']:.1f} absMed={dv['overall_abs_median_m']:.5f} absRMS={dv['overall_abs_rms_m']:.5f} relMed={dv['overall_rel_median_pct']:.4f}% relRMS={dv['overall_rel_rms_pct']:.4f}% delta_vs_seed101={json.dumps(M37.sanitize(dv['delta_vs_seed101_2000']))}")

    # ---------------- 6. write runs summary CSV ----------------
    csv_rows = []
    run_order = ["baseline_repro"] + [f"seed_{s}" for s in SEEDS] + [
        "init_cold_sq_fixedR_seed101", "init_cold_sqc_fixedR_seed101", "data_all_multiview_seed101"]
    for tag in run_order:
        if tag in res["runs"]:
            csv_rows.append(res["runs"][tag]["summary"])
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wr.writeheader()
        for sm in csv_rows:
            wr.writerow({k: csv_val(sm.get(k)) for k in CSV_COLUMNS})
    log(f"\n[6] wrote runs summary CSV: {os.path.relpath(OUT_CSV, ROOT)} ({len(csv_rows)} runs, {len(CSV_COLUMNS)} columns)")

    # ---------------- 7. cleanup, integrity, resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-038_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
        "protected_targets": BASE_PROTECTED, "extra_readonly_targets": EXTRA_READONLY,
        "protected_snapshot_compare": integrity_prot, "all_targets_snapshot_compare": integrity_all,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after_script),
        "experiment_log_before": exp_log_before, "experiment_log_after_script": exp_log_after_script,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change); EXP-033..037 artifacts, scripts and __pycache__ are extra read-only checks.",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["ok"] = True

    log("\n[7] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033..037 artifacts, __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {res['integrity']['experiment_log_untouched_by_script']}")
    log(f"\n[8] Done. Results JSON: {os.path.relpath(OUT_JSON, ROOT)}")

    write_json(OUT_JSON, res)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")


def log_run_brief(run):
    sm = run["summary"]
    s0 = run["selection"]["comp0"]; s1 = run["selection"]["comp1"]
    log(f"  selection: comp0 {s0['n_selected_tracks']} tracks/{s0['n_selected_observations']} obs (mean len {s0['selected_mean_length']:.2f}, id_sha {s0['selected_track_ids_sha256_16']}) | comp1 {s1['n_selected_tracks']} tracks/{s1['n_selected_observations']} obs (mean len {s1['selected_mean_length']:.2f}, id_sha {s1['selected_track_ids_sha256_16']})")
    log(f"  pinhole jointR: comp0 nfev={sm['comp0_pinhole_jointR_nfev']} status={sm['comp0_pinhole_jointR_status']} cost={sm['comp0_pinhole_jointR_cost_final']:.3f} | comp1 nfev={sm['comp1_pinhole_jointR_nfev']} status={sm['comp1_pinhole_jointR_status']} cost={sm['comp1_pinhole_jointR_cost_final']:.3f} | metric {sm['pinhole_jointR_metric_score_pct']:.4f}/{sm['pinhole_jointR_metric_mAA_pct']:.4f} relRMS {sm['pinhole_jointR_rel_rms_pct']:.3f}%")
    for cid in (0, 1):
        info = run["ba"][f"comp{cid}"]
        b = info["reproj_after"]; bb = info["reproj_before"]
        st = "/".join(f"{h['stage'][:2]}:{h['nfev']}({h['status']},{'ok' if h['success'] else 'fail'})" for h in info["stages"])
        log(f"  comp{cid}: r0={run['r0_sq'][f'comp{cid}']['r0_sq_used']:.6f} (true mean r2={run['r0_sq'][f'comp{cid}']['true_mean_r2']}) | final success={info['final_stage_success']} status={info['final_stage_status']} nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} cap_hit={info['final_stage_iteration_cap_hit']} all_stages={info['all_stages_success']} stages={st} | cost {info['cost_initial_variant']:.3f}->{info['cost_final_data']:.3f} | obs med {bb['obs']['median_px']:.4f}->{b['obs']['median_px']:.4f} rms {bb['obs']['rms_px']:.4f}->{b['obs']['rms_px']:.4f} | track rms {bb['track_rms']['rms_px']:.4f}->{b['track_rms']['rms_px']:.4f} | minDepth={info['min_depth_after']:.4f} | ok_conv={info['ok_ba_converged']} | t_opt={info['time_opt_s']:.2f}s")
        log(f"    k=[{info['k_stats']['min']:+.5f},{info['k_stats']['max']:+.5f}] max|k|={info['k_max_abs']:.5f} bound_hits={info['k_bound_hit_count']} | f/f0=[{info['f_ratio_stats']['min']:.5f},{info['f_ratio_stats']['max']:.5f}] bound_hits={info['f_bound_hit_count']} | corner_scale=[{info['corner_radial_scale_1_plus_k_r2']['min']:.4f},{info['corner_radial_scale_1_plus_k_r2']['max']:.4f}] | gauge_err={info['gauge']['gauge_coord_abs_err']:.1e} root_err={info['gauge']['root_center_max_abs']:.1e}")
    ce = run["centers_eval"]; met = run["metric"]
    log(f"  EVAL {run['tag']} [{run['variant_name']}, init={run['init']}, seed={run['seed']}]: absMed={ce['abs_median']:.5f} absRMS={ce['abs_rms']:.5f} relMed={ce['rel_median']*100:.4f}% relRMS={ce['rel_rms']*100:.4f}% | score={met['score_percent']:.4f}% mAA={met['mAA_percent']:.4f}% cluster={met['clusterness_percent']:.1f}% A={met['A_over_52'][0]}/{met['A_over_52'][1]} | rot_med={run['rotation_global_median_deg']:.3f}deg | time={run['timings_s']['total_s']:.2f}s (pinhole {run['timings_s']['pinhole_ba_s']:.2f}s, radial {run['timings_s']['radial_ba_s']:.2f}s)")
    for sc in ("another_ET", "ET"):
        d = ce["per_scene"].get(sc, {})
        log(f"    [{sc}] absMed={d.get('abs_median', float('nan')):.5f} absRMS={d.get('abs_rms', float('nan')):.5f} relMed={d.get('rel_median', float('nan'))*100:.4f}% relRMS={d.get('rel_rms', float('nan'))*100:.4f}% Horn mAA={d.get('horn_mAA')} hits={d.get('horn_hits')}")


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
