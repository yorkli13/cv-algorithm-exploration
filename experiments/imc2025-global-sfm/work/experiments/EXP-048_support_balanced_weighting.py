#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-048: Support-Balanced Weighting (SBW) on top of EXP-041 C1 radial BA (ETs).
Pure CPU 4 threads; no GPU; no external weights; no Kaggle submission.

Main variant (single fixed formula, frozen in EXP-048_preregistration.json BEFORE any BA):
  - Reuse C1 exactly: selection (2000 tracks/component), S1 60 / S2 150 / S3 1500,
    V2 base weights/guards after S3, S4 weighted cap 4800, sqc per-image f+k,
    soft_l1 f_scale=4px, trf x_scale='jac' xtol=ftol=gtol=1e-7, bounds unchanged.
  - For each component and each camera i:
      W_i = sum_{j in obs(i)} w_ij  (w_ij = final C1 V2 base weight after V2 guard/track floor)
      n_ref = median_i W_i
      alpha_i = clip(sqrt(n_ref / W_i), 0.5, 2.0)
      w'_ij = alpha_i * w_ij  (frozen at S3; no obs/track deletion; no second guard after scaling)
  - Runs: deterministic C1 reproduction + SBW deterministic + SBW seeds 101/202/303.
  - GT only for evaluation and eval-only diagnostics; all weights/alpha GT-free.

Read-only reuse: EXP-046 module (which loads EXP-045/044/041/040/039/038/037/035/034/033),
ETs featureout keypoints/matches, stored EXP-041 C1 results/CSV, EXP-044 spread table.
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-048_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E46_PATH = os.path.join(EXP_DIR, "EXP-046_high_tail_reweight_replication.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E44_JSON_PATH = os.path.join(EXP_DIR, "EXP-044_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-048_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-048_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-048_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-048_runs_summary.csv")

SUBMISSION_C1_DET = "EXP-048_submission_C1_det_repro.csv"
SUBMISSION_SBW_DET = "EXP-048_submission_SBW_det.csv"
SUBMISSION_SBW_SEED = {sd: f"EXP-048_submission_SBW_seed{sd}.csv" for sd in (101, 202, 303)}

# ---------------------------------------------------------------------------
# Load EXP-046 module (read-only) and bind submodules
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("exp046_ref_for_exp048", E46_PATH)
M46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M46)
M45 = M46.M45
M44 = M46.M44
M41 = M46.M41
M40 = M46.M40
M39 = M46.M39
M38 = M46.M38
M37 = M46.M37
E33 = M46.E33
E34 = M46.E34
E35 = M46.E35
for _mod in (M46, M45, M44, M41, M40, M39, M38, M37, getattr(M37, "M", None), E33, E34, E35):
    if _mod is not None and hasattr(_mod, "TMP_DIR"):
        _mod.TMP_DIR = TMP_DIR

SEEDS = [101, 202, 303]
S4_CAP = 4800
TRACK_CAP = 2000
COV_MIN_OBS_IMAGE = 50
COV_KEEP_FRAC = 0.80
ALPHA_MIN = 0.5
ALPHA_MAX = 2.0
BASE_W_MIN = 0.02
STAGE_S4_NAME = "S4_joint_all_sbw_weighted"
SBW_RULE_STR = ("support-balanced weighting on C1 V2 base weights: W_i=sum_j w_ij; n_ref=median_i W_i; "
                "alpha_i=clip(sqrt(n_ref/W_i),0.5,2.0); w'_ij=alpha_i*w_ij; frozen at S3; no obs/track deletion; "
                "no post-scale guard; scaled S4 cap4800")
PRIMARY_CFG = dict(M46.PRIMARY_CFG)
STAGES_C1 = [dict(s) for s in M46.STAGES_C1]

# Reference literals frozen in EXP-048_preregistration.json
C1_DET_REF = {
    "score_percent": 57.53424657534247,
    "mAA_percent": 40.38461538461539,
    "clusterness_percent": 100.0,
    "A_over_52": [21, 52],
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
    "per_seed": {
        101: {"score_percent": 57.53424657534247, "mAA_percent": 40.38461538461539,
              "rel_rms": 0.007495763066195386, "rel_median": 0.004987100402460697,
              "abs_median": 0.021559615944723748, "abs_rms": 0.030522649926668463,
              "rotation_global_median_deg": 0.3220192544427677,
              "submission_csv": "EXP-041_submission_seed101_C1.csv",
              "submission_sha256": "6615eddfe70958376dbcf5477c953f3f45d10bf470342db6bf4c9eb51e5ec55f"},
        202: {"score_percent": 51.42857142857142, "mAA_percent": 34.61538461538461,
              "rel_rms": 0.007916841955788487, "rel_median": 0.006229665265303574,
              "abs_median": 0.027369663713310816, "abs_rms": 0.03280561262441289,
              "rotation_global_median_deg": 0.34367458471364726,
              "submission_csv": "EXP-041_submission_seed202_C1.csv",
              "submission_sha256": "5817429894a3a895ab25735b7783b99b34d1faf1af214865c196011e0a7fba57"},
        303: {"score_percent": 55.55555555555556, "mAA_percent": 38.46153846153847,
              "rel_rms": 0.00824337374589805, "rel_median": 0.005162454251707244,
              "abs_median": 0.02132152053708961, "abs_rms": 0.033478855214569336,
              "rotation_global_median_deg": 0.2836555812701879,
              "submission_csv": "EXP-041_submission_seed303_C1.csv",
              "submission_sha256": "5d3040cec4793b54b057342d05e518252a5f5c5aa36481eabdef6bd79919c793"},
    },
    "det_submission_csv": "EXP-041_submission_C1_v2_budget4800.csv",
}
EXP044_A_3SEED_REF = {"score_percent_mean": 56.1058, "mAA_percent_mean": 39.1026, "rel_rms_mean": 0.008077}
EXP046_B_3SEED_REF = {"score_percent_mean": 54.7635, "mAA_percent_mean": 37.8205, "rel_rms_mean": 0.007878}
EXP047_B2_3SEED_REF = {"score_percent_mean": 53.3878, "mAA_percent_mean": 36.5385, "rel_rms_mean": 0.007867}
EXP041_C1_3SEED_REF_VALUES = C1_3SEED_REF
EXP038_4SEED_REF = {"score_percent_mean": 52.8670, "mAA_percent_mean": 36.0577, "rel_rms_mean": 0.008287}
COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}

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


def build_integrity_targets_048():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    pat = re.compile(r"^EXP-0(3[3-9]|4[0-7])_")
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-048"):
            continue
        if fn == "__pycache__":
            extra_rel.append("work/experiments/__pycache__")
            continue
        if pat.match(fn):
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
# SBW weights (fixed formula, GT-free) and diagnostics
# ---------------------------------------------------------------------------
def make_sbw_weights_048(pc, err_s3, nodes, w_v2, rw_v2, wd_v2):
    obs = pc["obs"]
    obs_point, obs_node = obs[0], obs[1]
    sel = pc["sel"]
    P = int(len(sel))
    m = int(len(err_s3))
    err_s3 = np.asarray(err_s3, dtype=np.float64)
    w_v2 = np.asarray(w_v2, dtype=np.float64)
    n = int(len(nodes))
    counts = np.bincount(obs_node, minlength=n).astype(np.int64)

    W_base = np.array([float(w_v2[obs_node == i].sum()) for i in range(n)], dtype=np.float64)
    valid = counts > 0
    n_ref = float(np.median(W_base[valid]))
    raw_alpha = np.sqrt(n_ref / np.maximum(W_base, 1e-30))
    alpha = np.clip(raw_alpha, ALPHA_MIN, ALPHA_MAX)
    w_sbw = w_v2 * alpha[obs_node]

    W_scaled = np.array([float(w_sbw[obs_node == i].sum()) for i in range(n)], dtype=np.float64)
    base_frac = {nodes[i]: (float(W_base[i] / counts[i]) if counts[i] > 0 else 1.0) for i in range(n)}
    scaled_frac = {nodes[i]: (float(W_scaled[i] / counts[i]) if counts[i] > 0 else 0.0) for i in range(n)}

    lens = np.array([len(tr["members"]) for tr in sel], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    base_active = np.zeros(P, dtype=np.int64)
    scaled_active = np.zeros(P, dtype=np.int64)
    scaled_pos = np.zeros(P, dtype=np.int64)
    for p in range(P):
        a, b = int(offs[p]), int(offs[p + 1])
        base_active[p] = int((w_v2[a:b] >= 0.5).sum())
        scaled_active[p] = int((w_sbw[a:b] >= 0.5).sum())
        scaled_pos[p] = int((w_sbw[a:b] > 0.0).sum())

    ad = np.abs(w_sbw - w_v2)
    per_image = {}
    for i, nm in enumerate(nodes):
        idx = np.where(obs_node == i)[0]
        wi_base = w_v2[idx]
        wi_sbw = w_sbw[idx]
        ei = err_s3[idx]
        per_image[nm] = {
            "n_obs": int(counts[i]),
            "alpha": float(alpha[i]),
            "alpha_raw_unclipped": float(raw_alpha[i]),
            "alpha_clipped_lo": bool(raw_alpha[i] < ALPHA_MIN - 1e-12),
            "alpha_clipped_hi": bool(raw_alpha[i] > ALPHA_MAX + 1e-12),
            "W_base": float(W_base[i]),
            "W_scaled": float(W_scaled[i]),
            "W_ratio_scaled_over_base": float(alpha[i]),
            "base_retained_weight_frac": float(base_frac[nm]),
            "scaled_retained_weight_frac": float(scaled_frac[nm]),
            "base_weight_min": float(wi_base.min()) if len(wi_base) else None,
            "base_weight_max": float(wi_base.max()) if len(wi_base) else None,
            "scaled_weight_min": float(wi_sbw.min()) if len(wi_sbw) else None,
            "scaled_weight_max": float(wi_sbw.max()) if len(wi_sbw) else None,
            "n_obs_base_w_lt_1": int((wi_base < 1.0 - 1e-12).sum()),
            "n_obs_base_w_lt_0p5": int((wi_base < 0.5).sum()),
            "n_obs_base_w_lt_0p1": int((wi_base < 0.1).sum()),
            "n_obs_scaled_w_gt_1": int((wi_sbw > 1.0 + 1e-12).sum()),
            "n_obs_scaled_w_lt_0p5": int((wi_sbw < 0.5).sum()),
            "n_obs_scaled_w_lt_0p1": int((wi_sbw < 0.1).sum()),
            "n_obs_changed_gt_1e-4": int((np.abs(wi_sbw - wi_base) > 1e-4).sum()),
            "n_gt_8px_s3": int((ei > 8.0).sum()),
            "residual_max_px_s3": float(ei.max()) if len(ei) else 0.0,
        }

    alpha_stats = {
        "min": float(alpha.min()), "max": float(alpha.max()), "mean": float(alpha.mean()),
        "std": float(alpha.std(ddof=0)), "median": float(np.median(alpha)),
        "n_cameras": int(n),
        "n_alpha_gt_1": int((alpha > 1.0 + 1e-12).sum()),
        "n_alpha_lt_1": int((alpha < 1.0 - 1e-12).sum()),
        "n_alpha_eq_1": int((np.abs(alpha - 1.0) <= 1e-12).sum()),
        "n_clipped_lo_0p5": int((raw_alpha < ALPHA_MIN - 1e-12).sum()),
        "n_clipped_hi_2p0": int((raw_alpha > ALPHA_MAX + 1e-12).sum()),
        "cameras_alpha_gt_1": [nodes[i] for i in range(n) if alpha[i] > 1.0 + 1e-12],
        "cameras_alpha_lt_1": [nodes[i] for i in range(n) if alpha[i] < 1.0 - 1e-12],
        "alpha_per_camera": {nodes[i]: float(alpha[i]) for i in range(n)},
        "raw_alpha_per_camera": {nodes[i]: float(raw_alpha[i]) for i in range(n)},
    }
    ta = {
        "n_tracks": int(P), "n_obs": int(m),
        "min_base_active_ge_0p5_per_track": int(base_active.min()) if P else 0,
        "min_scaled_active_ge_0p5_per_track": int(scaled_active.min()) if P else 0,
        "min_scaled_positive_per_track": int(scaled_pos.min()) if P else 0,
        "n_tracks_base_active_lt_2": int((base_active < 2).sum()),
        "n_tracks_scaled_active_lt_2": int((scaled_active < 2).sum()),
        "n_tracks_scaled_positive_lt_2": int((scaled_pos < 2).sum()),
        "base_active_mean": float(base_active.mean()) if P else 0.0,
        "scaled_active_mean": float(scaled_active.mean()) if P else 0.0,
    }
    continuity = {
        "alpha_finite_in_bounds": bool(np.all(np.isfinite(alpha)) and float(alpha.min()) >= ALPHA_MIN - 1e-12
                                       and float(alpha.max()) <= ALPHA_MAX + 1e-12),
        "base_weights_finite_in_0.02_1.0": bool(np.all(np.isfinite(w_v2)) and float(w_v2.min()) >= BASE_W_MIN - 1e-12
                                                and float(w_v2.max()) <= 1.0 + 1e-12),
        "scaled_weights_finite_positive": bool(np.all(np.isfinite(w_sbw)) and np.all(w_sbw > 0.0)),
        "scaled_weights_within_0.01_2.0": bool(float(w_sbw.min()) >= BASE_W_MIN * ALPHA_MIN - 1e-12
                                               and float(w_sbw.max()) <= ALPHA_MAX + 1e-12),
        "base_v2_guard_binding_images": list(rw_v2.get("guard_binding_images", [])),
        "base_v2_n_guard_binding_images": int(rw_v2.get("n_guard_binding_images", 0)),
        "base_v2_min_retained_weight_frac_image": float(rw_v2.get("min_retained_weight_frac_image", 0.0)),
        "base_v2_track_floor_applied_tracks": int(rw_v2.get("track_floor_applied_tracks", 0)),
        "min_base_retained_weight_frac_image_ge_0.80": bool(float(min(base_frac.values())) >= COV_KEEP_FRAC - 1e-9),
        "min_scaled_retained_weight_frac_image_ge_0.40": bool(float(min(scaled_frac.values())) >= 0.5 * COV_KEEP_FRAC - 1e-9),
        "all_tracks_base_active_ge_2": bool(int(base_active.min()) >= 2) if P else True,
        "all_tracks_scaled_positive_ge_2": bool(int(scaled_pos.min()) >= 2) if P else True,
        "post_scaling_guard_applied": False,
        "guard_semantics": ("V2 base guards/floor applied before scaling exactly as C1 (expected guard binding 0); "
                            "after multiplying by alpha no second guard is applied; cameras with alpha<1 are explicitly "
                            "downweighted (scaled mean weight = alpha_i * base retained frac); scaled mean weight lower bound "
                            "0.5*0.80=0.40 recorded."),
    }
    info = {
        "rule": SBW_RULE_STR,
        "alpha_min_clip": ALPHA_MIN, "alpha_max_clip": ALPHA_MAX,
        "n_ref_median_W_base": n_ref,
        "W_base_total": float(W_base.sum()),
        "W_scaled_total": float(W_scaled.sum()),
        "W_scaled_over_base_ratio": float(W_scaled.sum() / max(W_base.sum(), 1e-30)),
        "weight_loss_fraction_base": float(1.0 - w_v2.mean()),
        "weight_loss_fraction_scaled": float(1.0 - w_sbw.mean()),
        "weight_mean_base": float(w_v2.mean()), "weight_mean_scaled": float(w_sbw.mean()),
        "weight_stats_base": E33.stats(w_v2.tolist()),
        "weight_stats_scaled": E33.stats(w_sbw.tolist()),
        "scaled_weight_percentiles": {f"p{q}": float(np.percentile(w_sbw, q)) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)},
        "n_obs": m, "n_tracks": P,
        "n_obs_changed_gt_1e-4": int((ad > 1e-4).sum()),
        "frac_obs_changed_gt_1e-4": float((ad > 1e-4).mean()) if m else 0.0,
        "n_obs_changed_gt_1e-2": int((ad > 1e-2).sum()),
        "frac_obs_changed_gt_1e-2": float((ad > 1e-2).mean()) if m else 0.0,
        "max_abs_weight_delta": float(ad.max()) if m else 0.0,
        "mean_abs_weight_delta": float(ad.mean()) if m else 0.0,
        "sum_weight_delta": float((w_sbw - w_v2).sum()),
        "n_obs_scaled_gt_1": int((w_sbw > 1.0 + 1e-12).sum()),
        "n_obs_scaled_lt_0p5": int((w_sbw < 0.5).sum()),
        "n_obs_scaled_lt_0p1": int((w_sbw < 0.1).sum()),
        "n_obs_base_lt_0p5": int((w_v2 < 0.5).sum()),
        "n_obs_base_lt_0p1": int((w_v2 < 0.1).sum()),
        "alpha_stats": alpha_stats,
        "alpha_per_camera": alpha_stats["alpha_per_camera"],
        "raw_alpha_per_camera": alpha_stats["raw_alpha_per_camera"],
        "W_base_per_camera": {nodes[i]: float(W_base[i]) for i in range(n)},
        "W_scaled_per_camera": {nodes[i]: float(W_scaled[i]) for i in range(n)},
        "base_retained_weight_frac_per_image": base_frac,
        "scaled_retained_weight_frac_per_image": scaled_frac,
        "downweighted_cameras_alpha_lt_1": alpha_stats["cameras_alpha_lt_1"],
        "upweighted_cameras_alpha_gt_1": alpha_stats["cameras_alpha_gt_1"],
        "min_base_retained_weight_frac_image": float(min(base_frac.values())),
        "min_scaled_retained_weight_frac_image": float(min(scaled_frac.values())),
        "max_scaled_retained_weight_frac_image": float(max(scaled_frac.values())),
        "n_cameras_scaled_frac_lt_0p8": int(sum(1 for v in scaled_frac.values() if v < 0.8 - 1e-12)),
        "n_cameras_scaled_frac_lt_0p6": int(sum(1 for v in scaled_frac.values() if v < 0.6 - 1e-12)),
        "track_activity": ta,
        "continuity_checks": continuity,
        "per_image": per_image,
    }
    return w_sbw, info


def build_sbw_winfo_048(pc, w_sbw, meta, rw_v2, wd_v2, nodes):
    obs = pc["obs"]
    obs_point, obs_node = obs[0], obs[1]
    sel = pc["sel"]
    P = int(len(sel))
    m = int(len(obs_point))
    n = int(len(nodes))
    counts = np.bincount(obs_node, minlength=n).astype(np.int64)
    per_image = {}
    for i, nm in enumerate(nodes):
        mi = meta["per_image"][nm]
        per_image[nm] = {
            "n_obs": int(counts[i]),
            "retained_weight_sum": float(meta["W_scaled_per_camera"][nm]),
            "retained_weight_frac": float(meta["scaled_retained_weight_frac_per_image"][nm]),
            "raw_retained_weight_frac": float(meta["scaled_retained_weight_frac_per_image"][nm]),
            "base_retained_weight_sum": float(meta["W_base_per_camera"][nm]),
            "base_retained_weight_frac": float(meta["base_retained_weight_frac_per_image"][nm]),
            "alpha": float(meta["alpha_per_camera"][nm]),
        }
    base_guard = list(meta["continuity_checks"]["base_v2_guard_binding_images"])
    winfo = {
        "after_stage": "S3_joint_all", "rule": SBW_RULE_STR,
        "thr_px": 8.0, "scale_px": 4.0, "w_floor": BASE_W_MIN,
        "per_image_keep_frac_min": COV_KEEP_FRAC, "per_track_min_active": 2, "per_track_min_weight": 0.5,
        "w_floor_scaled_min": BASE_W_MIN * ALPHA_MIN, "alpha_min": ALPHA_MIN, "alpha_max": ALPHA_MAX,
        "n_obs": m, "n_obs_over_thr": int(rw_v2.get("n_obs_over_thr", 0)),
        "frac_obs_over_thr": float(rw_v2.get("frac_obs_over_thr", 0.0)),
        "n_obs_removed": 0, "n_tracks_before": P, "n_tracks_after": P,
        "n_obs_weight_lt_0p5": int(meta["n_obs_scaled_lt_0p5"]),
        "n_obs_weight_lt_0p1": int(meta["n_obs_scaled_lt_0p1"]),
        "n_obs_weight_ge_0p999": int(np.sum(np.asarray(w_sbw) >= 0.999)),
        "weight_stats": E33.stats(np.asarray(w_sbw).tolist()),
        "weight_loss_fraction": float(meta["weight_loss_fraction_scaled"]),
        "per_image_raw_retained_frac": meta["scaled_retained_weight_frac_per_image"],
        "per_image_retained_weight_frac": meta["scaled_retained_weight_frac_per_image"],
        "per_image_base_retained_weight_frac": meta["base_retained_weight_frac_per_image"],
        "per_image_effective_weight_sum": meta["W_scaled_per_camera"],
        "per_image_base_effective_weight_sum": meta["W_base_per_camera"],
        "alpha_per_image": meta["alpha_per_camera"],
        "min_retained_weight_frac_image": float(meta["min_scaled_retained_weight_frac_image"]),
        "min_base_retained_weight_frac_image": float(meta["min_base_retained_weight_frac_image"]),
        "min_effective_weight_sum_image": float(min(meta["W_scaled_per_camera"].values())),
        "guard_binding_images": base_guard, "n_guard_binding_images": len(base_guard),
        "post_scaling_guard_applied": False,
        "downweighted_cameras_alpha_lt_1": list(meta["downweighted_cameras_alpha_lt_1"]),
        "track_floor_applied_tracks": int(meta["continuity_checks"]["base_v2_track_floor_applied_tracks"]),
        "min_obs_active_ge_0p5_per_track": int(meta["track_activity"]["min_base_active_ge_0p5_per_track"]),
        "min_scaled_active_ge_0p5_per_track": int(meta["track_activity"]["min_scaled_active_ge_0p5_per_track"]),
        "per_image": per_image,
        "residual_stats_over_thr": rw_v2.get("residual_stats_over_thr"),
        "coverage_after": M40.coverage_stats_040(nodes, obs_node, obs_point, P, sqrt_w=np.sqrt(w_sbw)),
        "sbw_W_base_total": float(meta["W_base_total"]),
        "sbw_W_scaled_total": float(meta["W_scaled_total"]),
        "sbw_n_ref": float(meta["n_ref_median_W_base"]),
    }
    return winfo


# ---------------------------------------------------------------------------
# SBW S4 branch
# ---------------------------------------------------------------------------
def solve_branch_sbw_048(shared, base):
    t_branch0 = time.perf_counter()
    states = {}
    ba_infos = {}
    per_comp_s = {}
    for cid in sorted(shared["s3_by_comp"]):
        s3 = shared["s3_by_comp"][cid]
        pc = s3["pc"]
        nodes = s3["nodes"]
        tb = time.perf_counter()
        w_sbw, meta = make_sbw_weights_048(pc, s3["err_s3"], nodes, s3["w_v2"], s3["rw_v2"], s3["wd_s3_v2"])
        winfo = build_sbw_winfo_048(pc, w_sbw, meta, s3["rw_v2"], s3["wd_s3_v2"], nodes)
        rec, state4, err1, z1, stats1, statsw1, x_new = M44.solve_weighted_stage_044(
            PRIMARY_CFG, pc, M46.copy_state(s3["state_s3"]), w_sbw, s3["r0_sq"], S4_CAP,
            STAGE_S4_NAME, round_index=1)
        stages_all = [dict(h) for h in s3["stages_s3"]] + [rec]
        jac_all = [dict(j) for j in s3["jac_s3"]] + [
            {"stage": rec["stage"], "weighted": True, **rec["jacobian_check_this_stage"]}]
        extra = {
            "robust_mode": "reweight_sbw",
            "weight_diag_s3": s3["wd_s3_v2"],
            "s3_v2_residual_diag": s3["s3_residual_diag"],
            "v2_weights_loss_fraction": float(1.0 - s3["w_v2"].mean()),
            "sbw_weights_loss_fraction": float(1.0 - w_sbw.mean()),
            "sbw_rule_full": SBW_RULE_STR,
            "sbw_diag": meta,
        }
        info = M44.finalize_info_044(
            PRIMARY_CFG, pc, s3["init_state"], state4, w_sbw, stages_all, [winfo], [], [], None, None,
            extra, s3["r0_sq"], nodes, base["Kinfo"], t_branch0, jac_all)
        info["reweights"] = [winfo]
        info["weight_diag_s3"] = s3["wd_s3_v2"]
        info["s3_v2_weight_diag"] = s3["wd_s3_v2"]
        info["s3_v2_residual_diag"] = s3["s3_residual_diag"]
        info["sbw_diag"] = meta
        info["v2_weights_loss_fraction"] = float(1.0 - s3["w_v2"].mean())
        info["sbw_weights_loss_fraction"] = float(1.0 - w_sbw.mean())
        states[cid] = state4
        ba_infos[f"comp{cid}"] = info
        per_comp_s[f"comp{cid}"] = float(time.perf_counter() - tb)
    return states, ba_infos, per_comp_s, float(time.perf_counter() - t_branch0)


def finalize_sbw_record_048(rec, shared, states, ba_infos, ev, nodes_by_comp):
    per_cam = {}
    for cid in sorted(shared["s3_by_comp"]):
        nodes = nodes_by_comp[cid]
        info = ba_infos[f"comp{cid}"]
        meta = info["sbw_diag"]
        wd3 = (info.get("s3_v2_weight_diag") or {}).get("per_image", {})
        rot_pi = ev["rotation_eval"].get("overall_per_scene_aligned", {}).get("per_image", {})
        for nm in nodes:
            gpi = ev["centers_eval"].get("per_image", {}).get(nm) or {}
            d3 = wd3.get(nm, {})
            mi = meta["per_image"][nm]
            per_cam[nm] = {
                "component": int(cid),
                "n_obs": int(mi["n_obs"]),
                "gt_abs_err_m": (float(gpi["abs"]) if gpi.get("abs") is not None else None),
                "gt_rel_err": (float(gpi["rel"]) if gpi.get("rel") is not None else None),
                "gt_rot_err_deg": (float(rot_pi[nm]) if nm in rot_pi else None),
                "alpha": float(mi["alpha"]),
                "alpha_raw_unclipped": float(mi["alpha_raw_unclipped"]),
                "W_base": float(mi["W_base"]),
                "W_scaled": float(mi["W_scaled"]),
                "base_retained_weight_frac": float(mi["base_retained_weight_frac"]),
                "scaled_retained_weight_frac": float(mi["scaled_retained_weight_frac"]),
                "s3_v2_n_gt_8px": int(d3.get("n_gt_8px", 0)),
                "s3_v2_n_w_lt_0p5": int(d3.get("n_w_lt_0.5", 0)),
                "s3_v2_n_w_lt_0p1": int(d3.get("n_w_lt_0.1", 0)),
                "s3_v2_retained_weight_frac": d3.get("retained_weight_frac"),
                "s3_v2_weight_loss_frac": (float(1.0 - d3["retained_weight_frac"]) if d3.get("retained_weight_frac") is not None else None),
                "s3_v2_residual_max_px": d3.get("residual_max_px"),
            }
    poses_final = {}
    for cid in sorted(states):
        nodes = nodes_by_comp[cid]
        for i, nm in enumerate(nodes):
            poses_final[nm] = {"c": np.asarray(states[cid]["C"][i], dtype=np.float64).copy(),
                               "R": np.asarray(states[cid]["R"][i], dtype=np.float64).copy()}
    rec["centers_summary"] = M39.center_summary_039(ev["centers_eval"])
    rec["metric_summary"] = M39.metric_summary_039(ev["metric"])
    rec["centers_eval"] = ev["centers_eval"]
    rec["metric"] = ev["metric"]
    rec["rotation_eval"] = ev["rotation_eval"]
    rec["rotation_global_median_deg"] = float(ev["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"])
    rec["per_camera"] = per_cam
    rec["poses_final"] = poses_final
    rec["submission_file"] = os.path.basename(rec["submission_file"])
    rec["submission_sha256"] = ev["submission_sha256"]
    return rec


def build_sbw_record_048(tag, category, label, sel_mode, seed, shared, base, pipe,
                         states, ba_infos, ev, timings_s, out_sub_name):
    nodes_by_comp = {cid: shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(shared["pinhole"])}
    rec = {
        "tag": tag, "category": category, "label": label, "sel_mode": sel_mode,
        "seed": (None if seed is None else int(seed)),
        "variant_tag": "SBW", "robust_mode": "reweight_sbw",
        "config": PRIMARY_CFG, "stages_spec": STAGES_C1,
        "selection": shared["sel_stats"], "r0_sq": shared["r0_info"],
        "pinhole_ba_summary": shared["pin_summary"], "ba": ba_infos,
        "sbw_patch_note": {"patched": True, "rule": SBW_RULE_STR, "alpha_min": ALPHA_MIN, "alpha_max": ALPHA_MAX,
                           "stage": STAGE_S4_NAME, "cap": S4_CAP},
        "timings_s": timings_s,
        "submission_file": out_sub_name,
    }
    return rec


# ---------------------------------------------------------------------------
# Gate / coverage checks for SBW
# ---------------------------------------------------------------------------
def gate_sbw_048(rec, pair_cov):
    reasons = []
    comps = {}
    for ck in ("comp0", "comp1"):
        b = rec["ba"][ck]
        meta = b["sbw_diag"]
        ci = b["coverage_integrity"]
        ca = b["coverage_after"]
        cv = pair_cov["per_component"][ck]
        wd3 = b.get("s3_v2_weight_diag") or {}
        strict2 = bool(b["final_stage_success"] and b["final_stage_status"] == 2
                       and b["final_stage_nfev"] < b["final_stage_max_nfev"])
        ok_ba = bool(b["ok_ba_converged"])
        jac = b.get("jacobian_checks") or []
        jok = bool(jac and all(j.get("passed") for j in jac))
        jac_max = float(max([j.get("max_rel_err", 0.0) for j in jac], default=0.0))
        conv_ok = bool(strict2 and ok_ba and b["all_stages_success"] and not b["any_stage_cap_hit"]
                       and b["all_depths_positive_after"] and b["gauge_ok"] and b["constraints_ok"]
                       and b["finite_ok"] and jok and b["final_stage"] == STAGE_S4_NAME)
        cov_reasons = []
        if len(ci["zero_obs_images"]) > 0:
            cov_reasons.append(f"zero_obs={ci['zero_obs_images']}")
        if not bool(ci["all_tracks_and_obs_retained"]):
            cov_reasons.append("not_all_tracks_obs_retained")
        if int(ci["n_tracks_after"]) != int(ci["n_tracks_original"]) or int(ci["n_obs_after"]) != int(ci["n_obs_original"]):
            cov_reasons.append("retained_counts_mismatch")
        if int(ci["min_obs_image"]) < COV_MIN_OBS_IMAGE:
            cov_reasons.append(f"min_obs_image={ci['min_obs_image']}<{COV_MIN_OBS_IMAGE}")
        if not (cv["pair_covered_nondec"] and cv["pair_possible_equal"] and cv["all_camera_obs_equal"]):
            cov_reasons.append("pair_or_camera_obs_coverage_loss")
        if int(meta["continuity_checks"]["base_v2_n_guard_binding_images"]) != 0:
            cov_reasons.append(f"base_guard_binding={meta['continuity_checks']['base_v2_guard_binding_images']}")
        if not meta["continuity_checks"]["base_weights_finite_in_0.02_1.0"]:
            cov_reasons.append("base_weights_out_of_range")
        if not meta["continuity_checks"]["min_base_retained_weight_frac_image_ge_0.80"]:
            cov_reasons.append(f"min_base_frac={meta['min_base_retained_weight_frac_image']}<0.80")
        if not meta["continuity_checks"]["all_tracks_base_active_ge_2"]:
            cov_reasons.append("base_track_active_lt_2")
        if not meta["continuity_checks"]["alpha_finite_in_bounds"]:
            cov_reasons.append("alpha_out_of_bounds_or_nonfinite")
        if not meta["continuity_checks"]["scaled_weights_finite_positive"]:
            cov_reasons.append("scaled_weights_not_positive_finite")
        if not meta["continuity_checks"]["scaled_weights_within_0.01_2.0"]:
            cov_reasons.append("scaled_weights_out_of_range")
        if not meta["continuity_checks"]["min_scaled_retained_weight_frac_image_ge_0.40"]:
            cov_reasons.append(f"min_scaled_frac={meta['min_scaled_retained_weight_frac_image']}<0.40")
        if not meta["continuity_checks"]["all_tracks_scaled_positive_ge_2"]:
            cov_reasons.append("scaled_track_positive_lt_2")
        cov_ok = len(cov_reasons) == 0
        if not cov_ok:
            reasons.extend([f"{ck}: {x}" for x in cov_reasons])
        comps[ck] = {
            "final_stage": b["final_stage"],
            "final_stage_success": bool(b["final_stage_success"]),
            "final_stage_status": int(b["final_stage_status"]),
            "final_stage_nfev": int(b["final_stage_nfev"]),
            "final_stage_max_nfev": int(b["final_stage_max_nfev"]),
            "final_stage_cap_hit": bool(b["final_stage_iteration_cap_hit"]),
            "strict_status2_noncap": strict2,
            "ok_ba_converged": ok_ba,
            "all_stages_success": bool(b["all_stages_success"]),
            "any_stage_cap_hit": bool(b["any_stage_cap_hit"]),
            "all_depths_positive_after": bool(b["all_depths_positive_after"]),
            "gauge_ok": bool(b["gauge_ok"]), "constraints_ok": bool(b["constraints_ok"]),
            "finite_ok": bool(b["finite_ok"]), "jacobian_fd_ok": jok,
            "jacobian_fd_max_rel_err": jac_max,
            "convergence_ok": conv_ok,
            "coverage_ok": cov_ok, "coverage_reasons": cov_reasons,
            "base_v2_guard_binding_images": list(meta["continuity_checks"]["base_v2_guard_binding_images"]),
            "min_base_weight_frac_image": float(meta["min_base_retained_weight_frac_image"]),
            "min_scaled_weight_frac_image": float(meta["min_scaled_retained_weight_frac_image"]),
            "max_scaled_weight_frac_image": float(meta["max_scaled_retained_weight_frac_image"]),
            "n_cameras_scaled_frac_lt_0p8": int(meta["n_cameras_scaled_frac_lt_0p8"]),
            "downweighted_cameras_alpha_lt_1": list(meta["downweighted_cameras_alpha_lt_1"]),
            "alpha_min": float(meta["alpha_stats"]["min"]), "alpha_max": float(meta["alpha_stats"]["max"]),
            "alpha_mean": float(meta["alpha_stats"]["mean"]),
            "n_alpha_gt_1": int(meta["alpha_stats"]["n_alpha_gt_1"]),
            "n_alpha_lt_1": int(meta["alpha_stats"]["n_alpha_lt_1"]),
            "n_clipped_lo_0p5": int(meta["alpha_stats"]["n_clipped_lo_0p5"]),
            "n_clipped_hi_2p0": int(meta["alpha_stats"]["n_clipped_hi_2p0"]),
            "n_obs_changed_gt_1e-4": int(meta["n_obs_changed_gt_1e-4"]),
            "frac_obs_changed_gt_1e-4": float(meta["frac_obs_changed_gt_1e-4"]),
            "scaled_weight_min": float(meta["weight_stats_scaled"]["min"]),
            "scaled_weight_max": float(meta["weight_stats_scaled"]["max"]),
            "min_scaled_active_ge_0p5_per_track": int(meta["track_activity"]["min_scaled_active_ge_0p5_per_track"]),
            "min_base_active_ge_0p5_per_track": int(meta["track_activity"]["min_base_active_ge_0p5_per_track"]),
            "min_scaled_positive_per_track": int(meta["track_activity"]["min_scaled_positive_per_track"]),
            "pair_coverage": {
                "pair_covered_nondec": bool(cv["pair_covered_nondec"]),
                "pair_possible_equal": bool(cv["pair_possible_equal"]),
                "all_camera_obs_equal": bool(cv["all_camera_obs_equal"]),
                "baseline_pair_covered": int(cv["baseline_pair_covered"]),
                "baseline_pair_possible": int(cv["baseline_pair_possible"]),
                "after_pair_covered": int(cv["after_pair_covered"]),
                "after_pair_possible": int(cv["after_pair_possible"]),
                "baseline_pairs_lt5": int(cv["baseline_pairs_lt5"]),
                "after_pairs_lt5": int(cv["after_pairs_lt5"]),
                "baseline_min_cam_obs": int(cv["baseline_min_cam_obs"]),
                "after_min_cam_obs": int(cv["after_min_cam_obs"]),
            },
            "coverage_integrity": {
                "n_tracks_after": int(ci["n_tracks_after"]), "n_tracks_original": int(ci["n_tracks_original"]),
                "n_obs_after": int(ci["n_obs_after"]), "n_obs_original": int(ci["n_obs_original"]),
                "min_obs_image": int(ci["min_obs_image"]),
                "zero_obs_images": list(ci["zero_obs_images"]),
                "all_tracks_and_obs_retained": bool(ci["all_tracks_and_obs_retained"]),
            },
            "stages_nfev": [int(h["nfev"]) for h in b["stages"]],
            "stages_status": [int(h["status"]) for h in b["stages"]],
            "stages_data_cost_after": [float(h["data_cost_after"]) for h in b["stages"]],
            "weighted_obs_rms_after_px": float(b["weighted_reproj_after"]["obs"]["rms_px"]),
            "unweighted_obs_rms_after_px": float(b["reproj_after"]["obs"]["rms_px"]),
            "weighted_track_rms_after_px": float(b["weighted_reproj_after"]["track_rms"]["rms_px"]),
            "unweighted_track_rms_after_px": float(b["reproj_after"]["track_rms"]["rms_px"]),
            "k_range": [float(b["k_stats"]["min"]), float(b["k_stats"]["max"])],
            "f_ratio_range": [float(b["f_ratio_stats"]["min"]), float(b["f_ratio_stats"]["max"])],
            "min_depth_after": float(b["min_depth_after"]),
            "cost_final_final_dataset_final_objective": float(b["cost_final_final_dataset_final_objective"]),
            "n_obs": int(b["n_obs"]), "n_tracks": int(b["n_points"]),
        }
    cluster = float(rec["metric"]["breakdown"]["clusterness_percent"])
    gate_ok = bool(all(comps[ck]["convergence_ok"] and comps[ck]["coverage_ok"] for ck in comps)
                   and cluster >= 100.0 - 1e-9)
    all_jac_ok = all(comps[ck]["jacobian_fd_ok"] for ck in comps)
    return {"run_gate_ok": gate_ok, "components": comps, "coverage_ok": bool(all(comps[ck]["coverage_ok"] for ck in comps)),
            "convergence_ok": bool(all(comps[ck]["convergence_ok"] for ck in comps)),
            "clusterness_percent": cluster, "all_jacobian_fd_ok": all_jac_ok, "coverage": {"reasons": reasons}}


# ---------------------------------------------------------------------------
# Low-support target group (GT-free)
# ---------------------------------------------------------------------------
def low_support_from_obs(obs_counts, nodes):
    vals = np.array([float(obs_counts[nm]) for nm in nodes], dtype=np.float64)
    q1 = float(np.percentile(vals, 25, method="linear"))
    med = float(np.median(vals))
    targets = sorted([nm for nm in nodes if float(obs_counts[nm]) <= q1], key=lambda nm: (obs_counts[nm], nm))
    return targets, {"q1": q1, "median": med, "obs": {nm: int(obs_counts[nm]) for nm in nodes}}


# ---------------------------------------------------------------------------
# Stored C1 pose CSV reading & spread
# ---------------------------------------------------------------------------
def read_poses_from_csv_048(csv_path, metric_mod, valid_names):
    ud = metric_mod.read_csv(csv_path)
    ds = ud["ETs"] if "ETs" in ud else ud[list(ud.keys())[0]]
    centers, rotations = {}, {}
    ortho_max = 0.0
    det_err_max = 0.0
    for sc, imgs in ds.items():
        for nm, d in imgs.items():
            if nm in valid_names:
                R = np.asarray(d["R"], dtype=np.float64)
                c = np.asarray(d["c"], dtype=np.float64)
                rotations[nm] = R
                centers[nm] = c
                ortho_max = max(ortho_max, float(np.max(np.abs(R.T @ R - np.eye(3)))))
                det_err_max = max(det_err_max, abs(float(np.linalg.det(R)) - 1.0))
    poses = {nm: {"c": centers[nm].copy(), "R": rotations[nm].copy()} for nm in centers}
    checks = {"n_valid_poses": len(poses), "complete": bool(set(poses.keys()) == set(valid_names)),
              "max_orthogonality_err": ortho_max, "max_det_abs_err": det_err_max}
    checks["valid"] = bool(checks["complete"] and ortho_max < 1e-6 and det_err_max < 1e-6)
    return poses, checks


def _stats_list(vals):
    vals = [float(v) for v in vals]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "min": float(np.min(vals)),
            "max": float(np.max(vals)), "values": vals}


# ---------------------------------------------------------------------------
# Summary CSV
# ---------------------------------------------------------------------------
def compact_row_048(rec, gate_ok, pair_ok, is_sbw):
    b0, b1 = rec["ba"]["comp0"], rec["ba"]["comp1"]
    ms = rec["metric_summary"]
    cs = rec["centers_summary"]
    row = {
        "tag": rec["tag"], "category": rec["category"], "sel_mode": rec["sel_mode"], "seed": rec.get("seed"),
        "variant_tag": rec.get("variant_tag"), "robust_mode": rec.get("robust_mode"),
        "comp0_stages_nfev": "/".join(str(x) for x in [h["nfev"] for h in b0["stages"]]),
        "comp1_stages_nfev": "/".join(str(x) for x in [h["nfev"] for h in b1["stages"]]),
        "abs_median_mm": cs["abs_median"] * 1000.0, "abs_rms_mm": cs["abs_rms"] * 1000.0,
        "rel_median_pct": cs["rel_median"] * 100.0, "rel_rms_pct": cs["rel_rms"] * 100.0,
        "score_pct": ms["score_percent"], "mAA_pct": ms["mAA_percent"], "clusterness_pct": ms["clusterness_percent"],
        "A_over_52": f"{ms['A_over_52'][0]}/{ms['A_over_52'][1]}",
        "rotation_median_deg": rec["rotation_global_median_deg"],
        "run_gate_ok": bool(gate_ok), "pair_coverage_ok": bool(pair_ok),
        "s3_shared_s": rec["timings_s"].get("s3_shared_s"),
        "s4_branch_s": rec["timings_s"].get("s4_branch_s", rec["timings_s"].get("radial_ba_s")),
        "eval_s": rec["timings_s"].get("eval_s"), "total_s": rec["timings_s"].get("total_s"),
        "submission_file": rec.get("submission_file"), "submission_sha256": rec.get("submission_sha256"),
    }
    for ck, b in (("comp0", b0), ("comp1", b1)):
        meta = b.get("sbw_diag") if is_sbw else None
        rw = (b.get("reweights") or [{}])[-1]
        wd3 = b.get("weight_diag_s3") or {}
        ci = b["coverage_integrity"]
        ca = b["coverage_after"]
        row[f"{ck}_tracks"] = int(b["n_points"])
        row[f"{ck}_obs"] = int(b["n_obs"])
        row[f"{ck}_nfev"] = int(b["final_stage_nfev"])
        row[f"{ck}_cap"] = int(b["final_stage_max_nfev"])
        row[f"{ck}_status"] = int(b["final_stage_status"])
        row[f"{ck}_success"] = bool(b["final_stage_success"])
        row[f"{ck}_strict_status2"] = bool(b["final_stage_strict_status2_noncap"])
        row[f"{ck}_ok"] = bool(b["ok_ba_converged"])
        row[f"{ck}_v2_weight_loss_pct"] = float(wd3.get("weight_loss_fraction", 0.0)) * 100.0
        row[f"{ck}_min_obs_image"] = int(ci["min_obs_image"])
        row[f"{ck}_pair_coverage"] = f"{ca['pair_covered']}/{ca['pair_possible']}"
        row[f"{ck}_pairs_lt5"] = int(ca["pairs_lt5"])
        row[f"{ck}_base_guard_binding"] = len(list(rw.get("guard_binding_images") or []))
        row[f"{ck}_zero_obs"] = len(ci["zero_obs_images"])
        row[f"{ck}_weighted_obs_rms_after_px"] = float(b["weighted_reproj_after"]["obs"]["rms_px"])
        row[f"{ck}_unweighted_obs_rms_after_px"] = float(b["reproj_after"]["obs"]["rms_px"])
        row[f"{ck}_weighted_track_rms_after_px"] = float(b["weighted_reproj_after"]["track_rms"]["rms_px"])
        row[f"{ck}_k_min"] = float(b["k_stats"]["min"])
        row[f"{ck}_k_max"] = float(b["k_stats"]["max"])
        row[f"{ck}_fr_min"] = float(b["f_ratio_stats"]["min"])
        row[f"{ck}_fr_max"] = float(b["f_ratio_stats"]["max"])
        row[f"{ck}_weighted_total_eps_check"] = float(b["cost_final_final_dataset_final_objective"])
        if is_sbw and meta is not None:
            row[f"{ck}_sbw_weight_loss_pct"] = float(meta["weight_loss_fraction_scaled"]) * 100.0
            row[f"{ck}_alpha_min"] = float(meta["alpha_stats"]["min"])
            row[f"{ck}_alpha_max"] = float(meta["alpha_stats"]["max"])
            row[f"{ck}_alpha_mean"] = float(meta["alpha_stats"]["mean"])
            row[f"{ck}_n_alpha_gt_1"] = int(meta["alpha_stats"]["n_alpha_gt_1"])
            row[f"{ck}_n_alpha_lt_1"] = int(meta["alpha_stats"]["n_alpha_lt_1"])
            row[f"{ck}_n_clip_lo"] = int(meta["alpha_stats"]["n_clipped_lo_0p5"])
            row[f"{ck}_n_clip_hi"] = int(meta["alpha_stats"]["n_clipped_hi_2p0"])
            row[f"{ck}_min_base_frac"] = float(meta["min_base_retained_weight_frac_image"])
            row[f"{ck}_min_scaled_frac"] = float(meta["min_scaled_retained_weight_frac_image"])
            row[f"{ck}_scaled_w_min"] = float(meta["weight_stats_scaled"]["min"])
            row[f"{ck}_scaled_w_max"] = float(meta["weight_stats_scaled"]["max"])
            row[f"{ck}_n_obs_changed_gt1e4"] = int(meta["n_obs_changed_gt_1e-4"])
            row[f"{ck}_min_scaled_active_ge_0p5_per_track"] = int(meta["track_activity"]["min_scaled_active_ge_0p5_per_track"])
        else:
            row[f"{ck}_sbw_weight_loss_pct"] = None
            row[f"{ck}_min_base_frac"] = float(rw.get("min_retained_weight_frac_image", 0.0)) if rw else None
            row[f"{ck}_min_scaled_frac"] = None
    return row


def write_summary_csv_048(path, rows):
    cols = [
        "tag", "category", "sel_mode", "seed", "variant_tag", "robust_mode",
        "comp0_tracks", "comp0_obs", "comp1_tracks", "comp1_obs",
        "comp0_stages_nfev", "comp1_stages_nfev",
        "comp0_nfev", "comp0_cap", "comp0_status", "comp0_success", "comp0_strict_status2", "comp0_ok",
        "comp1_nfev", "comp1_cap", "comp1_status", "comp1_success", "comp1_strict_status2", "comp1_ok",
        "comp0_v2_weight_loss_pct", "comp0_sbw_weight_loss_pct",
        "comp0_alpha_min", "comp0_alpha_max", "comp0_alpha_mean", "comp0_n_alpha_gt_1", "comp0_n_alpha_lt_1",
        "comp0_n_clip_lo", "comp0_n_clip_hi",
        "comp0_min_base_frac", "comp0_min_scaled_frac", "comp0_scaled_w_min", "comp0_scaled_w_max",
        "comp0_n_obs_changed_gt1e4", "comp0_min_scaled_active_ge_0p5_per_track",
        "comp0_min_obs_image", "comp0_pair_coverage", "comp0_pairs_lt5", "comp0_base_guard_binding", "comp0_zero_obs",
        "comp1_v2_weight_loss_pct", "comp1_sbw_weight_loss_pct",
        "comp1_alpha_min", "comp1_alpha_max", "comp1_alpha_mean", "comp1_n_alpha_gt_1", "comp1_n_alpha_lt_1",
        "comp1_n_clip_lo", "comp1_n_clip_hi",
        "comp1_min_base_frac", "comp1_min_scaled_frac", "comp1_scaled_w_min", "comp1_scaled_w_max",
        "comp1_n_obs_changed_gt1e4", "comp1_min_scaled_active_ge_0p5_per_track",
        "comp1_min_obs_image", "comp1_pair_coverage", "comp1_pairs_lt5", "comp1_base_guard_binding", "comp1_zero_obs",
        "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
        "comp0_unweighted_obs_rms_after_px", "comp1_unweighted_obs_rms_after_px",
        "comp0_weighted_track_rms_after_px", "comp1_weighted_track_rms_after_px",
        "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max",
        "comp0_fr_min", "comp0_fr_max", "comp1_fr_min", "comp1_fr_max",
        "abs_median_mm", "abs_rms_mm", "rel_median_pct", "rel_rms_pct",
        "score_pct", "mAA_pct", "clusterness_pct", "A_over_52", "rotation_median_deg",
        "run_gate_ok", "pair_coverage_ok", "s3_shared_s", "s4_branch_s", "eval_s", "total_s",
        "submission_file", "submission_sha256",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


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

    # Pre-registration must already exist (written BEFORE any EXP-048 BA / metric computation)
    if not os.path.isfile(OUT_PREREG):
        raise RuntimeError("EXP-048_preregistration.json missing; must be written before running")
    prereg = json.load(open(OUT_PREREG, "r", encoding="utf-8"))
    prereg_sha_start = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    ref_hashes = {k: sha256_file(os.path.join(EXP_DIR, f)) for k, f in (
        ("EXP-046", "EXP-046_high_tail_reweight_replication.py"),
        ("EXP-045", "EXP-045_targeted_track_augmentation.py"),
        ("EXP-044", "EXP-044_irls_local_ba.py"),
        ("EXP-041", "EXP-041_v2_convergence.py"),
        ("EXP-040", "EXP-040_robust_ba_replication.py"),
        ("EXP-039", "EXP-039_robust_track_ba.py"),
        ("EXP-038", "EXP-038_ba_repeatability.py"),
        ("EXP-037", "EXP-037_staged_radial_ba.py"))}
    base_targets, extra_rel, integ_paths = build_integrity_targets_048()
    snap_before = snapshot_targets(integ_paths)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-048: Support-Balanced Weighting (SBW) on EXP-041 C1 radial BA: deterministic + 3-seed verification (ETs)")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha_start}")
    log(f"SBW fixed rule: {SBW_RULE_STR}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-048", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start, "started_utc": started_utc,
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                 "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": ref_hashes, "pre_registration_file": os.path.basename(OUT_PREREG),
                 "pre_registration_sha256": prereg_sha_start, "pre_registration": prereg, "seed_list": SEEDS},
        "sanity": {}, "flow_reproduction": {}, "selection_repro": {}, "runs": {}, "run_compact": {},
        "baseline_c1_repro": {}, "s3_seed_repro": {}, "pair_coverage_checks": {},
        "c1_stored_per_camera": {}, "sbw_per_camera_runs": {}, "low_support": {}, "per_camera_4run_table": {},
        "spread": {}, "seed_summary": {}, "horn_hit_detail": {}, "criteria": {}, "comparisons": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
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
    stored_c1_det = r41["runs"]["C1_v2_budget4800"]
    stored_c1_seed = {sd: r41["runs"][f"seed_{sd}_C1"] for sd in SEEDS}
    nodes_by_comp = {comp["component_id"]: comp["nodes"] for comp in pipe["comp_records"]}
    all_nodes = sorted([nm for cid in nodes_by_comp for nm in nodes_by_comp[cid]])
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")
    log(f"  components: comp0 nodes={len(nodes_by_comp[0])} comp1 nodes={len(nodes_by_comp[1])} (total {len(all_nodes)})")

    # ---------------- 2. selection reproduction (det + seeds) ----------------
    log("\n[2] Baseline selection reproduction: deterministic top-2000 and seeds 101/202/303 (obs, tracks, sha16 vs stored EXP-041 C1)")
    t0 = time.perf_counter()
    sel_repro = {}
    all_sel_ok = True
    det_obs_counts = {}

    def _sel_one(tag, sel_mode, seed, stored_run):
        ok_all = True
        for comp in pipe["comp_records"]:
            cid = comp["component_id"]
            nodes = comp["nodes"]
            sel, st = M39.select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
            stored = stored_run["selection"][f"comp{cid}"]
            obs_counts, _ = M45.compute_camera_obs(sel, nodes)
            ok = bool(st["selected_track_ids_sha256_16"] == stored["selected_track_ids_sha256_16"]
                      and int(st["n_selected_observations"]) == int(stored["n_selected_observations"])
                      and int(st["n_selected_tracks"]) == int(stored["n_selected_tracks"]))
            ok_all = ok_all and ok
            key = f"{tag}_comp{cid}"
            sel_repro[key] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]), "n_obs": int(st["n_selected_observations"]),
                              "stored_n_tracks": int(stored["n_selected_tracks"]), "stored_n_obs": int(stored["n_selected_observations"]),
                              "sha16_now": st["selected_track_ids_sha256_16"],
                              "sha16_stored": stored["selected_track_ids_sha256_16"],
                              "obs_counts": {nm: int(obs_counts[nm]) for nm in nodes}}
            if tag == "det":
                det_obs_counts[cid] = {nm: int(obs_counts[nm]) for nm in nodes}
        return ok_all

    all_sel_ok = all_sel_ok and _sel_one("det", "baseline_top2000", None, stored_c1_det)
    for sd in SEEDS:
        all_sel_ok = all_sel_ok and _sel_one(f"seed{sd}", "random_uniform_multiview_2000", sd, stored_c1_seed[sd])
    res["selection_repro"] = {"all_ok": bool(all_sel_ok), "detail": sel_repro}
    log(f"  selection reproduction all_ok={all_sel_ok} | " + "; ".join(f"{k}:{v['n_obs']}obs ok={v['ok']}" for k, v in sel_repro.items()))
    timings["selection_repro_s"] = float(time.perf_counter() - t0)

    # ---------------- 3. deterministic C1 repro + SBW det from shared fresh S3 ----------------
    log("\n[3] Deterministic run: fresh selection/pinhole/S1-S3 shared, then C1 S4 reproduction and SBW S4")
    t_det0 = time.perf_counter()
    det_shared = M46.prepare_s3_046("baseline_top2000", None, base, pipe)
    timings["det_prepare_s3_s"] = det_shared["timings"]["prepare_total_s"]
    for ck in ("comp0", "comp1"):
        cid = int(ck[-1])
        s3 = det_shared["s3_by_comp"][cid]
        log(f"  [det {ck}] fresh S3 nfev={[h['nfev'] for h in s3['stages_s3']]} status={[h['status'] for h in s3['stages_s3']]} | V2 loss={s3['wd_s3_v2']['weight_loss_fraction']*100:.4f}% >8px={s3['wd_s3_v2']['n_obs_gt_8px']} guard={s3['rw_v2'].get('n_guard_binding_images')}")

    # C1 deterministic branch (reproduction)
    t_c1 = time.perf_counter()
    states_c1, ba_c1, per_comp_c1, t_s4_c1 = M46.solve_branch_with_kinfo_046(det_shared, "v2", base)
    out_sub_c1 = os.path.join(EXP_DIR, SUBMISSION_C1_DET)
    t_ev = time.perf_counter()
    ev_c1 = M39.evaluate_states_039(base, pipe["scene_map"], states_c1,
                                    {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])},
                                    "C1_det_repro", out_sub_c1)
    t_eval_c1 = time.perf_counter() - t_ev
    tim_c1 = {"selection_aug_s": det_shared["timings"]["selection_s"] / 2.0,
              "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"] / 2.0,
              "s3_shared_s": det_shared["timings"]["s3_shared_s"] / 2.0,
              "radial_ba_s": float(t_s4_c1), "s4_branch_s": float(t_s4_c1), "eval_s": float(t_eval_c1),
              "total_s": float(det_shared["timings"]["prepare_total_s"] / 2.0 + t_s4_c1 + t_eval_c1),
              "det_flow_shared_s3_s": float(det_shared["timings"]["s3_shared_s"]),
              "s4_per_comp_s": per_comp_c1}
    rec_c1 = M46.build_run_record_046("C1_det_repro", "baseline_reproduction",
                                      "EXP-041 C1 deterministic reproduction (baseline_top2000, V2 weights, S4 cap4800)",
                                      "baseline_top2000", None, "C1_det_repro", "v2", det_shared, base, pipe,
                                      (states_c1, ba_c1), tim_c1, SUBMISSION_C1_DET, ev_c1["submission_sha256"])
    rec_c1 = M46.finalize_run_record_046(rec_c1, base, pipe, states_c1, ba_c1, ev_c1, out_sub_c1)
    gate_c1 = M45.check_run_gate_045(rec_c1)
    pcv_c1 = M46.pair_cov_check_046(rec_c1, pipe, base, "baseline_top2000", None)
    rec_c1["coverage"] = gate_c1["coverage"]["per_component"]
    res["runs"]["C1_det_repro"] = rec_c1
    res["pair_coverage_checks"]["C1_det_repro"] = pcv_c1
    c1_check = M45.check_baseline_repro_045(rec_c1, stored_c1_det)
    res["baseline_c1_repro"] = c1_check
    det_s3_check = M46.check_s3_repro_046(det_shared, stored_c1_det, None)
    res["s3_seed_repro"]["det"] = det_s3_check
    bad = [k for k, v in c1_check["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
    log(f"  C1 det repro: S4 nfev={ba_c1['comp0']['final_stage_nfev']}/{ba_c1['comp1']['final_stage_nfev']} status={ba_c1['comp0']['final_stage_status']}/{ba_c1['comp1']['final_stage_status']} cost={ba_c1['comp0']['cost_final_final_dataset_final_objective']:.6f}/{ba_c1['comp1']['cost_final_final_dataset_final_objective']:.6f} | score={rec_c1['metric_summary']['score_percent']:.4f}% mAA={rec_c1['metric_summary']['mAA_percent']:.4f}% cluster={rec_c1['metric_summary']['clusterness_percent']:.1f}% A={rec_c1['metric_summary']['A_over_52'][0]}/{rec_c1['metric_summary']['A_over_52'][1]} | absMed={rec_c1['centers_summary']['abs_median']*1000:.3f}mm relRMS={rec_c1['centers_summary']['rel_rms']*100:.4f}% | sha={rec_c1['submission_sha256'][:16]}..")
    log(f"  C1 det repro passed={c1_check['passed']} mismatches={bad} | det S3/V2 check passed={det_s3_check['passed']} | gate={gate_c1['run_gate_ok']} pair={pcv_c1['passed']}")
    res["run_compact"]["C1_det_repro"] = compact_row_048(rec_c1, gate_c1["run_gate_ok"], pcv_c1["passed"], False)

    # SBW deterministic branch (fresh from same S3 state)
    t_sbw = time.perf_counter()
    states_sbw, ba_sbw, per_comp_sbw, t_s4_sbw = solve_branch_sbw_048(det_shared, base)
    out_sub_sbw = os.path.join(EXP_DIR, SUBMISSION_SBW_DET)
    t_ev = time.perf_counter()
    ev_sbw = M39.evaluate_states_039(base, pipe["scene_map"], states_sbw,
                                     {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])},
                                     "SBW_det", out_sub_sbw)
    t_eval_sbw = time.perf_counter() - t_ev
    tim_sbw = {"selection_aug_s": det_shared["timings"]["selection_s"] / 2.0,
               "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"] / 2.0,
               "s3_shared_s": det_shared["timings"]["s3_shared_s"] / 2.0,
               "radial_ba_s": float(t_s4_sbw), "s4_branch_s": float(t_s4_sbw), "eval_s": float(t_eval_sbw),
               "total_s": float(det_shared["timings"]["prepare_total_s"] / 2.0 + t_s4_sbw + t_eval_sbw),
               "s4_per_comp_s": per_comp_sbw}
    rec_sbw = build_sbw_record_048("SBW_det", "variant_SBW_support_balanced_weights",
                                   "SBW deterministic: alpha_i=clip(sqrt(n_ref/W_i),0.5,2), w'=alpha*w_V2, S4 cap4800",
                                   "baseline_top2000", None, det_shared, base, pipe,
                                   states_sbw, ba_sbw, ev_sbw, tim_sbw, SUBMISSION_SBW_DET)
    rec_sbw = finalize_sbw_record_048(rec_sbw, det_shared, states_sbw, ba_sbw, ev_sbw,
                                      {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])})
    pcv_sbw = M46.pair_cov_check_046(rec_sbw, pipe, base, "baseline_top2000", None)
    gate_sbw = gate_sbw_048(rec_sbw, pcv_sbw)
    res["pair_coverage_checks"]["SBW_det"] = pcv_sbw
    res["runs"]["SBW_det"] = rec_sbw
    res["run_compact"]["SBW_det"] = compact_row_048(rec_sbw, gate_sbw["run_gate_ok"], pcv_sbw["passed"], True)
    for ck in ("comp0", "comp1"):
        b = ba_sbw[ck]; meta = b["sbw_diag"]; ast = meta["alpha_stats"]
        log(f"  [SBW_det {ck}] alpha: min={ast['min']:.4f} max={ast['max']:.4f} mean={ast['mean']:.4f} up={ast['n_alpha_gt_1']} down={ast['n_alpha_lt_1']} clip_lo={ast['n_clipped_lo_0p5']} clip_hi={ast['n_clipped_hi_2p0']} n_ref={meta['n_ref_median_W_base']:.2f} W_base_total={meta['W_base_total']:.2f} -> W_scaled_total={meta['W_scaled_total']:.2f}")
        log(f"      alpha per cam: " + ", ".join(f"{nm.replace('.png','')}:{v:.3f}" for nm, v in meta["alpha_per_camera"].items()))
        log(f"      scaled weights: min={meta['weight_stats_scaled']['min']:.4f} max={meta['weight_stats_scaled']['max']:.4f} mean={meta['weight_stats_scaled']['mean']:.4f} loss%={meta['weight_loss_fraction_scaled']*100:.4f} changed>1e-4={meta['n_obs_changed_gt_1e-4']}/{meta['n_obs']} | base frac min={meta['min_base_retained_weight_frac_image']:.5f} scaled frac min={meta['min_scaled_retained_weight_frac_image']:.5f} (downweighted cams: {[x.replace('.png','') for x in meta['downweighted_cameras_alpha_lt_1']]}) | track act base/scaled min={meta['track_activity']['min_base_active_ge_0p5_per_track']}/{meta['track_activity']['min_scaled_active_ge_0p5_per_track']} scaled_pos_min={meta['track_activity']['min_scaled_positive_per_track']}")
        log(f"      SBW S4 nfev={b['final_stage_nfev']}/{b['final_stage_max_nfev']} status={b['final_stage_status']} success={b['final_stage_success']} strict2={b['final_stage_strict_status2_noncap']} ok_ba={b['ok_ba_converged']} cost={b['cost_final_final_dataset_final_objective']:.6f} | wObsRMS={b['weighted_reproj_after']['obs']['rms_px']:.4f} unwObsRMS={b['reproj_after']['obs']['rms_px']:.4f} wTrackRMS={b['weighted_reproj_after']['track_rms']['rms_px']:.4f} k=[{b['k_stats']['min']:+.5f},{b['k_stats']['max']:+.5f}] fr=[{b['f_ratio_stats']['min']:.5f},{b['f_ratio_stats']['max']:.5f}] minDepth={b['min_depth_after']:.4f} | 5-stage nfev={[h['nfev'] for h in b['stages']]} status={[h['status'] for h in b['stages']]}")
    log(f"  SBW_det gate: gate_ok={gate_sbw['run_gate_ok']} conv_ok={gate_sbw['convergence_ok']} cov_ok={gate_sbw['coverage_ok']} reasons={gate_sbw['coverage']['reasons']} pair_ok={pcv_sbw['passed']}")
    log(f"  SBW_det EVAL: absMed={rec_sbw['centers_summary']['abs_median']*1000:.3f}mm absRMS={rec_sbw['centers_summary']['abs_rms']*1000:.3f}mm relMed={rec_sbw['centers_summary']['rel_median']*100:.4f}% relRMS={rec_sbw['centers_summary']['rel_rms']*100:.4f}% | score={rec_sbw['metric_summary']['score_percent']:.4f}% mAA={rec_sbw['metric_summary']['mAA_percent']:.4f}% cluster={rec_sbw['metric_summary']['clusterness_percent']:.1f}% A={rec_sbw['metric_summary']['A_over_52'][0]}/{rec_sbw['metric_summary']['A_over_52'][1]} | rotMed={rec_sbw['rotation_global_median_deg']:.3f}deg | sha={rec_sbw['submission_sha256'][:16]}.. | t_s4={t_s4_sbw:.2f}s")
    timings["det_flow_c1_s"] = float(time.perf_counter() - t_c1)
    timings["det_flow_sbw_s"] = float(time.perf_counter() - t_sbw)
    timings["det_flow_wall_s"] = float(time.perf_counter() - t_det0)

    # ---------------- 4. Multi-seed SBW runs ----------------
    log("\n[4] Multi-seed SBW runs (seeds 101/202/303): fresh selection + pinhole + fresh S1-S3 verified vs stored C1 same seed, then SBW S4 cap4800 + eval")
    sbw_seed_recs = {}
    sbw_seed_gates = {}
    seed_s3_checks = {}
    for sd in SEEDS:
        log(f"\n===== SEED {sd} =====")
        t_sd0 = time.perf_counter()
        sh = M46.prepare_s3_046("random_uniform_multiview_2000", sd, base, pipe)
        t_prep = sh["timings"]["prepare_total_s"]
        timings[f"seed{sd}_prepare_s3_s"] = float(t_prep)
        s3chk = M46.check_s3_repro_046(sh, stored_c1_seed[sd], None)
        seed_s3_checks[str(sd)] = s3chk
        log(f"  [seed{sd}] fresh S1-S3 nfev={[h['nfev'] for h in sh['s3_by_comp'][0]['stages_s3']]}/{[h['nfev'] for h in sh['s3_by_comp'][1]['stages_s3']]} status={[h['status'] for h in sh['s3_by_comp'][0]['stages_s3']]}/{[h['status'] for h in sh['s3_by_comp'][1]['stages_s3']]} | S3/V2 repro passed={s3chk['passed']} (prep {t_prep:.2f}s)")
        tag = f"SBW_seed{sd}"
        out_sub_name = SUBMISSION_SBW_SEED[sd]
        out_sub_path = os.path.join(EXP_DIR, out_sub_name)
        t_sbws = time.perf_counter()
        states_s, ba_s, per_comp_s, t_s4_s = solve_branch_sbw_048(sh, base)
        t_eval0 = time.perf_counter()
        ev_s = M39.evaluate_states_039(base, pipe["scene_map"], states_s,
                                       {cid: sh["pinhole"][cid]["comp"]["nodes"] for cid in sorted(sh["pinhole"])},
                                       tag, out_sub_path)
        t_eval_s = time.perf_counter() - t_eval0
        flow_sd = time.perf_counter() - t_sd0
        tim_s = {"selection_aug_s": sh["timings"]["selection_s"], "pinhole_ba_s": sh["timings"]["pinhole_ba_s"],
                 "s3_shared_s": sh["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4_s),
                 "s4_branch_s": float(t_s4_s), "eval_s": float(t_eval_s),
                 "total_s": float(flow_sd), "s4_per_comp_s": per_comp_s}
        rec_s = build_sbw_record_048(tag, "variant_SBW_support_balanced_weights_multiseed",
                                     f"SBW seed={sd}: alpha_i=clip(sqrt(n_ref/W_i),0.5,2), w'=alpha*w_V2, S4 cap4800",
                                     "random_uniform_multiview_2000", sd, sh, base, pipe,
                                     states_s, ba_s, ev_s, tim_s, out_sub_name)
        rec_s = finalize_sbw_record_048(rec_s, sh, states_s, ba_s, ev_s,
                                        {cid: sh["pinhole"][cid]["comp"]["nodes"] for cid in sorted(sh["pinhole"])})
        pcv_s = M46.pair_cov_check_046(rec_s, pipe, base, "random_uniform_multiview_2000", sd)
        gate_s = gate_sbw_048(rec_s, pcv_s)
        res["pair_coverage_checks"][tag] = pcv_s
        res["runs"][tag] = rec_s
        res["run_compact"][tag] = compact_row_048(rec_s, gate_s["run_gate_ok"], pcv_s["passed"], True)
        sbw_seed_recs[sd] = rec_s
        sbw_seed_gates[sd] = gate_s
        for ck in ("comp0", "comp1"):
            b = ba_s[ck]; meta = b["sbw_diag"]; ast = meta["alpha_stats"]
            log(f"  [{tag} {ck}] alpha min/max/mean={ast['min']:.4f}/{ast['max']:.4f}/{ast['mean']:.4f} up={ast['n_alpha_gt_1']} down={ast['n_alpha_lt_1']} clip_lo/hi={ast['n_clipped_lo_0p5']}/{ast['n_clipped_hi_2p0']} W {meta['W_base_total']:.1f}->{meta['W_scaled_total']:.1f} | scaled w [{meta['weight_stats_scaled']['min']:.4f},{meta['weight_stats_scaled']['max']:.4f}] changed>1e-4={meta['n_obs_changed_gt_1e-4']}/{meta['n_obs']} frac min base/scaled={meta['min_base_retained_weight_frac_image']:.5f}/{meta['min_scaled_retained_weight_frac_image']:.5f}")
            log(f"      S4 nfev={b['final_stage_nfev']}/{b['final_stage_max_nfev']} status={b['final_stage_status']} strict2={b['final_stage_strict_status2_noncap']} ok_ba={b['ok_ba_converged']} cost={b['cost_final_final_dataset_final_objective']:.6f} | 5-stage nfev={[h['nfev'] for h in b['stages']]} | wObsRMS={b['weighted_reproj_after']['obs']['rms_px']:.4f} unwObsRMS={b['reproj_after']['obs']['rms_px']:.4f} k=[{b['k_stats']['min']:+.5f},{b['k_stats']['max']:+.5f}] fr=[{b['f_ratio_stats']['min']:.5f},{b['f_ratio_stats']['max']:.5f}]")
        log(f"  {tag} gate: gate_ok={gate_s['run_gate_ok']} conv_ok={gate_s['convergence_ok']} cov_ok={gate_s['coverage_ok']} reasons={gate_s['coverage']['reasons']} pair_ok={pcv_s['passed']}")
        log(f"  {tag} EVAL: absMed={rec_s['centers_summary']['abs_median']*1000:.3f}mm absRMS={rec_s['centers_summary']['abs_rms']*1000:.3f}mm relMed={rec_s['centers_summary']['rel_median']*100:.4f}% relRMS={rec_s['centers_summary']['rel_rms']*100:.4f}% | score={rec_s['metric_summary']['score_percent']:.4f}% mAA={rec_s['metric_summary']['mAA_percent']:.4f}% cluster={rec_s['metric_summary']['clusterness_percent']:.1f}% A={rec_s['metric_summary']['A_over_52'][0]}/{rec_s['metric_summary']['A_over_52'][1]} | rotMed={rec_s['rotation_global_median_deg']:.3f}deg | sha={rec_s['submission_sha256'][:16]}.. | t_s4={t_s4_s:.2f}s flow={flow_sd:.2f}s")
        timings[f"run_sbw_seed{sd}_s"] = float(flow_sd)
    res["s3_seed_repro"]["seeds"] = seed_s3_checks
    all_seed_s3_ok = bool(all(v["passed"] for v in seed_s3_checks.values()))
    log(f"\n  all seed S1-S3/V2 reproduction checks passed={all_seed_s3_ok}")

    # ---------------- 5. C1 stored per-camera + spread recompute from stored CSV ----------------
    log("\n[5] C1 stored baseline per-camera + C1 spread recomputation from stored CSV (verify vs EXP-044 table)")
    c1_run_map = {"det": stored_c1_det, "101": stored_c1_seed[101], "202": stored_c1_seed[202], "303": stored_c1_seed[303]}
    c1_tags = {"det": "C1_v2_budget4800", "101": "seed_101_C1", "202": "seed_202_C1", "303": "seed_303_C1"}
    c1_stored_per_cam = {}
    for nm in all_nodes:
        cid = int([c for c in (0, 1) if nm in nodes_by_comp[c]][0])
        entry = {"component": cid, "per_run": {}}
        for k in ("det", "101", "202", "303"):
            r = c1_run_map[k]
            gpi = r["centers_eval"]["per_image"][nm]
            rot = r["rotation_eval"]["overall_per_scene_aligned"]["per_image"].get(nm)
            rw = r["ba"][f"comp{cid}"]["reweights"][-1]
            wd3 = r["ba"][f"comp{cid}"]["weight_diag_s3"]["per_image"][nm]
            entry["per_run"][k] = {
                "obs": int(wd3["n_obs"]),
                "gt_abs_err_m": float(gpi["abs"]), "gt_rel_err": float(gpi["rel"]),
                "gt_rot_err_deg": float(rot) if rot is not None else None,
                "v2_retained_weight_frac": float(wd3["retained_weight_frac"]),
                "v2_weight_loss_frac": float(1.0 - wd3["retained_weight_frac"]),
                "s3_n_gt_8px": int(wd3["n_gt_8px"]),
            }
        c1_stored_per_cam[nm] = entry
    res["c1_stored_per_camera"] = c1_stored_per_cam

    # Read stored C1 CSVs and verify sha
    c1_csv_map = {"det": (C1_3SEED_REF["det_submission_csv"], C1_DET_REF["submission_sha256"])}
    for sd in SEEDS:
        c1_csv_map[str(sd)] = (C1_3SEED_REF["per_seed"][sd]["submission_csv"], C1_3SEED_REF["per_seed"][sd]["submission_sha256"])
    c1_csv_checks = {}
    c1_poses_stored = {}
    for k, (fn, expected_sha) in c1_csv_map.items():
        path = os.path.join(EXP_DIR, fn)
        sha_now = sha256_file(path)
        poses, ck = read_poses_from_csv_048(path, base["imc_metric"], set(all_nodes))
        ck["sha256_now"] = sha_now
        ck["sha256_expected"] = expected_sha
        ck["sha_match"] = bool(sha_now == expected_sha)
        ck["valid"] = bool(ck["valid"] and ck["sha_match"])
        c1_csv_checks[k] = ck
        c1_poses_stored[k] = poses
    c1_poses_list = [c1_poses_stored["det"], c1_poses_stored["101"], c1_poses_stored["202"], c1_poses_stored["303"]]
    c1_scale = M44.scene_scales_044(c1_poses_stored["det"], nodes_by_comp)
    c1_spread, _ = M44.cross_solution_spread(c1_poses_list, c1_poses_stored["det"], nodes_by_comp, c1_scale)
    c1_tab = r44["diagnosis"]["table"]
    c1_recompute_diffs = {"mm": 0.0, "rel_pct": 0.0, "rot_deg": 0.0}
    for nm in all_nodes:
        c1_recompute_diffs["mm"] = max(c1_recompute_diffs["mm"], abs(c1_spread[nm]["center_spread_rms_m"] * 1000.0 - float(c1_tab[nm]["spread_c1_center_rms_mm"])))
        c1_recompute_diffs["rel_pct"] = max(c1_recompute_diffs["rel_pct"], abs(c1_spread[nm]["center_spread_rel_rms"] * 100.0 - float(c1_tab[nm]["spread_c1_center_rel_pct"])))
        c1_recompute_diffs["rot_deg"] = max(c1_recompute_diffs["rot_deg"], abs(c1_spread[nm]["rot_spread_rms_deg"] - float(c1_tab[nm]["spread_c1_rot_rms_deg"])))
    c1_spread_verify_ok = bool(all(ck["valid"] for ck in c1_csv_checks.values())
                               and max(c1_recompute_diffs.values()) < 1e-6)
    log(f"  stored C1 CSV sha checks: " + "; ".join(f"{k}:ok={v['valid']}" for k, v in c1_csv_checks.items()))
    log(f"  C1 spread recompute vs EXP-044 table max diffs: mm={c1_recompute_diffs['mm']:.3e} rel_pct={c1_recompute_diffs['rel_pct']:.3e} rot_deg={c1_recompute_diffs['rot_deg']:.3e} -> verify_ok={c1_spread_verify_ok}")

    # SBW spread from fresh poses
    sbw_run_map = {"det": res["runs"]["SBW_det"], "101": sbw_seed_recs[101], "202": sbw_seed_recs[202], "303": sbw_seed_recs[303]}
    sbw_poses_list = [sbw_run_map[k]["poses_final"] for k in ("det", "101", "202", "303")]
    sbw_ref = sbw_run_map["det"]["poses_final"]
    sbw_scale = M44.scene_scales_044(sbw_ref, nodes_by_comp)
    sbw_spread, _ = M44.cross_solution_spread(sbw_poses_list, sbw_ref, nodes_by_comp, sbw_scale)

    # ---------------- 6. Low-support dynamic groups + per-camera 4-run table ----------------
    log("\n[6] Low-support target groups (GT-free: per-camera obs <= Q1 per component per run) and per-camera 4-run table")
    low_support = {"per_run": {}, "per_component_det": {}, "primary_target_group": [], "det_target_group": []}
    # obs counts per run/comp from selection repro
    obs_by_run = {}
    for k in ("det", "101", "202", "303"):
        tag = "det" if k == "det" else f"seed{k}"
        obs_by_run[k] = {}
        for cid in (0, 1):
            obs_counts = sel_repro[f"{tag}_comp{cid}"]["obs_counts"]
            obs_by_run[k][cid] = obs_counts
            targets, info = low_support_from_obs(obs_counts, nodes_by_comp[cid])
            low_support["per_run"].setdefault(k, {})[f"comp{cid}"] = {
                "targets": targets, "q1": info["q1"], "median": info["median"],
                "obs": info["obs"],
                "targets_names_short": [x.replace(".png", "") for x in targets],
            }
    det_target_group = sorted([nm for cid in (0, 1) for nm in low_support["per_run"]["det"][f"comp{cid}"]["targets"]])
    union_target = sorted(set(nm for k in ("det", "101", "202", "303") for cid in (0, 1)
                              for nm in low_support["per_run"][k][f"comp{cid}"]["targets"]))
    identical_across_runs = bool(all(set(low_support["per_run"][k][f"comp{cid}"]["targets"]) ==
                                     set(low_support["per_run"]["det"][f"comp{cid}"]["targets"])
                                     for k in ("101", "202", "303") for cid in (0, 1)))
    low_support["det_target_group"] = det_target_group
    low_support["primary_target_group"] = union_target
    low_support["identical_across_runs"] = identical_across_runs
    for cid in (0, 1):
        low_support["per_component_det"][f"comp{cid}"] = low_support["per_run"]["det"][f"comp{cid}"]
    log(f"  dynamic obs<=Q1 targets det: comp0={[x.replace('.png','') for x in low_support['per_run']['det']['comp0']['targets']]} (Q1={low_support['per_run']['det']['comp0']['q1']:.1f}), comp1={[x.replace('.png','') for x in low_support['per_run']['det']['comp1']['targets']]} (Q1={low_support['per_run']['det']['comp1']['q1']:.1f}) | identical_across_runs={identical_across_runs} | primary={[x.replace('.png','') for x in union_target]}")
    for k in ("101", "202", "303"):
        log(f"    seed{k} targets: comp0={[x.replace('.png','') for x in low_support['per_run'][k]['comp0']['targets']]}, comp1={[x.replace('.png','') for x in low_support['per_run'][k]['comp1']['targets']]}")

    # C1 per-camera values per run; C1 spread from recomputed
    per_cam_table = {}
    for nm in all_nodes:
        cid = int([c for c in (0, 1) if nm in nodes_by_comp[c]][0])
        table = {
            "component": cid,
            "in_det_target_group": bool(nm in det_target_group),
            "in_primary_target_group": bool(nm in union_target),
            "low_support_per_run": {k: bool(nm in low_support["per_run"][k][f"comp{cid}"]["targets"]) for k in ("det", "101", "202", "303")},
            "obs": {k: int(obs_by_run[k][cid][nm]) for k in ("det", "101", "202", "303")},
            "c1": {
                "abs_mm": {k: float(c1_stored_per_cam[nm]["per_run"][k]["gt_abs_err_m"] * 1000.0) for k in ("det", "101", "202", "303")},
                "rel_pct": {k: float(c1_stored_per_cam[nm]["per_run"][k]["gt_rel_err"] * 100.0) for k in ("det", "101", "202", "303")},
                "rot_deg": {k: float(c1_stored_per_cam[nm]["per_run"][k]["gt_rot_err_deg"]) for k in ("det", "101", "202", "303")},
                "spread_center_rms_mm": float(c1_spread[nm]["center_spread_rms_m"] * 1000.0),
                "spread_center_rel_pct": float(c1_spread[nm]["center_spread_rel_rms"] * 100.0),
                "spread_rot_rms_deg": float(c1_spread[nm]["rot_spread_rms_deg"]),
            },
            "sbw": {
                "abs_mm": {k: float(sbw_run_map[k]["per_camera"][nm]["gt_abs_err_m"] * 1000.0) for k in ("det", "101", "202", "303")},
                "rel_pct": {k: float(sbw_run_map[k]["per_camera"][nm]["gt_rel_err"] * 100.0) for k in ("det", "101", "202", "303")},
                "rot_deg": {k: float(sbw_run_map[k]["per_camera"][nm]["gt_rot_err_deg"]) for k in ("det", "101", "202", "303")},
                "spread_center_rms_mm": float(sbw_spread[nm]["center_spread_rms_m"] * 1000.0),
                "spread_center_rel_pct": float(sbw_spread[nm]["center_spread_rel_rms"] * 100.0),
                "spread_rot_rms_deg": float(sbw_spread[nm]["rot_spread_rms_deg"]),
                "alpha": {k: float(sbw_run_map[k]["per_camera"][nm]["alpha"]) for k in ("det", "101", "202", "303")},
                "W_base": {k: float(sbw_run_map[k]["per_camera"][nm]["W_base"]) for k in ("det", "101", "202", "303")},
                "W_scaled": {k: float(sbw_run_map[k]["per_camera"][nm]["W_scaled"]) for k in ("det", "101", "202", "303")},
                "base_retained_weight_frac": {k: float(sbw_run_map[k]["per_camera"][nm]["base_retained_weight_frac"]) for k in ("det", "101", "202", "303")},
                "scaled_retained_weight_frac": {k: float(sbw_run_map[k]["per_camera"][nm]["scaled_retained_weight_frac"]) for k in ("det", "101", "202", "303")},
            },
        }
        for who in ("c1", "sbw"):
            table[who]["mean_abs_mm_4runs"] = float(np.mean(list(table[who]["abs_mm"].values())))
            table[who]["mean_rel_pct_4runs"] = float(np.mean(list(table[who]["rel_pct"].values())))
            table[who]["mean_rot_deg_4runs"] = float(np.mean(list(table[who]["rot_deg"].values())))
        table["ratio_sbw_over_c1"] = {
            "spread_center_rel": float(table["sbw"]["spread_center_rel_pct"] / table["c1"]["spread_center_rel_pct"]),
            "spread_center_mm": float(table["sbw"]["spread_center_rms_mm"] / table["c1"]["spread_center_rms_mm"]),
            "spread_rot": float(table["sbw"]["spread_rot_rms_deg"] / table["c1"]["spread_rot_rms_deg"]),
            "mean_gt_abs_4runs": float(table["sbw"]["mean_abs_mm_4runs"] / table["c1"]["mean_abs_mm_4runs"]),
            "mean_gt_rel_4runs": float(table["sbw"]["mean_rel_pct_4runs"] / table["c1"]["mean_rel_pct_4runs"]),
            "mean_gt_rot_4runs": float(table["sbw"]["mean_rot_deg_4runs"] / table["c1"]["mean_rot_deg_4runs"]),
        }
        per_cam_table[nm] = table
    res["per_camera_4run_table"] = per_cam_table

    def _agg_group(names, label):
        if not names:
            return {"n_cameras": 0, "cameras": []}
        sbw_rel = [per_cam_table[nm]["sbw"]["spread_center_rel_pct"] for nm in names]
        c1_rel = [per_cam_table[nm]["c1"]["spread_center_rel_pct"] for nm in names]
        sbw_mm = [per_cam_table[nm]["sbw"]["spread_center_rms_mm"] for nm in names]
        c1_mm = [per_cam_table[nm]["c1"]["spread_center_rms_mm"] for nm in names]
        sbw_rot = [per_cam_table[nm]["sbw"]["spread_rot_rms_deg"] for nm in names]
        c1_rot = [per_cam_table[nm]["c1"]["spread_rot_rms_deg"] for nm in names]
        sbw_gt = [per_cam_table[nm]["sbw"]["mean_abs_mm_4runs"] for nm in names]
        c1_gt = [per_cam_table[nm]["c1"]["mean_abs_mm_4runs"] for nm in names]
        sbw_gtrel = [per_cam_table[nm]["sbw"]["mean_rel_pct_4runs"] for nm in names]
        c1_gtrel = [per_cam_table[nm]["c1"]["mean_rel_pct_4runs"] for nm in names]
        a = {
            "group_name": label, "n_cameras": len(names), "cameras": list(names),
            "cameras_short": [x.replace(".png", "") for x in names],
            "sbw_mean_spread_rel_pct": float(np.mean(sbw_rel)), "c1_mean_spread_rel_pct": float(np.mean(c1_rel)),
            "spread_rel_ratio": float(np.mean(sbw_rel) / np.mean(c1_rel)),
            "sbw_mean_spread_center_rms_mm": float(np.mean(sbw_mm)), "c1_mean_spread_center_rms_mm": float(np.mean(c1_mm)),
            "spread_mm_ratio": float(np.mean(sbw_mm) / np.mean(c1_mm)),
            "sbw_mean_spread_rot_deg": float(np.mean(sbw_rot)), "c1_mean_spread_rot_deg": float(np.mean(c1_rot)),
            "spread_rot_ratio": float(np.mean(sbw_rot) / np.mean(c1_rot)),
            "sbw_mean_gt_abs_mm_4runs": float(np.mean(sbw_gt)), "c1_mean_gt_abs_mm_4runs": float(np.mean(c1_gt)),
            "gt_abs_ratio": float(np.mean(sbw_gt) / np.mean(c1_gt)),
            "sbw_mean_gt_rel_pct_4runs": float(np.mean(sbw_gtrel)), "c1_mean_gt_rel_pct_4runs": float(np.mean(c1_gtrel)),
            "gt_rel_ratio": float(np.mean(sbw_gtrel) / np.mean(c1_gtrel)),
            "n_cameras_spread_rel_improved": int(sum(1 for nm in names if per_cam_table[nm]["ratio_sbw_over_c1"]["spread_center_rel"] < 1.0)),
            "n_cameras_gt_abs_improved": int(sum(1 for nm in names if per_cam_table[nm]["ratio_sbw_over_c1"]["mean_gt_abs_4runs"] < 1.0)),
        }
        a["min_of_three_ratios"] = float(min(a["spread_rel_ratio"], a["spread_mm_ratio"], a["gt_abs_ratio"]))
        a["any_ratio_le_0.90"] = bool(a["min_of_three_ratios"] <= 0.90 + 1e-12)
        return a

    non_target = [nm for nm in all_nodes if nm not in union_target]
    group_names = {
        "primary_target_group": union_target,
        "det_target_group": det_target_group,
        "non_target_group": non_target,
        "all_19_cameras": all_nodes,
    }
    groups_agg = {g: _agg_group(names, g) for g, names in group_names.items()}
    low_support["groups"] = groups_agg
    res["low_support"] = low_support
    for g in ("primary_target_group", "det_target_group", "non_target_group", "all_19_cameras"):
        a = groups_agg[g]
        log(f"  GROUP {g} ({a['n_cameras']} cams): spread_rel SBW {a['sbw_mean_spread_rel_pct']:.4f}% vs C1 {a['c1_mean_spread_rel_pct']:.4f}% (ratio {a['spread_rel_ratio']:.3f}) | spread_mm {a['sbw_mean_spread_center_rms_mm']:.3f} vs {a['c1_mean_spread_center_rms_mm']:.3f} mm (ratio {a['spread_mm_ratio']:.3f}) | rot {a['sbw_mean_spread_rot_deg']:.4f} vs {a['c1_mean_spread_rot_deg']:.4f} deg (ratio {a['spread_rot_ratio']:.3f}) | GTabs4run {a['sbw_mean_gt_abs_mm_4runs']:.2f} vs {a['c1_mean_gt_abs_mm_4runs']:.2f} mm (ratio {a['gt_abs_ratio']:.3f}) | min3={a['min_of_three_ratios']:.3f} any<=0.90={a['any_ratio_le_0.90']}")
    log("  per-camera target table (T=obs<=Q1 det; SBW/C1 spread mm & GT abs mm, alpha det):")
    for nm in sorted(union_target, key=lambda n: (per_cam_table[n]["component"], n)):
        t = per_cam_table[nm]
        log(f"    T {nm.replace('.png',''):<24} c{t['component']} obs={t['obs']['det']} alpha={t['sbw']['alpha']['det']:.3f} spread {t['sbw']['spread_center_rms_mm']:.3f}/{t['c1']['spread_center_rms_mm']:.3f}mm (ratio {t['ratio_sbw_over_c1']['spread_center_mm']:.3f}) | GTabs4run {t['sbw']['mean_abs_mm_4runs']:.2f}/{t['c1']['mean_abs_mm_4runs']:.2f}mm (ratio {t['ratio_sbw_over_c1']['mean_gt_abs_4runs']:.3f}) | rel% {t['sbw']['spread_center_rel_pct']:.4f}/{t['c1']['spread_center_rel_pct']:.4f} | rot {t['sbw']['mean_rot_deg_4runs']:.3f}/{t['c1']['mean_rot_deg_4runs']:.3f}")

    res["spread"] = {
        "c1_recomputed_per_camera": {nm: {"center_spread_rms_mm": float(c1_spread[nm]["center_spread_rms_m"] * 1000.0),
                                           "center_spread_rel_pct": float(c1_spread[nm]["center_spread_rel_rms"] * 100.0),
                                           "rot_spread_rms_deg": float(c1_spread[nm]["rot_spread_rms_deg"]),
                                           "component": int(c1_spread[nm]["component"])} for nm in all_nodes},
        "sbw_per_camera": {nm: {"center_spread_rms_mm": float(sbw_spread[nm]["center_spread_rms_m"] * 1000.0),
                                 "center_spread_rel_pct": float(sbw_spread[nm]["center_spread_rel_rms"] * 100.0),
                                 "rot_spread_rms_deg": float(sbw_spread[nm]["rot_spread_rms_deg"]),
                                 "component": int(sbw_spread[nm]["component"])} for nm in all_nodes},
        "c1_csv_checks": c1_csv_checks,
        "c1_recompute_vs_exp044_max_abs_diffs": c1_recompute_diffs,
        "c1_spread_verify_ok": c1_spread_verify_ok,
        "c1_scene_scales_m": {str(k): float(v) for k, v in c1_scale.items()},
        "sbw_scene_scales_m": {str(k): float(v) for k, v in sbw_scale.items()},
        "definition": "EXP-044 cross_solution_spread: 4 solutions (det+seeds 101/202/303) aligned per component to each config's det via Umeyama Sim(3); spread relative to det scene RMS radius; GT-free",
    }

    # ---------------- 7. 3-seed summary + Horn hit detail ----------------
    log("\n[7] 3-seed summary (SBW vs stored C1 same seeds, mean±std ddof=0) and Horn hit differences")
    sbw_seed_vals, c1_seed_vals = [], []
    horn_hit_detail = {}
    run_pairs = [("det", res["runs"]["SBW_det"], stored_c1_det, "C1_v2_budget4800"),
                 ("101", sbw_seed_recs[101], stored_c1_seed[101], "seed_101_C1"),
                 ("202", sbw_seed_recs[202], stored_c1_seed[202], "seed_202_C1"),
                 ("303", sbw_seed_recs[303], stored_c1_seed[303], "seed_303_C1")]
    for k, rec_s, rec_c, c_tag in run_pairs:
        ms_s = rec_s["metric_summary"]; ms_c = rec_c["metric_summary"]
        cs_s = rec_s["centers_summary"]; cs_c = rec_c["centers_summary"]
        hits_by_scene = {}
        for sc in sorted(set(list(ms_s["per_gt_scene"].keys()) + list(ms_c["per_gt_scene"].keys()))):
            hs = ms_s["per_gt_scene"].get(sc, {}).get("hits_by_threshold", {})
            hc = ms_c["per_gt_scene"].get(sc, {}).get("hits_by_threshold", {})
            ths = sorted(set(list(hs.keys()) + list(hc.keys())), key=float)
            diffs = {}
            for th in ths:
                a = int(hc.get(th, 0)); b = int(hs.get(th, 0))
                if a != b:
                    diffs[th] = {"c1_hits": a, "sbw_hits": b, "delta": b - a}
            hits_by_scene[sc] = {
                "c1_hits_by_threshold": {th: int(hc.get(th, 0)) for th in ths},
                "sbw_hits_by_threshold": {th: int(hs.get(th, 0)) for th in ths},
                "changed_thresholds": diffs,
                "c1_beyond": int(ms_c["per_gt_scene"].get(sc, {}).get("hits_beyond_to_dec", 0)),
                "sbw_beyond": int(ms_s["per_gt_scene"].get(sc, {}).get("hits_beyond_to_dec", 0)),
            }
        horn_hit_detail[k] = {
            "c1_tag": c_tag,
            "c1_score": float(ms_c["score_percent"]), "sbw_score": float(ms_s["score_percent"]),
            "c1_mAA": float(ms_c["mAA_percent"]), "sbw_mAA": float(ms_s["mAA_percent"]),
            "c1_A": int(ms_c["A_over_52"][0]), "sbw_A": int(ms_s["A_over_52"][0]),
            "delta_A_hits": int(ms_s["A_over_52"][0] - ms_c["A_over_52"][0]),
            "delta_score_pp": float(ms_s["score_percent"] - ms_c["score_percent"]),
            "delta_mAA_pp": float(ms_s["mAA_percent"] - ms_c["mAA_percent"]),
            "per_scene": hits_by_scene,
            "interpretation_note": "Per EXP-047, +/-1 beyond-hit changes (1.9231pp) often arise from Horn RANSAC triplet/model-selection threshold crossings under sub-millimetre pose changes; continuous errors are primary.",
        }
        if k != "det":
            sd = int(k)
            sbw_seed_vals.append({
                "seed": sd, "tag": rec_s["tag"],
                "score_percent": float(ms_s["score_percent"]), "mAA_percent": float(ms_s["mAA_percent"]),
                "clusterness_percent": float(ms_s["clusterness_percent"]),
                "A_over_52": [int(ms_s["A_over_52"][0]), int(ms_s["A_over_52"][1])],
                "abs_median": float(cs_s["abs_median"]), "abs_rms": float(cs_s["abs_rms"]),
                "rel_median": float(cs_s["rel_median"]), "rel_rms": float(cs_s["rel_rms"]),
                "rotation_global_median_deg": float(rec_s["rotation_global_median_deg"]),
                "comp0_stages_nfev": [int(h["nfev"]) for h in rec_s["ba"]["comp0"]["stages"]],
                "comp1_stages_nfev": [int(h["nfev"]) for h in rec_s["ba"]["comp1"]["stages"]],
                "comp0_status": int(rec_s["ba"]["comp0"]["final_stage_status"]),
                "comp1_status": int(rec_s["ba"]["comp1"]["final_stage_status"]),
                "comp0_strict_status2_noncap": bool(rec_s["ba"]["comp0"]["final_stage_strict_status2_noncap"]),
                "comp1_strict_status2_noncap": bool(rec_s["ba"]["comp1"]["final_stage_strict_status2_noncap"]),
                "run_gate_ok": bool(sbw_seed_gates[sd]["run_gate_ok"]),
            })
            c1_seed_vals.append({
                "seed": sd,
                "score_percent": float(ms_c["score_percent"]), "mAA_percent": float(ms_c["mAA_percent"]),
                "clusterness_percent": float(ms_c["clusterness_percent"]),
                "A_over_52": [int(ms_c["A_over_52"][0]), int(ms_c["A_over_52"][1])],
                "abs_median": float(cs_c["abs_median"]), "abs_rms": float(cs_c["abs_rms"]),
                "rel_median": float(cs_c["rel_median"]), "rel_rms": float(cs_c["rel_rms"]),
                "rotation_global_median_deg": float(rec_c["rotation_global_median_deg"]),
                "comp0_stages_nfev": [int(h["nfev"]) for h in rec_c["ba"]["comp0"]["stages"]],
                "comp1_stages_nfev": [int(h["nfev"]) for h in rec_c["ba"]["comp1"]["stages"]],
                "comp0_status": int(rec_c["ba"]["comp0"]["final_stage_status"]),
                "comp1_status": int(rec_c["ba"]["comp1"]["final_stage_status"]),
            })
    res["horn_hit_detail"] = horn_hit_detail
    keys_stats = ["score_percent", "mAA_percent", "clusterness_percent", "abs_median", "abs_rms", "rel_median",
                  "rel_rms", "rotation_global_median_deg"]
    means = {}
    for k in keys_stats:
        bv = [x[k] for x in sbw_seed_vals]
        cv = [x[k] for x in c1_seed_vals]
        means[k] = {"SBW": _stats_list(bv), "C1": _stats_list(cv), "delta_mean": float(np.mean(bv) - np.mean(cv))}
    b_hits = [x["A_over_52"][0] for x in sbw_seed_vals]
    c_hits = [x["A_over_52"][0] for x in c1_seed_vals]
    means["A_hits_over_52"] = {"SBW": _stats_list(b_hits), "C1": _stats_list(c_hits), "delta_mean": float(np.mean(b_hits) - np.mean(c_hits))}
    per_seed = {}
    for i, sd in enumerate(SEEDS):
        b = sbw_seed_vals[i]; c = c1_seed_vals[i]
        per_seed[str(sd)] = {
            "SBW": b, "C1": c,
            "delta": {
                "score_pp": float(b["score_percent"] - c["score_percent"]),
                "mAA_pp": float(b["mAA_percent"] - c["mAA_percent"]),
                "rel_rms_pp": float((b["rel_rms"] - c["rel_rms"]) * 100.0),
                "abs_median_mm": float((b["abs_median"] - c["abs_median"]) * 1000.0),
                "abs_rms_mm": float((b["abs_rms"] - c["abs_rms"]) * 1000.0),
                "rel_median_pp": float((b["rel_median"] - c["rel_median"]) * 100.0),
                "rotation_median_deg": float(b["rotation_global_median_deg"] - c["rotation_global_median_deg"]),
                "delta_A_hits": int(b["A_over_52"][0] - c["A_over_52"][0]),
            },
        }
    res["seed_summary"] = {"SBW_per_seed": {str(x["seed"]): x for x in sbw_seed_vals},
                           "C1_stored_per_seed": {str(x["seed"]): x for x in c1_seed_vals},
                           "means": means, "per_seed": per_seed,
                           "C1_reference_constants": C1_3SEED_REF}
    log("  3-seed summary (mean±std ddof=0):")
    for k in keys_stats:
        b = means[k]["SBW"]; c = means[k]["C1"]
        if k in ("rel_rms", "rel_median"):
            fmt = lambda v: f"{v*100:.4f}%"
        elif k in ("abs_median", "abs_rms"):
            fmt = lambda v: f"{v*1000:.4f}mm"
        else:
            fmt = lambda v: f"{v:.4f}"
        log(f"    {k:<28}: SBW {fmt(b['mean'])}±{fmt(b['std'])} [{fmt(b['min'])}..{fmt(b['max'])}] | C1 {fmt(c['mean'])}±{fmt(c['std'])} [{fmt(c['min'])}..{fmt(c['max'])}] | delta {means[k]['delta_mean']:+.6f}")
    for sd in SEEDS:
        d = per_seed[str(sd)]; b = d["SBW"]; c = d["C1"]
        log(f"    seed{sd}: SBW score={b['score_percent']:.4f}% mAA={b['mAA_percent']:.4f}% A={b['A_over_52'][0]} relRMS={b['rel_rms']*100:.4f}% absMed={b['abs_median']*1000:.3f}mm stages={b['comp0_stages_nfev']}/{b['comp1_stages_nfev']} status={b['comp0_status']}/{b['comp1_status']} gate={b['run_gate_ok']} | vs C1: dScore={d['delta']['score_pp']:+.4f}pp dA={d['delta']['delta_A_hits']:+d} dmAA={d['delta']['mAA_pp']:+.4f}pp dRelRMS={d['delta']['rel_rms_pp']:+.4f}pp dAbsMed={d['delta']['abs_median_mm']:+.3f}mm")
    for k in ("det", "101", "202", "303"):
        hd = horn_hit_detail[k]
        changed = {sc: v["changed_thresholds"] for sc, v in hd["per_scene"].items() if v["changed_thresholds"]}
        log(f"    hits {k}: C1 A={hd['c1_A']} SBW A={hd['sbw_A']} deltaA={hd['delta_A_hits']:+d} dScore={hd['delta_score_pp']:+.4f}pp changed_thresholds={changed if changed else 'none'}")

    # ---------------- 8. Criteria / verdict ----------------
    log("\n[8] Pre-registered criteria / verdict")
    all_sbw_gates = [gate_sbw] + [sbw_seed_gates[sd] for sd in SEEDS]
    all_pair = [pcv_sbw["passed"]] + [res["pair_coverage_checks"][f"SBW_seed{sd}"]["passed"] for sd in SEEDS]
    all_jac_ok = True
    for rec in [rec_c1, res["runs"]["SBW_det"], sbw_seed_recs[101], sbw_seed_recs[202], sbw_seed_recs[303]]:
        for ck in ("comp0", "comp1"):
            jac = rec["ba"][ck].get("jacobian_checks") or []
            all_jac_ok = all_jac_ok and bool(jac and all(j.get("passed") for j in jac))
    run_gate_all_ok = bool(all(g["run_gate_ok"] for g in all_sbw_gates) and all(all_pair))
    sanity_repro_ok = bool(static_ok and flow_repro_ok and all_sel_ok and all_jac_ok
                           and c1_check["passed"] and gate_c1["run_gate_ok"]
                           and det_s3_check["passed"] and all_seed_s3_ok and c1_spread_verify_ok)
    cs_det = res["runs"]["SBW_det"]["centers_summary"]; ms_det = res["runs"]["SBW_det"]["metric_summary"]
    det_score = float(ms_det["score_percent"]); det_mAA = float(ms_det["mAA_percent"]); det_rel = float(cs_det["rel_rms"]); det_abs = float(cs_det["abs_rms"])
    det_metric_ge = bool(det_score >= C1_DET_REF["score_percent"] - 1e-12 and det_mAA >= C1_DET_REF["mAA_percent"] - 1e-12)
    det_rel_le = bool(det_rel <= C1_DET_REF["rel_rms"] + 1e-12)
    det_abs_le = bool(det_abs <= C1_DET_REF["abs_rms"] + 1e-12)
    mean_score = float(means["score_percent"]["SBW"]["mean"]); mean_maa = float(means["mAA_percent"]["SBW"]["mean"])
    mean_rel = float(means["rel_rms"]["SBW"]["mean"]); mean_abs = float(means["abs_rms"]["SBW"]["mean"])
    mean_score_gt = bool(mean_score > C1_3SEED_REF["score_percent_mean"] + 1e-9)
    mean_maa_gt = bool(mean_maa > C1_3SEED_REF["mAA_percent_mean"] + 1e-9)
    mean_rel_le = bool(mean_rel <= C1_3SEED_REF["rel_rms_mean"] + 1e-12)
    mean_abs_le = bool(mean_abs <= C1_3SEED_REF["abs_rms_mean"] + 1e-12)
    mean_metric_ge = bool(mean_score >= C1_3SEED_REF["score_percent_mean"] - 1e-9 and mean_maa >= C1_3SEED_REF["mAA_percent_mean"] - 1e-9)
    step_pp = 100.0 / 52.0
    per_seed_delta = {}
    any_seed_collapse = False
    any_seed_notably_lower = False
    for sd in SEEDS:
        d = per_seed[str(sd)]["delta"]
        coll = bool(d["score_pp"] < -2.0 * step_pp - 1e-9 or d["mAA_pp"] < -2.0 * step_pp - 1e-9)
        nl = bool(d["score_pp"] < -step_pp - 1e-9 or d["mAA_pp"] < -step_pp - 1e-9)
        per_seed_delta[str(sd)] = {"delta_score_pp": d["score_pp"], "delta_mAA_pp": d["mAA_pp"],
                                    "delta_A_hits": d["delta_A_hits"],
                                    "collapse_2hits": coll, "notably_lower_1hit": nl}
        any_seed_collapse = any_seed_collapse or coll
        any_seed_notably_lower = any_seed_notably_lower or nl
    no_seed_collapse = not any_seed_collapse
    prim = groups_agg["primary_target_group"]
    target_min_ratio = float(prim["min_of_three_ratios"])
    target_ok = bool(prim["any_ratio_le_0.90"])
    det_metric_worse = bool(det_score < C1_DET_REF["score_percent"] - 1e-9 or det_mAA < C1_DET_REF["mAA_percent"] - 1e-9)
    det_rel_worse_material = bool(det_rel > C1_DET_REF["rel_rms"] * 1.02 + 1e-12)
    det_abs_worse_material = bool(det_abs > C1_DET_REF["abs_rms"] * 1.02 + 1e-12)
    joint_mean_deterioration = bool(((mean_score < C1_3SEED_REF["score_percent_mean"] - 1e-9) or (mean_maa < C1_3SEED_REF["mAA_percent_mean"] - 1e-9))
                                    and ((mean_rel > C1_3SEED_REF["rel_rms_mean"] + 1e-12) or (mean_abs > C1_3SEED_REF["abs_rms_mean"] + 1e-12)))
    strong_positive = bool(sanity_repro_ok and run_gate_all_ok and det_metric_ge and det_rel_le
                           and mean_score_gt and mean_maa_gt and mean_rel_le
                           and target_ok and no_seed_collapse)
    negative = bool((not sanity_repro_ok) or (not run_gate_all_ok) or any_seed_collapse
                    or det_metric_worse or det_rel_worse_material or det_abs_worse_material
                    or joint_mean_deterioration)
    partial_parts = {
        "det_metric_ge_and_relRMS_lt_C1": bool(det_metric_ge and det_rel < C1_DET_REF["rel_rms"] - 1e-12),
        "det_metric_ge_and_absRMS_lt_C1": bool(det_metric_ge and det_abs < C1_DET_REF["abs_rms"] - 1e-12),
        "mean_metric_ge_and_relRMS_lt_C1": bool(mean_metric_ge and mean_rel < C1_3SEED_REF["rel_rms_mean"] - 1e-12),
        "target_group_ratio_le_0.90": bool(target_ok),
    }
    partial_positive = bool(sanity_repro_ok and run_gate_all_ok and (not strong_positive) and (not negative)
                            and any(partial_parts.values()))
    if strong_positive:
        verdict = "strong_positive"; classification = "strong_positive"
    elif negative:
        verdict = "negative"; classification = "negative"
    elif partial_positive:
        verdict = "partial_positive"; classification = "partial_positive"
    else:
        verdict = "negative"; classification = "negative"
    criteria = {
        "static_sanity_passed": bool(static_ok),
        "flow_reproduction_ok": bool(flow_repro_ok),
        "selection_reproduction_all_ok": bool(all_sel_ok),
        "all_runs_all_stage_jacobian_fd_passed": bool(all_jac_ok),
        "det_c1_repro_passed": bool(c1_check["passed"]),
        "det_c1_run_gate_ok": bool(gate_c1["run_gate_ok"]),
        "det_s3_repro_passed": bool(det_s3_check["passed"]),
        "seed_s3_repro_passed": bool(all_seed_s3_ok),
        "c1_spread_verify_ok": bool(c1_spread_verify_ok),
        "sanity_repro_ok": bool(sanity_repro_ok),
        "run_gate_each": {t: {"run_gate_ok": bool(g["run_gate_ok"]), "convergence_ok": bool(g["convergence_ok"]),
                              "coverage_ok": bool(g["coverage_ok"]), "pair_coverage_ok": bool(p),
                              "coverage_reasons": g["coverage"]["reasons"]}
                          for t, g, p in zip(["SBW_det", "SBW_seed101", "SBW_seed202", "SBW_seed303"],
                                             all_sbw_gates, all_pair)},
        "run_gate_all_ok": bool(run_gate_all_ok),
        "coverage_ok_all_runs": bool(all(g["coverage_ok"] for g in all_sbw_gates)),
        "convergence_ok_all_runs": bool(all(g["convergence_ok"] for g in all_sbw_gates)),
        "sbw_det_score_percent": det_score, "sbw_det_mAA_percent": det_mAA,
        "sbw_det_rel_rms": det_rel, "sbw_det_abs_rms": det_abs, "sbw_det_abs_median": float(cs_det["abs_median"]),
        "C1_det_score_percent": C1_DET_REF["score_percent"], "C1_det_mAA_percent": C1_DET_REF["mAA_percent"],
        "C1_det_rel_rms": C1_DET_REF["rel_rms"], "C1_det_abs_rms": C1_DET_REF["abs_rms"],
        "det_metric_ge_C1": det_metric_ge, "det_relRMS_le_C1": det_rel_le, "det_absRMS_le_C1": det_abs_le,
        "mean_score_SBW": mean_score, "mean_score_C1": C1_3SEED_REF["score_percent_mean"],
        "mean_mAA_SBW": mean_maa, "mean_mAA_C1": C1_3SEED_REF["mAA_percent_mean"],
        "mean_relRMS_SBW": mean_rel, "mean_relRMS_C1": C1_3SEED_REF["rel_rms_mean"],
        "mean_absRMS_SBW": mean_abs, "mean_absRMS_C1": C1_3SEED_REF["abs_rms_mean"],
        "mean_score_strictly_gt_C1": mean_score_gt, "mean_mAA_strictly_gt_C1": mean_maa_gt,
        "mean_relRMS_le_C1": mean_rel_le, "mean_absRMS_le_C1": mean_abs_le,
        "per_seed_delta": per_seed_delta,
        "no_seed_collapse_2hits": bool(no_seed_collapse),
        "any_seed_collapse_2hits": bool(any_seed_collapse),
        "any_seed_notably_lower_1hit": bool(any_seed_notably_lower),
        "det_metric_worse": det_metric_worse,
        "det_relRMS_worse_material": det_rel_worse_material,
        "det_absRMS_worse_material": det_abs_worse_material,
        "joint_mean_deterioration": joint_mean_deterioration,
        "low_support_group": prim,
        "target_min_of_three_ratios": target_min_ratio,
        "target_group_any_ratio_le_0.90": target_ok,
        "strong_positive": bool(strong_positive),
        "partial_positive": bool(partial_positive),
        "partial_positive_parts": partial_parts,
        "negative": bool(negative),
        "overall_verdict": verdict, "classification": classification,
        "best_configuration_note": ("SBW becomes deterministic main candidate only if strong_positive=True; "
                                    "otherwise EXP-041 C1_v2_budget4800 remains best deterministic main configuration."),
        "no_posthoc_tuning": True,
    }
    res["criteria"] = criteria
    log(f"  sanity/repro: static={static_ok} flow={flow_repro_ok} sel={all_sel_ok} jac={all_jac_ok} C1repro={c1_check['passed']} C1gate={gate_c1['run_gate_ok']} detS3={det_s3_check['passed']} seedS3={all_seed_s3_ok} c1spread={c1_spread_verify_ok} -> sanity_repro_ok={sanity_repro_ok}")
    log(f"  SBW gates: " + "; ".join(f"{t}:gate={g['run_gate_ok']},conv={g['convergence_ok']},cov={g['coverage_ok']},pair={p}" for t, g, p in zip(["SBW_det", "SBW_seed101", "SBW_seed202", "SBW_seed303"], all_sbw_gates, all_pair)) + f" -> run_gate_all_ok={run_gate_all_ok}")
    log(f"  det SBW: score {det_score:.4f}% (C1 {C1_DET_REF['score_percent']:.4f}%) mAA {det_mAA:.4f}% (C1 {C1_DET_REF['mAA_percent']:.4f}%) relRMS {det_rel*100:.4f}% (C1 {C1_DET_REF['rel_rms']*100:.4f}%) | metric_ge={det_metric_ge} relRMS_le={det_rel_le}")
    log(f"  3-seed mean SBW: score {mean_score:.4f}% (C1 {C1_3SEED_REF['score_percent_mean']:.4f}%, > {mean_score_gt}) | mAA {mean_maa:.4f}% (C1 {C1_3SEED_REF['mAA_percent_mean']:.4f}%, > {mean_maa_gt}) | relRMS {mean_rel*100:.4f}% (C1 {C1_3SEED_REF['rel_rms_mean']*100:.4f}%, <= {mean_rel_le}) | absRMS {mean_abs*1000:.4f}mm (C1 {C1_3SEED_REF['abs_rms_mean']*1000:.4f}mm, <= {mean_abs_le})")
    log(f"  per-seed deltas: " + "; ".join(f"seed{sd}:dScore={v['delta_score_pp']:+.4f}pp,dA={v['delta_A_hits']:+d},dmAA={v['delta_mAA_pp']:+.4f}pp,collapse={v['collapse_2hits']}" for sd, v in per_seed_delta.items()) + f" -> no_seed_collapse={no_seed_collapse}")
    log(f"  low-support primary target group: min3_ratio={target_min_ratio:.4f} any<=0.90={target_ok} (spread_rel={prim['spread_rel_ratio']:.3f}, spread_mm={prim['spread_mm_ratio']:.3f}, gt_abs={prim['gt_abs_ratio']:.3f}, rot={prim['spread_rot_ratio']:.3f})")
    log(f"  negative flags: sanity_fail={not sanity_repro_ok} gate_fail={not run_gate_all_ok} collapse={any_seed_collapse} det_metric_worse={det_metric_worse} det_rel_worse={det_rel_worse_material} det_abs_worse={det_abs_worse_material} joint_mean_deterioration={joint_mean_deterioration}")
    log(f"  VERDICT: strong_positive={strong_positive} partial_positive={partial_positive} negative={negative} -> overall_verdict={verdict} classification={classification}")

    res["comparisons"] = {
        "EXP-041_C1_det_ref": C1_DET_REF, "EXP-041_C1_3seed_ref": C1_3SEED_REF,
        "EXP-044_A_3seed_ref": EXP044_A_3SEED_REF, "EXP-046_B_3seed_ref": EXP046_B_3SEED_REF,
        "EXP-047_B2_3seed_ref": EXP047_B2_3SEED_REF, "EXP-038_4seed_ref": EXP038_4SEED_REF,
        "COLMAP_pinhole": COLMAP_PINHOLE_REF, "COLMAP_simple_radial": COLMAP_RADIAL_REF,
        "SBW_det_gap_to_colmap_radial_pp": [float(COLMAP_RADIAL_REF["score_percent"] - det_score),
                                            float(COLMAP_RADIAL_REF["mAA_percent"] - det_mAA)],
        "SBW_3seed_gap_to_colmap_radial_pp": [float(COLMAP_RADIAL_REF["score_percent"] - mean_score),
                                              float(COLMAP_RADIAL_REF["mAA_percent"] - mean_maa)],
    }

    # ---------------- 9. summary CSV ----------------
    csv_rows = []
    csv_rows.append(res["run_compact"]["C1_det_repro"])
    for t in ("SBW_det", "SBW_seed101", "SBW_seed202", "SBW_seed303"):
        csv_rows.append(res["run_compact"][t])
    write_summary_csv_048(OUT_SUMMARY_CSV, csv_rows)
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)
    log(f"\n[9] Summary CSV written: {os.path.basename(OUT_SUMMARY_CSV)} ({len(csv_rows)} rows)")

    # ---------------- 10. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-048_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
        "note": "Protected source/data/learning files (including EXPERIMENT_LOG.md, untouched by script) and EXP-033..047 artifacts are read-only checks; EXP-048 files are excluded (log appended after script by session).",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    prereg_sha_end = sha256_file(OUT_PREREG)
    res["meta"]["preregistration_sha256_at_end"] = prereg_sha_end
    res["meta"]["preregistration_unchanged"] = bool(prereg_sha_end == prereg_sha_start)
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["meta"]["script_unchanged"] = bool(res["meta"]["script_sha256_at_end"] == script_sha_start)
    res["ok"] = True

    log("\n[10] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added'][:5]} removed={integrity['removed'][:5]} changed={integrity['changed'][:5]}")
    log(f"  prereg unchanged={res['meta']['preregistration_unchanged']} script unchanged={res['meta']['script_unchanged']} ok={res['ok']}")
    log("\n[11] Done. Results JSON: work/experiments/EXP-048_results.json")

    # Remove large/non-serializable references before writing JSON
    # (poses_final etc. are numpy arrays and handled by M37.sanitize)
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
