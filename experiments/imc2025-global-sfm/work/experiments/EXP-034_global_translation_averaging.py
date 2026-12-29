#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-034: Global SfM stage C -- relative translation directions, translation averaging
(linear spectral initialization + robust nonlinear refinement) and camera-center recovery
on top of the EXP-033 ETs Stage A/B (relative pose + SO(3) rotation averaging) results.

Scope / conventions (identical to EXP-033):
  X_cam_i = R_i X_world + t_i        (world -> camera rotation, t_i; camera center c_i = -R_i^T t_i)
  canonical pair (a, b), a < b: findEssentialMat(p_a, p_b) + recoverPose -> (R_ab, t_ab) with
      X_cam_b = R_ab X_cam_a + t_ab,  R_ab = R_b R_a^T,  t_ab = t_b - R_ab t_a = -R_b (c_b - c_a)
  => world-frame unit direction  d_ab = -R_b^T t_ab  is parallel to (c_b - c_a)  [oriented].
  Camera pose output: R_i from RA, t_i = -R_i c_i (verified against c_i = -R_i^T t_i).

Algorithm (fixed before the clean run; see PRE_REG written to EXP-034_preregistration.json):
  1. Re-run EXP-033 ETs primary Stage A (recon_pinhole K with legality gate/fallback) and Stage B
     (rotation averaging) read-only on existing ETs keypoints/matches; verify identical RA result
     against work/experiments/EXP-033_results.json (median global rotation error ~1.481 deg).
  2. Stage C edge set (GT-free, same as EXP-033): reliable Stage-A edges with post-RA rotation
     residual < 5 deg; connected components; iterative degree<=1 pruning (2-core) for comps >= 3 nodes.
  3. Per component: root = max weighted-degree node (tie lexicographic), c_root = 0.
     Linear spectral init: minimize sum_e w_e ||(I - d_e d_e^T)(c_b - c_a)||^2,
       w_e = n_valid / median(n_valid), via smallest eigenvector of reduced L; RMS radius = 1.
     The spectral objective is invariant to the sign of (c_b - c_a), so the global eigenvector sign
     is resolved GT-free by maximizing sum_e w_e dot(unit(c_b - c_a), d_e) (flip if negative).
     Robust nonlinear refinement: variables = all non-root centers (3(n-1)); inside residual C is
     normalized to RMS radius 1 (scale gauge; residual itself is scale invariant).
       r_e = sqrt(w_e) * (unit(c_b - c_a) - d_e) in R^3, unit = 0 guard if ||c_b-c_a|| <= 1e-12
       (a collapsed pair then gives residual norm 1, penalizing collapse instead of rewarding it).
     scipy.optimize.least_squares(method='trf', loss='soft_l1', f_scale=0.05 rad, max_nfev=200,
       xtol=ftol=gtol=1e-10), initialized at the linear solution.
       ||unit - d|| = 2 sin(theta/2) ~ theta (rad) for small angular error; f_scale = 0.05 rad is
       the same robust scale used for rotation averaging. No loss/weight grid search.
  4. Submission / scene labels (GT-free): each finalized 2-core component = one user scene
     ("cluster{component_id}"); images without centers = "outliers" with NaN R,t.
     R_i = RA rotation, t_i = -R_i c_i.
  5. Evaluation (GT only here): per GT scene Umeyama similarity alignment -> absolute center errors,
     relative-to-GT-scene-RMS errors (median and RMS), metric.py score/mAA/clusterness via temporary
     filtered ETs GT/threshold files in EXP-034_tmp (cleaned), plus per-scene metric-style Horn analog.
     Oracle / noise-floor diagnostics (GT directions -> solver exactness; noisy GT directions 1/2/3 deg)
     quantify the direction-only bottleneck. These diagnostics never feed the algorithm.
  6. Optional stairs hard-control: re-run Stage A+RA only (same EXP-033 settings); report failure and
     that Stage C trigger (<10 deg) is not met.

Outputs: work/experiments/EXP-034_preregistration.json, EXP-034_results.json, EXP-034_analysis.log,
         EXP-034_pairs.csv, EXP-034_submission.csv, EXP-034_submission_linear.csv (report separate).
Pure CPU, 4 threads. Read-only on work/featureout, data, core code, EXP-033 artifacts, protected files.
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
import threading
import shutil
import traceback
import importlib.util
from collections import defaultdict, OrderedDict
from datetime import datetime, timezone

import numpy as np
import cv2
import h5py
from scipy.optimize import least_squares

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

# ---------------------------------------------------------------------------
# Paths & fixed configuration (pre-registered)
# ---------------------------------------------------------------------------
SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")
TMP_DIR = os.path.join(EXP_DIR, "EXP-034_tmp")
DATA_ROOT = os.path.join(ROOT, "data")
FEATUREOUT = os.path.join(ROOT, "work", "featureout")
E33_PATH = os.path.join(EXP_DIR, "EXP-033_rotation_averaging.py")
E33_JSON_PATH = os.path.join(EXP_DIR, "EXP-033_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-034_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-034_analysis.log")
OUT_CSV = os.path.join(EXP_DIR, "EXP-034_pairs.csv")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-034_preregistration.json")
OUT_SUB_NL = os.path.join(EXP_DIR, "EXP-034_submission.csv")
OUT_SUB_LIN = os.path.join(EXP_DIR, "EXP-034_submission_linear.csv")

SEED = 20261222
STAGE_C_RESID_THRESH_DEG = 5.0      # same rotation-consistency edge threshold as EXP-033 Stage C
TA_LOSS = "soft_l1"
TA_F_SCALE_RAD = 0.05               # same robust scale as RA (radians; chordal dir residual ~ angle)
TA_MAX_NFEV = 200
TA_XTOL = 1e-10
TA_FTOL = 1e-10
TA_GTOL = 1e-10
STAGE_C_TRIGGER_ROT_MEDIAN_DEG = 10.0
EXP033_RA_MEDIAN_STORED_DEG = 1.4810008090777305
EXP033_RA_MEDIAN_TOL_DEG = 0.05
NOISE_SIGMAS_DEG = [1.0, 2.0, 3.0]
NOISE_TRIALS = 5

PRE_REG = {
    "experiment_id": "EXP-034",
    "title": "Global SfM stage C: translation direction estimation, translation averaging (linear spectral init + robust nonlinear refinement), camera-center recovery",
    "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": "GT labels (data/train_labels.csv) are used ONLY for evaluation, category statistics, coordinate-convention validation and oracle/noise-floor diagnostics. GT never participates in edge selection, weights, initialization, optimization, component labels or threshold/loss selection.",
    "hypotheses": {
        "H1_center_accuracy": "Robust nonlinear translation averaging (soft_l1 on oriented unit-direction residuals) reduces the overall camera-center error relative to the EXP-033 linear spectral translation averaging, especially where linear projection residuals are biased by high-weight noisy relative-translation directions.",
        "H2_metric": "Improved center accuracy may unlock some ETs metric threshold hits (non-zero mAA/score), but because kept-edge world direction errors are ~2-3 deg while ETs thresholds 0.008-0.04 m correspond to ~0.2-1% of scene RMS, metric-level parity with COLMAP is NOT expected from pairwise direction-only TA.",
    },
    "reuse_stage_a_b": {
        "script_reference": "work/experiments/EXP-033_rotation_averaging.py (imported read-only; sys.dont_write_bytecode=True)",
        "K": "ETs primary recon_pinhole from featureout/ETs/colmap_rec_aliked/0 cameras.bin with legality gate and DB-prior fallback (identical to EXP-033)",
        "stage_a": "identical EXP-033 primary: raw>=15, 5-point E RANSAC prob=.999, threshold=4/sqrt(f1*f2), maxIters=1000, seed=20261222; recoverPose cheirality; reliable edge nE>=30 & nE/raw>=0.5 & nvalid/nE>=0.8",
        "stage_b": "identical EXP-033: per connected component root=max weighted degree R_root=I; Kruskal max spanning tree init; residual sqrt(nvalid/median)*Log(R_j^T R_ij R_i); least_squares trf soft_l1 f_scale=0.05 rad max_nfev=200; root-gauge rotations compared to EXP-033_results.json",
        "ra_reproduction_tolerance_deg": EXP033_RA_MEDIAN_TOL_DEG,
    },
    "coordinate_convention": {
        "pose": "X_cam_i = R_i X_world + t_i; camera center c_i = -R_i^T t_i; inverse t_i = -R_i c_i",
        "relative_pose": "for canonical (a,b) a<b: X_cam_b = R_ab X_cam_a + t_ab, R_ab = R_b R_a^T, t_ab = t_b - R_ab t_a = -R_b(c_b - c_a)",
        "world_direction": "d_ab = -R_b^T t_ab (unit) is directed parallel to c_b - c_a",
        "sanity": "synthetic multi-camera 3D E/recoverPose direction test + pose roundtrip; synthetic exact TA recovery; synthetic TA with one low-weight outlier edge; RA reproduction check",
    },
    "stage_c": {
        "edge_filter_gt_free": "reliable Stage-A edges with post-RA rotation residual < 5.0 deg; connected components; iterative degree<=1 pruning (2-core) while >=3 nodes; components with <3 nodes / no edges get no centers",
        "weights": "w_e = n_valid / median_component(n_valid) (same as EXP-033 Stage C / RA)",
        "gauge_root": "root = max weighted-degree node (tie lexicographic), c_root = 0; RMS radius of component centers normalized to 1",
        "linear_init": "minimize sum_e w_e ||(I - d_e d_e^T)(c_b - c_a)||^2 via smallest eigenvector of reduced L (same as EXP-033 Stage C); resolve global eigenvector sign GT-free by maximizing sum_e w_e dot(unit(c_b-c_a), d_e) (flip all centers if negative)",
        "nonlinear_refinement": {
            "parameters": "all non-root camera centers (3(n-1)); root=0; C normalized to RMS radius 1 inside residual (scale gauge)",
            "residual_per_edge": "r_e = sqrt(w_e) * (unit(c_b - c_a) - d_e) in R^3; unit=0 if ||c_b-c_a||<=1e-12 (collapse residual norm 1, penalized)",
            "optimizer": {"method": "trf", "loss": TA_LOSS, "f_scale_rad": TA_F_SCALE_RAD, "max_nfev": TA_MAX_NFEV, "xtol": TA_XTOL, "ftol": TA_FTOL, "gtol": TA_GTOL, "init": "linear spectral solution"},
            "note": "||unit-d|| = 2 sin(theta/2) ~ theta near 0; fixed loss/scale/weights, no grid search",
        },
        "scene_labels_and_submission": "each finalized 2-core component -> user scene 'cluster{component_id}' (GT-free); images without centers -> user scene 'outliers' with NaN R,t; pose R_i=RA rotation, t_i=-R_i c_i",
        "metric": "third_party/metric.py score(gt_csv,user_csv,thresholds_csv,inl_cf=0,strict_cf=-1,combo_mode=harmonic default,skip_top_thresholds=2,to_dec=3) on temporary filtered ETs GT/threshold files in EXP-034_tmp; cross-checked against explicit breakdown using metric.py helpers; temp files cleaned",
    },
    "evaluation": {
        "center_error": "per GT scene Umeyama similarity alignment of estimated centers to GT centers c_gt=-R_gt^T t_gt; stats of absolute error and error/GT-scene-RMS (about centroid); rel_median = median(err/RMS), rel_rms = sqrt(mean((err/RMS)^2)); EXP-033 Stage C 'relative RMS' numbers 3.0%/13.1% correspond to rel_median; overall combines the 19 estimated non-outlier images (per-scene aligned)",
        "metric_detail": "full metric.score score/mAA/clusterness + per-scene Horn register_by_Horn/mAA_on_cameras analog and threshold hit counts",
        "comparators": "EXP-033 Stage C linear spectral (reproduced here), COLMAP pinhole baseline EXP-001 (score 42.42%, mAA 26.92%, clusterness 100%), radial references EXP-023/025 (not rerun)",
        "oracle_noise_diagnostics_eval_only": "solve same linear/nonlinear pipeline with GT directions (solver exactness); noisy GT directions sigma=1/2/3 deg, 5 trials, seed 20261222 (direction-noise floor); real kept-edge aligned world direction errors after RA",
    },
    "criteria": {
        "sanity_and_ra": "all coordinate/TA sanity checks pass AND recomputed RA overall median global rotation error within 0.05 deg of EXP-033 stored 1.4810 deg AND root-gauge rotations match EXP-033 stored to 1e-6",
        "center_overall_significant": "vs linear init on the 19 estimated non-outlier images (per-scene Umeyama aligned): overall median absolute center error reduction >= 20% AND overall RMS absolute center error reduction >= 20%",
        "scene_guard": "no GT scene's relative-median center error worsens by > 25% vs linear init",
        "metric_nonzero": "metric.score ETs-only score > 0 AND mAA > 0 AND clusterness >= linear-init clusterness (100%)",
        "positive": "sanity_and_ra AND scene_guard AND (center_overall_significant OR metric_nonzero)",
        "partial": "sanity_and_ra AND scene_guard AND (some improvement without meeting positive thresholds)",
        "negative": "otherwise; report honestly; no threshold/result tuning; metric-level parity with COLMAP not required for positive because task allows either center improvement or non-zero mAA",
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


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (str, int)) or obj is None:
        return obj
    return str(obj)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize(obj), f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------------------
# Protected/read-only snapshot (includes EXP-033 artifacts and __pycache__ check)
# ---------------------------------------------------------------------------
BASE_PROTECTED = [
    "work/featureout",
    "data",
    "run_local.py",
    "third_party",
    "learning/notes",
    "learning/PROGRESS.md",
    "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]
EXTRA_READONLY = [
    "work/experiments/EXP-033_rotation_averaging.py",
    "work/experiments/EXP-033_results.json",
    "work/experiments/EXP-033_report.md",
    "work/experiments/EXP-033_pairs.csv",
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
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "sha256": sha256_file(fp),
            }
    return snap


def compare_snapshots(before, after):
    kb, ka = set(before.keys()), set(after.keys())
    changed = []
    for k in sorted(kb & ka):
        if before[k] != after[k]:
            fields = [f for f in ("size", "mtime_ns", "sha256") if before[k].get(f) != after[k].get(f)]
            changed.append({"path": k, "fields": fields})
    return {
        "n_files_before": len(kb), "n_files_after": len(ka),
        "added": sorted(ka - kb), "removed": sorted(kb - ka), "changed": changed,
        "all_unchanged": bool(ka == kb and not changed),
    }


# ---------------------------------------------------------------------------
# Translation-averaging core (new in EXP-034)
# ---------------------------------------------------------------------------
def unit_rows(v):
    v = np.asarray(v, dtype=np.float64)
    nv = np.linalg.norm(v, axis=1)
    out = np.zeros_like(v)
    good = nv > 1e-12
    out[good] = v[good] / nv[good, None]
    return out, nv


def edge_angles_deg(C, ia, ib, d_arr):
    v = C[ib] - C[ia]
    nv = np.linalg.norm(v, axis=1)
    ang = np.full(len(v), 90.0, dtype=np.float64)
    good = nv > 1e-12
    if np.any(good):
        u = v[good] / nv[good, None]
        dot = np.sum(u * d_arr[good], axis=1)
        ang[good] = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    return ang


def ta_linear_component(nodes, specs, d_arr, w_raw):
    """Linear spectral translation averaging (same algebraic objective as EXP-033 Stage C) +
    GT-free global eigenvector sign resolution using oriented directions."""
    t0 = time.perf_counter()
    nodes = list(nodes)
    n = len(nodes)
    n_idx = {nm: i for i, nm in enumerate(nodes)}
    wdeg = {nm: 0.0 for nm in nodes}
    for sp, w in zip(specs, w_raw):
        wdeg[sp["a"]] += float(w)
        wdeg[sp["b"]] += float(w)
    root = sorted(nodes, key=lambda nm: (-wdeg[nm], str(nm)))[0]
    free = [nm for nm in nodes if nm != root]
    f_idx = {nm: i for i, nm in enumerate(free)}
    w_raw = np.asarray(w_raw, dtype=np.float64)
    med_w = float(np.median(w_raw)) if w_raw.size else 1.0
    med_w = med_w if med_w > 0 else 1.0
    w_norm = w_raw / med_w
    nf = len(free)
    dim = 3 * nf
    L = np.zeros((dim, dim), dtype=np.float64)
    for sp, d, w in zip(specs, d_arr, w_norm):
        P = np.eye(3) - np.outer(d, d)
        a, b = sp["a"], sp["b"]
        ib = [f_idx[b] * 3 + k for k in range(3)] if b in f_idx else None
        ia = [f_idx[a] * 3 + k for k in range(3)] if a in f_idx else None
        if ib is not None:
            L[np.ix_(ib, ib)] += w * P
        if ia is not None:
            L[np.ix_(ia, ia)] += w * P
        if ib is not None and ia is not None:
            L[np.ix_(ib, ia)] -= w * P
            L[np.ix_(ia, ib)] -= w * P
    evals, evecs = np.linalg.eigh(L)
    v = evecs[:, 0]
    C = np.zeros((n, 3), dtype=np.float64)
    for i, nm in enumerate(free):
        C[n_idx[nm]] = v[i * 3:(i + 1) * 3]
    rms = float(np.sqrt(np.mean(np.sum(C * C, axis=1))))
    C = C / max(rms, 1e-12)
    # GT-free oriented sign canonicalization
    ia = np.array([n_idx[sp["a"]] for sp in specs], dtype=np.int64)
    ib = np.array([n_idx[sp["b"]] for sp in specs], dtype=np.int64)
    u, nv = unit_rows(C[ib] - C[ia])
    cosines = np.sum(u * d_arr, axis=1)
    score_before = float(np.sum(w_norm * cosines) / np.sum(w_norm))
    sign_flipped = False
    if score_before < 0.0:
        C = -C
        sign_flipped = True
        cosines = -cosines
    score_after = float(np.sum(w_norm * cosines) / np.sum(w_norm))
    angs = edge_angles_deg(C, ia, ib, d_arr)
    # algebraic cost at solution
    vv = C[ib] - C[ia]
    proj = vv - np.sum(vv * d_arr, axis=1, keepdims=True) * d_arr
    alg_cost = float(np.sum(w_norm[:, None] * proj * proj))
    return {
        "C": C, "root": root, "nodes": nodes, "n_idx": n_idx, "w_norm": w_norm,
        "median_weight_raw": med_w, "smallest_eigenvalues": [float(x) for x in evals[:3]],
        "eigen_gap_1_0": float(evals[1] - evals[0]) if len(evals) > 1 else None,
        "sign_flipped_by_oriented_score": bool(sign_flipped),
        "oriented_cosine_weighted_before": score_before,
        "oriented_cosine_weighted_after": score_after,
        "edge_dir_residual_deg": angs,
        "edge_dir_residual_stats_deg": E33.stats(angs.tolist()),
        "algebraic_projection_cost": alg_cost,
        "time_s": float(time.perf_counter() - t0),
    }


def ta_nonlinear_component(nodes, specs, d_arr, w_norm, C_init, root):
    """Robust nonlinear refinement of camera centers with oriented unit-direction residuals."""
    t0 = time.perf_counter()
    nodes = list(nodes)
    n = len(nodes)
    n_idx = {nm: i for i, nm in enumerate(nodes)}
    free = [nm for nm in nodes if nm != root]
    free_idx = [n_idx[nm] for nm in free]
    ia = np.array([n_idx[sp["a"]] for sp in specs], dtype=np.int64)
    ib = np.array([n_idx[sp["b"]] for sp in specs], dtype=np.int64)
    sqrt_w = np.sqrt(np.asarray(w_norm, dtype=np.float64))
    root_idx = n_idx[root]

    def make_C(x):
        C = np.zeros((n, 3), dtype=np.float64)
        if len(free) > 0:
            C[free_idx] = x.reshape(-1, 3)
        rms_c = float(np.sqrt(np.mean(np.sum(C * C, axis=1))))
        if rms_c < 1e-12:
            rms_c = 1.0
        return C / rms_c

    def residual(x):
        C = make_C(x)
        v = C[ib] - C[ia]
        nv = np.linalg.norm(v, axis=1)
        unit = np.zeros_like(v)
        good = nv > 1e-12
        unit[good] = v[good] / nv[good, None]
        r = unit - d_arr  # collapse guard: unit=0 -> r=-d (norm 1), penalized
        return (sqrt_w[:, None] * r).ravel()

    C_init = np.asarray(C_init, dtype=np.float64)
    x0 = np.concatenate([C_init[i] for i in free_idx]) if free_idx else np.zeros(0, dtype=np.float64)
    C0 = make_C(x0)
    r0 = residual(x0)
    cost0 = E33.robust_cost_soft_l1(r0, TA_F_SCALE_RAD)
    ang_before = edge_angles_deg(C0, ia, ib, d_arr)
    t_opt0 = time.perf_counter()
    res = least_squares(residual, x0, method="trf", loss=TA_LOSS, f_scale=TA_F_SCALE_RAD,
                        max_nfev=TA_MAX_NFEV, xtol=TA_XTOL, ftol=TA_FTOL, gtol=TA_GTOL)
    t_opt = time.perf_counter() - t_opt0
    C1 = make_C(res.x)
    r1 = residual(res.x)
    cost1 = E33.robust_cost_soft_l1(r1, TA_F_SCALE_RAD)
    ang_after = edge_angles_deg(C1, ia, ib, d_arr)
    # center displacement between linear init and nonlinear result (gauge identical: root=0, RMS=1)
    disp = np.linalg.norm(C1 - C0, axis=1)
    return {
        "C": C1, "nodes": nodes, "n_idx": n_idx, "root": root,
        "n_free_nodes": len(free), "n_params": int(3 * len(free)),
        "loss": TA_LOSS, "f_scale_rad": float(TA_F_SCALE_RAD), "max_nfev": int(TA_MAX_NFEV),
        "success": bool(res.success), "status": int(res.status), "message": str(res.message),
        "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
        "cost_initial_computed": float(cost0), "cost_final_computed": float(cost1),
        "cost_final_scipy": float(res.cost), "cost_decreased": bool(cost1 <= cost0 + 1e-12),
        "weighted_residual_norm_before": float(np.linalg.norm(r0)),
        "weighted_residual_norm_after": float(np.linalg.norm(r1)),
        "edge_dir_residual_deg_before": E33.stats(ang_before.tolist()),
        "edge_dir_residual_deg_after": E33.stats(ang_after.tolist()),
        "edge_dir_residual_before_deg": ang_before, "edge_dir_residual_after_deg": ang_after,
        "center_change_norm_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_change_norm_max": float(np.max(disp)) if len(disp) else 0.0,
        "time_s": float(t_opt), "time_total_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers (GT usage only)
# ---------------------------------------------------------------------------
def evaluate_centers(centers, labels, names, ths, metric_mod, scene_order):
    out = {"per_scene": {}, "overall": {}, "per_image": {}}
    all_abs, all_rel = [], []
    for scene in scene_order:
        imgs_all = sorted([nm for nm in names if labels.get(nm, {}).get("scene") == scene])
        imgs = [nm for nm in imgs_all if centers.get(nm) is not None and np.all(np.isfinite(centers[nm]))]
        n_gt = len(imgs_all)
        if len(imgs) < 3:
            out["per_scene"][scene] = {"n_estimated": len(imgs), "n_gt_in_scene": n_gt, "note": "fewer than 3 estimated centers"}
            continue
        u = np.stack([centers[nm] for nm in imgs], axis=1)
        g = np.stack([-labels[nm]["R"].T @ labels[nm]["t"] for nm in imgs], axis=1)
        ga = E33.umeyama_similarity(u, g)
        errs_abs = np.linalg.norm(ga - g, axis=0)
        gt_rms = float(np.sqrt(np.mean(np.sum((g - g.mean(axis=1, keepdims=True)) ** 2, axis=0))))
        rel = errs_abs / max(gt_rms, 1e-12)
        rms_abs = float(np.sqrt(np.mean(errs_abs ** 2)))
        rms_rel = float(np.sqrt(np.mean(rel ** 2)))
        all_abs.extend(errs_abs.tolist())
        all_rel.extend(rel.tolist())
        th = np.asarray(ths.get(scene, []), dtype=np.float64)
        sc = {
            "n_estimated": len(imgs), "n_gt_in_scene": n_gt,
            "estimated_images": imgs,
            "scene_gt_rms": gt_rms,
            "umeyama_center_err_abs": E33.stats(errs_abs.tolist()),
            "umeyama_center_err_abs_rms": rms_abs,
            "umeyama_center_err_rel_to_scene_rms": E33.stats(rel.tolist()),
            "umeyama_center_err_rel_median": float(np.median(rel)),
            "umeyama_center_err_rel_rms": rms_rel,
            "per_image_abs_err": {nm: float(e) for nm, e in zip(imgs, errs_abs)},
            "per_image_rel_err": {nm: float(e) for nm, e in zip(imgs, rel)},
            "thresholds": th.tolist(),
            "threshold_hits_umeyama": {str(float(t)): int(np.sum(errs_abs < t)) for t in th},
        }
        if len(th) > 0:
            model = metric_mod.register_by_Horn(u, g, th, 0, -1)
            err_mat = np.asarray(model["err"], dtype=np.float64)
            maa = float(metric_mod.mAA_on_cameras(err_mat, th, n_gt, 2, 3))
            hits = {str(float(t)): int(np.sum(err_mat[:, i] < t)) for i, t in enumerate(th)}
            beyond = int(sum(max(0, hits[str(float(t))] - 3) for t in th[2:]))
            sc["metric_style_horn"] = {
                "mAA": maa, "threshold_hits_beyond_to_dec": beyond,
                "hits_by_threshold": hits,
                "err_min_per_threshold": {str(float(t)): float(np.min(err_mat[:, i])) for i, t in enumerate(th)},
                "err_median_per_threshold": {str(float(t)): float(np.median(err_mat[:, i])) for i, t in enumerate(th)},
                "note": "third_party/metric.py register_by_Horn(u,g,th,0,-1) + mAA_on_cameras(err,th,n_gt,2,3); Horn picks best triplet per threshold",
            }
        out["per_scene"][scene] = sc
        out["per_image"].update({nm: {"abs": float(e), "rel": float(r)} for nm, e, r in zip(imgs, errs_abs, rel)})
    if all_abs:
        aa = np.asarray(all_abs); rr = np.asarray(all_rel)
        out["overall"] = {
            "n_estimated": int(aa.size),
            "abs_err": E33.stats(aa.tolist()),
            "abs_err_rms": float(np.sqrt(np.mean(aa ** 2))),
            "rel_err": E33.stats(rr.tolist()),
            "rel_err_median": float(np.median(rr)),
            "rel_err_rms": float(np.sqrt(np.mean(rr ** 2))),
        }
    return out


def build_submission(centers, scene_map, ra, names, path):
    """GT-free submission: cluster{component_id} for centered images, outliers+NaN otherwise."""
    n_pose_checked = 0
    max_pose_roundtrip_err = 0.0
    with open(path, "w", encoding="utf-8") as f:
        f.write("dataset,scene,image,rotation_matrix,translation_vector\n")
        for nm in names:
            c = centers.get(nm)
            R = ra["rotations"].get(nm)
            if c is None or R is None or not np.all(np.isfinite(c)) or not np.all(np.isfinite(R)):
                f.write("ETs,outliers,%s,%s,%s\n" % (nm, ";".join(["nan"] * 9), ";".join(["nan"] * 3)))
                continue
            t = -R @ c
            c_chk = -R.T @ t
            max_pose_roundtrip_err = max(max_pose_roundtrip_err, float(np.max(np.abs(c_chk - c))))
            n_pose_checked += 1
            scene = scene_map[nm]
            f.write("ETs,%s,%s,%s,%s\n" % (
                scene, nm,
                ";".join("%.9f" % x for x in R.flatten()),
                ";".join("%.9f" % x for x in t),
            ))
    return {"path": path, "n_pose_rows": n_pose_checked, "max_pose_roundtrip_err_c_minus_RtTt": max_pose_roundtrip_err}


def metric_breakdown(metric_mod, gt_csv, user_csv, th_csv, dataset="ETs"):
    """Explicit breakdown mirroring third_party/metric.py::score for one dataset."""
    gt_data = metric_mod.read_csv(gt_csv)
    user_data = metric_mod.read_csv(user_csv)
    th_all, th_n = metric_mod.tth_from_csv(th_csv)
    thresholds = th_all[dataset]
    skip_top, to_dec = 2, 3
    lt = th_n - skip_top
    gt_scenes = [s for s in gt_data[dataset].keys() if s != "outliers"]
    user_scenes = [s for s in user_data[dataset].keys() if s != "outliers"]
    total_gt = 0
    A = 0
    cluster_num, cluster_den = 0, 0
    per_gt_scene = []
    for gs in gt_scenes:
        gc = gt_data[dataset][gs]
        m = len(gc)
        total_gt += m
        th = np.asarray(thresholds[gs], dtype=np.float64)
        cands = []
        for us in user_scenes:
            uc = user_data[dataset][us]
            common = [k for k in gc.keys() if k in uc.keys()]
            n = len(common)
            rec = {"user_scene": us, "n_common": n, "user_scene_sum": len(uc), "m_gt": m, "mAA": 0.0,
                   "hits_beyond_to_dec": 0, "hits_by_threshold": {}, "err_min": {}, "err_median": {}}
            if n > 0:
                u = np.stack([uc[k]["c"] for k in common], axis=1)
                g = np.stack([gc[k]["c"] for k in common], axis=1)
                model = metric_mod.register_by_Horn(u, g, th, 0, -1)
                err = np.asarray(model["err"], dtype=np.float64)
                rec["mAA"] = float(metric_mod.mAA_on_cameras(err, th, m, skip_top, to_dec))
                for i, t in enumerate(th):
                    rec["hits_by_threshold"][str(float(t))] = int(np.sum(err[:, i] < t))
                    rec["err_min"][str(float(t))] = float(np.min(err[:, i]))
                    rec["err_median"][str(float(t))] = float(np.median(err[:, i]))
                rec["hits_beyond_to_dec"] = int(sum(max(0, rec["hits_by_threshold"][str(float(t))] - to_dec) for t in th[skip_top:]))
            cands.append(rec)
        best_idx = 0
        for j in range(1, len(cands)):
            # metric.py: np.lexsort((-mAA_table[i], -cluster_table[i]))[0] -> primary n_common, then mAA
            if (cands[j]["n_common"], cands[j]["mAA"]) > (cands[best_idx]["n_common"], cands[best_idx]["mAA"]):
                best_idx = j
        b = cands[best_idx]
        A += b["hits_beyond_to_dec"]
        cluster_num += b["n_common"]
        cluster_den += b["user_scene_sum"]
        per_gt_scene.append({"gt_scene": gs, "selected": b, "candidates": cands})
    denom = lt * (total_gt - len(gt_scenes) * to_dec)
    mAA_score = float(A / denom) if denom > 0 else 0.0
    cluster_score = float(cluster_num / cluster_den) if cluster_den > 0 else 0.0
    score = float(metric_mod.fuse_score(mAA_score, cluster_score, "harmonic"))
    return {
        "score_percent": 100.0 * score,
        "mAA_percent": 100.0 * mAA_score,
        "clusterness_percent": 100.0 * cluster_score,
        "numerator_hits_beyond_to_dec": int(A),
        "mAA_denominator": int(denom),
        "cluster_numerator": int(cluster_num), "cluster_denominator": int(cluster_den),
        "per_gt_scene": per_gt_scene,
    }


def evaluate_submission_and_metric(tag, centers, scene_map, ra, names, tmp_gt, tmp_th, metric_mod, out_sub_path):
    sub_info = build_submission(centers, scene_map, ra, names, out_sub_path)
    ret = metric_mod.score(gt_csv=tmp_gt, user_csv=out_sub_path, thresholds_csv=tmp_th,
                           inl_cf=0, strict_cf=-1, verbose=False)
    metric_score = float(ret[0][0])
    breakdown = metric_breakdown(metric_mod, tmp_gt, out_sub_path, tmp_th, dataset="ETs")
    crosscheck = abs(metric_score - breakdown["score_percent"]) < 1e-6
    return {
        "submission": sub_info,
        "metric_score_percent": metric_score,
        "metric_score_scene_dict": sanitize(ret[1][0]),
        "breakdown": breakdown,
        "crosscheck_breakdown_vs_metric_score": bool(crosscheck),
        "crosscheck_abs_diff_percent": float(abs(metric_score - breakdown["score_percent"])),
    }


# ---------------------------------------------------------------------------
# Convention & algorithm sanity checks
# ---------------------------------------------------------------------------
def _center_rel_err(C_est, nodes, gt_c):
    nodes = list(nodes)
    u = np.stack([C_est[nm] for nm in nodes], axis=1)
    g = np.stack([gt_c[nm] for nm in nodes], axis=1)
    ga = E33.umeyama_similarity(u, g)
    errs = np.linalg.norm(ga - g, axis=0)
    rms = float(np.sqrt(np.mean(np.sum((g - g.mean(axis=1, keepdims=True)) ** 2, axis=0))))
    return float(np.median(errs) / max(rms, 1e-12)), float(np.max(errs) / max(rms, 1e-12))


def synthetic_direction_convention_sanity():
    """Multi-camera 3D test: project points, recoverPose pairs, verify R_ab/t_ab/d_ab and wrong signs."""
    rng = np.random.default_rng(20261222)
    N, M = 6, 400
    R_i, c_i, t_i = [], [], []
    for i in range(N):
        theta = -0.35 + 0.7 * i / (N - 1)
        R = E33.so3_exp_single(np.array([0.10 * math.sin(1.3 * i), 0.12 * math.cos(1.7 * i), theta]))
        phi = 2.0 * math.pi * i / N
        c = np.array([1.2 * math.cos(phi), 1.2 * math.sin(phi), 0.0])
        t = -R @ c
        R_i.append(R); c_i.append(c); t_i.append(t)
    X = np.column_stack([rng.uniform(-2.0, 2.0, M), rng.uniform(-1.5, 1.5, M), rng.uniform(7.5, 8.5, M)])
    pix = []
    min_depth = 1e9
    for i in range(N):
        Xc = (R_i[i] @ X.T).T + t_i[i]
        min_depth = min(min_depth, float(np.min(Xc[:, 2])))
        pix.append(Xc[:, :2] / Xc[:, 2:3])
    roundtrip_err = 0.0
    for i in range(N):
        cc = -R_i[i].T @ t_i[i]
        tt = -R_i[i] @ c_i[i]
        roundtrip_err = max(roundtrip_err, float(np.max(np.abs(cc - c_i[i]))), float(np.max(np.abs(tt - t_i[i]))))
    pairs = [(0, 1), (0, 5), (1, 3), (2, 4), (4, 5)]
    rows = []
    for (a, b) in pairs:
        est = E33.estimate_relative_pose(pix[a], pix[b], 1e-3)
        if est is None:
            rows.append({"pair": [a, b], "degenerate": True})
            continue
        R_ab, t_ab, nE, nvalid = est
        R_gt = R_i[b] @ R_i[a].T
        c_diff = c_i[b] - c_i[a]
        d_gt = c_diff / np.linalg.norm(c_diff)
        t_gt = -R_i[b] @ c_diff
        t_gt = t_gt / np.linalg.norm(t_gt)
        d_est = -R_i[b].T @ t_ab
        d_est = d_est / np.linalg.norm(d_est)
        r_err = E33.geodesic_deg(R_ab.T @ R_gt)
        r_err_transpose = E33.geodesic_deg(R_ab @ R_gt)
        t_err = float(np.degrees(np.arccos(np.clip(np.dot(t_ab, t_gt), -1.0, 1.0))))
        d_err = float(np.degrees(np.arccos(np.clip(np.dot(d_est, d_gt), -1.0, 1.0))))
        sign_wrong = float(np.degrees(np.arccos(np.clip(np.dot(-d_est, d_gt), -1.0, 1.0))))
        d_wrong_transpose = -R_i[a].T @ t_ab
        d_wrong_transpose = d_wrong_transpose / np.linalg.norm(d_wrong_transpose)
        trans_wrong = float(np.degrees(np.arccos(np.clip(np.dot(d_wrong_transpose, d_gt), -1.0, 1.0))))
        rows.append({
            "pair": [a, b], "n_E_inliers": int(nE), "n_cheirality_valid": int(nvalid), "n_points": M,
            "R_ab_vs_gt_deg": float(r_err), "R_ab_wrong_transpose_deg": float(r_err_transpose),
            "t_ab_camframe_vs_gt_deg": t_err, "d_est_world_vs_gt_center_dir_deg": d_err,
            "wrong_sign_plus_RbT_t_vs_gt_deg": sign_wrong,
            "wrong_rotation_RaT_t_vs_gt_deg": trans_wrong,
        })
    ok_rows = [r for r in rows if not r.get("degenerate")]
    max_r = max(r["R_ab_vs_gt_deg"] for r in ok_rows)
    max_t = max(r["t_ab_camframe_vs_gt_deg"] for r in ok_rows)
    max_d = max(r["d_est_world_vs_gt_center_dir_deg"] for r in ok_rows)
    min_sign = min(r["wrong_sign_plus_RbT_t_vs_gt_deg"] for r in ok_rows)
    min_trans = min(r["wrong_rotation_RaT_t_vs_gt_deg"] for r in ok_rows)
    min_rt = min(r["R_ab_wrong_transpose_deg"] for r in ok_rows)
    passed = bool(len(ok_rows) == len(pairs) and max_r < 0.5 and max_t < 0.5 and max_d < 0.5 and
                  min_sign > 150.0 and min_trans > 5.0 and min_rt > 5.0 and roundtrip_err < 1e-9 and min_depth > 0 and
                  all(r["n_cheirality_valid"] >= 0.9 * M for r in ok_rows))
    return {
        "n_cameras": N, "n_points": M, "min_depth": float(min_depth),
        "pose_roundtrip_max_err": roundtrip_err,
        "pairs": rows,
        "max_R_ab_vs_gt_deg": float(max_r), "max_t_ab_camframe_vs_gt_deg": float(max_t),
        "max_d_est_world_vs_gt_deg": float(max_d),
        "min_wrong_sign_err_deg": float(min_sign), "min_wrong_RaT_err_deg": float(min_trans),
        "min_R_ab_wrong_transpose_deg": float(min_rt),
        "passed": passed,
    }


def synthetic_ta_sanity():
    """Exact synthetic TA recovery (linear + nonlinear) and one low-weight outlier edge robustness."""
    rng = np.random.default_rng(20261223)
    N = 7
    Cgt = rng.normal(0.0, 1.0, (N, 3))
    Cgt[:, 2] *= 1.5
    nodes = ["n%d" % i for i in range(N)]
    gt_c = {nodes[i]: Cgt[i] for i in range(N)}

    def make_graph(with_outlier=False):
        specs, ws, ds = [], [], []
        for i in range(N):
            for j in range(i + 1, N):
                if j - i <= 2:
                    specs.append({"a": nodes[i], "b": nodes[j]})
                    ws.append(float(100 + 10 * (j - i)))
                    d = Cgt[j] - Cgt[i]
                    ds.append(d / np.linalg.norm(d))
        if with_outlier:
            a, b = nodes[0], nodes[N - 1]
            d_true = Cgt[N - 1] - Cgt[0]
            d_true = d_true / np.linalg.norm(d_true)
            axis = np.array([1.0, 2.0, -1.5]); axis /= np.linalg.norm(axis)
            axis = axis - np.dot(axis, d_true) * d_true; axis /= np.linalg.norm(axis)
            ang = math.radians(120.0)
            d_out = math.cos(ang) * d_true + math.sin(ang) * axis
            specs.append({"a": a, "b": b})
            ws.append(10.0)  # low weight relative to inlier edges 110-120
            ds.append(d_out)
        return specs, np.asarray(ws, dtype=np.float64), np.stack(ds, axis=0)

    # exact
    specs, ws, ds = make_graph(False)
    lin = ta_linear_component(nodes, specs, ds, ws)
    nl = ta_nonlinear_component(nodes, specs, ds, lin["w_norm"], lin["C"], lin["root"])
    lin_rel, lin_max = _center_rel_err({nm: lin["C"][lin["n_idx"][nm]] for nm in nodes}, nodes, gt_c)
    nl_rel, nl_max = _center_rel_err({nm: nl["C"][nl["n_idx"][nm]] for nm in nodes}, nodes, gt_c)
    exact = {
        "linear_rel_median_err": lin_rel, "linear_rel_max_err": lin_max,
        "nonlinear_rel_median_err": nl_rel, "nonlinear_rel_max_err": nl_max,
        "linear_sign_flipped": lin["sign_flipped_by_oriented_score"],
        "linear_edge_resid_med_deg": lin["edge_dir_residual_stats_deg"]["median"],
        "nonlinear_edge_resid_med_deg": nl["edge_dir_residual_deg_after"]["median"],
        "nonlinear_success": nl["success"], "nonlinear_nfev": nl["nfev"],
        "passed": bool(lin_rel < 1e-3 and nl_rel < 1e-3 and lin_max < 1e-3 and nl_max < 1e-3 and nl["success"]),
    }
    # one outlier edge (low weight)
    specs_o, ws_o, ds_o = make_graph(True)
    lin_o = ta_linear_component(nodes, specs_o, ds_o, ws_o)
    nl_o = ta_nonlinear_component(nodes, specs_o, ds_o, lin_o["w_norm"], lin_o["C"], lin_o["root"])
    lin_o_rel, lin_o_max = _center_rel_err({nm: lin_o["C"][lin_o["n_idx"][nm]] for nm in nodes}, nodes, gt_c)
    nl_o_rel, nl_o_max = _center_rel_err({nm: nl_o["C"][nl_o["n_idx"][nm]] for nm in nodes}, nodes, gt_c)
    out_ang = float(nl_o["edge_dir_residual_after_deg"][-1])
    in_ang = nl_o["edge_dir_residual_after_deg"][:-1]
    robust = {
        "n_edges": len(specs_o), "outlier_edge_weight": float(ws_o[-1]),
        "linear_rel_median_err": lin_o_rel, "linear_rel_max_err": lin_o_max,
        "nonlinear_rel_median_err": nl_o_rel, "nonlinear_rel_max_err": nl_o_max,
        "nonlinear_outlier_edge_resid_deg": out_ang,
        "nonlinear_inlier_edge_resid_median_deg": float(np.median(in_ang)),
        "nonlinear_success": nl_o["success"], "nonlinear_nfev": nl_o["nfev"],
        "passed": bool(nl_o["success"] and nl_o_rel < 0.05 and out_ang > 20.0 and float(np.median(in_ang)) < 5.0),
    }
    return {"exact": exact, "with_one_low_weight_outlier_edge": robust,
            "passed": bool(exact["passed"] and robust["passed"])}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global E33
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # Load EXP-033 implementation read-only (no bytecode writes)
    e33_sha = sha256_file(E33_PATH)
    spec = importlib.util.spec_from_file_location("exp033_mod", E33_PATH)
    E33 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E33)

    # write pre-registration before any data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)

    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                      "size": int(os.stat(exp_log_path).st_size)}
    snap_targets = BASE_PROTECTED + EXTRA_READONLY
    snap_before = snapshot_targets(snap_targets)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()

    timings = {}
    log("=" * 104)
    log("EXP-034: Global SfM stage C -- translation directions, Translation Averaging (linear + robust nonlinear), camera centers")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={__import__('scipy').__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"EXP-033 reference script: {os.path.relpath(E33_PATH, ROOT)} sha256={e33_sha}")
    log(f"pre-registration: {os.path.relpath(OUT_PREREG, ROOT)} sha256={prereg_sha}")
    log("=" * 104)

    results = {
        "meta": {
            "experiment_id": "EXP-034", "script": os.path.basename(SCRIPT_PATH),
            "script_sha256": sha256_file(SCRIPT_PATH),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "environment": {
                "python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": np.__version__, "cv2": cv2.__version__, "scipy": __import__("scipy").__version__,
                "h5py": h5py.__version__, "psutil": getattr(psutil, "__version__", None),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count(),
            },
            "exp033_reference_script": os.path.relpath(E33_PATH, ROOT).replace("\\", "/"),
            "exp033_reference_sha256": e33_sha,
            "pre_registration": PRE_REG,
            "pre_registration_file": os.path.basename(OUT_PREREG),
            "pre_registration_sha256": prereg_sha,
        },
        "sanity": {}, "ra_reuse": {}, "stage_c": {}, "metric": {}, "comparison": {},
        "diagnostics": {}, "stairs_control": {}, "criteria": {}, "timings_s": timings,
        "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 1. sanity checks ----------------
    log("\n[1] Convention / algorithm sanity checks")
    t0 = time.perf_counter()
    syn_dir = synthetic_direction_convention_sanity()
    syn_ta = synthetic_ta_sanity()
    timings["sanity_s"] = time.perf_counter() - t0
    results["sanity"] = {"synthetic_direction_convention": syn_dir, "synthetic_translation_averaging": syn_ta}
    log(f"  synthetic 3D direction convention: passed={syn_dir['passed']} n_pairs={len(syn_dir['pairs'])} min_depth={syn_dir['min_depth']:.2f} max_R_ab_vs_gt={syn_dir['max_R_ab_vs_gt_deg']:.4f} deg max_t_ab_err={syn_dir['max_t_ab_camframe_vs_gt_deg']:.4f} deg max_d_world_err={syn_dir['max_d_est_world_vs_gt_deg']:.4f} deg wrong_sign_min={syn_dir['min_wrong_sign_err_deg']:.2f} deg wrong_RaT_min={syn_dir['min_wrong_RaT_err_deg']:.2f} deg R_ab_transpose_wrong_min={syn_dir['min_R_ab_wrong_transpose_deg']:.2f} deg pose_roundtrip={syn_dir['pose_roundtrip_max_err']:.2e}")
    ex = syn_ta["exact"]; rb = syn_ta["with_one_low_weight_outlier_edge"]
    log(f"  synthetic TA exact: passed={ex['passed']} linear rel med={ex['linear_rel_median_err']:.2e} max={ex['linear_rel_max_err']:.2e} sign_flipped={ex['linear_sign_flipped']} edge med {ex['linear_edge_resid_med_deg']:.4f}->{ex['nonlinear_edge_resid_med_deg']:.4f} deg nl nfev={ex['nonlinear_nfev']}")
    log(f"  synthetic TA one low-weight outlier edge (w={rb['outlier_edge_weight']}): passed={rb['passed']} linear rel med={rb['linear_rel_median_err']:.4f} -> nonlinear rel med={rb['nonlinear_rel_median_err']:.4f} max={rb['nonlinear_rel_max_err']:.4f}; outlier edge resid={rb['nonlinear_outlier_edge_resid_deg']:.2f} deg; inlier med={rb['nonlinear_inlier_edge_resid_median_deg']:.3f} deg; nfev={rb['nonlinear_nfev']}")

    # ---------------- 2. load ETs + EXP-033 Stage A/B ----------------
    log("\n[2] ETs data load + EXP-033 Stage A/B reuse (primary K recon_pinhole)")
    t0 = time.perf_counter()
    labels, label_pre = E33.load_labels("ETs")
    spec_ds = E33.DS_SPECS["ETs"]
    names, kps = E33.load_keypoints_h5(os.path.join(spec_ds["feature_dir"], "keypoints.h5"))
    raw, mstats = E33.load_matches_h5(os.path.join(spec_ds["feature_dir"], "matches.h5"), apply_orientation=True)
    db_cams = E33.read_db_cameras("ETs")
    db_dims = {nm: (db_cams[nm]["width"], db_cams[nm]["height"]) for nm in db_cams}
    rec_cams, et_rec = E33.load_ets_recon_cameras("ETs", db_cams)
    Kinfo, Ksumm = E33.build_k_variant("ETs", "recon_pinhole", names, db_cams, db_dims, rec_cams=rec_cams)
    kp_norm = E33.normalise_keypoints(kps, Kinfo, names)
    timings["load_ETs_s"] = time.perf_counter() - t0
    log(f"  ETs images={len(names)} keypoints={sum(len(v) for v in kps.values())} stored_pairs={mstats['n_stored_pairs']} raw_matches={mstats['total_matches']} K recon_pinhole primary={Ksumm['n_primary_source']} fallback={Ksumm['n_fallback']} sha_kp={sha256_file(os.path.join(spec_ds['feature_dir'], 'keypoints.h5'))[:12]} sha_mt={sha256_file(os.path.join(spec_ds['feature_dir'], 'matches.h5'))[:12]}")

    t_a0 = time.perf_counter()
    pair_rows, edges, a_summ, a_dt = E33.stage_a_run("ETs", "recon_pinhole", kp_norm, Kinfo, raw, labels)
    timings["stage_a_s"] = time.perf_counter() - t_a0
    rel_edges = [e for e in edges if e["reliable"]]
    log(f"  Stage A: pairs={a_summ['n_pairs_considered']} degenerate={a_summ['n_degenerate_E']} reliable={a_summ['n_reliable_edges']} time={a_dt:.3f}s; reliable same/cross/outlier={a_summ['categories']['same_scene']['n_reliable_edges']}/{a_summ['categories']['cross_scene']['n_reliable_edges']}/{a_summ['categories']['outlier_involved']['n_reliable_edges']} (category eval only)")
    log(f"    reliable same-scene rel rot err med={a_summ['categories']['same_scene']['rel_rot_err_deg_reliable']['median']:.3f} deg, t_dir cam-frame err med={a_summ['categories']['same_scene']['t_dir_err_deg_reliable']['median']:.3f} deg (GT eval only)")

    t_b0 = time.perf_counter()
    ra = E33.rotation_averaging(names, rel_edges, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
    timings["stage_b_s"] = time.perf_counter() - t_b0
    eval_global = E33.eval_global_rotations(ra["rotations"], labels, E33.DS_SPECS["ETs"]["scene_order"])
    comp_scene = E33.component_scene_summary(ra, labels)
    ra_med = eval_global["overall_per_scene_aligned"]["errors_deg"]["median"]
    e33_res = json.load(open(E33_JSON_PATH, "r", encoding="utf-8"))
    stored_med = e33_res["stage_b"]["ETs_primary"]["global_rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]
    stored_rots = e33_res["stage_b"]["ETs_primary"]["rotations_root_gauge"]
    max_rot_diff = 0.0
    n_cmp = 0
    for nm, R in ra["rotations"].items():
        if R is not None and stored_rots.get(nm) is not None:
            max_rot_diff = max(max_rot_diff, float(np.max(np.abs(R - np.asarray(stored_rots[nm], dtype=np.float64)))))
            n_cmp += 1
    ra_ok = bool(abs(ra_med - stored_med) < EXP033_RA_MEDIAN_TOL_DEG and max_rot_diff < 1e-6)
    results["ra_reuse"] = {
        "stage_a_summary": a_summ, "time_stage_a_s": float(timings["stage_a_s"]),
        "stage_b_time_s": float(timings["stage_b_s"]),
        "components_scene_eval_only": comp_scene,
        "full_components": ra["components"],
        "global_rotation_eval": eval_global,
        "overall_median_global_rot_err_deg": ra_med,
        "exp033_stored_median_global_rot_err_deg": float(stored_med),
        "abs_diff_vs_exp033_deg": float(abs(ra_med - stored_med)),
        "max_abs_rotation_matrix_diff_vs_exp033": float(max_rot_diff), "n_rotations_compared": int(n_cmp),
        "passed": ra_ok,
    }
    log(f"  Stage B RA: reliable_edges={len(rel_edges)} comps={[(c['n_nodes'], c['n_edges'], c['is_isolated'], c['scene_composition']) for c in comp_scene]} time={ra['time_s']:.3f}s")
    log(f"    RA global rotation err (per-scene aligned): overall med={ra_med:.3f} deg (EXP-033 stored {stored_med:.3f}, diff {abs(ra_med-stored_med):.4f}); root-gauge max |dR| vs EXP-033={max_rot_diff:.2e} over {n_cmp} images -> ra_reuse_passed={ra_ok}")
    for scene, sc in eval_global["per_scene"].items():
        e = sc["errors_deg"]
        log(f"    RA [{scene}] estimated={sc['n_estimated']}/{sc['n_gt_in_scene']} median={e['median']:.3f} p90={e['p90']:.3f} max={e['max']:.3f} deg")

    # ---------------- 3. Stage C: edge filter, components, linear + nonlinear TA ----------------
    log("\n[3] Stage C: rotation-consistent edges -> components -> linear spectral init -> robust nonlinear refinement")
    t_c0 = time.perf_counter()
    keep_edges = [e for e in rel_edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < STAGE_C_RESID_THRESH_DEG]
    keep_cat = {c: int(sum(1 for e in keep_edges if e["category"] == c)) for c in ("same_scene", "cross_scene", "outlier_involved")}
    node_list = sorted(ra["rotations"].keys())
    comps = E33.connected_components(node_list, keep_edges)
    log(f"  Edge filter (GT-free): reliable={len(rel_edges)} -> residual<{STAGE_C_RESID_THRESH_DEG}deg: {len(keep_edges)} (by GT category eval only={keep_cat}); components before 2-core: {[(i, len(c)) for i, c in enumerate(comps)]}")

    centers_linear = {nm: None for nm in names}
    centers_nl = {nm: None for nm in names}
    scene_map = {}
    comp_out = []
    pruned_all = []
    edge_lin_angle = {}
    edge_nl_angle = {}
    active_edge_info = {}
    for cid, comp in enumerate(comps):
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        ces = [e for e in keep_edges if e["a"] in comp_set and e["b"] in comp_set]
        active_nodes = set(comp)
        active_edges = list(ces)
        while len(active_nodes) >= 3:
            deg = {nm: 0 for nm in active_nodes}
            for e in active_edges:
                deg[e["a"]] += 1
                deg[e["b"]] += 1
            remove = {nm for nm, dd in deg.items() if dd <= 1}
            if not remove:
                break
            active_nodes -= remove
            active_edges = [e for e in active_edges if e["a"] in active_nodes and e["b"] in active_nodes]
        pruned = sorted(comp_set - active_nodes)
        pruned_all.extend(pruned)
        if len(active_nodes) < 3 or not active_edges:
            log(f"  comp{cid}: nodes={len(comp)} edges={len(ces)} -> after 2-core <3 nodes/edges, skipped; pruned={pruned}")
            continue
        nodes = sorted(active_nodes)
        specs = []
        d_list, w_list = [], []
        for e in active_edges:
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]
            nd = float(np.linalg.norm(d))
            d = d / nd if nd > 1e-12 else d
            specs.append({"a": e["a"], "b": e["b"], "weight": float(e["weight"]), "nvalid": int(e["nvalid"]), "edge": e})
            d_list.append(d)
            w_list.append(float(e["weight"]))
        d_arr = np.stack(d_list, axis=0)
        w_raw = np.asarray(w_list, dtype=np.float64)
        lin = ta_linear_component(nodes, specs, d_arr, w_raw)
        t_opt0 = time.perf_counter()
        nl = ta_nonlinear_component(nodes, specs, d_arr, lin["w_norm"], lin["C"], lin["root"])
        t_nl_total = time.perf_counter() - t_opt0
        n_idx = lin["n_idx"]
        for k, sp in enumerate(specs):
            key = (sp["a"], sp["b"])
            edge_lin_angle[key] = float(lin["edge_dir_residual_deg"][k])
            edge_nl_angle[key] = float(nl["edge_dir_residual_after_deg"][k])
            active_edge_info[key] = {"component_id": cid, "w_norm": float(lin["w_norm"][k]), "nvalid": sp["nvalid"], "category": sp["edge"]["category"]}
        for i, nm in enumerate(nodes):
            centers_linear[nm] = lin["C"][i].copy()
            centers_nl[nm] = nl["C"][i].copy()
            scene_map[nm] = f"cluster{cid}"
        # per-edge table (eval category included for reporting)
        edge_rows = []
        for k, sp in enumerate(specs):
            edge_rows.append({
                "a": sp["a"], "b": sp["b"], "category_eval_only": sp["edge"]["category"],
                "nvalid": int(sp["nvalid"]), "weight_norm": float(lin["w_norm"][k]),
                "lin_dir_resid_deg": float(lin["edge_dir_residual_deg"][k]),
                "nl_dir_resid_deg": float(nl["edge_dir_residual_after_deg"][k]),
            })
        comp_info = {
            "component_id": cid, "n_nodes_original": len(comp), "n_edges_original": len(ces),
            "n_nodes_2core": len(nodes), "n_edges_2core": len(active_edges),
            "pruned_nodes": pruned, "nodes": nodes,
            "scene_composition_eval_only": {s: int(sum(1 for nm in nodes if labels[nm]["scene"] == s)) for s in sorted(set(labels[nm]["scene"] for nm in nodes))},
            "root": lin["root"],
            "linear": {k: v for k, v in lin.items() if k not in ("C", "nodes", "n_idx", "w_norm", "edge_dir_residual_deg")},
            "linear_edge_dir_residual_deg": lin["edge_dir_residual_deg"].tolist(),
            "nonlinear": {k: v for k, v in nl.items() if k not in ("C", "nodes", "n_idx", "edge_dir_residual_before_deg", "edge_dir_residual_after_deg")},
            "nonlinear_edge_dir_residual_deg": nl["edge_dir_residual_after_deg"].tolist(),
            "edges": edge_rows,
            "centers_linear_root_gauge": {nm: np.round(lin["C"][n_idx[nm]], 9).tolist() for nm in nodes},
            "centers_nonlinear_root_gauge": {nm: np.round(nl["C"][n_idx[nm]], 9).tolist() for nm in nodes},
            "nonlinear_time_s": float(t_nl_total),
        }
        comp_out.append(comp_info)
        log(f"  comp{cid}: nodes {len(comp)}->{len(nodes)} edges {len(ces)}->{len(active_edges)} scenes(GT eval only)={comp_info['scene_composition_eval_only']} root={lin['root']} pruned={pruned}")
        log(f"    linear: eigs={[round(x, 6) for x in lin['smallest_eigenvalues']]} gap={lin['eigen_gap_1_0']:.6f}; sign_flipped={lin['sign_flipped_by_oriented_score']} oriented_cos={lin['oriented_cosine_weighted_after']:.5f}; dir resid med/p90/max={lin['edge_dir_residual_stats_deg']['median']:.3f}/{lin['edge_dir_residual_stats_deg']['p90']:.3f}/{lin['edge_dir_residual_stats_deg']['max']:.3f} deg")
        log(f"    nonlinear: success={nl['success']} status={nl['status']} nfev={nl['nfev']} njev={nl['njev']} nparams={nl['n_params']} cost {nl['cost_initial_computed']:.5g}->{nl['cost_final_computed']:.5g} (scipy={nl['cost_final_scipy']:.5g}, decreased={nl['cost_decreased']}) time={nl['time_s']:.3f}s; dir resid med/p90/max={nl['edge_dir_residual_deg_after']['median']:.3f}/{nl['edge_dir_residual_deg_after']['p90']:.3f}/{nl['edge_dir_residual_deg_after']['max']:.3f} deg; center change RMS={nl['center_change_norm_rms']:.4f} max={nl['center_change_norm_max']:.4f}")
    timings["stage_c_total_s"] = time.perf_counter() - t_c0
    images_without_centers = sorted([nm for nm in names if centers_nl.get(nm) is None])
    images_with_centers = sorted([nm for nm in names if centers_nl.get(nm) is not None])
    log(f"  Stage C centers recovered for {len(images_with_centers)}/{len(names)} images; without centers (outliers/pruned/isolated)={images_without_centers}")
    for c in comp_out:
        log(f"    user scene cluster{c['component_id']}: {len(c['nodes'])} images, GT eval composition={c['scene_composition_eval_only']}")

    # ---------------- metrics + GT evaluation ----------------
    log("\n[4] Evaluation (GT eval only): Umeyama center errors + third_party metric.py")
    t_e0 = time.perf_counter()
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import metric as imc_metric
    ths = E33.load_thresholds("ETs")
    # temp filtered GT/threshold files (never write data dir)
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
    # GT-free submission scene map (component ids); missing -> outliers
    eval_lin = evaluate_centers(centers_linear, labels, names, ths, imc_metric, E33.DS_SPECS["ETs"]["scene_order"])
    eval_nl = evaluate_centers(centers_nl, labels, names, ths, imc_metric, E33.DS_SPECS["ETs"]["scene_order"])
    met_lin = evaluate_submission_and_metric("linear", centers_linear, scene_map, ra, names, tmp_gt, tmp_th, imc_metric, OUT_SUB_LIN)
    met_nl = evaluate_submission_and_metric("nonlinear", centers_nl, scene_map, ra, names, tmp_gt, tmp_th, imc_metric, OUT_SUB_NL)
    timings["evaluation_s"] = time.perf_counter() - t_e0

    for tag, ev, met in (("linear", eval_lin, met_lin), ("nonlinear", eval_nl, met_nl)):
        log(f"\n  --- {tag.upper()} translation averaging ---")
        for scene, sc in ev["per_scene"].items():
            if "umeyama_center_err_abs" not in sc:
                log(f"    [{scene}] {sc}")
                continue
            e = sc["umeyama_center_err_abs"]; rel = sc["umeyama_center_err_rel_to_scene_rms"]
            ms = sc.get("metric_style_horn", {})
            log(f"    [{scene}] centers={sc['n_estimated']}/{sc['n_gt_in_scene']} sceneRMS={sc['scene_gt_rms']:.4f} | abs err med/mean/p90/max={e['median']:.4f}/{e['mean']:.4f}/{e['p90']:.4f}/{e['max']:.4f} rms={sc['umeyama_center_err_abs_rms']:.4f} | rel med={sc['umeyama_center_err_rel_median']:.4f} rms={sc['umeyama_center_err_rel_rms']:.4f} | Horn mAA={ms.get('mAA')} hits={ms.get('hits_by_threshold')} umeyama_hits={sc['threshold_hits_umeyama']}")
        ov = ev["overall"]
        log(f"    [overall] n={ov['n_estimated']} abs med/mean/p90/max={ov['abs_err']['median']:.4f}/{ov['abs_err']['mean']:.4f}/{ov['abs_err']['p90']:.4f}/{ov['abs_err']['max']:.4f} rms={ov['abs_err_rms']:.4f} | rel med={ov['rel_err_median']:.4f} rms={ov['rel_err_rms']:.4f}")
        b = met["breakdown"]
        log(f"    metric.score ETs-only: score={met['metric_score_percent']:.4f}% mAA={b['mAA_percent']:.4f}% clusterness={b['clusterness_percent']:.4f}% (A={b['numerator_hits_beyond_to_dec']}/{b['mAA_denominator']}, cluster {b['cluster_numerator']}/{b['cluster_denominator']}; crosscheck={met['crosscheck_breakdown_vs_metric_score']} diff={met['crosscheck_abs_diff_percent']:.2e})")
        for row in b["per_gt_scene"]:
            s = row["selected"]
            log(f"      metric best match GT[{row['gt_scene']}] <-> user[{s['user_scene']}]: n_common={s['n_common']} user_scene_sum={s['user_scene_sum']} mAA={s['mAA']:.4f} hits={s['hits_by_threshold']} beyond_to_dec={s['hits_beyond_to_dec']}")

    # comparison linear vs nonlinear
    def rel_red(a, b):
        return float(1.0 - b / a) if a > 1e-12 else None
    comp = {
        "overall_median_abs_reduction": rel_red(eval_lin["overall"]["abs_err"]["median"], eval_nl["overall"]["abs_err"]["median"]),
        "overall_rms_abs_reduction": rel_red(eval_lin["overall"]["abs_err_rms"], eval_nl["overall"]["abs_err_rms"]),
        "overall_median_rel_reduction": rel_red(eval_lin["overall"]["rel_err_median"], eval_nl["overall"]["rel_err_median"]),
        "overall_rms_rel_reduction": rel_red(eval_lin["overall"]["rel_err_rms"], eval_nl["overall"]["rel_err_rms"]),
        "per_scene": {},
        "exp033_report_reference": {"ET_abs_median": 0.1324, "ET_rel_median_as_report_relative_RMS": 0.0300,
                                     "another_ET_abs_median": 0.5141, "another_ET_rel_median_as_report_relative_RMS": 0.1310,
                                     "metric_style_mAA": 0.0},
        "colmap_reference": {"EXP001_ETs_pinhole_baseline_score_percent": 42.42, "EXP001_ETs_pinhole_mAA_percent": 26.92, "clusterness_percent": 100.0,
                             "EXP023_simple_radial_score_percent_mean": 61.94, "EXP023_simple_radial_mAA_percent": 44.87,
                             "note": "reference values from learning/experiments/EXPERIMENT_LOG.md; not rerun in this experiment"},
    }
    for scene in E33.DS_SPECS["ETs"]["scene_order"]:
        lsc = eval_lin["per_scene"].get(scene, {}); nsc = eval_nl["per_scene"].get(scene, {})
        if "umeyama_center_err_abs" in lsc and "umeyama_center_err_abs" in nsc:
            comp["per_scene"][scene] = {
                "linear_abs_median": lsc["umeyama_center_err_abs"]["median"],
                "nonlinear_abs_median": nsc["umeyama_center_err_abs"]["median"],
                "abs_median_reduction": rel_red(lsc["umeyama_center_err_abs"]["median"], nsc["umeyama_center_err_abs"]["median"]),
                "linear_rel_median": lsc["umeyama_center_err_rel_median"],
                "nonlinear_rel_median": nsc["umeyama_center_err_rel_median"],
                "rel_median_ratio_nonlinear_over_linear": (nsc["umeyama_center_err_rel_median"] / lsc["umeyama_center_err_rel_median"]) if lsc["umeyama_center_err_rel_median"] > 0 else None,
                "linear_rel_rms": lsc["umeyama_center_err_rel_rms"],
                "nonlinear_rel_rms": nsc["umeyama_center_err_rel_rms"],
                "rel_rms_ratio_nonlinear_over_linear": (nsc["umeyama_center_err_rel_rms"] / lsc["umeyama_center_err_rel_rms"]) if lsc["umeyama_center_err_rel_rms"] > 0 else None,
                "linear_metric_horn_mAA": lsc.get("metric_style_horn", {}).get("mAA"),
                "nonlinear_metric_horn_mAA": nsc.get("metric_style_horn", {}).get("mAA"),
            }

    # ---------------- 5. diagnostics: direction errors, oracle & noise floor ----------------
    log("\n[5] Diagnostics (GT eval only): world direction errors, oracle solver exactness, direction-noise floor")
    t_d0 = time.perf_counter()
    # per-scene gauge Q for aligned world direction error of kept edges
    Q_scene = {}
    for scene in E33.DS_SPECS["ETs"]["scene_order"]:
        imgs = sorted([nm for nm in names if labels[nm]["scene"] == scene and ra["rotations"].get(nm) is not None])
        Q_scene[scene] = E33.kabsch_rotation([ra["rotations"][nm] for nm in imgs], [labels[nm]["R"] for nm in imgs])
    gt_c = {nm: -labels[nm]["R"].T @ labels[nm]["t"] for nm in names if labels[nm]["R"] is not None}
    dir_err_by_scene = {}
    dir_err_all = []
    for scene in E33.DS_SPECS["ETs"]["scene_order"]:
        errs = []
        for e in keep_edges:
            if labels[e["a"]]["scene"] != scene or labels[e["b"]]["scene"] != scene:
                continue
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]
            d = d / np.linalg.norm(d)
            gt = gt_c[e["b"]] - gt_c[e["a"]]
            gt = gt / np.linalg.norm(gt)
            d_aligned = Q_scene[scene].T @ d
            err = float(np.degrees(np.arccos(np.clip(np.dot(d_aligned, gt), -1.0, 1.0))))
            errs.append({"a": e["a"], "b": e["b"], "world_dir_err_aligned_deg": err, "weight": float(e["weight"])})
        dir_err_by_scene[scene] = {"n_edges": len(errs), "errors_deg": E33.stats([x["world_dir_err_aligned_deg"] for x in errs])}
        dir_err_all.extend([x["world_dir_err_aligned_deg"] for x in errs])
    # stage-A camera-frame t dir errors for kept same-scene edges
    kept_same_tcam = [e["t_dir_err_deg"] for e in keep_edges if e["category"] == "same_scene" and e["t_dir_err_deg"] is not None]
    # oracle + noise simulation per component (using GT directions in GT world frame; Umeyama removes orientation)
    noise_diag = {"per_component": {}, "sigmas_deg": NOISE_SIGMAS_DEG, "trials": NOISE_TRIALS}
    for c in comp_out:
        nodes = c["nodes"]
        cid = c["component_id"]
        ces = [e for e in keep_edges if e["a"] in set(nodes) and e["b"] in set(nodes) and (e["a"], e["b"]) in edge_lin_angle]
        # use the exact same active edges as stored in component (all edges with key in active_edge_info cid)
        ces = [e for e in keep_edges if active_edge_info.get((e["a"], e["b"]), {}).get("component_id") == cid]
        specs = [{"a": e["a"], "b": e["b"], "weight": float(e["weight"])} for e in ces]
        d_real = []
        d_gt_comp = []
        w_raw = []
        same_scene_all = True
        for e in ces:
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]; d = d / np.linalg.norm(d)
            d_real.append(d)
            if labels[e["a"]]["scene"] != labels[e["b"]]["scene"] or labels[e["a"]]["is_outlier"]:
                same_scene_all = False
            gt = gt_c[e["b"]] - gt_c[e["a"]]
            d_gt_comp.append(gt / np.linalg.norm(gt))
            w_raw.append(float(e["weight"]))
        if not same_scene_all:
            noise_diag["per_component"][f"comp{cid}"] = {"skipped": "not all edges same non-outlier GT scene"}
            continue
        d_gt_comp = np.stack(d_gt_comp, axis=0)
        w_raw = np.asarray(w_raw, dtype=np.float64)
        d_real = np.stack(d_real, axis=0)
        # oracle exact directions
        lin_gt = ta_linear_component(nodes, specs, d_gt_comp, w_raw)
        nl_gt = ta_nonlinear_component(nodes, specs, d_gt_comp, lin_gt["w_norm"], lin_gt["C"], lin_gt["root"])
        c_or_lin = {nm: lin_gt["C"][lin_gt["n_idx"][nm]] for nm in nodes}
        c_or_nl = {nm: nl_gt["C"][nl_gt["n_idx"][nm]] for nm in nodes}
        or_lin_rel, or_lin_max = _center_rel_err(c_or_lin, nodes, gt_c)
        or_nl_rel, or_nl_max = _center_rel_err(c_or_nl, nodes, gt_c)
        # noisy GT directions
        rng = np.random.default_rng(SEED + cid * 101)
        noise_rows = {}
        for sig in NOISE_SIGMAS_DEG:
            rels = []
            for trial in range(NOISE_TRIALS):
                d_noisy = []
                for d0 in d_gt_comp:
                    pert = rng.normal(0.0, 1.0, 3)
                    pert -= np.dot(pert, d0) * d0
                    pert /= np.linalg.norm(pert)
                    angle = math.radians(sig) * float(rng.normal())
                    dn = math.cos(angle) * d0 + math.sin(angle) * pert
                    d_noisy.append(dn / np.linalg.norm(dn))
                d_noisy = np.stack(d_noisy, axis=0)
                lin_n = ta_linear_component(nodes, specs, d_noisy, w_raw)
                nl_n = ta_nonlinear_component(nodes, specs, d_noisy, lin_n["w_norm"], lin_n["C"], lin_n["root"])
                cen = {nm: nl_n["C"][nl_n["n_idx"][nm]] for nm in nodes}
                rmed, rmax = _center_rel_err(cen, nodes, gt_c)
                rels.append(rmed)
            noise_rows[str(float(sig))] = {"rel_median_mean": float(np.mean(rels)), "rel_median_std": float(np.std(rels)), "rel_median_values": [float(x) for x in rels]}
        # real-data evaluation relative error for this component (same nodes)
        real_lin_rel, real_lin_max = _center_rel_err({nm: centers_linear[nm] for nm in nodes}, nodes, gt_c)
        real_nl_rel, real_nl_max = _center_rel_err({nm: centers_nl[nm] for nm in nodes}, nodes, gt_c)
        noise_diag["per_component"][f"comp{cid}"] = {
            "nodes": nodes, "n_edges": len(ces), "scene_eval_only": labels[nodes[0]]["scene"],
            "oracle_gt_dirs_linear_rel_median_err": or_lin_rel, "oracle_gt_dirs_linear_rel_max_err": or_lin_max,
            "oracle_gt_dirs_nonlinear_rel_median_err": or_nl_rel, "oracle_gt_dirs_nonlinear_rel_max_err": or_nl_max,
            "real_data_linear_rel_median_err": real_lin_rel, "real_data_nonlinear_rel_median_err": real_nl_rel,
            "real_data_linear_rel_max_err": real_lin_max, "real_data_nonlinear_rel_max_err": real_nl_max,
            "noisy_gt_directions": noise_rows,
        }
    timings["diagnostics_s"] = time.perf_counter() - t_d0
    # CSV pair table
    pair_fieldnames = ["dataset", "k_variant", "img_i", "img_j", "scene_i", "scene_j", "category", "raw_matches",
                       "n_E_inliers", "inlier_ratio", "n_cheirality_valid", "cheirality_ratio", "reliable_edge",
                       "weight_n_valid", "rel_rot_err_deg", "t_dir_cam_gt_err_deg", "ra_final_resid_deg",
                       "kept_stage_c", "component_id", "in_2core", "world_dir_gt_err_after_RA_aligned_deg",
                       "lin_dir_resid_deg", "nl_dir_resid_deg"]
    edge_map = {(e["a"], e["b"]): e for e in edges}
    world_dir_err_map = {}
    for scene in E33.DS_SPECS["ETs"]["scene_order"]:
        for e in keep_edges:
            if labels[e["a"]]["scene"] != scene or labels[e["b"]]["scene"] != scene:
                continue
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]; d = d / np.linalg.norm(d)
            gt = gt_c[e["b"]] - gt_c[e["a"]]; gt = gt / np.linalg.norm(gt)
            world_dir_err_map[(e["a"], e["b"])] = float(np.degrees(np.arccos(np.clip(np.dot(Q_scene[scene].T @ d, gt), -1.0, 1.0))))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pair_fieldnames)
        w.writeheader()
        for row in pair_rows:
            key = (row["img_i"], row["img_j"])
            e = edge_map.get(key)
            sol = ra["edge_solution"].get(id(e), {}) if e is not None else {}
            ai = active_edge_info.get(key)
            out = {
                "dataset": "ETs", "k_variant": "recon_pinhole", "img_i": row["img_i"], "img_j": row["img_j"],
                "scene_i": row["scene_i"], "scene_j": row["scene_j"], "category": row["category"],
                "raw_matches": row["raw_matches"], "n_E_inliers": row["n_E_inliers"], "inlier_ratio": row["inlier_ratio"],
                "n_cheirality_valid": row["n_cheirality_valid"], "cheirality_ratio": row["cheirality_ratio"],
                "reliable_edge": row["reliable_edge"], "weight_n_valid": row["weight_n_valid"],
                "rel_rot_err_deg": row["rel_rot_err_deg"], "t_dir_cam_gt_err_deg": row["t_dir_err_deg"],
                "ra_final_resid_deg": sol.get("residual_after_deg"),
                "kept_stage_c": bool(e is not None and e in keep_edges),
                "component_id": ai["component_id"] if ai else None,
                "in_2core": bool(ai is not None),
                "world_dir_gt_err_after_RA_aligned_deg": world_dir_err_map.get(key),
                "lin_dir_resid_deg": edge_lin_angle.get(key),
                "nl_dir_resid_deg": edge_nl_angle.get(key),
            }
            w.writerow({k: ("" if out.get(k) is None else out.get(k)) for k in pair_fieldnames})
    results["stage_c"] = {
        "edge_filter": {"n_reliable_edges": len(rel_edges), "n_keep_residual_lt_5deg": len(keep_edges),
                        "keep_by_gt_category_eval_only": keep_cat, "threshold_deg": STAGE_C_RESID_THRESH_DEG},
        "pruned_nodes": sorted(set(pruned_all)),
        "images_with_centers": images_with_centers,
        "images_without_centers": images_without_centers,
        "scene_map_gt_free": {nm: scene_map.get(nm, "outliers") for nm in names},
        "components": comp_out,
        "linear": {"centers_root_gauge": {nm: (np.round(c, 9).tolist() if c is not None else None) for nm, c in centers_linear.items()},
                   "evaluation": eval_lin, "metric": met_lin},
        "nonlinear": {"centers_root_gauge": {nm: (np.round(c, 9).tolist() if c is not None else None) for nm, c in centers_nl.items()},
                      "evaluation": eval_nl, "metric": met_nl},
        "time_s": float(timings["stage_c_total_s"]),
    }
    # compare our linear centers/eval with EXP-033 stored Stage C (sign-insensitive for centers)
    e33_sc = e33_res.get("stage_c", {})
    exp033_cmp = {"stored_centers_compare": {}, "stored_eval_compare": {}}
    stored_centers = e33_sc.get("centers_root_gauge", {})
    max_center_cmp = 0.0
    n_center_cmp = 0
    for nm, C in centers_linear.items():
        if C is None or stored_centers.get(nm) is None:
            continue
        Cs = np.asarray(stored_centers[nm], dtype=np.float64)
        d_pos = float(np.max(np.abs(C - Cs)))
        d_neg = float(np.max(np.abs(C + Cs)))
        d_use = min(d_pos, d_neg)
        max_center_cmp = max(max_center_cmp, d_use)
        n_center_cmp += 1
    for scene in E33.DS_SPECS["ETs"]["scene_order"]:
        if scene in e33_sc.get("evaluation", {}).get("per_scene", {}) and scene in eval_lin["per_scene"]:
            s33 = e33_sc["evaluation"]["per_scene"][scene]
            s34 = eval_lin["per_scene"][scene]
            if "umeyama_center_err_abs" in s33 and "umeyama_center_err_abs" in s34:
                exp033_cmp["stored_eval_compare"][scene] = {
                    "exp033_abs_median": s33["umeyama_center_err_abs"]["median"],
                    "this_linear_abs_median": s34["umeyama_center_err_abs"]["median"],
                    "abs_diff": abs(s33["umeyama_center_err_abs"]["median"] - s34["umeyama_center_err_abs"]["median"]),
                    "exp033_rel_median": s33["umeyama_center_err_rel_to_scene_rms"]["median"],
                    "this_linear_rel_median": s34["umeyama_center_err_rel_median"],
                }
    exp033_cmp["stored_centers_compare"] = {"n_compared": n_center_cmp, "max_abs_diff_up_to_global_sign": max_center_cmp}
    results["diagnostics"] = {
        "kept_edge_world_direction_err_after_RA_aligned": {
            "per_scene": dir_err_by_scene,
            "overall_errors_deg": E33.stats(dir_err_all),
            "stage_a_camera_frame_t_dir_err_kept_same_scene_deg": E33.stats(kept_same_tcam),
            "note": "world direction error = angle(Q_scene^T (-R_b^T t_ab), unit(c_gt_b - c_gt_a)); includes Stage-A t noise and RA rotation error; eval only",
        },
        "oracle_noise_floor": noise_diag,
        "exp033_reproduction": exp033_cmp,
        "pairs_csv": {"path": os.path.basename(OUT_CSV), "n_rows": len(pair_rows), "columns": pair_fieldnames},
    }
    log(f"  kept-edge aligned world direction error after RA: overall med/p90/max={E33.stats(dir_err_all)['median']:.2f}/{E33.stats(dir_err_all)['p90']:.2f}/{E33.stats(dir_err_all)['max']:.2f} deg (n={len(dir_err_all)}); Stage-A cam-frame t err kept same-scene med={E33.stats(kept_same_tcam)['median']:.2f} deg")
    for scene, d in dir_err_by_scene.items():
        log(f"    [{scene}] kept edges={d['n_edges']} aligned world dir err med/p90/max={d['errors_deg']['median']:.2f}/{d['errors_deg']['p90']:.2f}/{d['errors_deg']['max']:.2f} deg")
    for cname, nd in noise_diag["per_component"].items():
        if "skipped" in nd:
            continue
        sig_txt = "; ".join(f"sigma={k}deg mean rel_med={v['rel_median_mean']:.4f}" for k, v in nd["noisy_gt_directions"].items())
        log(f"  oracle [{cname}/{nd['scene_eval_only']}] GT dirs: linear rel_med={nd['oracle_gt_dirs_linear_rel_median_err']:.2e}, nonlinear rel_med={nd['oracle_gt_dirs_nonlinear_rel_median_err']:.2e} | real data rel_med linear={nd['real_data_linear_rel_median_err']:.4f} -> nonlinear={nd['real_data_nonlinear_rel_median_err']:.4f} | noisy GT dirs: {sig_txt}")
    log(f"  EXP-033 linear reproduction: centers compared={n_center_cmp} max|diff| (up to global sign)={max_center_cmp:.2e}; eval compare={json.dumps(sanitize(exp033_cmp['stored_eval_compare']))}")

    results["comparison"] = comp
    log("\n  --- comparison ---")
    log(f"  overall: median abs {eval_lin['overall']['abs_err']['median']:.4f} -> {eval_nl['overall']['abs_err']['median']:.4f} (reduction {comp['overall_median_abs_reduction']*100:.1f}%); RMS abs {eval_lin['overall']['abs_err_rms']:.4f} -> {eval_nl['overall']['abs_err_rms']:.4f} (reduction {comp['overall_rms_abs_reduction']*100:.1f}%); median rel {eval_lin['overall']['rel_err_median']:.4f} -> {eval_nl['overall']['rel_err_median']:.4f}; RMS rel {eval_lin['overall']['rel_err_rms']:.4f} -> {eval_nl['overall']['rel_err_rms']:.4f}")
    for scene, ps in comp["per_scene"].items():
        log(f"    [{scene}] abs med {ps['linear_abs_median']:.4f}->{ps['nonlinear_abs_median']:.4f}; rel med {ps['linear_rel_median']:.4f}->{ps['nonlinear_rel_median']:.4f} (ratio {ps['rel_median_ratio_nonlinear_over_linear']:.2f}); rel rms {ps['linear_rel_rms']:.4f}->{ps['nonlinear_rel_rms']:.4f} (ratio {ps['rel_rms_ratio_nonlinear_over_linear']:.2f}); Horn mAA {ps['linear_metric_horn_mAA']:.4f}->{ps['nonlinear_metric_horn_mAA']:.4f}")
    log(f"  metric ETs-only: linear score={met_lin['metric_score_percent']:.2f}% mAA={met_lin['breakdown']['mAA_percent']:.2f}% cluster={met_lin['breakdown']['clusterness_percent']:.2f}% -> nonlinear score={met_nl['metric_score_percent']:.2f}% mAA={met_nl['breakdown']['mAA_percent']:.2f}% cluster={met_nl['breakdown']['clusterness_percent']:.2f}% | COLMAP pinhole reference 42.42%/26.92%/100%")

    # ---------------- 6. stairs hard control (Stage A+RA only) ----------------
    log("\n[6] Optional stairs hard control (Stage A+B only; EXP-033 settings; no TA if RA trigger not met)")
    t_s0 = time.perf_counter()
    stairs_ctrl = {"ran": False}
    try:
        labels_s, _ = E33.load_labels("stairs")
        spec_st = E33.DS_SPECS["stairs"]
        names_s, kps_s = E33.load_keypoints_h5(os.path.join(spec_st["feature_dir"], "keypoints.h5"))
        raw_s, mstats_s = E33.load_matches_h5(os.path.join(spec_st["feature_dir"], "matches.h5"), apply_orientation=True)
        db_cams_s = E33.read_db_cameras("stairs")
        db_dims_s = {nm: (db_cams_s[nm]["width"], db_cams_s[nm]["height"]) for nm in db_cams_s}
        rec_cams_s, _ = E33.load_ets_recon_cameras("stairs", db_cams_s)
        K_s, Ksumm_s = E33.build_k_variant("stairs", "db_prior_pinhole", names_s, db_cams_s, db_dims_s, rec_cams=rec_cams_s)
        kp_norm_s = E33.normalise_keypoints(kps_s, K_s, names_s)
        pair_rows_s, edges_s, a_s, a_dt_s = E33.stage_a_run("stairs", "db_prior_pinhole", kp_norm_s, K_s, raw_s, labels_s)
        rel_s = [e for e in edges_s if e["reliable"]]
        ra_s = E33.rotation_averaging(names_s, rel_s, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
        eval_s = E33.eval_global_rotations(ra_s["rotations"], labels_s, spec_st["scene_order"])
        comp_s = E33.component_scene_summary(ra_s, labels_s)
        med_s = eval_s["overall_per_scene_aligned"]["errors_deg"]["median"]
        trig_s = bool(med_s is not None and med_s < STAGE_C_TRIGGER_ROT_MEDIAN_DEG)
        stairs_ctrl = {
            "ran": True, "K_variant": "db_prior_pinhole", "n_images": len(names_s),
            "stage_a_reliable_edges": int(a_s["n_reliable_edges"]),
            "stage_a_reliable_same_cross": [int(a_s["categories"]["same_scene"]["n_reliable_edges"]), int(a_s["categories"]["cross_scene"]["n_reliable_edges"])],
            "stage_a_time_s": float(a_dt_s), "stage_b_time_s": float(ra_s["time_s"]),
            "components_scene_eval_only": comp_s,
            "overall_global_rotation_err_deg": eval_s["overall_per_scene_aligned"]["errors_deg"],
            "per_scene_global_rotation_err_deg": {sc: v["errors_deg"] for sc, v in eval_s["per_scene"].items()},
            "trigger_threshold_deg": STAGE_C_TRIGGER_ROT_MEDIAN_DEG,
            "stage_c_triggered": trig_s,
            "stage_c_run": False,
            "reason": ("stage C trigger not met (RA global median >= 10 deg): translation averaging skipped; stairs RA failure reproduces EXP-033"
                       if not trig_s else "trigger met unexpectedly; TA not run in optional control"),
        }
        log(f"  stairs: images={len(names_s)} reliable_edges={a_s['n_reliable_edges']} (same/cross eval={stairs_ctrl['stage_a_reliable_same_cross']}) RA global rot err med={med_s:.2f} deg p90={eval_s['overall_per_scene_aligned']['errors_deg']['p90']:.2f}; components={[(c['n_nodes'], c['n_edges'], c['scene_composition']) for c in comp_s]}; stage_c_triggered={trig_s} -> {stairs_ctrl['reason']}")
    except Exception as ex:
        stairs_ctrl = {"ran": False, "error": str(ex)}
        log(f"  stairs hard control failed to run: {ex}")
    timings["stairs_control_s"] = time.perf_counter() - t_s0
    results["stairs_control"] = stairs_ctrl

    # ---------------- 7. criteria ----------------
    log("\n[7] Pre-registered criteria")
    sanity_all = bool(syn_dir["passed"] and syn_ta["passed"])
    center_sig = bool(comp["overall_median_abs_reduction"] is not None and comp["overall_rms_abs_reduction"] is not None and
                      comp["overall_median_abs_reduction"] >= 0.20 and comp["overall_rms_abs_reduction"] >= 0.20)
    scene_guard = True
    scene_guard_detail = {}
    for scene, ps in comp["per_scene"].items():
        ratio = ps["rel_median_ratio_nonlinear_over_linear"]
        ok = bool(ratio is not None and ratio <= 1.25)
        scene_guard_detail[scene] = {"ratio": ratio, "ok": ok}
        if not ok:
            scene_guard = False
    metric_nonzero = bool(met_nl["metric_score_percent"] > 0 and met_nl["breakdown"]["mAA_percent"] > 0 and
                          met_nl["breakdown"]["clusterness_percent"] >= met_lin["breakdown"]["clusterness_percent"])
    sanity_ra_ok = bool(sanity_all and ra_ok)
    positive = bool(sanity_ra_ok and scene_guard and (center_sig or metric_nonzero))
    partial = bool((not positive) and sanity_ra_ok and scene_guard and
                   ((comp["overall_median_abs_reduction"] or 0) > 0 or (comp["overall_rms_abs_reduction"] or 0) > 0 or
                    met_nl["metric_score_percent"] > 0))
    verdict = "positive" if positive else ("partial" if partial else "negative")
    results["criteria"] = {
        "sanity_all_passed": sanity_all,
        "ra_reproduction_passed": ra_ok,
        "sanity_and_ra": sanity_ra_ok,
        "center_overall_significant": center_sig,
        "center_overall_significant_threshold": 0.20,
        "overall_median_abs_reduction": comp["overall_median_abs_reduction"],
        "overall_rms_abs_reduction": comp["overall_rms_abs_reduction"],
        "scene_guard_no_rel_median_worse_gt_25pct": scene_guard,
        "scene_guard_detail": scene_guard_detail,
        "metric_nonzero": metric_nonzero,
        "metric_linear_score_mAA_cluster": [met_lin["metric_score_percent"], met_lin["breakdown"]["mAA_percent"], met_lin["breakdown"]["clusterness_percent"]],
        "metric_nonlinear_score_mAA_cluster": [met_nl["metric_score_percent"], met_nl["breakdown"]["mAA_percent"], met_nl["breakdown"]["clusterness_percent"]],
        "verdict": verdict, "positive": positive,
        "note": "metric-level parity with COLMAP not required for positive; reported separately as limitation",
    }
    log(f"  sanity_all={sanity_all} ra_ok={ra_ok} center_overall_significant={center_sig} (median_abs_reduction={comp['overall_median_abs_reduction']*100:.1f}%>=20%, rms_abs_reduction={comp['overall_rms_abs_reduction']*100:.1f}%>=20%) scene_guard={scene_guard} {sanitize(scene_guard_detail)} metric_nonzero={metric_nonzero} -> verdict={verdict.upper()}")

    # ---------------- 8. cleanup tmp + integrity + resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-034_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    timings["cleanup_s"] = time.perf_counter() - t_clean0
    results["cleanup"] = cleanup

    snap_after = snapshot_targets(snap_targets)
    integrity_all = compare_snapshots(snap_before, snap_after)
    snap_before_prot = {k: v for k, v in snap_before.items() if k in set(BASE_PROTECTED) or any(k.startswith(t + "/") for t in BASE_PROTECTED if os.path.isdir(os.path.join(ROOT, t)))}
    snap_after_prot = {k: v for k, v in snap_after.items() if k in snap_before_prot}
    integrity_prot = compare_snapshots(snap_before_prot, snap_after_prot)
    exp_log_after = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns), "size": int(os.stat(exp_log_path).st_size)}
    results["integrity"] = {
        "protected_targets": BASE_PROTECTED,
        "extra_readonly_targets": EXTRA_READONLY,
        "protected_snapshot_compare": integrity_prot,
        "all_targets_snapshot_compare": integrity_all,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after),
        "experiment_log_before": exp_log_before, "experiment_log_after_script": exp_log_after,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change); EXP-033 artifacts and __pycache__ are extra read-only checks.",
    }

    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    results["resources"] = res_summary
    results["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["ok"] = True

    log("\n[8] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(sanitize(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033 artifacts/__pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {results['integrity']['experiment_log_untouched_by_script']}")
    log("\n[9] Done. Results JSON: work/experiments/EXP-034_results.json")

    write_json(OUT_JSON, results)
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
