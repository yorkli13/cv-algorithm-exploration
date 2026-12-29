#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-035: Lightweight local Global-SfM closure on ETs -- multi-view feature tracks,
DLT triangulation, and sparse robust Bundle Adjustment on top of EXP-033/EXP-034.

Inputs (read-only):
  - work/featureout/ETs/{keypoints.h5,matches.h5,colmap.db,colmap_rec_aliked/0}
  - work/experiments/EXP-033_rotation_averaging.py / EXP-033_results.json (RA)
  - work/experiments/EXP-034_global_translation_averaging.py / EXP-034_results.json (TA + metric protocol)
  - data/train_labels.csv, data/train_thresholds.csv (GT used ONLY for evaluation / sanity / diagnostics)

Fixed coordinate convention (identical to EXP-033/034):
  X_cam_i = R_i X_world + t_i = R_i (X_world - c_i),  c_i = -R_i^T t_i,  t_i = -R_i c_i
  normalized pinhole: x_norm = (u - cx)/f, v_norm = (v - cy)/f
  projection in pixels: u = f * X_cam.x / X_cam.z + cx, v = f * X_cam.y / X_cam.z + cy
  normalized camera matrix (world -> normalized image): P_i = [R_i | -R_i c_i]
  canonical pair (a,b), a<b: R_ab = R_b R_a^T, t_ab = -R_b(c_b-c_a), d_ab = -R_b^T t_ab || (c_b-c_a)

Pipeline:
  1. Reproduce EXP-033 Stage A/B (ETs primary recon_pinhole K) and EXP-034 Stage C nonlinear TA
     centers read-only; verify exact reproduction of RA rotations, TA centers, center errors and metric.
  2. Build multi-view keypoint tracks ONLY on the reliable rotation-consistent 2-core edges of the
     two pure components (cluster0 = another_ET 10 nodes/31 edges; cluster1 = ET 9 nodes/25 edges).
     Greedy conflict-aware union-find (edges sorted by nvalid desc; image-disjoint merge; conflicting
     match discarded; deterministic canonical track order).
  3. Linear DLT triangulation per track with P_i = [R_i | -R_i c_i^init]; reject non-positive depth,
     RMS reprojection error >= 20 px, or max ray parallax < 2 deg. Record track/reprojection stats.
  4. Deterministic sampling: up to 2000 valid tracks per component, preferring tracks with >=3 views,
     then longer tracks, higher parallax, lower RMS reprojection error, canonical track id.
  5. Sparse robust Bundle Adjustment (scipy least_squares trf, soft_l1 f_scale=4 px, max_nfev=40,
     analytic sparse Jacobian verified against finite differences):
       - BA_fixedR (primary): variables = free camera centers + all 3D points; RA rotations fixed.
         Gauge: root center = 0; one gauge coordinate c_g[a] = initial value (exact scale+translation gauge).
       - BA_jointR (secondary, time permitting): initialize from BA_fixedR; also optimize non-root
         rotations with left perturbation R_i = exp([delta_i]_x) R_i^0, root rotation fixed (rotation gauge).
  6. Evaluate (GT only here): per GT scene Umeyama similarity alignment of camera centers (abs/rel
     median, RMS), third_party/metric.py score/mAA/clusterness on temporary filtered ETs GT/threshold
     files, per-scene Horn analog; compare vs EXP-034 baseline and COLMAP references; eval-only
     diagnostics (implied world direction errors, rotation errors).

Outputs: work/experiments/EXP-035_preregistration.json, EXP-035_results.json, EXP-035_analysis.log,
         EXP-035_tracks_summary.csv, EXP-035_submission.csv (BA_fixedR primary),
         EXP-035_submission_jointR.csv, EXP-035_submission_baseline.csv (report written separately).
Pure CPU, 4 threads. Never modifies featureout/data/core/protected files. No Kaggle submission.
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
import scipy
from scipy.optimize import least_squares
from scipy import sparse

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
# Paths & pre-registered fixed configuration
# ---------------------------------------------------------------------------
SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")
TMP_DIR = os.path.join(EXP_DIR, "EXP-035_tmp")
DATA_ROOT = os.path.join(ROOT, "data")
FEATUREOUT = os.path.join(ROOT, "work", "featureout")
E33_PATH = os.path.join(EXP_DIR, "EXP-033_rotation_averaging.py")
E34_PATH = os.path.join(EXP_DIR, "EXP-034_global_translation_averaging.py")
E33_JSON_PATH = os.path.join(EXP_DIR, "EXP-033_results.json")
E34_JSON_PATH = os.path.join(EXP_DIR, "EXP-034_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-035_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-035_analysis.log")
OUT_CSV = os.path.join(EXP_DIR, "EXP-035_tracks_summary.csv")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-035_preregistration.json")
OUT_SUB_PRIMARY = os.path.join(EXP_DIR, "EXP-035_submission.csv")
OUT_SUB_JOINT = os.path.join(EXP_DIR, "EXP-035_submission_jointR.csv")
OUT_SUB_BASELINE = os.path.join(EXP_DIR, "EXP-035_submission_baseline.csv")

SEED = 20261222
STAGE_C_RESID_THRESH_DEG = 5.0
MAX_TRACKS_PER_COMPONENT = 2000      # deterministic cap on BA 3D points per component
MIN_TRACK_LEN = 2
REPROJ_RMS_MAX_PX = 20.0             # valid 3D point gate (track RMS reprojection error, px)
PARALLAX_MIN_DEG = 2.0               # valid 3D point gate (max pairwise ray angle)
DEPTH_MIN = 1e-9                     # positive depth in all views
BA_LOSS = "soft_l1"
BA_F_SCALE_PX = 4.0                  # same 4 px scale as EXP-033 E threshold
BA_MAX_NFEV = 50                     # within requested 20-50
BA_XTOL = 1e-7
BA_FTOL = 1e-7
BA_GTOL = 1e-7
BA_Z_MIN = 1e-4                      # numerical depth floor in projection (penalize behind-camera)
BA_X_SCALE = "jac"
EXP034_RA_MEDIAN_TOL_DEG = 0.05
EXP034_REPRO_TOL_CENTER = 1e-6
EXP034_REPRO_TOL_METRIC = 1e-6

PRE_REG = {
    "experiment_id": "EXP-035",
    "title": "Lightweight local Global-SfM closure on ETs: multi-view tracks, DLT triangulation and robust Bundle Adjustment on EXP-033 RA + EXP-034 TA initialization",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": "GT labels (data/train_labels.csv) are used ONLY for evaluation, category statistics, coordinate-convention validation and eval-only diagnostics. GT never participates in track building, triangulation gates, track selection, BA variables/residuals/loss/gauge, scene labels or submission generation.",
    "hypotheses": {
        "H1_ba_center": "Starting from EXP-033 RA rotations (median global rot error ~1.48 deg) and EXP-034 nonlinear TA centers (relative median center error ~3.75% overall; another_ET 4.95%, ET 3.47%), multi-view triangulation + robust BA (centers+3D points with fixed rotations, then optionally joint rotations) converges in reprojection error. BA may refine center shape beyond angle-only TA, but fixed ~1.5 deg rotation error can also bias center updates; hence center improvement is not assumed and will be judged against pre-registered criteria.",
        "H2_metric": "If BA center accuracy improves materially, metric score/mAA may exceed the EXP-034 baseline (score 3.77%, mAA 1.92%, clusterness 100%); given baseline error 3.5-5% of scene RMS vs thresholds 0.2-1% (0.002-0.04 m), only marginal metric change is likely unless center errors drop by an order of magnitude.",
        "H3_tracks": "The reliable component edges are dense (57,195 raw match rows over 56 active edges); conflict-aware keypoint tracks yield thousands of multi-view tracks per component; linear DLT with RA/TA initialization gives positive-depth tracks with median RMS reprojection error a few px, sufficient for local sparse BA on a deterministic 2000-track cap per component.",
    },
    "coordinate_convention": {
        "pose": "X_cam_i = R_i X_world + t_i = R_i (X_world - c_i); c_i = -R_i^T t_i; t_i = -R_i c_i",
        "projection": "per-image SIMPLE_PINHOLE K (primary recon_pinhole from featureout ETs colmap_rec_aliked/0 with legality gate/fallback, identical EXP-033): x_norm=(u-cx)/f, y_norm=(v-cy)/f; u_px=f*X_cam.x/X_cam.z+cx; v_px=f*X_cam.y/X_cam.z+cy; P_norm=[R|-R c]",
        "relative_pose": "canonical (a,b), a<b: R_ab=R_b R_a^T, t_ab=-R_b(c_b-c_a), d_ab=-R_b^T t_ab || unit(c_b-c_a)",
        "sanity": "synthetic h5 orientation unit test; synthetic multi-camera projection + DLT + gauge-similarity invariance test; synthetic fixedR/jointR BA test; analytic sparse Jacobian directional finite-difference check on real initial states; exact EXP-033 RA / EXP-034 TA/metric reproduction checks",
    },
    "reuse": {
        "exp033": "read-only import of EXP-033 script; re-run ETs recon_pinhole K Stage A (raw>=15, 5-point E RANSAC threshold 4/sqrt(f1 f2), prob .999, maxIters 1000, seed 20261222; reliable edge nE>=30 & ratio>=0.5 & cheirality>=0.8) and Stage B RA (soft_l1 f_scale=0.05 rad, max_nfev=200); verify median global rot error diff <0.05 deg and root-gauge rotation max abs diff <1e-6 vs EXP-033_results.json",
        "exp034": "read-only import of EXP-034 script; re-run Stage C edge filter (post-RA residual <5 deg), connected components, 2-core pruning, linear spectral TA + oriented nonlinear soft_l1 TA; verify nonlinear centers max abs diff <1e-6 vs EXP-034_results.json and baseline metric/center eval reproduction (score 3.773584905660378, mAA 1.9230769230769231, clusterness 100)",
    },
    "tracks_triangulation": {
        "edge_set": "active edges of the two EXP-034 2-core components (cluster0 another_ET 10 nodes/31 edges; cluster1 ET 9 nodes/25 edges); cross-scene/outlier edges excluded",
        "track_rule": "keypoint-level greedy conflict-aware union-find on canonical raw matches; edges sorted by (-nvalid, a, b); rows in stored order; merge two observation tracks only if their image sets are disjoint; if same root already linked ignore; if image sets overlap record conflict and discard that match edge; require >=2 observations (at most one keypoint per image); canonical track order by sorted tuple of (image, kp_idx)",
        "dlt": "per track solve homogeneous A (2L x 4) rows [x*P3-P1; y*P3-P2] in normalized pixel coords, P_i=[R_i|-R_i c_i^init], smallest right singular vector via SVD",
        "valid_point_gates": {"positive_depth_all_views": True, "depth_min": DEPTH_MIN, "track_rms_reproj_px_lt": REPROJ_RMS_MAX_PX, "track_parallax_max_pairwise_angle_deg_ge": PARALLAX_MIN_DEG, "min_track_length": MIN_TRACK_LEN},
        "ba_sampling": {"max_tracks_per_component": MAX_TRACKS_PER_COMPONENT, "selection": "valid tracks sorted by (0 if length>=3 else 1, -length, -parallax_deg, rms_reproj_px, track_id), take first 2000; record whether cap binds", "random_seed": SEED, "note": "deterministic sorting; no random subsetting needed"},
    },
    "ba": {
        "method_primary": "BA_fixedR: optimize free camera centers + all 3D points; RA rotations fixed",
        "method_secondary": "BA_jointR: initialized from BA_fixedR; optimize non-root camera rotations (left perturbation exp(delta) R_i^0) + free camera centers + 3D points; root rotation fixed",
        "gauge": "per component: root camera center fixed to 0; gauge camera g = non-root node with max initial distance from root, gauge axis a = argmax_k |c_g[k]-c_root[k]|, coordinate c_g[a] fixed to its initial value (exact scale+translation gauge); jointR additionally fixes root rotation R_root (rotation gauge)",
        "residuals": "per selected track observation (i,k): 2D pixel residual [f_i*(X_cam.x/max(X_cam.z,1e-4))+cx_i - u_k, f_i*(X_cam.y/max(...))+cy_i - v_k], X_cam=R_i(X_p-c_i); x_scale='jac'",
        "optimizer": {"library": "scipy.optimize.least_squares", "method": "trf", "loss": BA_LOSS, "f_scale_px": BA_F_SCALE_PX, "max_nfev": BA_MAX_NFEV, "xtol": BA_XTOL, "ftol": BA_FTOL, "gtol": BA_GTOL, "x_scale": BA_X_SCALE, "jacobian": "analytic sparse CSR (verified against finite differences)"},
        "note": "fixed loss/scale/weights/caps/iterations, no parameter grid search",
    },
    "evaluation": {
        "center_error": "per GT scene Umeyama similarity alignment of estimated camera centers to GT centers c_gt=-R_gt^T t_gt; absolute error stats and relative-to-GT-scene-RMS stats (rel median, rel RMS); overall over 19 estimated non-outlier images; recompute baseline EXP-034 nonlinear TA and verify identical",
        "metric": "ETs-only third_party/metric.py::score(inl_cf=0, strict_cf=-1, combo_mode=harmonic default, skip_top_thresholds=2, to_dec=3) on temporary filtered ETs GT/threshold files in EXP-035_tmp (cleaned) + explicit breakdown crosscheck; submission scene labels GT-free: cluster0 (10 nodes), cluster1 (9 nodes), 3 images without centers -> outliers NaN; pose t_i=-R_i c_i (R_i=RA, or jointR rotations for BA_jointR)",
        "comparators": "EXP-034 nonlinear baseline (recomputed, expected score 3.77%/mAA 1.92%/clusterness 100%), EXP-034 linear 0/0/100, COLMAP pinhole EXP-001 reference 42.42%/26.92%/100%, simple-radial EXP-023 reference 61.94%/44.87% (references not rerun)",
        "eval_only_diagnostics": "world direction errors of component edges implied by centers vs GT (per-scene RA Kabsch alignment), jointR rotation error vs RA/GT (per-scene Kabsch), reprojection error distributions before/after BA",
    },
    "criteria": {
        "sanity_reproduction": "orientation unit test + synthetic projection/DLT/gauge sanity + synthetic BA sanity + real-state analytic Jacobian directional checks (<1e-4 rel err) pass; EXP-033 RA reproduction (median diff <0.05 deg, rotation matrix diff <1e-6); EXP-034 baseline reproduction (nonlinear centers max diff <1e-6, metric score/mAA/clusterness match stored, center eval rel median match stored)",
        "ba_converged": "for the given BA method, both component runs success=True, scipy cost_final <= cost_initial, selected-track reproj RMS after < before, finite values, all post-BA selected-observation depths > 0",
        "center_improved": "vs recomputed EXP-034 nonlinear baseline: (overall abs median reduction >=20% AND overall abs RMS reduction >=20%) OR (at least one GT scene has relative-median reduction >=20% or abs-median reduction >=20%, AND the other scene's relative-median ratio <=1.25)",
        "metric_improved": "clusterness == 100% AND (mAA > baseline mAA OR score > baseline score) (strictly greater than EXP-034 baseline 1.9230769230769231% / 3.773584905660378%)",
        "positive": "sanity_reproduction AND ba_converged AND center_improved AND metric_improved",
        "partial": "sanity_reproduction AND ba_converged AND (some positive center reduction or metric improvement) but positive not met",
        "negative": "otherwise",
        "overall_verdict": "positive if BA_fixedR (primary) or BA_jointR (secondary) meets positive; report both method verdicts separately and state primary vs secondary",
    },
}


def log(msg=""):
    s = str(msg)
    print(s, flush=True)
    LOG_LINES.append(s)


LOG_LINES = []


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
# Read-only load of EXP-033 / EXP-034 reference implementations
# ---------------------------------------------------------------------------
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E33 = _load_module("exp033_ref_for_exp035", E33_PATH)
E34 = _load_module("exp034_ref_for_exp035", E34_PATH)
E34.E33 = E33


# ---------------------------------------------------------------------------
# Snapshot / integrity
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
    "work/experiments/EXP-034_global_translation_averaging.py",
    "work/experiments/EXP-034_results.json",
    "work/experiments/EXP-034_report.md",
    "work/experiments/EXP-034_pairs.csv",
    "work/experiments/EXP-034_preregistration.json",
    "work/experiments/EXP-034_analysis.log",
    "work/experiments/EXP-034_submission.csv",
    "work/experiments/EXP-034_submission_linear.csv",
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
                "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "sha256": sha256_file(fp),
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
# SO(3) helpers (for analytic jointR Jacobian)
# ---------------------------------------------------------------------------
def skew_batch(v):
    v = np.asarray(v, dtype=np.float64)
    single = v.ndim == 1
    if single:
        v = v[None, :]
    out = np.zeros((v.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 1] = -v[:, 2]
    out[:, 0, 2] = v[:, 1]
    out[:, 1, 0] = v[:, 2]
    out[:, 1, 2] = -v[:, 0]
    out[:, 2, 0] = -v[:, 1]
    out[:, 2, 1] = v[:, 0]
    return out[0] if single else out


def so3_left_jac_batch(w):
    """Left Jacobian J_l(w) of SO(3): exp([w+eps]_x) ~ exp([J_l(w) eps]_x) exp([w]_x)."""
    w = np.asarray(w, dtype=np.float64)
    single = (w.ndim == 1)
    if single:
        w = w[None, :]
    theta2 = np.sum(w * w, axis=1)
    theta = np.sqrt(np.maximum(theta2, 0.0))
    small = theta < 1e-3
    ts = np.where(small, 1.0, theta)
    B = np.where(small, 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
                 (1.0 - np.cos(theta)) / (ts * ts))
    C = np.where(small, 1.0 / 6.0 - theta2 / 120.0 + theta2 * theta2 / 5040.0,
                 (theta - np.sin(theta)) / (ts * ts * ts))
    K = skew_batch(w)
    K2 = np.einsum("nij,njk->nik", K, K)
    I = np.broadcast_to(np.eye(3, dtype=np.float64), (w.shape[0], 3, 3))
    J = I + B[:, None, None] * K + C[:, None, None] * K2
    return J[0] if single else J


# ---------------------------------------------------------------------------
# DLT triangulation helper (general, used by sanity and real tracks)
# ---------------------------------------------------------------------------
def dlt_solve_normalized(obs_norm, P_list):
    """obs_norm: list of (x_norm,y_norm); P_list: list of 3x4 normalized camera matrices."""
    n = len(obs_norm)
    A = np.empty((2 * n, 4), dtype=np.float64)
    for k, ((x, y), P) in enumerate(zip(obs_norm, P_list)):
        A[2 * k] = x * P[2] - P[0]
        A[2 * k + 1] = y * P[2] - P[1]
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-15 or not np.all(np.isfinite(Xh)):
        return None
    X = Xh[:3] / Xh[3]
    if not np.all(np.isfinite(X)):
        return None
    return X


# ---------------------------------------------------------------------------
# BAModel: robust sparse BA with centers (+ optional rotations) + 3D points
# ---------------------------------------------------------------------------
class BAModel:
    def __init__(self, centers_init, R_init, root_idx, obs_point, obs_node, obs_px,
                 obs_f, obs_cx, obs_cy, joint=False):
        self.C0 = np.asarray(centers_init, dtype=np.float64).copy()
        self.R0 = np.asarray(R_init, dtype=np.float64).copy()
        self.n = int(self.C0.shape[0])
        self.root = int(root_idx)
        self.obs_point = np.asarray(obs_point, dtype=np.int64)
        self.obs_node = np.asarray(obs_node, dtype=np.int64)
        self.obs_px = np.asarray(obs_px, dtype=np.float64)
        self.obs_f = np.asarray(obs_f, dtype=np.float64)
        self.obs_cx = np.asarray(obs_cx, dtype=np.float64)
        self.obs_cy = np.asarray(obs_cy, dtype=np.float64)
        self.m = int(self.obs_point.shape[0])
        self.P = int(self.obs_point.max()) + 1 if self.m > 0 else 0
        self.joint = bool(joint)
        # gauge: root center = 0; fix one coordinate of the non-root camera farthest from root
        dist = np.linalg.norm(self.C0 - self.C0[self.root], axis=1)
        dist[self.root] = -1.0
        g = int(np.argmax(dist))
        if dist[g] <= 1e-9:
            raise ValueError("degenerate gauge camera: all centers equal root")
        axis = int(np.argmax(np.abs(self.C0[g] - self.C0[self.root])))
        self.gauge_node = g
        self.gauge_axis = axis
        self.gauge_value = float(self.C0[g, axis])
        self.C_template = np.zeros((self.n, 3), dtype=np.float64)
        self.C_template[self.root] = 0.0
        self.C_template[g, axis] = self.gauge_value
        # center parameter columns
        self.col_center = np.full((self.n, 3), -1, dtype=np.int64)
        k = 0
        for i in range(self.n):
            for kk in range(3):
                if i == self.root:
                    continue
                if i == g and kk == axis:
                    continue
                self.col_center[i, kk] = k
                k += 1
        self.n_center_free = k
        self.point_offset = k
        k2 = self.point_offset + 3 * self.P
        self.rot_offset = k2
        self.rot_local = np.full(self.n, -1, dtype=np.int64)
        self.nonroot_nodes = np.array([i for i in range(self.n) if i != self.root], dtype=np.int64)
        if self.joint:
            for rr, i in enumerate(self.nonroot_nodes):
                self.rot_local[i] = rr
            self.n_rot_free = int(len(self.nonroot_nodes))
        else:
            self.n_rot_free = 0
        self.n_params = k2 + 3 * self.n_rot_free
        self._col3 = np.arange(3, dtype=np.int64)
        self._rows2 = np.arange(2, dtype=np.int64)

    def initial_x(self, X_init):
        x = np.zeros(self.n_params, dtype=np.float64)
        cols = self.col_center.ravel()
        mask = cols >= 0
        # col_center was assigned in row-major order of free entries, so x[:n_center_free]
        # holds the free center coordinates in that same order.
        x[:self.n_center_free] = self.C0.ravel()[mask]
        x[self.point_offset:self.point_offset + 3 * self.P] = np.asarray(X_init, dtype=np.float64).reshape(-1)
        return x

    def unpack(self, x):
        Cflat = self.C_template.ravel().copy()
        cols = self.col_center.ravel()
        mask = cols >= 0
        Cflat[mask] = x[cols[mask]]
        C = Cflat.reshape(self.n, 3)
        X = x[self.point_offset:self.point_offset + 3 * self.P].reshape(self.P, 3)
        delta = np.zeros((self.n, 3), dtype=np.float64)
        if self.joint:
            raw = x[self.rot_offset:self.rot_offset + 3 * self.n_rot_free].reshape(self.n_rot_free, 3)
            delta[self.nonroot_nodes] = raw
            R_cur = np.einsum("nij,njk->nik", E33.so3_exp_batch(delta), self.R0)
        else:
            R_cur = self.R0
        return C, X, R_cur, delta

    def _forward(self, x):
        C, X, R_cur, delta = self.unpack(x)
        d = X[self.obs_point] - C[self.obs_node]
        R_obs = R_cur[self.obs_node]
        w = np.einsum("mij,mj->mi", R_obs, d)
        z = w[:, 2]
        z_safe = np.maximum(z, BA_Z_MIN)
        invz = 1.0 / z_safe
        u = self.obs_f * w[:, 0] * invz + self.obs_cx
        v = self.obs_f * w[:, 1] * invz + self.obs_cy
        return C, X, R_cur, delta, R_obs, w, z, z_safe, invz, u, v

    def residual(self, x):
        _, _, _, _, _, _, _, _, _, u, v = self._forward(x)
        r = np.empty(2 * self.m, dtype=np.float64)
        r[0::2] = u - self.obs_px[:, 0]
        r[1::2] = v - self.obs_px[:, 1]
        return r

    def jacobian(self, x):
        _, _, _, delta, R_obs, w, z, z_safe, invz, _, _ = self._forward(x)
        m = self.m
        f = self.obs_f
        Jp = np.zeros((m, 2, 3), dtype=np.float64)
        Jp[:, 0, 0] = f * invz
        Jp[:, 0, 2] = -f * w[:, 0] * invz * invz
        Jp[:, 1, 1] = f * invz
        Jp[:, 1, 2] = -f * w[:, 1] * invz * invz
        JX = np.einsum("mab,mbc->mac", Jp, R_obs)  # d(u,v)/dX_p = Jp @ R_i (m,2,3)
        rows_pt = (2 * np.arange(m, dtype=np.int64)[:, None, None]
                   + self._rows2[None, :, None]
                   + np.zeros((1, 1, 3), dtype=np.int64))
        cols_pt = (self.point_offset
                   + 3 * self.obs_point[:, None, None]
                   + self._col3[None, None, :]
                   + np.zeros((1, 2, 1), dtype=np.int64))
        rows_list = [rows_pt.ravel()]
        cols_list = [cols_pt.ravel()]
        vals_list = [JX.ravel()]
        # centers: d(u,v)/dc_i = -Jp @ R_i
        cc = self.col_center[self.obs_node]  # (m,3)
        cc_b = np.broadcast_to(cc[:, None, :], (m, 2, 3))
        mask_c = cc_b >= 0
        rows_c = np.broadcast_to(rows_pt, (m, 2, 3))
        rows_list.append(rows_c[mask_c])
        cols_list.append(cc_b[mask_c])
        vals_list.append((-JX)[mask_c])
        if self.joint:
            # left perturbation R_i = exp(delta_i) R0_i:
            # d(X_cam)/d(delta) = -[w]_x J_l(delta); d(u,v)/d(delta) = Jp @ (-[w]_x J_l)
            delta_obs = delta[self.obs_node]
            Jl = so3_left_jac_batch(delta_obs)
            Sk = skew_batch(w)
            Jd = -np.einsum("mab,mbc,mcd->mad", Jp, Sk, Jl)  # (m,2,3)
            rl = self.rot_local[self.obs_node]
            rc = np.where(rl[:, None] >= 0,
                          self.rot_offset + 3 * np.maximum(rl, 0)[:, None] + self._col3[None, :],
                          -1)
            rc_b = np.broadcast_to(rc[:, None, :], (m, 2, 3))
            mask_r = rc_b >= 0
            rows_list.append(rows_c[mask_r])
            cols_list.append(rc_b[mask_r])
            vals_list.append(Jd[mask_r])
        rows_all = np.concatenate(rows_list)
        cols_all = np.concatenate(cols_list)
        vals_all = np.concatenate(vals_list)
        return sparse.csr_matrix((vals_all, (rows_all, cols_all)), shape=(2 * m, self.n_params))

    def obs_errors_px(self, x):
        _, _, _, _, _, _, z, _, _, u, v = self._forward(x)
        err = np.hypot(u - self.obs_px[:, 0], v - self.obs_px[:, 1])
        return err, z

    def points(self, x):
        return x[self.point_offset:self.point_offset + 3 * self.P].reshape(self.P, 3).copy()


def reproj_stats(err, obs_point, n_tracks):
    err = np.asarray(err, dtype=np.float64)
    obs = {
        "n_obs": int(err.size),
        "median_px": float(np.median(err)),
        "mean_px": float(np.mean(err)),
        "p90_px": float(np.percentile(err, 90)),
        "max_px": float(np.max(err)),
        "rms_px": float(np.sqrt(np.mean(err * err))),
        "n_lt_2px": int(np.sum(err < 2.0)),
        "n_lt_4px": int(np.sum(err < 4.0)),
        "n_lt_8px": int(np.sum(err < 8.0)),
        "n_lt_20px": int(np.sum(err < 20.0)),
    }
    sumsq = np.bincount(obs_point, weights=err * err, minlength=n_tracks)
    counts = np.bincount(obs_point, minlength=n_tracks)
    trms = np.sqrt(sumsq / np.maximum(counts, 1))
    trk = {
        "n_tracks": int(n_tracks),
        "n_obs_per_track_min_median_max": [int(counts.min()), float(np.median(counts)), int(counts.max())],
        "median_px": float(np.median(trms)),
        "mean_px": float(np.mean(trms)),
        "p90_px": float(np.percentile(trms, 90)),
        "max_px": float(np.max(trms)),
        "rms_px": float(np.sqrt(np.mean(trms * trms))),
    }
    return {"obs": obs, "track_rms": trk}


def directional_jacobian_check(model, x0, seed=SEED, eps=1e-6, n_random=4):
    rng = np.random.default_rng(seed)
    J = model.jacobian(x0)
    dirs = []
    for idx in (0, min(model.point_offset, model.n_params - 1), model.point_offset):
        e = np.zeros(model.n_params, dtype=np.float64)
        e[idx] = 1.0
        dirs.append(("e%d" % idx, e))
    if model.joint:
        e = np.zeros(model.n_params, dtype=np.float64)
        e[model.rot_offset] = 1.0
        dirs.append(("e_rot%d" % model.rot_offset, e))
    for k in range(n_random):
        v = rng.normal(0.0, 1.0, model.n_params)
        v /= max(np.linalg.norm(v), 1e-12)
        dirs.append(("rand%d" % k, v))
    rows = []
    max_rel = 0.0
    for name, v in dirs:
        rp = model.residual(x0 + eps * v)
        rm = model.residual(x0 - eps * v)
        fd = (rp - rm) / (2.0 * eps)
        an = J @ v
        abs_err = float(np.max(np.abs(fd - an)))
        denom = max(float(np.max(np.abs(fd))), 1e-9)
        rel_err = abs_err / denom
        max_rel = max(max_rel, rel_err)
        rows.append({"dir": name, "max_abs_err": abs_err, "max_abs_fd": float(denom), "rel_err": float(rel_err)})
    return {"max_rel_err": float(max_rel), "eps": eps, "checks": rows, "passed": bool(max_rel < 1e-4)}


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def orientation_unit_test_035():
    """Synthetic h5 unit test for stored match direction handling (key_1 > key_2 swaps columns)."""
    os.makedirs(TMP_DIR, exist_ok=True)
    kp_path = os.path.join(TMP_DIR, "_unit035_keypoints.h5")
    mt_path = os.path.join(TMP_DIR, "_unit035_matches.h5")
    kp_a = np.arange(12, dtype=np.float32).reshape(6, 2)
    kp_b = (100 + np.arange(10, dtype=np.float32)).reshape(5, 2)
    arr_ba = np.array([[0, 2], [1, 4], [2, 0]], dtype=np.int64)  # stored key_1=b.png > key_2=a.png: (b_idx, a_idx)
    arr_ab = np.array([[5, 0], [3, 1]], dtype=np.int64)          # stored key_1=a.png < key_2=b.png: (a_idx, b_idx)
    with h5py.File(kp_path, "w") as f:
        f.create_dataset("a.png", data=kp_a)
        f.create_dataset("b.png", data=kp_b)
    with h5py.File(mt_path, "w") as f:
        g = f.create_group("b.png")
        g.create_dataset("a.png", data=arr_ba)
        g = f.create_group("a.png")
        g.create_dataset("b.png", data=arr_ab)
    raw_corr, st_corr = E33.load_matches_h5(mt_path, apply_orientation=True)
    raw_bug, _ = E33.load_matches_h5(mt_path, apply_orientation=False)
    expected = np.array([[0, 2], [2, 0], [4, 1], [5, 0], [3, 1]], dtype=np.int64)
    expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
    got = raw_corr[("a.png", "b.png")]
    got_bug = raw_bug[("a.png", "b.png")]
    bounds_ok = bool(np.all((got[:, 0] >= 0) & (got[:, 0] < len(kp_a)) & (got[:, 1] >= 0) & (got[:, 1] < len(kp_b))))
    res = {
        "stored_order_b_gt_a_detected": bool(st_corr["n_key1_gt_key2"] == 1),
        "canonical_rows_expected": expected.tolist(),
        "canonical_rows_loaded": got.tolist(),
        "correct_orientation_rows_match_expected": bool(np.array_equal(got, expected)),
        "buggy_no_flip_rows": got_bug.tolist(),
        "buggy_differs_from_correct": bool(not np.array_equal(got_bug, got)),
        "bounds_ok_on_correct": bounds_ok,
        "passed": bool(np.array_equal(got, expected) and st_corr["n_key1_gt_key2"] == 1 and bounds_ok
                       and not np.array_equal(got_bug, got)),
    }
    for p in (kp_path, mt_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
    return res


def synthetic_projection_triangulation_sanity():
    """Known 3D points + 4 cameras: verify projection convention, DLT triangulation, depth and gauge similarity invariance."""
    rng = np.random.default_rng(SEED)
    N, M = 4, 200
    c_gt = np.array([[-0.6, 0.0, 0.2], [0.6, 0.1, -0.1], [0.0, 0.7, 0.15], [0.1, -0.6, -0.2]], dtype=np.float64)
    R_gt = []
    for i in range(N):
        w = np.array([0.06 * math.sin(1.1 * i + 0.2), 0.07 * math.cos(1.7 * i), 0.08 * (i - 1.5)], dtype=np.float64)
        R_gt.append(E33.so3_exp_single(w))
    R_gt = np.stack(R_gt, axis=0)
    fs = np.array([600.0, 620.0, 590.0, 610.0])
    cx, cy = 320.0, 240.0
    X_gt = np.column_stack([rng.uniform(-2.0, 2.0, M), rng.uniform(-1.5, 1.5, M), rng.uniform(6.0, 10.0, M)])
    Ks = [np.array([[fs[i], 0.0, cx], [0.0, fs[i], cy], [0.0, 0.0, 1.0]]) for i in range(N)]
    t_gt = [-R_gt[i] @ c_gt[i] for i in range(N)]
    # homogeneous projection check + pixel observations
    pix = np.zeros((N, M, 2), dtype=np.float64)
    max_homog_diff = 0.0
    max_roundtrip = 0.0
    for i in range(N):
        Xh = np.hstack([X_gt, np.ones((M, 1))])
        P_px = Ks[i] @ np.hstack([R_gt[i], t_gt[i][:, None]])
        ph = (P_px @ Xh.T).T
        uv_h = ph[:, :2] / ph[:, 2:3]
        Xc = (R_gt[i] @ (X_gt - c_gt[i]).T).T
        uv = np.column_stack([fs[i] * Xc[:, 0] / Xc[:, 2] + cx, fs[i] * Xc[:, 1] / Xc[:, 2] + cy])
        max_homog_diff = max(max_homog_diff, float(np.max(np.abs(uv_h - uv))))
        pix[i] = uv
        cc = -R_gt[i].T @ t_gt[i]
        tt = -R_gt[i] @ c_gt[i]
        max_roundtrip = max(max_roundtrip, float(np.max(np.abs(cc - c_gt[i]))), float(np.max(np.abs(tt - t_gt[i]))))
    min_depth_gt = min(float(np.min((R_gt[i] @ (X_gt - c_gt[i]).T).T[:, 2])) for i in range(N))
    # DLT with normalized camera matrices P=[R|-R c]
    P_norm = [np.hstack([R_gt[i], (-R_gt[i] @ c_gt[i])[:, None]]) for i in range(N)]
    X_est = np.zeros_like(X_gt)
    max_reproj_px = 0.0
    min_depth_tri = 1e9
    n_depth_ok = 0
    for m in range(M):
        obs_norm = [((pix[i, m, 0] - cx) / fs[i], (pix[i, m, 1] - cy) / fs[i]) for i in range(N)]
        X = dlt_solve_normalized(obs_norm, P_norm)
        if X is None:
            continue
        X_est[m] = X
        depths = [(R_gt[i] @ (X - c_gt[i]))[2] for i in range(N)]
        min_depth_tri = min(min_depth_tri, min(depths))
        if all(z > DEPTH_MIN for z in depths):
            n_depth_ok += 1
        for i in range(N):
            Xc = R_gt[i] @ (X - c_gt[i])
            uv = np.array([fs[i] * Xc[0] / Xc[2] + cx, fs[i] * Xc[1] / Xc[2] + cy])
            max_reproj_px = max(max_reproj_px, float(np.linalg.norm(uv - pix[i, m])))
    max_3d_err = float(np.max(np.linalg.norm(X_est - X_gt, axis=1)))
    # wrong sign convention c -> -c in P should be clearly inconsistent (large reproj error or negative depth)
    P_wrong = [np.hstack([R_gt[i], (R_gt[i] @ c_gt[i])[:, None]]) for i in range(N)]
    wrong_reproj = []
    wrong_depth_ok = 0
    for m in range(M):
        obs_norm = [((pix[i, m, 0] - cx) / fs[i], (pix[i, m, 1] - cy) / fs[i]) for i in range(N)]
        X = dlt_solve_normalized(obs_norm, P_wrong)
        if X is None:
            continue
        depths = [(R_gt[i] @ (X - (-c_gt[i])))[2] for i in range(N)]
        if all(z > DEPTH_MIN for z in depths):
            wrong_depth_ok += 1
        errs = []
        for i in range(N):
            Xc = R_gt[i] @ (X - (-c_gt[i]))
            uv = np.array([fs[i] * Xc[0] / Xc[2] + cx, fs[i] * Xc[1] / Xc[2] + cy])
            errs.append(float(np.linalg.norm(uv - pix[i, m])))
        wrong_reproj.append(float(np.median(errs)))
    # gauge similarity invariance: c' = s Q c, X' = s Q X, R' = R Q^T, f same -> identical pixels
    s_g = 2.5
    Q = E33.so3_exp_single(np.array([0.4, -0.3, 0.2], dtype=np.float64))
    c_tr = (s_g * (Q @ c_gt.T)).T
    X_tr = (s_g * (Q @ X_gt.T)).T
    R_tr = np.stack([R_gt[i] @ Q.T for i in range(N)], axis=0)
    max_gauge_pix = 0.0
    for i in range(N):
        Xc0 = (R_gt[i] @ (X_gt - c_gt[i]).T).T
        Xc1 = (R_tr[i] @ (X_tr - c_tr[i]).T).T
        uv0 = np.column_stack([fs[i] * Xc0[:, 0] / Xc0[:, 2] + cx, fs[i] * Xc0[:, 1] / Xc0[:, 2] + cy])
        uv1 = np.column_stack([fs[i] * Xc1[:, 0] / Xc1[:, 2] + cx, fs[i] * Xc1[:, 1] / Xc1[:, 2] + cy])
        max_gauge_pix = max(max_gauge_pix, float(np.max(np.abs(uv0 - uv1))))
    passed = bool(max_homog_diff < 1e-8 and max_roundtrip < 1e-12 and min_depth_gt > 0 and max_3d_err < 1e-6
                  and max_reproj_px < 1e-6 and n_depth_ok == M and wrong_depth_ok < 0.1 * M and max_gauge_pix < 1e-8)
    return {
        "n_cameras": N, "n_points": M, "min_depth_gt": min_depth_gt,
        "max_pixel_homogeneous_vs_direct_diff": max_homog_diff,
        "pose_roundtrip_max_err": max_roundtrip,
        "dlt_max_3d_abs_err": max_3d_err,
        "dlt_max_reproj_px": max_reproj_px,
        "dlt_min_depth": min_depth_tri, "dlt_depth_ok": int(n_depth_ok),
        "wrong_sign_c_depth_ok": int(wrong_depth_ok),
        "wrong_sign_c_median_reproj_px_min_over_points": float(np.min(wrong_reproj)) if wrong_reproj else None,
        "wrong_sign_c_median_reproj_px_median_over_points": float(np.median(wrong_reproj)) if wrong_reproj else None,
        "gauge_similarity_s": s_g, "gauge_similarity_max_pixel_diff": max_gauge_pix,
        "passed": passed,
    }


def synthetic_ba_sanity():
    """Small synthetic BA test: fixedR and jointR decrease cost/reproj and center (rotation) error."""
    rng = np.random.default_rng(SEED + 7)
    n, P = 4, 30
    c_gt = np.array([[-0.5, 0.05, 0.1], [0.55, 0.0, -0.05], [0.05, 0.6, 0.15], [0.0, -0.55, -0.1]], dtype=np.float64)
    R_gt = []
    for i in range(n):
        R_gt.append(E33.so3_exp_single(np.array([0.04 * math.sin(1.3 * i + 0.4), 0.05 * math.cos(1.9 * i), 0.06 * (i - 1.5)])))
    R_gt = np.stack(R_gt, axis=0)
    f, cx, cy = 620.0, 320.0, 240.0
    X_gt = np.column_stack([rng.uniform(-1.8, 1.8, P), rng.uniform(-1.3, 1.3, P), rng.uniform(5.0, 8.0, P)])
    obs_point, obs_node, obs_px = [], [], []
    for i in range(n):
        for p in range(P):
            Xc = R_gt[i] @ (X_gt[p] - c_gt[i])
            uv = np.array([f * Xc[0] / Xc[2] + cx, f * Xc[1] / Xc[2] + cy])
            uv = uv + rng.normal(0.0, 0.3, 2)
            obs_point.append(p); obs_node.append(i); obs_px.append(uv)
    obs_point = np.array(obs_point, dtype=np.int64); obs_node = np.array(obs_node, dtype=np.int64)
    obs_px = np.asarray(obs_px, dtype=np.float64)
    obs_f = np.full(len(obs_point), f); obs_cx = np.full(len(obs_point), cx); obs_cy = np.full(len(obs_point), cy)

    def center_rel_med(C_est):
        u = np.asarray(C_est, dtype=np.float64).T
        g = c_gt.T
        ga = E33.umeyama_similarity(u, g)
        errs = np.linalg.norm(ga - g, axis=0)
        rms = float(np.sqrt(np.mean(np.sum((g - g.mean(axis=1, keepdims=True)) ** 2, axis=0))))
        return float(np.median(errs) / max(rms, 1e-12))

    # fixedR
    C_init = c_gt + rng.normal(0.0, 0.035, c_gt.shape)
    X_init = X_gt + rng.normal(0.0, 0.08, X_gt.shape)
    modelF = BAModel(C_init, R_gt, 0, obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy, joint=False)
    x0F = modelF.initial_x(X_init)
    r0F = modelF.residual(x0F)
    cost0F = E33.robust_cost_soft_l1(r0F, BA_F_SCALE_PX)
    resF = least_squares(modelF.residual, x0F, jac=modelF.jacobian, method="trf", loss=BA_LOSS,
                         f_scale=BA_F_SCALE_PX, x_scale=BA_X_SCALE, max_nfev=BA_MAX_NFEV,
                         xtol=BA_XTOL, ftol=BA_FTOL, gtol=BA_GTOL)
    CF, XF, _, _ = modelF.unpack(resF.x)
    r1F = modelF.residual(resF.x)
    cost1F = E33.robust_cost_soft_l1(r1F, BA_F_SCALE_PX)
    err0F, z0F = modelF.obs_errors_px(x0F)
    err1F, z1F = modelF.obs_errors_px(resF.x)
    rel0F = center_rel_med(C_init)
    rel1F = center_rel_med(CF)

    # jointR: perturbed centers + non-root rotations, root rotation exact (gauge)
    delta_pert = np.zeros((n, 3))
    delta_pert[1:] = rng.normal(0.0, 0.012, (n - 1, 3))
    R_initJ = np.einsum("nij,njk->nik", E33.so3_exp_batch(delta_pert), R_gt)
    modelJ = BAModel(C_init, R_initJ, 0, obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy, joint=True)
    x0J = modelJ.initial_x(X_init)
    r0J = modelJ.residual(x0J)
    cost0J = E33.robust_cost_soft_l1(r0J, BA_F_SCALE_PX)
    resJ = least_squares(modelJ.residual, x0J, jac=modelJ.jacobian, method="trf", loss=BA_LOSS,
                         f_scale=BA_F_SCALE_PX, x_scale=BA_X_SCALE, max_nfev=BA_MAX_NFEV,
                         xtol=BA_XTOL, ftol=BA_FTOL, gtol=BA_GTOL)
    CJ, XJ, RJ, dJ = modelJ.unpack(resJ.x)
    r1J = modelJ.residual(resJ.x)
    cost1J = E33.robust_cost_soft_l1(r1J, BA_F_SCALE_PX)
    err0J, z0J = modelJ.obs_errors_px(x0J)
    err1J, z1J = modelJ.obs_errors_px(resJ.x)
    rot_err_before = [E33.geodesic_deg(R_initJ[i].T @ R_gt[i]) for i in range(1, n)]
    rot_err_after = [E33.geodesic_deg(E33.project_so3(RJ[i]).T @ R_gt[i]) for i in range(1, n)]
    jacF = directional_jacobian_check(modelF, x0F, seed=SEED + 8, n_random=2)
    jacJ = directional_jacobian_check(modelJ, x0J, seed=SEED + 9, n_random=2)
    rel0J = center_rel_med(C_init)
    rel1J = center_rel_med(CJ)
    passed = bool(
        resF.success and cost1F < cost0F and np.sqrt(np.mean(err1F ** 2)) < np.sqrt(np.mean(err0F ** 2))
        and rel1F < rel0F and np.min(z1F) > 0 and
        resJ.success and cost1J < cost0J and np.sqrt(np.mean(err1J ** 2)) < np.sqrt(np.mean(err0J ** 2))
        and np.median(rot_err_after) < np.median(rot_err_before) and rel1J < rel0J and np.min(z1J) > 0 and
        jacF["passed"] and jacJ["passed"]
    )
    return {
        "n_cameras": n, "n_points": P, "n_obs": int(len(obs_point)),
        "fixedR": {
            "success": bool(resF.success), "status": int(resF.status), "nfev": int(resF.nfev),
            "cost": [cost0F, cost1F],
            "reproj_rms_px": [float(np.sqrt(np.mean(err0F ** 2))), float(np.sqrt(np.mean(err1F ** 2)))],
            "center_rel_median_err": [rel0F, rel1F], "jacobian": jacF,
        },
        "jointR": {
            "success": bool(resJ.success), "status": int(resJ.status), "nfev": int(resJ.nfev),
            "cost": [cost0J, cost1J],
            "reproj_rms_px": [float(np.sqrt(np.mean(err0J ** 2))), float(np.sqrt(np.mean(err1J ** 2)))],
            "nonroot_rot_err_deg": [float(np.median(rot_err_before)), float(np.median(rot_err_after))],
            "center_rel_median_err": [rel0J, rel1J], "jacobian": jacJ,
        },
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Track building + triangulation
# ---------------------------------------------------------------------------
def build_tracks_and_triangulate(comp, raw, kps, kp_norm, Kinfo, ra_rotations, centers_init, cid):
    """Build conflict-aware keypoint tracks on component edges, triangulate with DLT, gate points."""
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
        if len(mem) >= MIN_TRACK_LEN:
            key = tuple(sorted(mem))
            all_tracks.append((key, mem))
    all_tracks.sort(key=lambda x: x[0])
    n_tracks_ge2 = len(all_tracks)
    n_tracks_len_hist = {str(k): int(v) for k, v in sorted(len_hist_all.items())}

    nodes = list(comp["nodes"])
    R = {nm: np.asarray(ra_rotations[nm], dtype=np.float64) for nm in nodes}
    C = {nm: np.asarray(centers_init[nm], dtype=np.float64) for nm in nodes}
    P_norm = {nm: np.hstack([R[nm], (-R[nm] @ C[nm])[:, None]]) for nm in nodes}
    P_pix = {nm: np.hstack([R[nm], (-R[nm] @ C[nm])[:, None]]) for nm in nodes}  # K folded below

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
        ok_obs = True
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
            f = Kinfo[im]["f"]
            cx = Kinfo[im]["cx"]
            cy = Kinfo[im]["cy"]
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
        if min_depth <= DEPTH_MIN:
            reject_depth += 1
            continue
        rms = float(np.sqrt(np.mean(errs * errs)))
        if rms >= REPROJ_RMS_MAX_PX:
            reject_rms += 1
            continue
        cosm = rays @ rays.T
        iu = np.triu_indices(L, 1)
        par = float(np.degrees(np.max(np.arccos(np.clip(cosm[iu], -1.0, 1.0))))) if L > 1 else 0.0
        if par < PARALLAX_MIN_DEG:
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
    # select tracks for BA deterministically
    sel = sorted(valid_tracks, key=lambda r: (
        0 if r["length"] >= 3 else 1, -r["length"], -r["parallax_deg"], r["rms_reproj_px"], r["track_id"]))
    selected = sel[:MAX_TRACKS_PER_COMPONENT]
    n_valid_multiview = int(sum(1 for r in valid_tracks if r["length"] >= 3))
    n_selected_multiview = int(sum(1 for r in selected if r["length"] >= 3))
    sel_len_hist = defaultdict(int)
    for r in selected:
        sel_len_hist[r["length"]] += 1
    sel_obs = int(sum(r["length"] for r in selected))
    stats = {
        "component_id": cid,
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
        "ba_sampling": {
            "max_tracks_per_component": MAX_TRACKS_PER_COMPONENT,
            "n_selected_tracks": int(len(selected)),
            "n_selected_multiview_len3plus": int(n_selected_multiview),
            "n_selected_observations": int(sel_obs),
            "selected_length_hist": {str(k): int(v) for k, v in sorted(sel_len_hist.items())},
            "selected_parallax_deg": E33.stats([r["parallax_deg"] for r in selected]),
            "selected_track_rms_reproj_px": E33.stats([r["rms_reproj_px"] for r in selected]),
            "note": "deterministic sort: (len>=3, -length, -parallax, rms, track_id); no random sampling",
        },
        "time_s": float(time.perf_counter() - t_start),
    }
    return selected, stats


# ---------------------------------------------------------------------------
# BA runner per component
# ---------------------------------------------------------------------------
def build_obs_arrays(comp, selected, kps, Kinfo):
    nodes = list(comp["nodes"])
    n_idx = {nm: i for i, nm in enumerate(nodes)}
    obs_point, obs_node = [], []
    obs_px, obs_f, obs_cx, obs_cy = [], [], [], []
    for pi, tr in enumerate(selected):
        for im, kpi in tr["members"]:
            u, v = kps[im][kpi]
            obs_point.append(pi)
            obs_node.append(n_idx[im])
            obs_px.append([float(u), float(v)])
            obs_f.append(float(Kinfo[im]["f"]))
            obs_cx.append(float(Kinfo[im]["cx"]))
            obs_cy.append(float(Kinfo[im]["cy"]))
    return (np.asarray(obs_point, np.int64), np.asarray(obs_node, np.int64),
            np.asarray(obs_px, np.float64), np.asarray(obs_f, np.float64),
            np.asarray(obs_cx, np.float64), np.asarray(obs_cy, np.float64))


def run_ba_fixed_r(comp, selected, obs_arrays, C_init_nodes, R_init_nodes, root_idx):
    t0 = time.perf_counter()
    obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy = obs_arrays
    X_init = np.stack([tr["X"] for tr in selected], axis=0)
    model = BAModel(C_init_nodes, R_init_nodes, root_idx, obs_point, obs_node, obs_px,
                    obs_f, obs_cx, obs_cy, joint=False)
    x0 = model.initial_x(X_init)
    jac_check = directional_jacobian_check(model, x0, seed=SEED + 101, n_random=4)
    err0, z0 = model.obs_errors_px(x0)
    r0 = model.residual(x0)
    cost0 = E33.robust_cost_soft_l1(r0, BA_F_SCALE_PX)
    stats0 = reproj_stats(err0, obs_point, len(selected))
    t_opt0 = time.perf_counter()
    res = least_squares(model.residual, x0, jac=model.jacobian, method="trf", loss=BA_LOSS,
                        f_scale=BA_F_SCALE_PX, x_scale=BA_X_SCALE, max_nfev=BA_MAX_NFEV,
                        xtol=BA_XTOL, ftol=BA_FTOL, gtol=BA_GTOL, verbose=0)
    t_opt = time.perf_counter() - t_opt0
    C1, X1, R_cur, _ = model.unpack(res.x)
    err1, z1 = model.obs_errors_px(res.x)
    r1 = model.residual(res.x)
    cost1 = E33.robust_cost_soft_l1(r1, BA_F_SCALE_PX)
    stats1 = reproj_stats(err1, obs_point, len(selected))
    g = model.gauge_node
    a = model.gauge_axis
    gauge_err = float(abs(C1[g, a] - model.gauge_value))
    root_err = float(np.max(np.abs(C1[model.root])))
    disp = np.linalg.norm(C1 - C_init_nodes, axis=1)
    shape_aligned = E33.umeyama_similarity(C1.T, C_init_nodes.T).T
    disp_aligned = np.linalg.norm(shape_aligned - C_init_nodes, axis=1)
    depth_ok = bool(np.all(z1 > DEPTH_MIN))
    out = {
        "method": "BA_fixedR", "joint": False,
        "n_points": len(selected), "n_obs": len(obs_point),
        "n_params": int(model.n_params),
        "n_center_free_params": int(model.n_center_free),
        "n_point_params": int(3 * len(selected)),
        "gauge": {"root_idx": int(model.root), "root_node": comp["nodes"][model.root],
                  "gauge_node_idx": int(g), "gauge_node": comp["nodes"][g],
                  "gauge_axis": int(a), "gauge_value_initial": float(model.gauge_value),
                  "gauge_value_after": float(C1[g, a]), "gauge_coord_abs_err": gauge_err,
                  "root_center_max_abs": root_err},
        "jacobian_check": jac_check,
        "success": bool(res.success), "status": int(res.status), "message": str(res.message),
        "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
        "cost_initial_computed": float(cost0), "cost_final_computed": float(cost1),
        "cost_final_scipy": float(res.cost), "cost_decreased": bool(cost1 <= cost0 + 1e-12),
        "cost_vs_scipy_abs_diff": float(abs(cost1 - res.cost)),
        "reproj_before": stats0, "reproj_after": stats1,
        "min_depth_before": float(np.min(z0)), "min_depth_after": float(np.min(z1)),
        "all_depths_positive_after": depth_ok,
        "n_nonpositive_depths_after": int(np.sum(z1 <= DEPTH_MIN)),
        "center_disp_root_gauge_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_disp_root_gauge_max": float(np.max(disp)),
        "center_disp_umeyama_aligned_rms": float(np.sqrt(np.mean(disp_aligned * disp_aligned))),
        "center_disp_umeyama_aligned_max": float(np.max(disp_aligned)),
        "time_opt_s": float(t_opt), "time_total_s": float(time.perf_counter() - t0),
        "ok": bool(res.success and cost1 <= cost0 + 1e-12 and np.all(np.isfinite(C1)) and np.all(np.isfinite(X1))
                   and depth_ok and gauge_err < 1e-7 and root_err < 1e-9),
    }
    return {"C": C1, "X": X1, "R": R_cur, "res": res, "model": model, "x": res.x, "info": out}


def run_ba_joint_r(comp, selected, obs_arrays, C_init_nodes, X_init_points, R_init_nodes, root_idx):
    t0 = time.perf_counter()
    obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy = obs_arrays
    model = BAModel(C_init_nodes, R_init_nodes, root_idx, obs_point, obs_node, obs_px,
                    obs_f, obs_cx, obs_cy, joint=True)
    x0 = model.initial_x(X_init_points)
    jac_check = directional_jacobian_check(model, x0, seed=SEED + 202, n_random=4)
    err0, z0 = model.obs_errors_px(x0)
    r0 = model.residual(x0)
    cost0 = E33.robust_cost_soft_l1(r0, BA_F_SCALE_PX)
    stats0 = reproj_stats(err0, obs_point, len(selected))
    t_opt0 = time.perf_counter()
    res = least_squares(model.residual, x0, jac=model.jacobian, method="trf", loss=BA_LOSS,
                        f_scale=BA_F_SCALE_PX, x_scale=BA_X_SCALE, max_nfev=BA_MAX_NFEV,
                        xtol=BA_XTOL, ftol=BA_FTOL, gtol=BA_GTOL, verbose=0)
    t_opt = time.perf_counter() - t_opt0
    C1, X1, R_cur, delta = model.unpack(res.x)
    R_final = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
    err1, z1 = model.obs_errors_px(res.x)
    r1 = model.residual(res.x)
    cost1 = E33.robust_cost_soft_l1(r1, BA_F_SCALE_PX)
    stats1 = reproj_stats(err1, obs_point, len(selected))
    g = model.gauge_node
    a = model.gauge_axis
    gauge_err = float(abs(C1[g, a] - model.gauge_value))
    root_err = float(np.max(np.abs(C1[model.root])))
    disp = np.linalg.norm(C1 - C_init_nodes, axis=1)
    rot_change = np.array([E33.geodesic_deg(R_final[i].T @ R_init_nodes[i]) for i in range(len(R_init_nodes))])
    root_rot_err = float(E33.geodesic_deg(R_final[model.root].T @ R_init_nodes[model.root]))
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", R_final, R_final) - np.eye(3)[None])))
    delta_norm_deg = np.degrees(np.linalg.norm(delta, axis=1))
    depth_ok = bool(np.all(z1 > DEPTH_MIN))
    out = {
        "method": "BA_jointR", "joint": True,
        "n_points": len(selected), "n_obs": len(obs_point),
        "n_params": int(model.n_params),
        "n_center_free_params": int(model.n_center_free),
        "n_point_params": int(3 * len(selected)),
        "n_rot_free_params": int(3 * model.n_rot_free),
        "gauge": {"root_idx": int(model.root), "root_node": comp["nodes"][model.root],
                  "gauge_node_idx": int(g), "gauge_node": comp["nodes"][g],
                  "gauge_axis": int(a), "gauge_value_initial": float(model.gauge_value),
                  "gauge_value_after": float(C1[g, a]), "gauge_coord_abs_err": gauge_err,
                  "root_center_max_abs": root_err, "root_rotation_change_deg": root_rot_err},
        "jacobian_check": jac_check,
        "success": bool(res.success), "status": int(res.status), "message": str(res.message),
        "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
        "cost_initial_computed": float(cost0), "cost_final_computed": float(cost1),
        "cost_final_scipy": float(res.cost), "cost_decreased": bool(cost1 <= cost0 + 1e-12),
        "cost_vs_scipy_abs_diff": float(abs(cost1 - res.cost)),
        "reproj_before": stats0, "reproj_after": stats1,
        "min_depth_before": float(np.min(z0)), "min_depth_after": float(np.min(z1)),
        "all_depths_positive_after": depth_ok,
        "n_nonpositive_depths_after": int(np.sum(z1 <= DEPTH_MIN)),
        "center_disp_vs_fixedR_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_disp_vs_fixedR_max": float(np.max(disp)),
        "rotation_change_vs_RA_deg": E33.stats(rot_change.tolist()),
        "rotation_change_vs_RA_nonroot_deg": E33.stats(rot_change[model.nonroot_nodes].tolist()),
        "rotation_change_vs_RA_root_deg": root_rot_err,
        "delta_vector_norm_deg_stats": E33.stats(delta_norm_deg.tolist()),
        "rotation_matrix_orthogonality_err": ortho_err,
        "time_opt_s": float(t_opt), "time_total_s": float(time.perf_counter() - t0),
        "ok": bool(res.success and cost1 <= cost0 + 1e-12 and np.all(np.isfinite(C1)) and np.all(np.isfinite(X1))
                   and np.all(np.isfinite(R_final)) and depth_ok and gauge_err < 1e-7 and root_err < 1e-9
                   and root_rot_err < 1e-9),
    }
    return {"C": C1, "X": X1, "R": R_final, "delta": delta, "res": res, "model": model, "info": out}


# ---------------------------------------------------------------------------
# Evaluation helpers (GT used ONLY for evaluation here)
# ---------------------------------------------------------------------------
def rel_red(a, b):
    return float(1.0 - b / a) if (a is not None and abs(a) > 1e-15) else None


def compare_eval(base_eval, base_met, eval_m, met_m, scene_order, method_tag):
    comp = {
        "method": method_tag,
        "overall_median_abs_reduction": rel_red(base_eval["overall"]["abs_err"]["median"], eval_m["overall"]["abs_err"]["median"]),
        "overall_rms_abs_reduction": rel_red(base_eval["overall"]["abs_err_rms"], eval_m["overall"]["abs_err_rms"]),
        "overall_median_rel_reduction": rel_red(base_eval["overall"]["rel_err_median"], eval_m["overall"]["rel_err_median"]),
        "overall_rms_rel_reduction": rel_red(base_eval["overall"]["rel_err_rms"], eval_m["overall"]["rel_err_rms"]),
        "metric_score_delta_percent": float(met_m["metric_score_percent"] - base_met["metric_score_percent"]),
        "metric_mAA_delta_percent": float(met_m["breakdown"]["mAA_percent"] - base_met["breakdown"]["mAA_percent"]),
        "metric_clusterness_delta_percent": float(met_m["breakdown"]["clusterness_percent"] - base_met["breakdown"]["clusterness_percent"]),
        "per_scene": {},
    }
    for scene in scene_order:
        bs = base_eval["per_scene"].get(scene, {})
        ms = eval_m["per_scene"].get(scene, {})
        if "umeyama_center_err_abs" not in bs or "umeyama_center_err_abs" not in ms:
            continue
        comp["per_scene"][scene] = {
            "baseline_abs_median": bs["umeyama_center_err_abs"]["median"],
            "method_abs_median": ms["umeyama_center_err_abs"]["median"],
            "abs_median_reduction": rel_red(bs["umeyama_center_err_abs"]["median"], ms["umeyama_center_err_abs"]["median"]),
            "baseline_rel_median": bs["umeyama_center_err_rel_median"],
            "method_rel_median": ms["umeyama_center_err_rel_median"],
            "rel_median_reduction": rel_red(bs["umeyama_center_err_rel_median"], ms["umeyama_center_err_rel_median"]),
            "rel_median_ratio_method_over_baseline": (ms["umeyama_center_err_rel_median"] / bs["umeyama_center_err_rel_median"])
            if bs["umeyama_center_err_rel_median"] > 1e-15 else None,
            "baseline_rel_rms": bs["umeyama_center_err_rel_rms"],
            "method_rel_rms": ms["umeyama_center_err_rel_rms"],
            "rel_rms_ratio_method_over_baseline": (ms["umeyama_center_err_rel_rms"] / bs["umeyama_center_err_rel_rms"])
            if bs["umeyama_center_err_rel_rms"] > 1e-15 else None,
            "baseline_metric_horn_mAA": bs.get("metric_style_horn", {}).get("mAA"),
            "method_metric_horn_mAA": ms.get("metric_style_horn", {}).get("mAA"),
            "baseline_umeyama_hits": bs.get("threshold_hits_umeyama"),
            "method_umeyama_hits": ms.get("threshold_hits_umeyama"),
        }
    return comp


def criteria_for_method(comp, base_met, met_m, ba_info_by_comp, scene_order):
    # ba convergence across both components
    conv_detail = {}
    conv_all = True
    for cid, info in sorted(ba_info_by_comp.items()):
        ok = bool(info["ok"] and info["reproj_after"]["track_rms"]["rms_px"] < info["reproj_before"]["track_rms"]["rms_px"]
                  and info["reproj_after"]["obs"]["rms_px"] < info["reproj_before"]["obs"]["rms_px"])
        conv_detail[str(cid)] = {
            "ok": ok, "success": info["success"], "cost_decreased": info["cost_decreased"],
            "reproj_track_rms_before_after": [info["reproj_before"]["track_rms"]["rms_px"], info["reproj_after"]["track_rms"]["rms_px"]],
            "reproj_obs_rms_before_after": [info["reproj_before"]["obs"]["rms_px"], info["reproj_after"]["obs"]["rms_px"]],
            "all_depths_positive_after": info["all_depths_positive_after"],
        }
        if not ok:
            conv_all = False
    overall_sig = bool(comp["overall_median_abs_reduction"] is not None and comp["overall_rms_abs_reduction"] is not None
                       and comp["overall_median_abs_reduction"] >= 0.20 and comp["overall_rms_abs_reduction"] >= 0.20)
    scene_sig_detail = {}
    scene_sig = False
    for scene in scene_order:
        ps = comp["per_scene"].get(scene)
        if ps is None:
            continue
        significant = bool((ps["rel_median_reduction"] is not None and ps["rel_median_reduction"] >= 0.20)
                           or (ps["abs_median_reduction"] is not None and ps["abs_median_reduction"] >= 0.20))
        ratio = ps["rel_median_ratio_method_over_baseline"]
        other_guard = bool(ratio is not None and ratio <= 1.25)
        scene_sig_detail[scene] = {"significant": significant, "rel_median_ratio": ratio, "other_scene_guard_ok": other_guard}
    for scene in scene_order:
        if scene not in scene_sig_detail:
            continue
        other_ok = all(scene_sig_detail[s2]["other_scene_guard_ok"] for s2 in scene_sig_detail if s2 != scene)
        if scene_sig_detail[scene]["significant"] and other_ok:
            scene_sig = True
            break
    center_improved = bool(overall_sig or scene_sig)
    base_score = base_met["metric_score_percent"]
    base_maa = base_met["breakdown"]["mAA_percent"]
    meth_score = met_m["metric_score_percent"]
    meth_maa = met_m["breakdown"]["mAA_percent"]
    meth_cluster = met_m["breakdown"]["clusterness_percent"]
    metric_improved = bool(meth_cluster >= 100.0 - 1e-9 and (meth_maa > base_maa + 1e-9 or meth_score > base_score + 1e-9))
    positive = bool(conv_all and center_improved and metric_improved)
    partial = bool((not positive) and conv_all and (
        ((comp["overall_median_abs_reduction"] or 0.0) > 0.0) or ((comp["overall_rms_abs_reduction"] or 0.0) > 0.0)
        or any((comp["per_scene"].get(s, {}).get("rel_median_reduction") or 0.0) > 0.0 for s in scene_order)
        or comp["metric_score_delta_percent"] > 1e-9 or comp["metric_mAA_delta_percent"] > 1e-9))
    verdict = "positive" if positive else ("partial" if partial else "negative")
    return {
        "ba_converged": bool(conv_all), "ba_converged_detail": conv_detail,
        "overall_sig": overall_sig, "scene_sig": scene_sig, "scene_sig_detail": scene_sig_detail,
        "center_improved": center_improved,
        "metric_improved": metric_improved,
        "metric_baseline_score_mAA_cluster": [base_score, base_maa, base_met["breakdown"]["clusterness_percent"]],
        "metric_method_score_mAA_cluster": [meth_score, meth_maa, meth_cluster],
        "positive": positive, "partial": partial, "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # write pre-registration before any data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    e33_sha = sha256_file(E33_PATH)
    e34_sha = sha256_file(E34_PATH)

    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                      "size": int(os.stat(exp_log_path).st_size)}
    snap_targets = BASE_PROTECTED + EXTRA_READONLY
    snap_before = snapshot_targets(snap_targets)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 108)
    log("EXP-035: ETs multi-view tracks + DLT triangulation + lightweight robust Bundle Adjustment on EXP-033/034")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"EXP-033 ref sha256={e33_sha} | EXP-034 ref sha256={e34_sha}")
    log(f"pre-registration: {os.path.relpath(OUT_PREREG, ROOT)} sha256={prereg_sha}")
    log("=" * 108)

    results = {
        "meta": {
            "experiment_id": "EXP-035", "script": os.path.basename(SCRIPT_PATH),
            "script_sha256_at_start": script_sha_start,
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "environment": {
                "python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                "h5py": h5py.__version__, "psutil": getattr(psutil, "__version__", None),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count(),
            },
            "exp033_reference_script": os.path.relpath(E33_PATH, ROOT).replace("\\", "/"),
            "exp033_reference_sha256": e33_sha,
            "exp034_reference_script": os.path.relpath(E34_PATH, ROOT).replace("\\", "/"),
            "exp034_reference_sha256": e34_sha,
            "pre_registration": PRE_REG, "pre_registration_file": os.path.basename(OUT_PREREG),
            "pre_registration_sha256": prereg_sha,
        },
        "sanity": {}, "ra_reuse": {}, "baseline_reproduction": {}, "tracks_triangulation": {},
        "ba": {}, "evaluation": {}, "comparison": {}, "diagnostics": {}, "criteria": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 1. sanity checks ----------------
    log("\n[1] Sanity checks (orientation / projection+DLT+gauge / synthetic BA)")
    t0 = time.perf_counter()
    unit_or = orientation_unit_test_035()
    syn_proj = synthetic_projection_triangulation_sanity()
    syn_ba = synthetic_ba_sanity()
    timings["sanity_s"] = time.perf_counter() - t0
    results["sanity"] = {
        "orientation_h5_unit_test": unit_or,
        "synthetic_projection_dlt_gauge": syn_proj,
        "synthetic_ba_fixedR_jointR": syn_ba,
    }
    log(f"  orientation h5 unit test: passed={unit_or['passed']} rows_match_expected={unit_or['correct_orientation_rows_match_expected']} buggy_differs={unit_or['buggy_differs_from_correct']}")
    log(f"  synthetic projection/DLT/gauge: passed={syn_proj['passed']} max_homog_pix_diff={syn_proj['max_pixel_homogeneous_vs_direct_diff']:.2e} pose_roundtrip={syn_proj['pose_roundtrip_max_err']:.2e} dlt_max_3d_err={syn_proj['dlt_max_3d_abs_err']:.2e} dlt_max_reproj_px={syn_proj['dlt_max_reproj_px']:.2e} depth_ok={syn_proj['dlt_depth_ok']}/{syn_proj['n_points']} wrong_sign_c_depth_ok={syn_proj['wrong_sign_c_depth_ok']}/{syn_proj['n_points']} gauge_pix_diff={syn_proj['gauge_similarity_max_pixel_diff']:.2e}")
    log(f"  synthetic BA: passed={syn_ba['passed']} | fixedR success={syn_ba['fixedR']['success']} nfev={syn_ba['fixedR']['nfev']} cost {syn_ba['fixedR']['cost'][0]:.3f}->{syn_ba['fixedR']['cost'][1]:.3f} reproj_rms {syn_ba['fixedR']['reproj_rms_px'][0]:.3f}->{syn_ba['fixedR']['reproj_rms_px'][1]:.3f} center_rel_med {syn_ba['fixedR']['center_rel_median_err'][0]:.4f}->{syn_ba['fixedR']['center_rel_median_err'][1]:.4f} jac_ok={syn_ba['fixedR']['jacobian']['passed']} | jointR success={syn_ba['jointR']['success']} nfev={syn_ba['jointR']['nfev']} cost {syn_ba['jointR']['cost'][0]:.3f}->{syn_ba['jointR']['cost'][1]:.3f} reproj_rms {syn_ba['jointR']['reproj_rms_px'][0]:.3f}->{syn_ba['jointR']['reproj_rms_px'][1]:.3f} rot_err_med {syn_ba['jointR']['nonroot_rot_err_deg'][0]:.4f}->{syn_ba['jointR']['nonroot_rot_err_deg'][1]:.4f} center_rel_med {syn_ba['jointR']['center_rel_median_err'][0]:.4f}->{syn_ba['jointR']['center_rel_median_err'][1]:.4f} jac_ok={syn_ba['jointR']['jacobian']['passed']}")
    sanity_pre_data_ok = bool(unit_or["passed"] and syn_proj["passed"] and syn_ba["passed"])
    if not sanity_pre_data_ok:
        raise RuntimeError("pre-data sanity checks failed")

    # ---------------- 2. load ETs + reproduce EXP-033 RA and EXP-034 baseline ----------------
    log("\n[2] ETs data load + EXP-033 Stage A/B + EXP-034 Stage C reproduction (primary recon_pinhole K)")
    t0 = time.perf_counter()
    labels, label_pre = E33.load_labels("ETs")
    spec_ds = E33.DS_SPECS["ETs"]
    kp_path = os.path.join(spec_ds["feature_dir"], "keypoints.h5")
    mt_path = os.path.join(spec_ds["feature_dir"], "matches.h5")
    names, kps = E33.load_keypoints_h5(kp_path)
    raw, mstats = E33.load_matches_h5(mt_path, apply_orientation=True)
    db_cams = E33.read_db_cameras("ETs")
    db_dims = {nm: (db_cams[nm]["width"], db_cams[nm]["height"]) for nm in db_cams}
    rec_cams, et_rec = E33.load_ets_recon_cameras("ETs", db_cams)
    Kinfo, Ksumm = E33.build_k_variant("ETs", "recon_pinhole", names, db_cams, db_dims, rec_cams=rec_cams)
    kp_norm = E33.normalise_keypoints(kps, Kinfo, names)
    raw_validation = E33.validate_raw_matches(raw, kps, db_dims)
    timings["load_data_s"] = time.perf_counter() - t0
    if not raw_validation["all_indices_in_range"]:
        raise RuntimeError("raw matches index validation failed")
    log(f"  ETs images={len(names)} keypoints={sum(len(v) for v in kps.values())} stored_pairs={mstats['n_stored_pairs']} key1>key2={mstats['n_key1_gt_key2']} raw_matches={mstats['total_matches']}")
    log(f"  raw matches validation: all_indices_in_range={raw_validation['all_indices_in_range']} dup_rows={raw_validation['exact_duplicate_rows']} kp_outside={raw_validation['keypoints_outside_image_bounds']}")
    log(f"  K recon_pinhole: primary={Ksumm['n_primary_source']} fallback={Ksumm['n_fallback']} models={Ksumm['models']} f=[{Ksumm['f_range_px'][0]:.2f},{Ksumm['f_range_px'][1]:.2f}] k_range={Ksumm['k_range']} all_legal={Ksumm['all_legal_after_fallback']}")
    log(f"  source hashes: keypoints={sha256_file(kp_path)[:12]} matches={sha256_file(mt_path)[:12]}")

    # Stage A/B RA
    t_a0 = time.perf_counter()
    pair_rows, edges, a_summ, a_dt = E33.stage_a_run("ETs", "recon_pinhole", kp_norm, Kinfo, raw, labels)
    timings["stage_a_s"] = time.perf_counter() - t_a0
    rel_edges = [e for e in edges if e["reliable"]]
    t_b0 = time.perf_counter()
    ra = E33.rotation_averaging(names, rel_edges, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
    timings["stage_b_ra_s"] = time.perf_counter() - t_b0
    eval_global = E33.eval_global_rotations(ra["rotations"], labels, E33.DS_SPECS["ETs"]["scene_order"])
    ra_med = eval_global["overall_per_scene_aligned"]["errors_deg"]["median"]
    e33_res = json.load(open(E33_JSON_PATH, "r", encoding="utf-8"))
    stored_med = e33_res["stage_b"]["ETs_primary"]["global_rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]
    stored_rots = e33_res["stage_b"]["ETs_primary"]["rotations_root_gauge"]
    max_rot_diff = 0.0
    n_rot_cmp = 0
    for nm, R in ra["rotations"].items():
        if R is not None and stored_rots.get(nm) is not None:
            max_rot_diff = max(max_rot_diff, float(np.max(np.abs(R - np.asarray(stored_rots[nm], dtype=np.float64)))))
            n_rot_cmp += 1
    ra_diff = float(abs(ra_med - stored_med))
    ra_ok = bool(ra_diff < EXP034_RA_MEDIAN_TOL_DEG and max_rot_diff < 1e-6)
    log(f"  Stage A: pairs={a_summ['n_pairs_considered']} reliable={a_summ['n_reliable_edges']} time={a_dt:.3f}s | Stage B RA: median global rot err={ra_med:.4f} deg vs stored {stored_med:.4f} (diff {ra_diff:.5f}); root-gauge dR max={max_rot_diff:.2e} over {n_rot_cmp} images -> passed={ra_ok}")

    # Stage C edge filter + components + 2-core + TA (EXP-034 protocol)
    t_c0 = time.perf_counter()
    keep_edges = [e for e in rel_edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < STAGE_C_RESID_THRESH_DEG]
    keep_cat = {c: int(sum(1 for e in keep_edges if e["category"] == c)) for c in ("same_scene", "cross_scene", "outlier_involved")}
    node_list = sorted(ra["rotations"].keys())
    comps = E33.connected_components(node_list, keep_edges)
    centers_lin = {nm: None for nm in names}
    centers_base = {nm: None for nm in names}
    scene_map = {}
    comp_records = []
    pruned_all = []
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
        lin = E34.ta_linear_component(nodes, specs, d_arr, w_raw)
        nl = E34.ta_nonlinear_component(nodes, specs, d_arr, lin["w_norm"], lin["C"], lin["root"])
        n_idx = lin["n_idx"]
        for k, sp in enumerate(specs):
            # store plain values for later use
            pass
        for i, nm in enumerate(nodes):
            centers_lin[nm] = lin["C"][i].copy()
            centers_base[nm] = nl["C"][i].copy()
            scene_map[nm] = f"cluster{cid}"
        comp_records.append({
            "component_id": cid, "nodes": nodes, "root": lin["root"],
            "root_idx": int(n_idx[lin["root"]]),
            "edges": [{"a": sp["a"], "b": sp["b"], "nvalid": int(sp["nvalid"]), "weight": float(sp["weight"]),
                       "category_eval_only": sp["edge"]["category"], "t_ab": sp["edge"]["t_ab"]} for sp in specs],
            "linear": {k: v for k, v in lin.items() if k not in ("C", "nodes", "n_idx", "w_norm", "edge_dir_residual_deg")},
            "nonlinear": {k: v for k, v in nl.items() if k not in ("C", "nodes", "n_idx", "edge_dir_residual_before_deg", "edge_dir_residual_after_deg")},
            "linear_edge_dir_residual_deg": lin["edge_dir_residual_deg"].tolist(),
            "nonlinear_edge_dir_residual_deg": nl["edge_dir_residual_after_deg"].tolist(),
        })
        log(f"  Stage C comp{cid}: nodes={len(nodes)} edges={len(active_edges)} root={lin['root']} pruned={pruned} | nonlinear nfev={nl['nfev']} success={nl['success']} dir_resid med {nl['edge_dir_residual_deg_after']['median']:.3f} deg")
    timings["baseline_ta_s"] = time.perf_counter() - t_c0
    images_with_centers = sorted([nm for nm in names if centers_base.get(nm) is not None])
    images_without_centers = sorted([nm for nm in names if centers_base.get(nm) is None])
    log(f"  centers recovered for {len(images_with_centers)}/{len(names)} images; without={images_without_centers}")

    # verify baseline centers vs stored EXP-034
    e34_res = json.load(open(E34_JSON_PATH, "r", encoding="utf-8"))
    stored_nl_centers = e34_res["stage_c"]["nonlinear"]["centers_root_gauge"]
    max_center_diff = 0.0
    n_center_cmp = 0
    for nm in images_with_centers:
        cs = np.asarray(stored_nl_centers[nm], dtype=np.float64)
        max_center_diff = max(max_center_diff, float(np.max(np.abs(centers_base[nm] - cs))))
        n_center_cmp += 1
    stored_scene_map = e34_res["stage_c"]["scene_map_gt_free"]
    scene_map_ok = bool(all(scene_map.get(nm, "outliers") == stored_scene_map.get(nm) for nm in names))
    baseline_centers_ok = bool(max_center_diff < EXP034_REPRO_TOL_CENTER and scene_map_ok)
    log(f"  EXP-034 baseline center reproduction: compared={n_center_cmp} max|diff|={max_center_diff:.2e} scene_map_equal={scene_map_ok} -> passed={baseline_centers_ok}")
    results["ra_reuse"] = {
        "stage_a_summary_head": {k: a_summ[k] for k in ("n_pairs_considered", "n_degenerate_E", "n_reliable_edges", "time_s")},
        "stage_b_time_s": float(ra["time_s"]),
        "ra_overall_median_global_rot_err_deg": float(ra_med),
        "exp033_stored_median_deg": float(stored_med),
        "abs_diff_vs_exp033_deg": ra_diff,
        "max_abs_rotation_matrix_diff_vs_exp033": float(max_rot_diff),
        "n_rotations_compared": int(n_rot_cmp),
        "stage_c_edge_filter": {"n_reliable": len(rel_edges), "n_keep_residual_lt_5deg": len(keep_edges),
                                "keep_by_gt_category_eval_only": keep_cat},
        "pruned_nodes": sorted(set(pruned_all)),
        "components": [{k: v for k, v in c.items() if k not in ("edges",)} for c in comp_records],
        "passed": ra_ok,
    }
    results["baseline_reproduction"] = {
        "centers_compared": n_center_cmp,
        "max_abs_center_diff_vs_exp034_stored": float(max_center_diff),
        "scene_map_equal": scene_map_ok,
        "images_with_centers": images_with_centers,
        "images_without_centers": images_without_centers,
        "passed": baseline_centers_ok,
    }
    if not (ra_ok and baseline_centers_ok):
        raise RuntimeError("RA / baseline EXP-034 reproduction check failed")

    # ---------------- 3. evaluation plumbing + baseline metric ----------------
    log("\n[3] Evaluation plumbing (GT eval only) + EXP-034 baseline metric reproduction")
    t_e0 = time.perf_counter()
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import metric as imc_metric
    ths = E33.load_thresholds("ETs")
    scene_order = E33.DS_SPECS["ETs"]["scene_order"]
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
    ra_like = {"rotations": ra["rotations"]}
    eval_base = E34.evaluate_centers(centers_base, labels, names, ths, imc_metric, scene_order)
    met_base = E34.evaluate_submission_and_metric("baseline_nonlinear_TA", centers_base, scene_map, ra_like,
                                                  names, tmp_gt, tmp_th, imc_metric, OUT_SUB_BASELINE)
    timings["baseline_eval_s"] = time.perf_counter() - t_e0
    stored_metric = e34_res["stage_c"]["nonlinear"]["metric"]
    stored_score = float(stored_metric["metric_score_percent"])
    stored_maa = float(stored_metric["breakdown"]["mAA_percent"])
    stored_cluster = float(stored_metric["breakdown"]["clusterness_percent"])
    metric_repro_ok = bool(abs(met_base["metric_score_percent"] - stored_score) < EXP034_REPRO_TOL_METRIC
                           and abs(met_base["breakdown"]["mAA_percent"] - stored_maa) < EXP034_REPRO_TOL_METRIC
                           and abs(met_base["breakdown"]["clusterness_percent"] - stored_cluster) < EXP034_REPRO_TOL_METRIC)
    stored_eval_nl = e34_res["stage_c"]["nonlinear"]["evaluation"]
    eval_repro_ok = True
    eval_repro_detail = {}
    for scene in scene_order:
        s_ref = stored_eval_nl["per_scene"][scene]
        s_now = eval_base["per_scene"][scene]
        d_abs = abs(s_now["umeyama_center_err_abs"]["median"] - s_ref["umeyama_center_err_abs"]["median"])
        d_rel = abs(s_now["umeyama_center_err_rel_median"] - s_ref["umeyama_center_err_rel_median"])
        eval_repro_detail[scene] = {"abs_median_now": s_now["umeyama_center_err_abs"]["median"],
                                    "abs_median_stored": s_ref["umeyama_center_err_abs"]["median"],
                                    "abs_diff": d_abs, "rel_median_now": s_now["umeyama_center_err_rel_median"],
                                    "rel_median_stored": s_ref["umeyama_center_err_rel_median"], "rel_diff": d_rel}
        if d_abs > 1e-6 or d_rel > 1e-8:
            eval_repro_ok = False
    d_ov = abs(eval_base["overall"]["abs_err"]["median"] - stored_eval_nl["overall"]["abs_err"]["median"])
    d_ov_rel = abs(eval_base["overall"]["rel_err_median"] - stored_eval_nl["overall"]["rel_err_median"])
    if d_ov > 1e-6 or d_ov_rel > 1e-8:
        eval_repro_ok = False
    results["baseline_reproduction"].update({
        "metric_score_percent_now": met_base["metric_score_percent"], "metric_score_percent_stored": stored_score,
        "metric_mAA_percent_now": met_base["breakdown"]["mAA_percent"], "metric_mAA_percent_stored": stored_maa,
        "metric_clusterness_percent_now": met_base["breakdown"]["clusterness_percent"],
        "metric_clusterness_percent_stored": stored_cluster,
        "metric_crosscheck": met_base["crosscheck_breakdown_vs_metric_score"],
        "metric_reproduction_passed": metric_repro_ok,
        "center_eval_reproduction_passed": bool(eval_repro_ok),
        "center_eval_repro_detail": eval_repro_detail,
        "center_eval_overall_abs_median_now_vs_stored": [eval_base["overall"]["abs_err"]["median"], stored_eval_nl["overall"]["abs_err"]["median"]],
        "center_eval_overall_rel_median_now_vs_stored": [eval_base["overall"]["rel_err_median"], stored_eval_nl["overall"]["rel_err_median"]],
        "passed": bool(baseline_centers_ok and metric_repro_ok and eval_repro_ok),
    })
    log(f"  baseline metric reproduction: score {met_base['metric_score_percent']:.4f}% (stored {stored_score:.4f}%) mAA {met_base['breakdown']['mAA_percent']:.4f}% (stored {stored_maa:.4f}%) clusterness {met_base['breakdown']['clusterness_percent']:.2f}% -> passed={metric_repro_ok}; center eval reproduction={eval_repro_ok}")
    log(f"  baseline center error: overall abs med={eval_base['overall']['abs_err']['median']:.4f} rms={eval_base['overall']['abs_err_rms']:.4f} rel med={eval_base['overall']['rel_err_median']:.4f} rel rms={eval_base['overall']['rel_err_rms']:.4f}")
    for scene in scene_order:
        sc = eval_base["per_scene"][scene]
        log(f"    [{scene}] n={sc['n_estimated']}/{sc['n_gt_in_scene']} sceneRMS={sc['scene_gt_rms']:.4f} abs med={sc['umeyama_center_err_abs']['median']:.4f} rel med={sc['umeyama_center_err_rel_median']:.4f} rel rms={sc['umeyama_center_err_rel_rms']:.4f} Horn mAA={sc.get('metric_style_horn', {}).get('mAA')}")
    if not results["baseline_reproduction"]["passed"]:
        raise RuntimeError("baseline reproduction (metric/center eval) failed")
    results["evaluation"]["baseline_nonlinear_TA"] = {
        "centers_eval": eval_base, "metric": met_base,
        "centers_root_gauge": {nm: (np.round(centers_base[nm], 9).tolist() if centers_base[nm] is not None else None) for nm in names},
    }

    # ---------------- 4. tracks + triangulation per component ----------------
    log("\n[4] Multi-view keypoint tracks + DLT triangulation per component (reliable 2-core edges only)")
    t_tr0 = time.perf_counter()
    comp_tracks = {}
    comp_stats = {}
    for comp in comp_records:
        cid = comp["component_id"]
        selected, stats = build_tracks_and_triangulate(comp, raw, kps, kp_norm, Kinfo, ra["rotations"], centers_base, cid)
        comp_tracks[cid] = selected
        comp_stats[cid] = stats
        tr = stats["triangulation"]
        sm = stats["ba_sampling"]
        log(f"  comp{cid} ({len(comp['nodes'])} nodes, {len(comp['edges'])} edges): match_rows={stats['n_match_rows_processed']} unique_obs={stats['n_unique_keypoint_observations']} tracks>=2={stats['n_tracks_ge2']} (conflicts_discarded={stats['n_conflicts_discarded']}, merges={stats['n_merges']})")
        log(f"    valid points={tr['n_valid_points']} (len>=3: {tr['n_valid_multiview_len3plus']}; reject depth={tr['reject_nonpositive_depth']} rms>={REPROJ_RMS_MAX_PX}px={tr['reject_rms_ge_threshold']} parallax<{PARALLAX_MIN_DEG}deg={tr['reject_parallax_lt_threshold']} svd={tr['reject_svd_or_nonfinite']}); valid obs reproj med={tr['valid_obs_reproj_px']['median']:.3f}px mean={tr['valid_obs_reproj_px']['mean']:.3f}px p90={tr['valid_obs_reproj_px']['p90']:.3f}px; parallax med={tr['valid_parallax_deg']['median']:.2f}deg; min_depth med={tr['valid_min_depth']['median']:.3f}")
        log(f"    BA sample: selected={sm['n_selected_tracks']} tracks (len>=3: {sm['n_selected_multiview_len3plus']}, obs={sm['n_selected_observations']}) length_hist={sm['selected_length_hist']} parallax med={sm['selected_parallax_deg']['median']:.2f}deg track_rms_med={sm['selected_track_rms_reproj_px']['median']:.3f}px time={stats['time_s']:.3f}s")
    timings["tracks_triangulation_s"] = time.perf_counter() - t_tr0
    results["tracks_triangulation"] = {
        "components": {f"comp{cid}": comp_stats[cid] for cid in sorted(comp_stats)},
        "total_valid_points": int(sum(comp_stats[c]["triangulation"]["n_valid_points"] for c in comp_stats)),
        "total_selected_tracks": int(sum(comp_stats[c]["ba_sampling"]["n_selected_tracks"] for c in comp_stats)),
        "total_selected_observations": int(sum(comp_stats[c]["ba_sampling"]["n_selected_observations"] for c in comp_stats)),
        "time_s": float(timings["tracks_triangulation_s"]),
    }

    # ---------------- 5. BA fixedR + jointR per component ----------------
    log("\n[5] Sparse robust Bundle Adjustment per component (BA_fixedR primary; BA_jointR secondary)")
    t_ba0 = time.perf_counter()
    ba_fixed = {}
    ba_joint = {}
    centers_fixed = {nm: None for nm in names}
    centers_joint = {nm: None for nm in names}
    rotations_joint = dict(ra["rotations"])
    all_jac_ok = True
    for comp in comp_records:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        n_idx = {nm: i for i, nm in enumerate(nodes)}
        root_idx = comp["root_idx"]
        C_init_nodes = np.stack([centers_base[nm] for nm in nodes], axis=0)
        R_init_nodes = np.stack([ra["rotations"][nm] for nm in nodes], axis=0)
        selected = comp_tracks[cid]
        obs_arrays = build_obs_arrays(comp, selected, kps, Kinfo)
        # fixedR
        rF = run_ba_fixed_r(comp, selected, obs_arrays, C_init_nodes, R_init_nodes, root_idx)
        ba_fixed[cid] = rF["info"]
        if not rF["info"]["jacobian_check"]["passed"]:
            all_jac_ok = False
        for i, nm in enumerate(nodes):
            centers_fixed[nm] = rF["C"][i].copy()
        # jointR initialized from fixedR
        rJ = run_ba_joint_r(comp, selected, obs_arrays, rF["C"], rF["X"], R_init_nodes, root_idx)
        ba_joint[cid] = rJ["info"]
        if not rJ["info"]["jacobian_check"]["passed"]:
            all_jac_ok = False
        for i, nm in enumerate(nodes):
            centers_joint[nm] = rJ["C"][i].copy()
            rotations_joint[nm] = rJ["R"][i].copy()
        iF = ba_fixed[cid]
        iJ = ba_joint[cid]
        log(f"  comp{cid} BA_fixedR: npts={iF['n_points']} nobs={iF['n_obs']} nparams={iF['n_params']} success={iF['success']} status={iF['status']} nfev={iF['nfev']} cost {iF['cost_initial_computed']:.3f}->{iF['cost_final_computed']:.3f} (scipy diff {iF['cost_vs_scipy_abs_diff']:.1e}) jac_ok={iF['jacobian_check']['passed']} ({iF['jacobian_check']['max_rel_err']:.2e}) time={iF['time_opt_s']:.2f}s")
        log(f"    reproj before: obs med={iF['reproj_before']['obs']['median_px']:.3f} rms={iF['reproj_before']['obs']['rms_px']:.3f} p90={iF['reproj_before']['obs']['p90_px']:.3f}px | after: obs med={iF['reproj_after']['obs']['median_px']:.3f} rms={iF['reproj_after']['obs']['rms_px']:.3f} p90={iF['reproj_after']['obs']['p90_px']:.3f}px | track_rms med {iF['reproj_before']['track_rms']['median_px']:.3f}->{iF['reproj_after']['track_rms']['median_px']:.3f} rms {iF['reproj_before']['track_rms']['rms_px']:.3f}->{iF['reproj_after']['track_rms']['rms_px']:.3f}px")
        log(f"    depths min {iF['min_depth_before']:.4f}->{iF['min_depth_after']:.4f} all_pos={iF['all_depths_positive_after']} | gauge_err={iF['gauge']['gauge_coord_abs_err']:.2e} root_err={iF['gauge']['root_center_max_abs']:.2e} | center disp rms={iF['center_disp_root_gauge_rms']:.4f} max={iF['center_disp_root_gauge_max']:.4f} (umeyama-aligned rms={iF['center_disp_umeyama_aligned_rms']:.4f} max={iF['center_disp_umeyama_aligned_max']:.4f})")
        log(f"  comp{cid} BA_jointR: npts={iJ['n_points']} nobs={iJ['n_obs']} nparams={iJ['n_params']} success={iJ['success']} status={iJ['status']} nfev={iJ['nfev']} cost {iJ['cost_initial_computed']:.3f}->{iJ['cost_final_computed']:.3f} (scipy diff {iJ['cost_vs_scipy_abs_diff']:.1e}) jac_ok={iJ['jacobian_check']['passed']} ({iJ['jacobian_check']['max_rel_err']:.2e}) time={iJ['time_opt_s']:.2f}s")
        log(f"    reproj before: obs med={iJ['reproj_before']['obs']['median_px']:.3f} rms={iJ['reproj_before']['obs']['rms_px']:.3f} p90={iJ['reproj_before']['obs']['p90_px']:.3f}px | after: obs med={iJ['reproj_after']['obs']['median_px']:.3f} rms={iJ['reproj_after']['obs']['rms_px']:.3f} p90={iJ['reproj_after']['obs']['p90_px']:.3f}px | track_rms med {iJ['reproj_before']['track_rms']['median_px']:.3f}->{iJ['reproj_after']['track_rms']['median_px']:.3f} rms {iJ['reproj_before']['track_rms']['rms_px']:.3f}->{iJ['reproj_after']['track_rms']['rms_px']:.3f}px")
        log(f"    depths min {iJ['min_depth_before']:.4f}->{iJ['min_depth_after']:.4f} all_pos={iJ['all_depths_positive_after']} | rotation change vs RA (non-root) med={iJ['rotation_change_vs_RA_nonroot_deg']['median']:.3f} p90={iJ['rotation_change_vs_RA_nonroot_deg']['p90']:.3f} max={iJ['rotation_change_vs_RA_nonroot_deg']['max']:.3f} deg root={iJ['rotation_change_vs_RA_root_deg']:.2e} | center disp vs fixedR rms={iJ['center_disp_vs_fixedR_rms']:.4f} max={iJ['center_disp_vs_fixedR_max']:.4f} | gauge_err={iJ['gauge']['gauge_coord_abs_err']:.2e}")
    timings["ba_total_s"] = time.perf_counter() - t_ba0
    results["ba"] = {
        "BA_fixedR": {f"comp{cid}": ba_fixed[cid] for cid in sorted(ba_fixed)},
        "BA_jointR": {f"comp{cid}": ba_joint[cid] for cid in sorted(ba_joint)},
        "all_jacobian_checks_passed": bool(all_jac_ok),
        "time_s": float(timings["ba_total_s"]),
    }

    # ---------------- 6. evaluate BA results (GT eval only) ----------------
    log("\n[6] Evaluation of BA results (GT eval only): Umeyama centers + third_party metric")
    t_ev0 = time.perf_counter()
    eval_fixed = E34.evaluate_centers(centers_fixed, labels, names, ths, imc_metric, scene_order)
    eval_joint = E34.evaluate_centers(centers_joint, labels, names, ths, imc_metric, scene_order)
    met_fixed = E34.evaluate_submission_and_metric("BA_fixedR", centers_fixed, scene_map, ra_like,
                                                   names, tmp_gt, tmp_th, imc_metric, OUT_SUB_PRIMARY)
    rotations_joint_like = {"rotations": rotations_joint}
    met_joint = E34.evaluate_submission_and_metric("BA_jointR", centers_joint, scene_map, rotations_joint_like,
                                                   names, tmp_gt, tmp_th, imc_metric, OUT_SUB_JOINT)
    timings["evaluation_s"] = time.perf_counter() - t_ev0

    for tag, ev, met in (("baseline_nonlinear_TA", eval_base, met_base), ("BA_fixedR", eval_fixed, met_fixed), ("BA_jointR", eval_joint, met_joint)):
        log(f"  --- {tag} ---")
        for scene in scene_order:
            sc = ev["per_scene"][scene]
            e = sc["umeyama_center_err_abs"]
            log(f"    [{scene}] centers={sc['n_estimated']}/{sc['n_gt_in_scene']} sceneRMS={sc['scene_gt_rms']:.4f} abs med/mean/p90/max={e['median']:.4f}/{e['mean']:.4f}/{e['p90']:.4f}/{e['max']:.4f} rms={sc['umeyama_center_err_abs_rms']:.4f} | rel med={sc['umeyama_center_err_rel_median']:.4f} rms={sc['umeyama_center_err_rel_rms']:.4f} | Horn mAA={sc.get('metric_style_horn', {}).get('mAA')} hits={sc.get('metric_style_horn', {}).get('hits_by_threshold')} umeyama_hits={sc['threshold_hits_umeyama']}")
        ov = ev["overall"]
        log(f"    [overall n={ov['n_estimated']}] abs med/mean/p90/max={ov['abs_err']['median']:.4f}/{ov['abs_err']['mean']:.4f}/{ov['abs_err']['p90']:.4f}/{ov['abs_err']['max']:.4f} rms={ov['abs_err_rms']:.4f} | rel med={ov['rel_err_median']:.4f} rms={ov['rel_err_rms']:.4f}")
        b = met["breakdown"]
        log(f"    metric ETs-only: score={met['metric_score_percent']:.4f}% mAA={b['mAA_percent']:.4f}% clusterness={b['clusterness_percent']:.4f}% (A={b['numerator_hits_beyond_to_dec']}/{b['mAA_denominator']} cluster {b['cluster_numerator']}/{b['cluster_denominator']}; crosscheck={met['crosscheck_breakdown_vs_metric_score']} diff={met['crosscheck_abs_diff_percent']:.1e})")
        for row in b["per_gt_scene"]:
            s = row["selected"]
            log(f"      GT[{row['gt_scene']}] <-> user[{s['user_scene']}]: n_common={s['n_common']} user_scene_sum={s['user_scene_sum']} mAA={s['mAA']:.4f} hits={s['hits_by_threshold']} beyond_to_dec={s['hits_beyond_to_dec']}")
    results["evaluation"]["BA_fixedR"] = {
        "centers_eval": eval_fixed, "metric": met_fixed,
        "centers_root_gauge": {nm: (np.round(centers_fixed[nm], 9).tolist() if centers_fixed[nm] is not None else None) for nm in names},
    }
    results["evaluation"]["BA_jointR"] = {
        "centers_eval": eval_joint, "metric": met_joint,
        "centers_root_gauge": {nm: (np.round(centers_joint[nm], 9).tolist() if centers_joint[nm] is not None else None) for nm in names},
        "rotations_root_gauge": {nm: (np.round(R, 9).tolist() if R is not None else None) for nm, R in rotations_joint.items()},
    }

    # comparison vs baseline
    comp_fixed = compare_eval(eval_base, met_base, eval_fixed, met_fixed, scene_order, "BA_fixedR")
    comp_joint = compare_eval(eval_base, met_base, eval_joint, met_joint, scene_order, "BA_jointR")
    colmap_ref = {
        "EXP001_ETs_pinhole_baseline_score_percent": 42.42, "EXP001_ETs_pinhole_mAA_percent": 26.92,
        "clusterness_percent": 100.0, "EXP023_simple_radial_score_percent_mean": 61.94,
        "EXP023_simple_radial_mAA_percent": 44.87,
        "note": "reference values from learning/experiments/EXPERIMENT_LOG.md; not rerun here",
    }
    results["comparison"] = {"BA_fixedR_vs_baseline": comp_fixed, "BA_jointR_vs_baseline": comp_joint, "colmap_reference": colmap_ref}
    log("\n  --- comparison vs EXP-034 nonlinear baseline ---")
    for tag, cc in (("BA_fixedR", comp_fixed), ("BA_jointR", comp_joint)):
        log(f"  {tag}: overall abs median reduction={cc['overall_median_abs_reduction']*100:.2f}% rms reduction={cc['overall_rms_abs_reduction']*100:.2f}% rel median reduction={cc['overall_median_rel_reduction']*100:.2f}% rel rms reduction={cc['overall_rms_rel_reduction']*100:.2f}%")
        for scene in scene_order:
            ps = cc["per_scene"][scene]
            log(f"    [{scene}] abs med {ps['baseline_abs_median']:.4f}->{ps['method_abs_median']:.4f} ({ps['abs_median_reduction']*100:.2f}%); rel med {ps['baseline_rel_median']:.4f}->{ps['method_rel_median']:.4f} ({ps['rel_median_reduction']*100:.2f}%, ratio {ps['rel_median_ratio_method_over_baseline']:.3f}); rel rms ratio {ps['rel_rms_ratio_method_over_baseline']:.3f}; Horn mAA {ps['baseline_metric_horn_mAA']}->{ps['method_metric_horn_mAA']}")
        log(f"    metric delta: score {cc['metric_score_delta_percent']:+.4f}pp, mAA {cc['metric_mAA_delta_percent']:+.4f}pp, clusterness {cc['metric_clusterness_delta_percent']:+.4f}pp")

    # ---------------- 7. eval-only diagnostics: implied directions + rotations ----------------
    log("\n[7] Diagnostics (GT eval only): implied world direction errors and jointR rotation change/error")
    t_d0 = time.perf_counter()
    gt_c = {nm: -labels[nm]["R"].T @ labels[nm]["t"] for nm in names if labels[nm]["R"] is not None}
    Q_scene_ra = {}
    for scene in scene_order:
        imgs = sorted([nm for nm in names if labels[nm]["scene"] == scene and ra["rotations"].get(nm) is not None])
        Q_scene_ra[scene] = E33.kabsch_rotation([ra["rotations"][nm] for nm in imgs], [labels[nm]["R"] for nm in imgs])

    def edge_dir_diag(centers, Q_by_scene):
        rows = []
        for comp in comp_records:
            for e in comp["edges"]:
                a, b = e["a"], e["b"]
                if labels[a]["scene"] != labels[b]["scene"] or labels[a]["is_outlier"]:
                    continue
                d = centers[b] - centers[a]
                nd = float(np.linalg.norm(d))
                if nd <= 1e-12:
                    continue
                d = d / nd
                gt = gt_c[b] - gt_c[a]
                gt = gt / np.linalg.norm(gt)
                scene = labels[a]["scene"]
                d_al = Q_by_scene[scene].T @ d
                err = float(np.degrees(np.arccos(np.clip(np.dot(d_al, gt), -1.0, 1.0))))
                rows.append({"a": a, "b": b, "scene": scene, "world_dir_err_aligned_deg": err})
        by_scene = {}
        for scene in scene_order:
            vals = [r["world_dir_err_aligned_deg"] for r in rows if r["scene"] == scene]
            by_scene[scene] = {"n_edges": len(vals), "errors_deg": E33.stats(vals)}
        return {"overall_errors_deg": E33.stats([r["world_dir_err_aligned_deg"] for r in rows]), "per_scene": by_scene}, rows

    dir_base, dir_rows_base = edge_dir_diag(centers_base, Q_scene_ra)
    dir_fixed, dir_rows_fixed = edge_dir_diag(centers_fixed, Q_scene_ra)
    # jointR: align its rotations to GT per scene for Q, also compute rotation global error stats
    Q_scene_joint = {}
    rot_err_joint = {}
    for scene in scene_order:
        imgs = sorted([nm for nm in names if labels[nm]["scene"] == scene and rotations_joint.get(nm) is not None])
        Qj = E33.kabsch_rotation([rotations_joint[nm] for nm in imgs], [labels[nm]["R"] for nm in imgs])
        Q_scene_joint[scene] = Qj
        errs = [E33.geodesic_deg((rotations_joint[nm] @ Qj).T @ labels[nm]["R"]) for nm in imgs]
        rot_err_joint[scene] = {"n": len(imgs), "errors_deg": E33.stats(errs)}
    rot_imgs = sorted([nm for nm in names if labels[nm]["scene"] in scene_order and rotations_joint.get(nm) is not None])
    rot_err_joint["overall_per_scene_aligned"] = {"errors_deg": E33.stats(
        [E33.geodesic_deg((rotations_joint[nm] @ Q_scene_joint[labels[nm]["scene"]]).T @ labels[nm]["R"]) for nm in rot_imgs])}
    dir_joint, dir_rows_joint = edge_dir_diag(centers_joint, Q_scene_joint)
    timings["diagnostics_s"] = time.perf_counter() - t_d0
    for tag, dd in (("baseline", dir_base), ("BA_fixedR", dir_fixed), ("BA_jointR", dir_joint)):
        e = dd["overall_errors_deg"]
        log(f"  implied center-direction error vs GT [{tag}]: overall med={e['median']:.3f} p90={e['p90']:.3f} max={e['max']:.3f} deg (n={e['n']}); per_scene={ {s: round(dd['per_scene'][s]['errors_deg']['median'],3) for s in scene_order} }")
    log(f"  jointR global rotation error vs GT (per-scene Kabsch aligned): overall med={rot_err_joint['overall_per_scene_aligned']['errors_deg']['median']:.3f} deg vs RA baseline {ra_med:.3f} deg")
    results["diagnostics"] = {
        "edge_world_direction_err_deg": {"baseline": dir_base, "BA_fixedR": dir_fixed, "BA_jointR": dir_joint},
        "jointR_global_rotation_eval_deg": rot_err_joint,
        "baseline_RA_global_rotation_eval_deg": eval_global,
        "per_edge_dir_err_detail": {
            "baseline": [{k: v for k, v in r.items()} for r in dir_rows_base],
            "BA_fixedR": dir_rows_fixed, "BA_jointR": dir_rows_joint,
        },
    }

    # ---------------- 8. criteria ----------------
    log("\n[8] Pre-registered criteria")
    sanity_repro_all = bool(
        unit_or["passed"] and syn_proj["passed"] and syn_ba["passed"] and all_jac_ok
        and results["ra_reuse"]["passed"] and results["baseline_reproduction"]["passed"]
    )
    crit_fixed = criteria_for_method(comp_fixed, met_base, met_fixed, ba_fixed, scene_order)
    crit_joint = criteria_for_method(comp_joint, met_base, met_joint, ba_joint, scene_order)
    crit_fixed["sanity_reproduction_passed"] = sanity_repro_all
    crit_joint["sanity_reproduction_passed"] = sanity_repro_all
    # positive also requires sanity_reproduction
    for cr in (crit_fixed, crit_joint):
        cr["positive_with_sanity"] = bool(cr["positive"] and sanity_repro_all)
        cr["partial_with_sanity"] = bool((not cr["positive_with_sanity"]) and cr["partial"] and sanity_repro_all)
        cr["verdict_with_sanity"] = "positive" if cr["positive_with_sanity"] else ("partial" if cr["partial_with_sanity"] else "negative")
    overall_positive = bool(crit_fixed["positive_with_sanity"] or crit_joint["positive_with_sanity"])
    overall_verdict = "positive" if overall_positive else (
        "partial" if (crit_fixed["partial_with_sanity"] or crit_joint["partial_with_sanity"]) else "negative")
    results["criteria"] = {
        "sanity_and_reproduction_all_passed": sanity_repro_all,
        "sanity_detail": {"orientation_unit": unit_or["passed"], "synthetic_projection_dlt_gauge": syn_proj["passed"],
                          "synthetic_ba": syn_ba["passed"], "real_state_jacobian_all_passed": bool(all_jac_ok),
                          "ra_reproduction": results["ra_reuse"]["passed"],
                          "exp034_baseline_reproduction": results["baseline_reproduction"]["passed"]},
        "BA_fixedR": crit_fixed, "BA_jointR": crit_joint,
        "overall_positive": overall_positive, "overall_verdict": overall_verdict,
    }
    log(f"  sanity_and_reproduction_all_passed={sanity_repro_all} (jacobian_all={all_jac_ok})")
    for tag, cr in (("BA_fixedR", crit_fixed), ("BA_jointR", crit_joint)):
        log(f"  [{tag}] ba_converged={cr['ba_converged']} center_improved={cr['center_improved']} (overall_sig={cr['overall_sig']} scene_sig={cr['scene_sig']}) metric_improved={cr['metric_improved']} -> positive={cr['positive_with_sanity']} partial={cr['partial_with_sanity']} verdict={cr['verdict_with_sanity']}")
    log(f"  overall_verdict={overall_verdict}")

    # write tracks summary CSV (small, component-level)
    csv_fields = ["component_id", "n_nodes", "n_edges", "n_match_rows", "n_unique_obs", "n_conflicts_discarded",
                  "n_tracks_ge2", "n_valid_points", "n_valid_multiview", "n_selected_tracks", "n_selected_obs",
                  "valid_obs_reproj_median_px", "valid_parallax_median_deg",
                  "ba_fixedR_reproj_track_rms_before_px", "ba_fixedR_reproj_track_rms_after_px",
                  "ba_fixedR_nfev", "ba_fixedR_success", "ba_fixedR_time_s",
                  "ba_jointR_reproj_track_rms_before_px", "ba_jointR_reproj_track_rms_after_px",
                  "ba_jointR_nfev", "ba_jointR_success", "ba_jointR_time_s"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for cid in sorted(comp_stats):
            st = comp_stats[cid]
            fF = ba_fixed[cid]; fJ = ba_joint[cid]
            w.writerow({
                "component_id": cid, "n_nodes": st["n_nodes"], "n_edges": st["n_edges"],
                "n_match_rows": st["n_match_rows_processed"], "n_unique_obs": st["n_unique_keypoint_observations"],
                "n_conflicts_discarded": st["n_conflicts_discarded"], "n_tracks_ge2": st["n_tracks_ge2"],
                "n_valid_points": st["triangulation"]["n_valid_points"],
                "n_valid_multiview": st["triangulation"]["n_valid_multiview_len3plus"],
                "n_selected_tracks": st["ba_sampling"]["n_selected_tracks"],
                "n_selected_obs": st["ba_sampling"]["n_selected_observations"],
                "valid_obs_reproj_median_px": st["triangulation"]["valid_obs_reproj_px"]["median"],
                "valid_parallax_median_deg": st["triangulation"]["valid_parallax_deg"]["median"],
                "ba_fixedR_reproj_track_rms_before_px": fF["reproj_before"]["track_rms"]["rms_px"],
                "ba_fixedR_reproj_track_rms_after_px": fF["reproj_after"]["track_rms"]["rms_px"],
                "ba_fixedR_nfev": fF["nfev"], "ba_fixedR_success": fF["success"], "ba_fixedR_time_s": fF["time_opt_s"],
                "ba_jointR_reproj_track_rms_before_px": fJ["reproj_before"]["track_rms"]["rms_px"],
                "ba_jointR_reproj_track_rms_after_px": fJ["reproj_after"]["track_rms"]["rms_px"],
                "ba_jointR_nfev": fJ["nfev"], "ba_jointR_success": fJ["success"], "ba_jointR_time_s": fJ["time_opt_s"],
            })

    # ---------------- 9. cleanup, integrity, resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-035_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    base_prefixes = [t.replace("\\", "/").rstrip("/") + "/" for t in BASE_PROTECTED if os.path.isdir(os.path.join(ROOT, t))]
    base_set = set(BASE_PROTECTED)

    def _is_prot(k):
        return bool(k in base_set or any(k.startswith(pref) for pref in base_prefixes))

    snap_before_prot = {k: v for k, v in snap_before.items() if _is_prot(k)}
    snap_after_prot = {k: v for k, v in snap_after.items() if _is_prot(k)}
    integrity_prot = compare_snapshots(snap_before_prot, snap_after_prot)
    exp_log_after_script = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                            "size": int(os.stat(exp_log_path).st_size)}
    results["integrity"] = {
        "protected_targets": BASE_PROTECTED,
        "extra_readonly_targets": EXTRA_READONLY,
        "protected_snapshot_compare": integrity_prot,
        "all_targets_snapshot_compare": integrity_all,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after_script),
        "experiment_log_before": exp_log_before, "experiment_log_after_script": exp_log_after_script,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change); EXP-033/034 artifacts and __pycache__ are extra read-only checks.",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    results["resources"] = res_summary
    results["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    results["ok"] = True

    log("\n[9] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(sanitize(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033/034 artifacts and __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {results['integrity']['experiment_log_untouched_by_script']}")
    log("\n[10] Done. Results JSON: work/experiments/EXP-035_results.json")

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
