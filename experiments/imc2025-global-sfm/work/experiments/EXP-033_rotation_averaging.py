#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-033: self-implemented Global SfM stage A+B (relative pose -> SO(3) rotation averaging).

Stage A: for each stored raw-match pair (ETs / stairs), normalize keypoints with per-image K
         (simple-pinhole equivalent or undistorted simple-radial), estimate Essential matrix
         with cv2.findEssentialMat (5-point RANSAC) and relative rotation / translation direction
         with cv2.recoverPose (cheirality).  Build a GT-free reliable edge list from fixed
         geometric thresholds only.
Stage B: per connected component SO(3) rotation averaging:
         - root = max weighted-degree node, R_root = I
         - propagate initial rotations along maximum spanning tree (Kruskal by weight)
         - scipy.optimize.least_squares on rotation-vector parameters of non-root nodes,
           residual = sqrt(w_ij / median_w) * Log(R_j^T R_ij R_i), loss = soft_l1, f_scale=0.05 rad
         - evaluate relative / global rotation errors vs GT (evaluation only; per-scene chordal
           Kabsch gauge alignment) and compare with COLMAP reconstruction rotations.
Stage C (optional, conditionally triggered): simple robust translation averaging from relative
         translation directions + RA rotations, evaluated vs GT camera centers / metric-style mAA.

Conventions:
  X_cam_i = R_i X_world + t_i   (world -> camera rotation, as in third_party/metric.py where c_i = -R_i^T t_i)
  For pair (i,j) with canonical names i < j:
      findEssentialMat(p_i, p_j) / recoverPose(p_i, p_j) returns (R_ij, t_ij) with
      X_cam_j = R_ij X_cam_i + t_ij  =>  R_ij = R_j R_i^T, t_ij = t_j - R_ij t_i.
      Relative rotation edge stored as R_ij (map camera i -> camera j).
      RA residual: Log(R_j^T R_ij R_i) = 0  (since R_ij = R_j R_i^T).
  GT relative rotation for same-scene pair (i,j): R_gt_ij = R_gt_j R_gt_i^T; error = angle(R_ij^T R_gt_ij).
  GT is used ONLY for evaluation / coordinate convention validation / category statistics.

Outputs (work/experiments/):
  EXP-033_preregistration.json, EXP-033_results.json, EXP-033_analysis.log,
  EXP-033_pairs.csv, (report written separately: EXP-033_report.md)
Pure CPU, 4 threads.  Read-only on work/featureout, data, core code, protected learning files.
"""
import os
import sys
sys.dont_write_bytecode = True
import time
import json
import csv
import math
import hashlib
import sqlite3
import platform
import threading
import shutil
import traceback
from collections import defaultdict, OrderedDict, deque
from datetime import datetime, timezone

# ---- thread limits must be set before heavy imports ----
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import cv2
import h5py
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as SciRotation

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
TMP_DIR = os.path.join(EXP_DIR, "EXP-033_tmp")
DATA_ROOT = os.path.join(ROOT, "data")
FEATUREOUT = os.path.join(ROOT, "work", "featureout")

OUT_JSON = os.path.join(EXP_DIR, "EXP-033_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-033_analysis.log")
OUT_CSV = os.path.join(EXP_DIR, "EXP-033_pairs.csv")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-033_preregistration.json")

SEED = 20261222
RAW_MIN_MATCHES = 15          # all stored pairs have >= 15 raw matches (baseline min_matches=15)
THR_PX = 4.0                  # pixel-equivalent Sampson threshold (same as EXP-024 E_RANSAC4)
CONF = 0.999
MAX_ITERS = 1000
EDGE_MIN_E_INLIERS = 30       # reliable edge: enough E inliers
EDGE_MIN_INLIER_RATIO = 0.5   # reliable edge: inliers / raw matches
EDGE_MIN_CHEIRALITY_RATIO = 0.8  # reliable edge: recoverPose-valid / E inliers
LOSS = "soft_l1"
F_SCALE_RAD = 0.05            # ~2.86 deg, applied to weighted residual vector
MAX_NFEV = 200
EDGE_OUTLIER_RESID_DEG = 5.0  # diagnostic only: post-RA edge residual considered outlier
STAGE_A_MEDIAN_ERR_DEG = 5.0  # pre-registered "interpretable" relative rotation error level
STAGE_B_MEDIAN_ERR_DEG = 10.0 # pre-registered RA global rotation median error target

DS_SPECS = {
    "ETs": {
        "feature_dir": os.path.join(FEATUREOUT, "ETs"),
        "rec_dir": os.path.join(FEATUREOUT, "ETs", "colmap_rec_aliked", "0"),
        "scene_order": ["another_ET", "ET"],
        "has_outliers": True,
    },
    "stairs": {
        "feature_dir": os.path.join(FEATUREOUT, "stairs"),
        "rec_dir": os.path.join(FEATUREOUT, "stairs", "colmap_rec_aliked", "0"),
        "scene_order": ["stairs_split_1", "stairs_split_2"],
        "has_outliers": False,
    },
}

PRE_REG = {
    "experiment_id": "EXP-033",
    "title": "Self-implemented Global SfM stage A+B: two-view relative pose + SO(3) rotation averaging",
    "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": "GT labels (data/train_labels.csv) are used only for evaluation, category statistics, and coordinate-convention sanity validation. GT never participates in edge selection, weights, initialization, or optimization.",
    "stage_a": {
        "min_raw_matches": RAW_MIN_MATCHES,
        "min_raw_matches_rationale": "consistent with baseline min_matches=15 and gives >=3x redundancy over 5-point minimal solver",
        "essential_estimator": "cv2.findEssentialMat(p1_norm, p2_norm, I, method=cv2.RANSAC [5-point], prob=0.999, threshold=4.0/sqrt(f1*f2), maxIters=1000), cv2.setRNGSeed(20261222) before each call",
        "pose_recovery": "cv2.recoverPose(E, p1_norm, p2_norm, I, mask=mask_E); cheirality-valid = output mask",
        "reliable_edge_rule_gt_free": {
            "min_E_inliers": EDGE_MIN_E_INLIERS,
            "min_inlier_ratio_nE_over_raw": EDGE_MIN_INLIER_RATIO,
            "min_cheirality_ratio_nvalid_over_nE": EDGE_MIN_CHEIRALITY_RATIO,
        },
        "criterion": "convention sanity checks pass AND reliable same-scene pairs >= 20 AND median relative rotation error on reliable same-scene pairs < 5.0 deg AND median inlier ratio >= 0.5 AND median cheirality ratio >= 0.9",
    },
    "stage_b": {
        "graph": "all reliable edges (undirected, fixed order-independent thresholds above); connected components; rotation averaging per component",
        "weight": "w_ij = n_cheirality_valid_inliers; residual weight sqrt(w_ij / median_component_weight)",
        "initialization": "per component: root = node with maximum weighted degree (tie: lexicographic); R_root = I; propagate along maximum spanning tree (Kruskal, weight desc, tie (a,b))",
        "residual": "sqrt(w_rel) * Log(R_j^T R_ij R_i) in radians (3-vector per edge)",
        "optimizer": {"method": "trf", "loss": LOSS, "f_scale_rad": F_SCALE_RAD, "max_nfev": MAX_NFEV, "xtol": 1e-10, "ftol": 1e-10, "gtol": 1e-10, "parameterization": "absolute rotation vector per non-root node, R=exp([w]_x)"},
        "evaluation_gauge": "per GT scene world-frame chordal alignment (right multiplication): Q = argmin sum_i ||R_est_i Q - R_gt_i||_F, closed-form SVD of sum_i R_est_i^T R_gt_i; aligned R_i = R_est_i Q; per-image error = geodesic angle(aligned_i^T R_gt_i)",
        "criterion": "ETs primary: median global rotation error on max connected component non-outlier estimated images < 10.0 deg AND optimizer converges (cost_after <= cost_before, success) AND RA-implied reliable same-scene relative rotation error median <= max(10.0 deg, stage-A median + 2.0 deg)",
    },
    "stage_c": {
        "trigger": "ETs primary stage B median global rotation error (non-outlier estimated images, per-scene Kabsch aligned) < 10.0 deg",
        "method_if_triggered": "GT-free linear translation averaging on rotation-consistent reliable edges (post-RA rotation residual < 5 deg): connected components + iterative degree<=1 pruning (2-core); per component root=max weighted-degree node with c_root=0; minimize sum_e w_e ||(I - d_e d_e^T)(c_b - c_a)||^2 with d_e = -R_b^T t_ab (unit, direction c_b - c_a), w_e = n_valid/median n_valid, via smallest eigenvector of reduced L = sum w B^T (I-dd^T) B, RMS radius normalized to 1; evaluated vs GT camera centers with Umeyama similarity + third_party/metric.py register_by_Horn / mAA_on_cameras analog",
    },
    "datasets": {
        "ETs": {"role": "primary + K sensitivity", "primary_K": "featureout ETs colmap_rec_aliked/0 reconstruction cameras.bin (SIMPLE_PINHOLE, BA-optimized, per-image) with legality gate -> DB prior fallback; sensitivity: DB prior pinhole and EXP-025 simple-radial BA artifact (undistortPointsIter)"},
        "stairs": {"role": "hard control (if time allows; cheap CPU run)", "primary_K": "featureout stairs colmap.db prior SIMPLE_PINHOLE per image (all 51 images 1280x1024, f=1536)"},
    },
}

# ---------------------------------------------------------------------------
# Logging / small utils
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


def R_of(angle_axis_or_list):
    return np.asarray(angle_axis_or_list, dtype=np.float64)


def skew(v):
    v = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def so3_exp_single(w):
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-12:
        R = np.eye(3) + K + 0.5 * (K @ K)
    else:
        R = np.eye(3) + (math.sin(theta) / theta) * K + ((1.0 - math.cos(theta)) / (theta * theta)) * (K @ K)
    return project_so3(R)


def so3_exp_batch(w):
    w = np.asarray(w, dtype=np.float64)
    single = (w.ndim == 1)
    if single:
        w = w[None, :]
    theta2 = np.sum(w * w, axis=1)
    theta = np.sqrt(np.maximum(theta2, 0.0))
    small = theta < 1e-8
    theta_safe = np.where(small, 1.0, theta)
    theta2_safe = np.where(small, 1.0, theta2)
    A = np.where(small, 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0, np.sin(theta) / theta_safe)
    B = np.where(small, 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0, (1.0 - np.cos(theta)) / theta2_safe)
    K = np.zeros((w.shape[0], 3, 3), dtype=np.float64)
    K[:, 0, 1] = -w[:, 2]
    K[:, 0, 2] = w[:, 1]
    K[:, 1, 0] = w[:, 2]
    K[:, 1, 2] = -w[:, 0]
    K[:, 2, 0] = -w[:, 1]
    K[:, 2, 1] = w[:, 0]
    R = np.eye(3)[None, :, :] + A[:, None, None] * K + B[:, None, None] * (K @ K)
    return R[0] if single else R


def so3_log_batch(R):
    R = np.asarray(R, dtype=np.float64)
    single = (R.ndim == 2)
    if single:
        R = R[None, :, :]
    tr = np.trace(R, axis1=1, axis2=2)
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    small = theta < 1e-7
    sin_t = np.sin(theta)
    scale = np.where(small, 0.5 + theta * theta / 12.0, theta / (2.0 * np.where(small, 1.0, sin_t)))
    out = scale[:, None] * v
    near_pi = (np.pi - theta) < 1e-5
    if np.any(near_pi):
        out[near_pi] = SciRotation.from_matrix(R[near_pi]).as_rotvec()
    return out[0] if single else out


def project_so3(R):
    R = np.asarray(R, dtype=np.float64)
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def geodesic_deg(R):
    R = np.asarray(R, dtype=np.float64)
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def stats(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "min": None, "median": None, "mean": None, "p90": None, "max": None}
    return {
        "n": int(a.size),
        "min": float(np.min(a)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
    }


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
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


# ---------------------------------------------------------------------------
# Resource sampler
# ---------------------------------------------------------------------------
class ResourceSampler(threading.Thread):
    def __init__(self, interval=0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_event = threading.Event()
        self.samples = []
        self.proc = psutil.Process() if psutil is not None else None
        if self.proc is not None:
            try:
                self.proc.cpu_percent(interval=None)
                psutil.cpu_percent(interval=None)
            except Exception:
                pass

    def run(self):
        if self.proc is None:
            return
        while not self._stop_event.is_set():
            try:
                mi = self.proc.memory_info()
                self.samples.append({
                    "t": time.perf_counter(),
                    "proc_cpu": float(self.proc.cpu_percent(interval=None)),
                    "sys_cpu": float(psutil.cpu_percent(interval=None)),
                    "rss": int(mi.rss),
                    "peak_wset": int(getattr(mi, "peak_wset", mi.rss)),
                })
            except Exception:
                pass
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=2.0)


def resource_summary(sampler, cpu_times_start, cpu_times_end, wall_s):
    out = {"wall_s": float(wall_s)}
    if sampler is not None and sampler.samples:
        s = sampler.samples
        out["n_samples"] = len(s)
        out["proc_cpu_percent_mean"] = float(np.mean([x["proc_cpu"] for x in s]))
        out["proc_cpu_percent_max"] = float(np.max([x["proc_cpu"] for x in s]))
        out["sys_cpu_percent_mean"] = float(np.mean([x["sys_cpu"] for x in s]))
        out["sys_cpu_percent_max"] = float(np.max([x["sys_cpu"] for x in s]))
        out["rss_max_mb"] = float(np.max([x["rss"] for x in s]) / (1024.0 * 1024.0))
        out["rss_mean_mb"] = float(np.mean([x["rss"] for x in s]) / (1024.0 * 1024.0))
        out["peak_wset_max_mb"] = float(np.max([x["peak_wset"] for x in s]) / (1024.0 * 1024.0))
    out["cpu_user_s"] = float(cpu_times_end.user - cpu_times_start.user)
    out["cpu_system_s"] = float(cpu_times_end.system - cpu_times_start.system)
    return out


# ---------------------------------------------------------------------------
# Protected file snapshot
# ---------------------------------------------------------------------------
PROTECTED_TARGETS = [
    "work/featureout",
    "data",
    "run_local.py",
    "third_party",
    "learning/notes",
    "learning/PROGRESS.md",
    "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]


def snapshot_protected():
    snap = {}
    for rel in PROTECTED_TARGETS:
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
    keys_b = set(before.keys())
    keys_a = set(after.keys())
    changed = []
    for k in sorted(keys_b & keys_a):
        if before[k] != after[k]:
            fields = [f for f in ("size", "mtime_ns", "sha256") if before[k].get(f) != after[k].get(f)]
            changed.append({"path": k, "fields": fields})
    return {
        "n_files_before": len(keys_b),
        "n_files_after": len(keys_a),
        "added": sorted(keys_a - keys_b),
        "removed": sorted(keys_b - keys_a),
        "changed": changed,
        "all_unchanged": bool(keys_a == keys_b and not changed),
    }


# ---------------------------------------------------------------------------
# Labels / h5 loading / orientation validation
# ---------------------------------------------------------------------------
def load_labels(ds):
    labels = OrderedDict()
    with open(os.path.join(DATA_ROOT, "train_labels.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] != ds:
                continue
            R = np.array([float(x) for x in row["rotation_matrix"].split(";")], dtype=np.float64).reshape(3, 3)
            t = np.array([float(x) for x in row["translation_vector"].split(";")], dtype=np.float64).reshape(3)
            labels[row["image"]] = {
                "scene": row["scene"],
                "R": R if np.all(np.isfinite(R)) else None,
                "t": t if np.all(np.isfinite(t)) else None,
                "is_outlier": row["scene"] == "outliers",
            }
    # cross-check with prefiltered label CSV if present
    pre_path = os.path.join(DATA_ROOT, f"train_labels_{ds}.csv")
    pre_info = {"exists": os.path.exists(pre_path)}
    if os.path.exists(pre_path):
        pre_names = set()
        with open(pre_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pre_names.add(row["image"])
        pre_info["n_prefiltered"] = len(pre_names)
        pre_info["same_image_set"] = bool(pre_names == set(labels.keys()))
    return labels, pre_info


def load_keypoints_h5(kp_path):
    with h5py.File(kp_path, "r") as f:
        names = sorted(str(k) for k in f.keys())
        kps = {str(k): np.asarray(f[k][()], dtype=np.float64) for k in f.keys()}
    return names, kps


def load_matches_h5(match_path, apply_orientation=True):
    """Read matches.h5.

    Storage convention (third_party/h5_to_db.py::add_matches):
      group key_1 -> key_2, row (c0, c1): c0 indexes key_1, c1 indexes key_2.
    Canonical unordered pair (a, b) with a < b: if stored key_1 < key_2 keep columns,
    otherwise swap columns (c0 belongs to key_2=b, c1 belongs to key_1=a -> after swap
    [c1, c0] gives (idx in a, idx in b)).
    """
    raw = {}
    stats = {"n_stored_pairs": 0, "n_key1_gt_key2": 0, "n_empty": 0, "duplicate_pair_keys": [], "n_rows_stored": 0}
    with h5py.File(match_path, "r") as f:
        for k1 in f.keys():
            g = f[k1]
            for k2 in g.keys():
                arr = np.asarray(g[k2][()], dtype=np.int64)
                if arr.size == 0:
                    arr = np.zeros((0, 2), dtype=np.int64)
                else:
                    arr = arr.reshape(-1, 2)
                stats["n_stored_pairs"] += 1
                stats["n_rows_stored"] += int(arr.shape[0])
                if arr.shape[0] == 0:
                    stats["n_empty"] += 1
                k1s, k2s = str(k1), str(k2)
                if k1s == k2s:
                    continue
                if k1s < k2s:
                    key = (k1s, k2s)
                    corr = arr.copy()
                else:
                    stats["n_key1_gt_key2"] += 1
                    key = (k2s, k1s)
                    corr = arr[:, ::-1].copy() if apply_orientation else arr.copy()
                if key in raw:
                    raw[key] = np.vstack([raw[key], corr])
                else:
                    raw[key] = corr
    for key in list(raw.keys()):
        arr = raw[key]
        if len(arr) > 1:
            raw[key] = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    stats["unique_unordered_pairs"] = int(len(raw))
    stats["total_matches"] = int(sum(len(v) for v in raw.values()))
    stats["max_pair_matches"] = int(max((len(v) for v in raw.values()), default=0))
    return raw, stats


def validate_raw_matches(raw, kps, dims):
    """Unit validation: every match index inside corresponding keypoint array; coordinates in image bounds; per-pair uniqueness."""
    out = {
        "n_pairs": len(raw),
        "pairs_empty": 0,
        "pairs_out_of_range": 0,
        "violations_col0": 0,
        "violations_col1": 0,
        "exact_duplicate_rows": 0,
        "pairs_with_many_to_one_col0": 0,
        "pairs_with_many_to_one_col1": 0,
        "keypoints_outside_image_bounds": 0,
        "n_keypoints_checked": 0,
        "all_indices_in_range": True,
    }
    for (a, b), arr in raw.items():
        if len(arr) == 0:
            out["pairs_empty"] += 1
            continue
        n0, n1 = len(kps[a]), len(kps[b])
        v0 = int(((arr[:, 0] < 0) | (arr[:, 0] >= n0)).sum())
        v1 = int(((arr[:, 1] < 0) | (arr[:, 1] >= n1)).sum())
        out["violations_col0"] += v0
        out["violations_col1"] += v1
        if v0 or v1:
            out["pairs_out_of_range"] += 1
            continue
        u = np.unique(arr, axis=0)
        out["exact_duplicate_rows"] += int(len(arr) - len(u))
        _, c0 = np.unique(arr[:, 0], return_counts=True)
        _, c1 = np.unique(arr[:, 1], return_counts=True)
        out["pairs_with_many_to_one_col0"] += int((c0 > 1).sum())
        out["pairs_with_many_to_one_col1"] += int((c1 > 1).sum())
    for nm, pts in kps.items():
        w, h = dims[nm]
        out["n_keypoints_checked"] += int(pts.shape[0])
        bad = int(((pts[:, 0] < 0) | (pts[:, 0] > w) | (pts[:, 1] < 0) | (pts[:, 1] > h)).sum())
        out["keypoints_outside_image_bounds"] += bad
    out["all_indices_in_range"] = bool(out["pairs_out_of_range"] == 0)
    return out


def orientation_unit_test():
    """Synthetic h5 unit test for stored-direction handling (key_1 > key_2 must swap match columns)."""
    os.makedirs(TMP_DIR, exist_ok=True)
    kp_path = os.path.join(TMP_DIR, "_unit_keypoints.h5")
    mt_path = os.path.join(TMP_DIR, "_unit_matches.h5")
    # synthetic: a.png has 6 keypoints, b.png has 5 keypoints
    kp_a = np.arange(12, dtype=np.float32).reshape(6, 2)
    kp_b = (100 + np.arange(10, dtype=np.float32)).reshape(5, 2)
    # stored direction 1: key_1="b.png" > key_2="a.png": rows (idx in b, idx in a)
    arr_ba = np.array([[0, 2], [1, 4], [2, 0]], dtype=np.int64)
    # stored direction 2: key_1="a.png" < key_2="b.png": rows (idx in a, idx in b)
    arr_ab = np.array([[5, 0], [3, 1]], dtype=np.int64)
    with h5py.File(kp_path, "w") as f:
        f.create_dataset("a.png", data=kp_a)
        f.create_dataset("b.png", data=kp_b)
    with h5py.File(mt_path, "w") as f:
        g = f.create_group("b.png")
        g.create_dataset("a.png", data=arr_ba)
        g = f.create_group("a.png")
        g.create_dataset("b.png", data=arr_ab)
    raw_corr, st_corr = load_matches_h5(mt_path, apply_orientation=True)
    raw_bug, _ = load_matches_h5(mt_path, apply_orientation=False)
    expected = np.array([[0, 2], [2, 0], [4, 1], [5, 0], [3, 1]], dtype=np.int64)
    expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
    got = raw_corr[("a.png", "b.png")]
    # check coordinates: each row maps kp_a[got[:,0]] <-> kp_b[got[:,1]]
    got_bug = raw_bug[("a.png", "b.png")]
    # in buggy version rows from b->a storage keep (b_idx, a_idx): (0,2) would be interpreted as a_idx=0,b_idx=2
    # check buggy has wrong mapping for first row
    test_bounds_ok = bool(np.all((got[:, 0] >= 0) & (got[:, 0] < len(kp_a)) & (got[:, 1] >= 0) & (got[:, 1] < len(kp_b))))
    res = {
        "stored_order_b_gt_a_detected": bool(st_corr["n_key1_gt_key2"] == 1),
        "canonical_pair_key": list(raw_corr.keys())[0],
        "canonical_rows_expected": expected.tolist(),
        "canonical_rows_loaded": got.tolist(),
        "correct_orientation_rows_match_expected": bool(np.array_equal(got, expected)),
        "buggy_no_flip_rows": got_bug.tolist(),
        "buggy_differs_from_correct": bool(not np.array_equal(got_bug, got)),
        "bounds_ok_on_correct": test_bounds_ok,
        "passed": bool(np.array_equal(got, expected) and st_corr["n_key1_gt_key2"] == 1 and test_bounds_ok and not np.array_equal(got_bug, got)),
    }
    try:
        os.remove(kp_path)
        os.remove(mt_path)
    except Exception:
        pass
    return res


# ---------------------------------------------------------------------------
# Camera intrinsics: load + legality + normalization
# ---------------------------------------------------------------------------
def read_db_cameras(ds):
    """Read per-image camera prior from featureout DB (read-only, immutable URI -> no sidecar writes)."""
    db_path = os.path.join(DS_SPECS[ds]["feature_dir"], "colmap.db")
    uri = "file:" + db_path.replace("\\", "/") + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT i.image_id, i.name, c.camera_id, c.model, c.width, c.height, c.params "
            "FROM images i JOIN cameras c ON i.camera_id = c.camera_id ORDER BY i.image_id"
        ).fetchall()
    finally:
        con.close()
    out = {}
    for image_id, name, cam_id, model, w, h, blob in rows:
        p = np.frombuffer(blob, dtype=np.float64).tolist() if blob is not None else []
        if int(model) == 0 and len(p) >= 3:  # SIMPLE_PINHOLE
            rec = {"model": "SIMPLE_PINHOLE", "width": int(w), "height": int(h), "f": float(p[0]), "cx": float(p[1]), "cy": float(p[2]), "k": 0.0}
        elif int(model) == 2 and len(p) >= 4:  # SIMPLE_RADIAL
            rec = {"model": "SIMPLE_RADIAL", "width": int(w), "height": int(h), "f": float(p[0]), "cx": float(p[1]), "cy": float(p[2]), "k": float(p[3])}
        else:
            rec = {"model": f"MODEL_{int(model)}", "width": int(w), "height": int(h), "f": None, "cx": None, "cy": None, "k": None, "params_raw": p}
        rec["camera_id"] = int(cam_id)
        rec["image_id"] = int(image_id)
        rec["source"] = "featureout_db_prior"
        out[str(name)] = rec
    return out


def check_camera_legal(cam, dims_ref=None):
    """Legality gate: finite, f>0, principal point inside image and reasonable, f_ratio in [0.3,1.5],
    |k|<=1.0, radial polynomial invertible over image corners (for k<0)."""
    reasons = []
    if cam is None:
        return False, ["missing"]
    for key in ("f", "cx", "cy", "k", "width", "height"):
        if cam.get(key) is None or not np.isfinite(cam.get(key, np.nan)):
            reasons.append(f"nonfinite_or_missing_{key}")
    if reasons:
        return False, reasons
    f, cx, cy, k, w, h = cam["f"], cam["cx"], cam["cy"], cam["k"], cam["width"], cam["height"]
    if not (f > 0):
        reasons.append("f<=0")
    if not (0 < cx < w):
        reasons.append("cx_out_of_image")
    if not (0 < cy < h):
        reasons.append("cy_out_of_image")
    if w <= 0 or h <= 0:
        reasons.append("bad_dimensions")
    if not (0.25 * w <= cx <= 0.75 * w):
        reasons.append("cx_not_central")
    if not (0.25 * h <= cy <= 0.75 * h):
        reasons.append("cy_not_central")
    f_ref = 1.2 * max(w, h)
    f_ratio = f / f_ref if f_ref > 0 else float("nan")
    if not (0.3 <= f_ratio <= 1.5):
        reasons.append("f_ratio_out_of_[0.3,1.5]")
    if abs(k) > 1.0:
        reasons.append("abs_k>1")
    if cam["model"] == "SIMPLE_RADIAL" and k < 0:
        # normalized corner radius (relative to principal point), radial model r_d = r(1+k r^2)
        dx = max(cx, w - cx)
        dy = max(cy, h - cy)
        r = math.sqrt(dx * dx + dy * dy) / f
        rd = r * (1.0 + k * r * r)
        rd_max = 2.0 / (3.0 * math.sqrt(3.0 * abs(k)))
        if rd <= 0 or rd / rd_max > 0.90:
            reasons.append("radial_corner_non_invertible")
    if cam["model"] not in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        reasons.append("unsupported_model")
    if dims_ref is not None:
        w_ref, h_ref = dims_ref
        if int(cam["width"]) != int(w_ref) or int(cam["height"]) != int(h_ref):
            reasons.append("dimension_mismatch_with_db")
    return (len(reasons) == 0), reasons


def load_ets_recon_cameras(ds, db_cams):
    """Read featureout reconstruction cameras.bin (read-only) per image."""
    rec_dir = DS_SPECS[ds]["rec_dir"]
    rec = pycolmap.Reconstruction(rec_dir)
    cams = {}
    for img_id, im in rec.images.items():
        cam = rec.cameras[im.camera_id]
        model = str(cam.model)
        p = [float(x) for x in cam.params]
        if "SIMPLE_PINHOLE" in model and len(p) >= 3 and "RADIAL" not in model:
            rec_c = {"model": "SIMPLE_PINHOLE", "width": int(cam.width), "height": int(cam.height), "f": p[0], "cx": p[1], "cy": p[2], "k": 0.0}
        elif "SIMPLE_RADIAL" in model and len(p) >= 4:
            rec_c = {"model": "SIMPLE_RADIAL", "width": int(cam.width), "height": int(cam.height), "f": p[0], "cx": p[1], "cy": p[2], "k": p[3]}
        else:
            continue
        rec_c["camera_id"] = int(im.camera_id)
        rec_c["image_id"] = int(img_id)
        rec_c["source"] = f"featureout_recon_{os.path.basename(rec_dir)}"
        rec_c["params_raw"] = p
        cams[str(im.name)] = rec_c
    return cams, rec


def build_k_variant(ds, variant_name, names, db_cams, db_dims, rec_cams=None, recon_cams=None):
    """Return (Kinfo dict, summary dict). Fallback chain: variant source -> recon pinhole -> DB prior."""
    Kinfo = OrderedDict()
    n_fallback = 0
    n_source = 0
    n_illegal = 0
    illegal_details = []
    for nm in names:
        w, h = db_dims[nm]
        cand = None
        cand_source = None
        if variant_name == "db_prior_pinhole":
            cand = dict(db_cams[nm])
            cand_source = "featureout_db_prior"
        elif variant_name == "recon_pinhole":
            cand = dict(rec_cams[nm]) if (rec_cams is not None and nm in rec_cams) else None
            cand_source = f"featureout_recon_bin"
        elif variant_name == "exp025_radial":
            cand = dict(recon_cams[nm]) if (recon_cams is not None and nm in recon_cams) else None
            cand_source = "EXP-025_ETs_radial_fresh_rep1_run_summary_radial_BA"
        else:
            raise ValueError(variant_name)
        ok, reasons = check_camera_legal(cand, dims_ref=(w, h))
        if not ok:
            n_illegal += 1
            illegal_details.append({"image": nm, "source": cand_source, "candidate": {k: cand.get(k) for k in ("model", "width", "height", "f", "cx", "cy", "k")} if cand else None, "reasons": reasons})
            # fallback 1: recon pinhole if legal
            fb = None
            fb_source = None
            if rec_cams is not None and nm in rec_cams and not (variant_name == "recon_pinhole"):
                ok2, _ = check_camera_legal(dict(rec_cams[nm]), dims_ref=(w, h))
                if ok2:
                    fb = dict(rec_cams[nm])
                    fb_source = "fallback_featureout_recon_pinhole"
            # fallback 2: DB prior
            if fb is None:
                cand_db = dict(db_cams[nm])
                ok3, reasons3 = check_camera_legal(cand_db, dims_ref=(w, h))
                if not ok3:
                    illegal_details.append({"image": nm, "fallback": "db_prior", "reasons": reasons3})
                fb = cand_db
                fb_source = "fallback_featureout_db_prior_pinhole"
            cand = fb
            cand_source = fb_source
            n_fallback += 1
        else:
            n_source += 1
        w_c, h_c = int(cand["width"]), int(cand["height"])
        f, cx, cy, k = float(cand["f"]), float(cand["cx"]), float(cand["cy"]), float(cand.get("k", 0.0))
        rec = {
            "image": nm, "width": w_c, "height": h_c, "model": cand["model"],
            "f": f, "cx": cx, "cy": cy, "k": k, "fx": f, "fy": f,
            "f_ratio_vs_1.2max": f / (1.2 * max(w_c, h_c)),
            "cx_over_w": cx / w_c, "cy_over_h": cy / h_c,
            "source": cand_source, "fallback_used": bool(cand_source.startswith("fallback")),
        }
        Kinfo[nm] = rec
    # summary
    models = sorted(set(v["model"] for v in Kinfo.values()))
    res_groups = sorted(set((v["width"], v["height"]) for v in Kinfo.values()))
    summary = {
        "variant": variant_name,
        "n_images": len(Kinfo),
        "n_primary_source": int(n_source),
        "n_fallback": int(n_fallback),
        "n_illegal_source_candidates": int(n_illegal),
        "illegal_candidates": illegal_details,
        "models": models,
        "resolution_groups": [[int(w), int(h), int(sum(1 for v in Kinfo.values() if v["width"] == w and v["height"] == h))] for w, h in res_groups],
        "f_range_px": [float(min(v["f"] for v in Kinfo.values())), float(max(v["f"] for v in Kinfo.values()))],
        "f_ratio_range": [float(min(v["f_ratio_vs_1.2max"] for v in Kinfo.values())), float(max(v["f_ratio_vs_1.2max"] for v in Kinfo.values()))],
        "k_range": [float(min(v["k"] for v in Kinfo.values())), float(max(v["k"] for v in Kinfo.values()))],
        "all_cx_cy_central": bool(all(0.25 * v["width"] <= v["cx"] <= 0.75 * v["width"] and 0.25 * v["height"] <= v["cy"] <= 0.75 * v["height"] for v in Kinfo.values())),
        "all_legal_after_fallback": bool(all(check_camera_legal(v, dims_ref=(db_dims[nm][0], db_dims[nm][1]))[0] for nm, v in Kinfo.items())),
        "distortion": "SIMPLE_RADIAL cameras normalized with cv2.undistortPointsIter(K, [k,0,0,0], criteria count+eps 100 iters, 1e-12) -> normalized undistorted coords; SIMPLE_PINHOLE: (p - [cx,cy])/f",
        "per_image": {nm: {k: v[k] for k in ("width", "height", "model", "f", "cx", "cy", "k", "f_ratio_vs_1.2max", "source", "fallback_used")} for nm, v in Kinfo.items()},
    }
    return Kinfo, summary


def normalise_keypoints(kps_raw, Kinfo, names):
    """Return per-image normalized (undistorted) keypoint arrays."""
    out = {}
    for nm in names:
        pts = np.asarray(kps_raw[nm], dtype=np.float64)
        c = Kinfo[nm]
        if c["model"] == "SIMPLE_PINHOLE" or abs(c["k"]) < 1e-15:
            out[nm] = (pts - np.array([c["cx"], c["cy"]], dtype=np.float64)) / c["f"]
        else:
            Km = np.array([[c["f"], 0.0, c["cx"]], [0.0, c["f"], c["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist = np.array([c["k"], 0.0, 0.0, 0.0], dtype=np.float64)
            und = cv2.undistortPointsIter(
                pts.reshape(-1, 1, 2), Km, dist, None, None,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12),
            )
            out[nm] = np.asarray(und, dtype=np.float64).reshape(-1, 2)
    return out


# ---------------------------------------------------------------------------
# Stage A: two-view relative pose
# ---------------------------------------------------------------------------
def estimate_relative_pose(p1, p2, thr_norm):
    """Return (R, t, n_E_inliers, n_cheirality_valid) or None if degenerate.
    Convention: X_cam_2 = R X_cam_1 + t (p1 in image 1, p2 in image 2); t unit."""
    p1 = np.ascontiguousarray(p1, dtype=np.float64)
    p2 = np.ascontiguousarray(p2, dtype=np.float64)
    cv2.setRNGSeed(SEED)
    ret = cv2.findEssentialMat(p1, p2, np.eye(3, dtype=np.float64), method=cv2.RANSAC,
                               prob=CONF, threshold=float(thr_norm), maxIters=MAX_ITERS)
    if isinstance(ret, tuple):
        E, maskE = ret[0], ret[1]
    else:
        return None
    if E is None or E.shape[0] < 3 or E.shape[1] != 3 or not np.all(np.isfinite(E)):
        return None
    if E.shape[0] > 3:
        E = E[:3, :]
    if maskE is None:
        return None
    maskE = np.asarray(maskE, dtype=np.uint8).reshape(-1, 1)
    nE = int(np.count_nonzero(maskE))
    if nE < 5:
        return None
    try:
        retval, R, t, maskP = cv2.recoverPose(E, p1, p2, np.eye(3, dtype=np.float64), mask=maskE.copy())
    except cv2.error:
        return None
    if R is None or t is None or not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
        return None
    R = project_so3(R)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    nt = float(np.linalg.norm(t))
    if nt < 1e-12:
        return None
    t = t / nt
    nvalid = int(np.count_nonzero(maskP)) if maskP is not None else 0
    return R, t, nE, nvalid


def pair_category(labels, a, b):
    sa, sb = labels[a]["scene"], labels[b]["scene"]
    if sa == "outliers" or sb == "outliers":
        return "outlier_involved"
    if sa == sb:
        return "same_scene"
    return "cross_scene"


def stage_a_run(ds, variant_name, kp_norm, Kinfo, raw, labels, kp_raw=None, dims=None, do_gt_eval=True):
    """Run stage A over all stored pairs with raw >= RAW_MIN_MATCHES. Returns (records, edges, summary, timings)."""
    t0 = time.perf_counter()
    edges = []
    degenerate = 0
    skipped_raw = 0
    pair_rows = []
    n_pairs = 0
    for (a, b) in sorted(raw.keys()):
        arr = raw[(a, b)]
        n_raw = int(arr.shape[0])
        if n_raw < RAW_MIN_MATCHES:
            skipped_raw += 1
            continue
        if kp_raw is not None and dims is not None:
            # use raw pixel keypoints only for normalization? kp_norm is aligned 1:1 with kp_raw
            pass
        kp_a = kp_norm[a]
        kp_b = kp_norm[b]
        if arr[:, 0].min() < 0 or arr[:, 0].max() >= len(kp_a) or arr[:, 1].min() < 0 or arr[:, 1].max() >= len(kp_b):
            skipped_raw += 1
            continue
        p1 = kp_a[arr[:, 0]]
        p2 = kp_b[arr[:, 1]]
        fa = Kinfo[a]["f"]
        fb = Kinfo[b]["f"]
        thr_norm = THR_PX / math.sqrt(fa * fb)
        n_pairs += 1
        est = estimate_relative_pose(p1, p2, thr_norm)
        cat = pair_category(labels, a, b)
        if est is None:
            degenerate += 1
            row = {
                "dataset": ds, "k_variant": variant_name, "img_i": a, "img_j": b,
                "scene_i": labels[a]["scene"], "scene_j": labels[b]["scene"], "category": cat,
                "raw_matches": n_raw, "n_E_inliers": 0, "inlier_ratio": 0.0,
                "n_cheirality_valid": 0, "cheirality_ratio": 0.0, "reliable_edge": False,
                "weight_n_valid": 0.0, "rel_rot_err_deg": None, "rel_rot_err_transpose_deg": None,
                "t_dir_err_deg": None, "t_cos": None,
            }
            pair_rows.append(row)
            continue
        R_ij, t_ij, nE, nvalid = est
        inlier_ratio = nE / float(n_raw)
        cheir_ratio = nvalid / float(max(nE, 1))
        reliable = bool(nE >= EDGE_MIN_E_INLIERS and inlier_ratio >= EDGE_MIN_INLIER_RATIO and cheir_ratio >= EDGE_MIN_CHEIRALITY_RATIO)
        err = None
        err_T = None
        t_dir_err = None
        t_cos = None
        if do_gt_eval and cat in ("same_scene", "cross_scene"):
            R_gt_i = labels[a]["R"]
            R_gt_j = labels[b]["R"]
            R_gt_rel = R_gt_j @ R_gt_i.T  # X_cam_j = R_gt_j R_gt_i^T X_cam_i + ...
            err = geodesic_deg(R_ij.T @ R_gt_rel)
            err_T = geodesic_deg(R_ij @ R_gt_rel)  # deliberately wrong transpose convention (audit only)
            # translation direction GT: t_gt_ij = t_j - R_gt_rel t_i
            t_gt = labels[b]["t"] - R_gt_rel @ labels[a]["t"]
            nt = np.linalg.norm(t_gt)
            if nt > 1e-12:
                t_gt_dir = t_gt / nt
                t_cos = float(np.dot(t_ij, t_gt_dir))
                t_dir_err = float(np.degrees(np.arccos(np.clip(t_cos, -1.0, 1.0))))
        rec = {
            "idx": len(edges), "a": a, "b": b, "R_ab": R_ij, "t_ab": t_ij,
            "raw": n_raw, "nE": nE, "nvalid": nvalid, "inlier_ratio": inlier_ratio,
            "cheirality_ratio": cheir_ratio, "reliable": reliable, "weight": float(nvalid),
            "category": cat, "rel_rot_err_deg": err, "rel_rot_err_transpose_deg": err_T,
            "t_dir_err_deg": t_dir_err, "t_cos": t_cos,
        }
        edges.append(rec)
        pair_rows.append({
            "dataset": ds, "k_variant": variant_name, "img_i": a, "img_j": b,
            "scene_i": labels[a]["scene"], "scene_j": labels[b]["scene"], "category": cat,
            "raw_matches": n_raw, "n_E_inliers": nE, "inlier_ratio": float(inlier_ratio),
            "n_cheirality_valid": nvalid, "cheirality_ratio": float(cheir_ratio),
            "reliable_edge": reliable, "weight_n_valid": float(nvalid),
            "rel_rot_err_deg": float(err) if err is not None else None,
            "rel_rot_err_transpose_deg": float(err_T) if err_T is not None else None,
            "t_dir_err_deg": float(t_dir_err) if t_dir_err is not None else None,
            "t_cos": float(t_cos) if t_cos is not None else None,
        })
    dt = time.perf_counter() - t0
    # summaries
    def sub(rel, cat=None):
        return [r for r in edges if r["reliable"] == rel and (cat is None or r["category"] == cat)]
    summary = {
        "dataset": ds, "k_variant": variant_name, "n_pairs_considered": n_pairs, "n_pairs_skipped_raw_or_bounds": skipped_raw,
        "n_degenerate_E": degenerate, "n_reliable_edges": len(sub(True)), "n_unreliable_edges": len(sub(False)),
        "time_s": float(dt),
        "thresholds": {"THR_PX": THR_PX, "CONF": CONF, "MAX_ITERS": MAX_ITERS, "SEED": SEED,
                       "EDGE_MIN_E_INLIERS": EDGE_MIN_E_INLIERS, "EDGE_MIN_INLIER_RATIO": EDGE_MIN_INLIER_RATIO,
                       "EDGE_MIN_CHEIRALITY_RATIO": EDGE_MIN_CHEIRALITY_RATIO},
        "categories": {},
    }
    for cat in ("same_scene", "cross_scene", "outlier_involved"):
        all_c = sub(False, cat) + sub(True, cat)
        rel_c = sub(True, cat)
        summary["categories"][cat] = {
            "n_all_pairs": len(all_c),
            "n_reliable_edges": len(rel_c),
            "nE_stats_all": stats([r["nE"] for r in all_c]),
            "inlier_ratio_stats_all": stats([r["inlier_ratio"] for r in all_c]),
            "cheirality_ratio_stats_all": stats([r["cheirality_ratio"] for r in all_c]),
            "inlier_ratio_stats_reliable": stats([r["inlier_ratio"] for r in rel_c]),
            "cheirality_ratio_stats_reliable": stats([r["cheirality_ratio"] for r in rel_c]),
            "nE_stats_reliable": stats([r["nE"] for r in rel_c]),
            "weight_stats_reliable": stats([r["weight"] for r in rel_c]),
            "rel_rot_err_deg_all": stats([r["rel_rot_err_deg"] for r in all_c if r["rel_rot_err_deg"] is not None]),
            "rel_rot_err_deg_reliable": stats([r["rel_rot_err_deg"] for r in rel_c if r["rel_rot_err_deg"] is not None]),
            "rel_rot_err_transpose_deg_reliable": stats([r["rel_rot_err_transpose_deg"] for r in rel_c if r["rel_rot_err_transpose_deg"] is not None]),
            "rel_rot_err_deg_unreliable": stats([r["rel_rot_err_deg"] for r in sub(False, cat) if r["rel_rot_err_deg"] is not None]),
            "t_dir_err_deg_reliable": stats([r["t_dir_err_deg"] for r in rel_c if r["t_dir_err_deg"] is not None]),
        }
    # worst reliable same-scene edges (diagnostic, eval only)
    rel_same = sorted(sub(True, "same_scene"), key=lambda r: -(r["rel_rot_err_deg"] or -1.0))
    summary["worst_reliable_same_scene_edges"] = [
        {"img_i": r["a"], "img_j": r["b"], "raw": r["raw"], "nE": r["nE"], "nvalid": r["nvalid"],
         "inlier_ratio": r["inlier_ratio"], "cheirality_ratio": r["cheirality_ratio"],
         "rel_rot_err_deg": r["rel_rot_err_deg"]} for r in rel_same[:10]
    ]
    return pair_rows, edges, summary, dt


def noflip_audit(ds, Kinfo, kp_norm, raw_buggy, labels):
    """Audit only: stage A GT relative rotation errors when stored k1>k2 pairs are NOT column-swapped."""
    errs = []
    skipped = 0
    for (a, b) in sorted(raw_buggy.keys()):
        arr = raw_buggy[(a, b)]
        if len(arr) < RAW_MIN_MATCHES:
            continue
        if pair_category(labels, a, b) != "same_scene":
            continue
        if arr[:, 0].max() >= len(kp_norm[a]) or arr[:, 1].max() >= len(kp_norm[b]):
            skipped += 1
            continue
        p1 = kp_norm[a][arr[:, 0]]
        p2 = kp_norm[b][arr[:, 1]]
        thr_norm = THR_PX / math.sqrt(Kinfo[a]["f"] * Kinfo[b]["f"])
        est = estimate_relative_pose(p1, p2, thr_norm)
        if est is None:
            skipped += 1
            continue
        R_ij = est[0]
        R_gt_rel = labels[b]["R"] @ labels[a]["R"].T
        errs.append(geodesic_deg(R_ij.T @ R_gt_rel))
    return {"n_same_scene_pairs_evaluated": len(errs), "n_skipped_or_degenerate": skipped,
            "rel_rot_err_deg_median": float(np.median(errs)) if errs else None,
            "rel_rot_err_deg_p90": float(np.percentile(errs, 90)) if errs else None,
            "rel_rot_err_deg_mean": float(np.mean(errs)) if errs else None}


# ---------------------------------------------------------------------------
# Stage B: rotation averaging on SO(3)
# ---------------------------------------------------------------------------
def connected_components(nodes, edges):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            if str(rx) <= str(ry):
                parent[ry] = rx
            else:
                parent[rx] = ry

    for e in edges:
        union(e["a"], e["b"])
    groups = defaultdict(list)
    for n in sorted(nodes):
        groups[find(n)].append(n)
    comps = sorted(groups.values(), key=lambda c: (-len(c), str(c[0])))
    return comps


def robust_cost_soft_l1(r, f_scale):
    """Matches scipy.optimize.least_squares cost for loss='soft_l1' (0.5 * sum(rho(f_i^2)))."""
    z = (np.asarray(r, dtype=np.float64) / f_scale) ** 2
    return float((f_scale ** 2) * np.sum(np.sqrt(1.0 + z) - 1.0))


def rotation_averaging(nodes, edges, loss=LOSS, f_scale=F_SCALE_RAD, max_nfev=MAX_NFEV):
    """Per-component robust SO(3) rotation averaging.
    nodes: list of hashable node ids; edges: list of dicts with a, b, R_ab (map a->b), w."""
    t_start = time.perf_counter()
    comps = connected_components(nodes, edges)
    rotations = {n: None for n in nodes}
    components_info = []
    edge_solution = {}
    opt_total_nfev = 0
    for comp_id, comp_nodes in enumerate(comps):
        comp_set = set(comp_nodes)
        comp_edges = [e for e in edges if e["a"] in comp_set and e["b"] in comp_set]
        info = {
            "component_id": comp_id, "n_nodes": len(comp_nodes), "nodes": list(comp_nodes),
            "n_edges": len(comp_edges), "root": None, "n_tree_edges": 0,
            "is_isolated": bool(len(comp_nodes) == 1 and len(comp_edges) == 0),
            "optimization": None, "rot_init": {}, "rot_final": {},
            "residuals_before": {}, "residuals_after": {},
        }
        if info["is_isolated"]:
            components_info.append(info)
            continue
        # weighted degree for root selection
        wdeg = {n: 0.0 for n in comp_nodes}
        for e in comp_edges:
            wdeg[e["a"]] += float(e["weight"])
            wdeg[e["b"]] += float(e["weight"])
        root = sorted(comp_nodes, key=lambda n: (-wdeg[n], str(n)))[0]
        info["root"] = root
        # Kruskal maximum spanning tree
        parent = {n: n for n in comp_nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        tree_edges = []
        sorted_edges = sorted(comp_edges, key=lambda e: (-float(e["weight"]), str(e["a"]), str(e["b"])))
        for e in sorted_edges:
            ra, rb = find(e["a"]), find(e["b"])
            if ra != rb:
                parent[rb] = ra
                tree_edges.append(e)
                if len(tree_edges) == len(comp_nodes) - 1:
                    break
        info["n_tree_edges"] = len(tree_edges)
        tree_edge_ids = set(id(e) for e in tree_edges)
        info["tree_edges"] = [{"a": e["a"], "b": e["b"], "weight": float(e["weight"]), "nvalid": int(e["nvalid"])} for e in tree_edges]
        # BFS propagate init rotations
        adj = defaultdict(list)
        for e in tree_edges:
            adj[e["a"]].append((e["b"], e["R_ab"]))
            adj[e["b"]].append((e["a"], e["R_ab"].T))
        R_init = {root: np.eye(3, dtype=np.float64)}
        dq = deque([root])
        while dq:
            u = dq.popleft()
            for (v, R_uv) in adj[u]:
                if v not in R_init:
                    R_init[v] = project_so3(R_uv @ R_init[u])
                    dq.append(v)
        if len(R_init) != len(comp_nodes):
            raise RuntimeError(f"spanning tree did not reach all nodes in component {comp_id}")
        info["rot_init"] = {str(n): np.round(R_init[n], 9).tolist() for n in comp_nodes}
        # local indexed arrays
        n_idx = {n: i for i, n in enumerate(comp_nodes)}
        root_idx = n_idx[root]
        free_nodes = [n for n in comp_nodes if n != root]
        free_idx = [n_idx[n] for n in free_nodes]
        ia = np.array([n_idx[e["a"]] for e in comp_edges], dtype=np.int64)
        ib = np.array([n_idx[e["b"]] for e in comp_edges], dtype=np.int64)
        R_edges = np.stack([e["R_ab"] for e in comp_edges], axis=0)
        w_raw = np.array([float(e["weight"]) for e in comp_edges], dtype=np.float64)
        med_w = float(np.median(w_raw)) if w_raw.size else 1.0
        med_w = med_w if med_w > 0 else 1.0
        sqrt_w = np.sqrt(w_raw / med_w)
        x0 = np.concatenate([so3_log_batch(R_init[n]) for n in free_nodes]) if free_nodes else np.zeros(0, dtype=np.float64)

        def make_R_all(x):
            R_all = np.broadcast_to(np.eye(3, dtype=np.float64), (len(comp_nodes), 3, 3)).copy()
            if len(free_nodes) > 0:
                R_free = so3_exp_batch(x.reshape(-1, 3))
                R_all[free_idx] = R_free
            # root stays I (even if root_idx != 0)
            return R_all

        def residual(x):
            R_all = make_R_all(x)
            M = np.transpose(R_all[ib], (0, 2, 1)) @ R_edges @ R_all[ia]
            rv = so3_log_batch(M)
            return (sqrt_w[:, None] * rv).ravel()

        r0 = residual(x0)
        cost0 = robust_cost_soft_l1(r0, f_scale)
        t_opt0 = time.perf_counter()
        res = least_squares(residual, x0, method="trf", loss=loss, f_scale=f_scale, max_nfev=max_nfev,
                            xtol=1e-10, ftol=1e-10, gtol=1e-10)
        t_opt = time.perf_counter() - t_opt0
        opt_total_nfev += int(res.nfev)
        r1 = residual(res.x)
        cost1 = robust_cost_soft_l1(r1, f_scale)
        R_all_final = make_R_all(res.x)
        R_final = {n: project_so3(R_all_final[n_idx[n]]) for n in comp_nodes}
        M_before = np.transpose(np.stack([R_init[e["b"]] for e in comp_edges]), (0, 2, 1)) @ R_edges @ np.stack([R_init[e["a"]] for e in comp_edges])
        M_after = np.transpose(np.stack([R_final[e["b"]] for e in comp_edges]), (0, 2, 1)) @ R_edges @ np.stack([R_final[e["a"]] for e in comp_edges])
        ang_before = np.degrees(np.linalg.norm(so3_log_batch(M_before), axis=1))
        ang_after = np.degrees(np.linalg.norm(so3_log_batch(M_after), axis=1))
        info["optimization"] = {
            "loss": loss, "f_scale_rad": float(f_scale), "max_nfev": int(max_nfev),
            "n_free_nodes": len(free_nodes), "n_params": int(3 * len(free_nodes)),
            "median_weight_raw": med_w, "w_rel_range": [float(np.min(w_raw / med_w)), float(np.max(w_raw / med_w))],
            "success": bool(res.success), "status": int(res.status), "message": str(res.message),
            "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
            "cost_initial_computed": float(cost0), "cost_final_computed": float(cost1),
            "cost_final_scipy": float(res.cost), "cost_decreased": bool(cost1 <= cost0 + 1e-12),
            "weighted_residual_norm_before": float(np.linalg.norm(r0)), "weighted_residual_norm_after": float(np.linalg.norm(r1)),
            "edge_residual_deg_before": stats(ang_before), "edge_residual_deg_after": stats(ang_after),
            "n_edges_residual_after_gt_5deg": int(np.sum(ang_after > EDGE_OUTLIER_RESID_DEG)),
            "time_s": float(t_opt),
        }
        info["rot_final"] = {str(n): np.round(R_final[n], 9).tolist() for n in comp_nodes}
        for n in comp_nodes:
            rotations[n] = R_final[n]
        for e, ab, aa in zip(comp_edges, ang_before, ang_after):
            edge_solution[id(e)] = {"residual_before_deg": float(ab), "residual_after_deg": float(aa),
                                    "edge_outlier": bool(aa > EDGE_OUTLIER_RESID_DEG)}
            info["residuals_before"][f"{e['a']}|{e['b']}"] = float(ab)
            info["residuals_after"][f"{e['a']}|{e['b']}"] = float(aa)
        components_info.append(info)
    return {
        "rotations": rotations,
        "components": components_info,
        "edge_solution": edge_solution,
        "time_s": float(time.perf_counter() - t_start),
        "total_nfev": int(opt_total_nfev),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers (GT usage only here)
# ---------------------------------------------------------------------------
def kabsch_rotation(R_est_list, R_ref_list):
    """World-frame gauge alignment for world->camera rotations (RIGHT multiplication).

    Find orthogonal Q minimizing sum_i ||R_est_i Q - R_ref_i||_F^2.
    M = sum_i R_est_i^T R_ref_i = U S V^T  =>  Q = U diag(1,1,det(U V^T)) V^T.
    Aligned estimate is R_est_i Q; error = angle((R_est_i Q)^T R_ref_i).
    (For world->camera rotations R_ij = R_j R_i^T is invariant under right multiplication
    R_i -> R_i G, i.e. changing the world frame; left multiplication is NOT a gauge.)
    """
    M = np.zeros((3, 3), dtype=np.float64)
    for Re, Rr in zip(R_est_list, R_ref_list):
        M += Re.T @ Rr
    U, S, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Q = U @ D @ Vt
    return project_so3(Q)


def eval_global_rotations(rotations, labels, scene_order, colmap_R=None):
    """Per-scene chordal Kabsch gauge alignment + single-reference alignment + optional COLMAP comparison."""
    out = {"per_scene": {}, "overall_per_scene_aligned": {}, "single_reference_alignment": {}, "colmap_comparison": {}}
    all_errs = []
    per_image = {}
    for scene in scene_order:
        imgs = [nm for nm, lab in labels.items() if lab["scene"] == scene]
        est_imgs = [nm for nm in imgs if rotations.get(nm) is not None]
        if len(est_imgs) == 0:
            out["per_scene"][scene] = {"n_gt_in_scene": len(imgs), "n_estimated": 0, "errors_deg": stats([]), "per_image": {}}
            continue
        Q = kabsch_rotation([rotations[nm] for nm in est_imgs], [labels[nm]["R"] for nm in est_imgs])
        errs = []
        per_img = {}
        for nm in est_imgs:
            R_aligned = rotations[nm] @ Q
            e = geodesic_deg(R_aligned.T @ labels[nm]["R"])
            errs.append(e)
            per_img[nm] = float(e)
            per_image[nm] = float(e)
        all_errs.extend(errs)
        out["per_scene"][scene] = {
            "n_gt_in_scene": len(imgs), "n_estimated": len(est_imgs), "n_missing": len(imgs) - len(est_imgs),
            "missing_images": [nm for nm in imgs if rotations.get(nm) is None],
            "errors_deg": stats(errs), "per_image": per_img,
            "Q_gauge_est_to_gt_right_multiply": np.round(Q, 9).tolist(),
        }
    out["overall_per_scene_aligned"] = {"errors_deg": stats(all_errs), "per_image": per_image}
    # single-reference alignment: first estimated non-outlier image (sorted) as reference
    ref = None
    for scene in scene_order:
        cand = sorted([nm for nm in labels if labels[nm]["scene"] == scene and rotations.get(nm) is not None])
        if cand:
            ref = cand[0]
            break
    if ref is not None:
        Q_single = rotations[ref].T @ labels[ref]["R"]
        errs_single = {}
        for nm, lab in labels.items():
            if lab["is_outlier"] or rotations.get(nm) is None:
                continue
            e = geodesic_deg((rotations[nm] @ Q_single).T @ lab["R"])
            errs_single[nm] = float(e)
        out["single_reference_alignment"] = {
            "reference_image": ref, "reference_scene": labels[ref]["scene"],
            "errors_deg": stats(list(errs_single.values())), "per_image": errs_single,
        }
    # COLMAP reconstruction comparison (if available)
    if colmap_R:
        cmp = {}
        for scene in scene_order:
            imgs = [nm for nm in labels if labels[nm]["scene"] == scene and rotations.get(nm) is not None and nm in colmap_R]
            if len(imgs) == 0:
                cmp[scene] = {"n_common": 0}
                continue
            # RA vs COLMAP (align RA to COLMAP per scene, right multiplication)
            Q = kabsch_rotation([rotations[nm] for nm in imgs], [colmap_R[nm] for nm in imgs])
            errs_ra_colmap = [geodesic_deg((rotations[nm] @ Q).T @ colmap_R[nm]) for nm in imgs]
            # COLMAP vs GT (align COLMAP to GT)
            Qc = kabsch_rotation([colmap_R[nm] for nm in imgs], [labels[nm]["R"] for nm in imgs])
            errs_colmap_gt = [geodesic_deg((colmap_R[nm] @ Qc).T @ labels[nm]["R"]) for nm in imgs]
            cmp[scene] = {
                "n_common": len(imgs),
                "ra_vs_colmap_deg": stats(errs_ra_colmap),
                "colmap_vs_gt_deg": stats(errs_colmap_gt),
                "ra_vs_gt_deg_same_subset": stats([per_image.get(nm) for nm in imgs]),
            }
        out["colmap_comparison"] = cmp
    return out


def eval_edges_after_ra(edges, ra, labels):
    """Edge residual after RA + RA-implied relative rotation error vs GT on same-scene reliable edges."""
    out = {"by_category": {}, "reliable_same_scene_ra_implied_vs_gt": {}, "all_same_scene_ra_implied_vs_gt": {}}
    rot = ra["rotations"]
    per_edge = []
    for e in edges:
        Ra, Rb = rot.get(e["a"]), rot.get(e["b"])
        if Ra is None or Rb is None:
            continue
        R_pred = Rb @ Ra.T  # maps a -> b
        res_deg = geodesic_deg(R_pred.T @ e["R_ab"])
        gt_implied = None
        if e["category"] == "same_scene":
            R_gt_rel = labels[e["b"]]["R"] @ labels[e["a"]]["R"].T
            gt_implied = geodesic_deg(R_pred.T @ R_gt_rel)
        sol = ra["edge_solution"].get(id(e), {})
        per_edge.append({"edge": e, "residual_after_deg": float(sol.get("residual_after_deg", res_deg)),
                         "residual_before_deg": float(sol.get("residual_before_deg", np.nan)),
                         "edge_outlier": bool(sol.get("edge_outlier", res_deg > EDGE_OUTLIER_RESID_DEG)),
                         "ra_implied_rel_err_deg": gt_implied})
    for cat in ("same_scene", "cross_scene", "outlier_involved"):
        rel = [x for x in per_edge if x["edge"]["reliable"] and x["edge"]["category"] == cat]
        if not rel:
            out["by_category"][cat] = {"n_reliable": 0}
            continue
        out["by_category"][cat] = {
            "n_reliable": len(rel),
            "residual_before_deg": stats([x["residual_before_deg"] for x in rel]),
            "residual_after_deg": stats([x["residual_after_deg"] for x in rel]),
            "n_edge_outliers_gt_5deg": int(sum(1 for x in rel if x["edge_outlier"])),
            "frac_edge_outliers_gt_5deg": float(np.mean([x["edge_outlier"] for x in rel])),
            "ra_implied_rel_rot_err_deg": stats([x["ra_implied_rel_err_deg"] for x in rel if x["ra_implied_rel_err_deg"] is not None]),
        }
    rel_same = [x["ra_implied_rel_err_deg"] for x in per_edge if x["edge"]["reliable"] and x["edge"]["category"] == "same_scene" and x["ra_implied_rel_err_deg"] is not None]
    all_same = [x["ra_implied_rel_err_deg"] for x in per_edge if x["edge"]["category"] == "same_scene" and x["ra_implied_rel_err_deg"] is not None]
    out["reliable_same_scene_ra_implied_vs_gt"] = stats(rel_same)
    out["all_same_scene_ra_implied_vs_gt"] = stats(all_same)
    return out, per_edge


def component_scene_summary(ra, labels):
    rows = []
    for ci in ra["components"]:
        nodes = ci["nodes"]
        scenes = {}
        for n in nodes:
            s = labels[n]["scene"] if n in labels else "unknown"
            scenes[s] = scenes.get(s, 0) + 1
        rows.append({
            "component_id": ci["component_id"], "n_nodes": ci["n_nodes"], "n_edges": ci["n_edges"],
            "nodes": list(nodes), "scene_composition": scenes, "is_isolated": ci["is_isolated"],
            "root": ci["root"], "n_tree_edges": ci["n_tree_edges"],
            "mixed_scenes": bool(sum(1 for k, v in scenes.items() if k != "outliers" and v > 0) > 1),
        })
    return rows


# ---------------------------------------------------------------------------
# Stage C helpers (optional translation averaging)
# ---------------------------------------------------------------------------
def umeyama_similarity(src, dst):
    """Align src (3,n) to dst (3,n) with similarity transform (scale, R, t); returns aligned src."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[1]
    mu_s = src.mean(axis=1, keepdims=True)
    mu_d = dst.mean(axis=1, keepdims=True)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs * xs, axis=0)))
    if var_s < 1e-18:
        return np.repeat(mu_d, n, axis=1)
    cov = (xd @ xs.T) / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.ones(3)
    D[2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag(D) @ Vt
    scale = float(np.sum(S * D) / var_s)
    t = mu_d - scale * R @ mu_s
    return scale * R @ src + t


def load_thresholds(ds):
    th = {}
    with open(os.path.join(DATA_ROOT, "train_thresholds.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == ds:
                th[row["scene"]] = [float(x) for x in row["thresholds"].split(";")]
    return th


def stage_c_translation_averaging_nonlinear_prototype(ra, edges, labels, Kinfo, ds, f_scale=0.05, max_nfev=200):
    """EARLIER PROTOTYPE (NOT CALLED): nonlinear soft_l1 translation averaging collapsed to C=0
    because the homogeneous cross-product objective + robust loss admits collapsed/leaf-localized
    solutions. Kept in the file only as an audit record of the failed first attempt; the active
    implementation is stage_c_translation_averaging() below."""
    t0 = time.perf_counter()
    node_to_comp = {}
    for ci in ra["components"]:
        for n in ci["nodes"]:
            node_to_comp[n] = ci["component_id"]
    centers = {n: None for n in ra["rotations"].keys()}
    comp_out = []
    for ci in ra["components"]:
        if ci["is_isolated"]:
            continue
        comp_nodes = ci["nodes"]
        comp_set = set(comp_nodes)
        comp_edges = [e for e in edges if e["a"] in comp_set and e["b"] in comp_set]
        if not comp_edges:
            continue
        n_idx = {n: i for i, n in enumerate(comp_nodes)}
        root = ci["root"]
        rot = ra["rotations"]
        # world-frame unit direction d_ab = -R_b^T t_ab = direction (c_b - c_a)
        d_world = []
        for e in comp_edges:
            Rb = rot[e["b"]]
            d = -Rb.T @ e["t_ab"]
            nd = np.linalg.norm(d)
            d_world.append(d / nd if nd > 1e-12 else d)
        d_world = np.stack(d_world, axis=0)
        ia = np.array([n_idx[e["a"]] for e in comp_edges], dtype=np.int64)
        ib = np.array([n_idx[e["b"]] for e in comp_edges], dtype=np.int64)
        # tree edges from RA component info (edge dicts are unique by (a,b))
        tree_set = set((te["a"], te["b"]) for te in ci.get("tree_edges", []))
        tree_edges = [e for e in comp_edges if (e["a"], e["b"]) in tree_set]
        adj = defaultdict(list)
        for ei, e in enumerate(comp_edges):
            if (e["a"], e["b"]) in tree_set:
                adj[e["a"]].append((e["b"], d_world[ei]))
                adj[e["b"]].append((e["a"], -d_world[ei]))
        c_init = {root: np.zeros(3)}
        dq = deque([root])
        while dq:
            u = dq.popleft()
            for v, d_uv in adj[u]:
                if v not in c_init:
                    c_init[v] = c_init[u] + d_uv
                    dq.append(v)
        C_init = np.stack([c_init[n] for n in comp_nodes], axis=0)
        rms = float(np.sqrt(np.mean(np.sum(C_init * C_init, axis=1))))
        if rms < 1e-12:
            rms = 1.0
        C_init = C_init / rms
        free_nodes = [n for n in comp_nodes if n != root]
        free_idx = [n_idx[n] for n in free_nodes]
        w_raw = np.array([float(e["weight"]) for e in comp_edges], dtype=np.float64)
        med_w = float(np.median(w_raw)) if w_raw.size else 1.0
        med_w = med_w if med_w > 0 else 1.0
        sqrt_w = np.sqrt(w_raw / med_w)
        x0 = np.concatenate([C_init[i] for i in free_idx]) if free_idx else np.zeros(0)

        def make_C(x):
            C = np.zeros((len(comp_nodes), 3), dtype=np.float64)
            if len(free_nodes) > 0:
                C[free_idx] = x.reshape(-1, 3)
            return C

        def res_t(x):
            C = make_C(x)
            # hard scale gauge: normalize RMS radius to 1 inside the residual (homogeneous
            # cross-product residuals are scale-invariant; an unnormalized robust scale penalty
            # has a spurious collapsed solution C=0 under soft_l1).
            rms_c = np.sqrt(np.mean(np.sum(C * C, axis=1)))
            Cn = C / max(rms_c, 1e-12)
            diff = Cn[ib] - Cn[ia]
            cr = np.cross(d_world, diff)
            return (sqrt_w[:, None] * cr).ravel()

        r0 = res_t(x0)
        cost0 = robust_cost_soft_l1(r0, f_scale)
        t_opt0 = time.perf_counter()
        res = least_squares(res_t, x0, method="trf", loss="soft_l1", f_scale=f_scale, max_nfev=max_nfev,
                            xtol=1e-10, ftol=1e-10, gtol=1e-10)
        t_opt = time.perf_counter() - t_opt0
        r1 = res_t(res.x)
        cost1 = robust_cost_soft_l1(r1, f_scale)
        C_final = make_C(res.x)
        rms_f = float(np.sqrt(np.mean(np.sum(C_final * C_final, axis=1))))
        C_final = C_final / max(rms_f, 1e-12)
        for i, n in enumerate(comp_nodes):
            centers[n] = C_final[i].copy()
        # residual direction angles
        diff = C_final[ib] - C_final[ia]
        nd = np.linalg.norm(diff, axis=1)
        unit = diff / np.maximum(nd[:, None], 1e-12)
        sin_ang = np.linalg.norm(np.cross(d_world, unit), axis=1)
        ang = np.degrees(np.arcsin(np.clip(sin_ang, -1.0, 1.0)))
        comp_out.append({
            "component_id": ci["component_id"], "n_nodes": len(comp_nodes), "n_edges": len(comp_edges),
            "root": root, "success": bool(res.success), "status": int(res.status), "nfev": int(res.nfev),
            "cost_initial": float(cost0), "cost_final": float(cost1), "cost_final_scipy": float(res.cost),
            "edge_dir_residual_deg_after": stats(ang), "time_s": float(t_opt),
            "centers": {str(n): np.round(C_final[i], 9).tolist() for i, n in enumerate(comp_nodes)},
        })
    # evaluation vs GT camera centers
    ths = load_thresholds(ds)
    gt_scene_names = [s for s in ths.keys() if s != "outliers"]
    eval_out = {"per_scene": {}, "overall_center_err_after_umeyama": {}}
    # import third_party metric for metric-style Horn / mAA analog
    try:
        sys.path.insert(0, os.path.join(ROOT, "third_party"))
        import metric as imc_metric
    except Exception:
        imc_metric = None
    all_rel_err = []
    for scene in gt_scene_names:
        imgs = sorted([nm for nm, lab in labels.items() if lab["scene"] == scene and centers.get(nm) is not None])
        if len(imgs) < 3:
            eval_out["per_scene"][scene] = {"n_estimated": len(imgs), "note": "fewer than 3 centers"}
            continue
        u = np.stack([centers[nm] for nm in imgs], axis=1)  # 3 x n
        g = np.stack([-labels[nm]["R"].T @ labels[nm]["t"] for nm in imgs], axis=1)
        g_aligned = umeyama_similarity(u, g)
        errs = np.linalg.norm(g_aligned - g, axis=0)
        rms_scale = float(np.sqrt(np.mean(np.sum((g - g.mean(axis=1, keepdims=True)) ** 2, axis=0))))
        rel_errs = errs / max(rms_scale, 1e-12)
        all_rel_err.extend(rel_errs.tolist())
        sc = {
            "n_estimated": len(imgs), "n_gt_in_scene": int(sum(1 for nm, lab in labels.items() if lab["scene"] == scene)),
            "estimated_images": imgs,
            "umeyama_center_err_abs": stats(errs.tolist()),
            "umeyama_center_err_rel_to_scene_rms": stats(rel_errs.tolist()),
            "scene_gt_rms": rms_scale,
            "thresholds": ths.get(scene),
            "threshold_hit_counts_all_cameras_umeyama": {str(t): int(np.sum(errs < t)) for t in ths.get(scene, [])},
        }
        if imc_metric is not None and len(ths.get(scene, [])) > 0:
            th = np.asarray(ths[scene], dtype=np.float64)
            try:
                model = imc_metric.register_by_Horn(u, g, th, 0, -1)
                n_gt_scene = int(sum(1 for nm, lab in labels.items() if lab["scene"] == scene))
                mAA = float(imc_metric.mAA_on_cameras(model["err"], th, n_gt_scene, 2, 3))
                sc["metric_style_register_by_Horn_mAA"] = mAA
                sc["metric_style_err_deg"] = "see third_party/metric.py register_by_Horn; err matrix row=estimated cameras, col=thresholds"
                sc["metric_style_err_median_per_threshold"] = {str(float(t)): float(np.median(model["err"][:, i])) for i, t in enumerate(th)}
            except Exception as ex:
                sc["metric_style_error"] = str(ex)
        eval_out["per_scene"][scene] = sc
    eval_out["overall_center_err_after_umeyama"] = stats(all_rel_err)
    return {"centers": centers, "components": comp_out, "evaluation": eval_out, "time_s": float(time.perf_counter() - t0)}


def stage_c_translation_averaging(ra, edges, labels, Kinfo, ds):
    """Simple GT-free linear translation averaging from RA rotations + relative translation directions.

    Steps:
      1. Keep reliable edges whose post-RA rotation residual < 5 deg (rotation-consistent edge set; GT-free).
      2. Connected components of the filtered graph; iteratively prune degree<=1 nodes (2-core) so that
         leaf / outlier images cannot dominate the homogeneous direction-only objective.
      3. Per component (>=3 nodes): root = max weighted-degree node, c_root = 0; for edge (a,b)
         world direction d_ab = -R_b^T t_ab (unit) equals direction (c_b - c_a); minimize
         sum_e w_e ||(I - d_e d_e^T)(c_b - c_a)||^2 (w_e = n_valid / median n_valid) via the smallest
         eigenvector of reduced L = sum_e w_e B_e^T (I - d_e d_e^T) B_e; RMS radius normalized to 1.
      4. Evaluate per GT scene with Umeyama similarity alignment + third_party/metric.py
         register_by_Horn / mAA_on_cameras analog (evaluation only).
    """
    t0 = time.perf_counter()
    rot = ra["rotations"]
    node_list = sorted(rot.keys())
    keep_edges = [e for e in edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < EDGE_OUTLIER_RESID_DEG]
    keep_cat = {c: int(sum(1 for e in keep_edges if e["category"] == c)) for c in ("same_scene", "cross_scene", "outlier_involved")}
    centers = {n: None for n in node_list}
    comps = connected_components(node_list, keep_edges)
    comp_out = []
    pruned_all = []
    for cid, comp in enumerate(comps):
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        ces = [e for e in keep_edges if e["a"] in comp_set and e["b"] in comp_set]
        # 2-core pruning (degree <= 1 iteratively)
        active_nodes = set(comp)
        active_edges = list(ces)
        while len(active_nodes) >= 3:
            deg = {n: 0 for n in active_nodes}
            for e in active_edges:
                deg[e["a"]] += 1
                deg[e["b"]] += 1
            remove = {n for n, d in deg.items() if d <= 1}
            if not remove:
                break
            active_nodes -= remove
            active_edges = [e for e in active_edges if e["a"] in active_nodes and e["b"] in active_nodes]
        pruned = sorted(comp_set - active_nodes)
        pruned_all.extend(pruned)
        if len(active_nodes) < 3 or not active_edges:
            continue
        nodes = sorted(active_nodes)
        n_idx = {n: i for i, n in enumerate(nodes)}
        wdeg = {n: 0.0 for n in nodes}
        for e in active_edges:
            wdeg[e["a"]] += float(e["weight"])
            wdeg[e["b"]] += float(e["weight"])
        root = sorted(nodes, key=lambda n: (-wdeg[n], str(n)))[0]
        free = [n for n in nodes if n != root]
        f_idx = {n: i for i, n in enumerate(free)}
        d_arr = []
        w_raw = []
        for e in active_edges:
            d = -rot[e["b"]].T @ e["t_ab"]
            nd = float(np.linalg.norm(d))
            d = d / nd if nd > 1e-12 else d
            d_arr.append(d)
            w_raw.append(float(e["weight"]))
        d_arr = np.stack(d_arr, axis=0)
        w_raw = np.asarray(w_raw, dtype=np.float64)
        med_w = float(np.median(w_raw)) if w_raw.size else 1.0
        med_w = med_w if med_w > 0 else 1.0
        w_norm = w_raw / med_w
        nf = len(free)
        dim = 3 * nf
        L = np.zeros((dim, dim), dtype=np.float64)
        for e, d, w in zip(active_edges, d_arr, w_norm):
            P = np.eye(3) - np.outer(d, d)
            a, b = e["a"], e["b"]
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
        C = np.zeros((len(nodes), 3), dtype=np.float64)
        for i, n in enumerate(free):
            C[n_idx[n]] = v[i * 3:(i + 1) * 3]
        rms = float(np.sqrt(np.mean(np.sum(C * C, axis=1))))
        C = C / max(rms, 1e-12)
        angs = []
        nds = []
        for e, d in zip(active_edges, d_arr):
            diff = C[n_idx[e["b"]]] - C[n_idx[e["a"]]]
            nd = float(np.linalg.norm(diff))
            nds.append(nd)
            if nd < 1e-12:
                angs.append(90.0)
            else:
                angs.append(float(np.degrees(np.arccos(np.clip(np.dot(d, diff / nd), -1.0, 1.0)))))
        for i, n in enumerate(nodes):
            centers[n] = C[i].copy()
        comp_out.append({
            "component_id": cid, "n_nodes_original": len(comp), "n_edges_original": len(ces),
            "n_nodes_2core": len(nodes), "n_edges_2core": len(active_edges), "pruned_nodes": pruned,
            "scene_composition": {s: sum(1 for n in comp if labels[n]["scene"] == s) for s in sorted(set(labels[n]["scene"] for n in comp))},
            "root": root, "median_weight_raw": med_w,
            "smallest_eigenvalues": [float(x) for x in evals[:3]],
            "eigen_gap_1_0": float(evals[1] - evals[0]) if len(evals) > 1 else None,
            "edge_dir_residual_deg_after": stats(angs),
            "edge_length_min_median_max": [float(np.min(nds)), float(np.median(nds)), float(np.max(nds))],
            "centers": {str(n): np.round(C[i], 9).tolist() for i, n in enumerate(nodes)},
        })
    # evaluation vs GT camera centers
    ths = load_thresholds(ds)
    gt_scene_names = [s for s in ths.keys() if s != "outliers"]
    eval_out = {"per_scene": {}, "overall_center_err_after_umeyama": {}}
    try:
        sys.path.insert(0, os.path.join(ROOT, "third_party"))
        import metric as imc_metric
    except Exception:
        imc_metric = None
    all_rel_err = []
    for scene in gt_scene_names:
        imgs = sorted([nm for nm, lab in labels.items() if lab["scene"] == scene and centers.get(nm) is not None])
        if len(imgs) < 3:
            eval_out["per_scene"][scene] = {"n_estimated": len(imgs), "note": "fewer than 3 centers"}
            continue
        u = np.stack([centers[nm] for nm in imgs], axis=1)
        g = np.stack([-labels[nm]["R"].T @ labels[nm]["t"] for nm in imgs], axis=1)
        g_aligned = umeyama_similarity(u, g)
        errs = np.linalg.norm(g_aligned - g, axis=0)
        rms_scale = float(np.sqrt(np.mean(np.sum((g - g.mean(axis=1, keepdims=True)) ** 2, axis=0))))
        rel_errs = errs / max(rms_scale, 1e-12)
        all_rel_err.extend(rel_errs.tolist())
        sc = {
            "n_estimated": len(imgs), "n_gt_in_scene": int(sum(1 for nm, lab in labels.items() if lab["scene"] == scene)),
            "estimated_images": imgs,
            "umeyama_center_err_abs": stats(errs.tolist()),
            "umeyama_center_err_rel_to_scene_rms": stats(rel_errs.tolist()),
            "scene_gt_rms": rms_scale,
            "thresholds": ths.get(scene),
            "threshold_hit_counts_all_cameras_umeyama": {str(t): int(np.sum(errs < t)) for t in ths.get(scene, [])},
        }
        if imc_metric is not None and len(ths.get(scene, [])) > 0:
            th = np.asarray(ths[scene], dtype=np.float64)
            try:
                model = imc_metric.register_by_Horn(u, g, th, 0, -1)
                n_gt_scene = int(sum(1 for nm, lab in labels.items() if lab["scene"] == scene))
                sc["metric_style_register_by_Horn_mAA"] = float(imc_metric.mAA_on_cameras(model["err"], th, n_gt_scene, 2, 3))
                sc["metric_style_err_median_per_threshold"] = {str(float(t)): float(np.median(model["err"][:, i])) for i, t in enumerate(th)}
            except Exception as ex:
                sc["metric_style_error"] = str(ex)
        eval_out["per_scene"][scene] = sc
    eval_out["overall_center_err_after_umeyama"] = stats(all_rel_err)
    return {
        "centers": centers, "components": comp_out, "evaluation": eval_out,
        "edge_filter": {"n_reliable_edges": len(edges), "n_keep_residual_lt_5deg": len(keep_edges), "keep_by_gt_category_eval_only": keep_cat},
        "pruned_nodes": sorted(set(pruned_all)),
        "images_without_centers": sorted([n for n, c in centers.items() if c is None]),
        "time_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Convention sanity checks
# ---------------------------------------------------------------------------
def synthetic_essential_sanity():
    rng = np.random.default_rng(7)
    R_gt = so3_exp_single(np.array([0.12, -0.25, 0.08]))
    t_gt = np.array([0.4, -0.15, 0.25], dtype=np.float64)
    t_gt = t_gt / np.linalg.norm(t_gt)
    X1 = np.column_stack([rng.uniform(-2.0, 2.0, 300), rng.uniform(-1.5, 1.5, 300), rng.uniform(3.0, 8.0, 300)])
    X2 = (R_gt @ X1.T).T + t_gt
    x1 = X1[:, :2] / X1[:, 2:3]
    x2 = X2[:, :2] / X2[:, 2:3]
    est = estimate_relative_pose(x1, x2, thr_norm=1e-3)
    if est is None:
        return {"passed": False, "error": "degenerate"}
    R_est, t_est, nE, nvalid = est
    err_correct = geodesic_deg(R_est.T @ R_gt)
    err_transpose = geodesic_deg(R_est @ R_gt)
    t_dot = float(np.dot(t_est, t_gt))
    res = {
        "ground_truth_convention": "X2 = R_gt X1 + t_gt",
        "recoverPose_interpretation": "X2 = R_est X1 + t_est",
        "R_est_vs_R_gt_deg": float(err_correct),
        "R_est_transpose_vs_R_gt_deg": float(err_transpose),
        "t_est_dot_t_gt": t_dot,
        "n_E_inliers": int(nE), "n_cheirality_valid": int(nvalid), "n_points": 300,
        "passed": bool(err_correct < 0.5 and t_dot > 0.99 and nvalid == 300 and err_transpose > 5.0),
    }
    res["recoverPose_interpretation"] = "X2 = R_est X1 + t_est (returned R maps camera-1 coords to camera-2 coords: R_ij = R_j R_i^T; t_ij = t_j - R_ij t_i)"
    return res


def synthetic_rotation_averaging_sanity():
    """Check RA sign/transpose convention on exact synthetic graph (no outlier) and robustness with one outlier edge."""
    rng = np.random.default_rng(11)
    N = 7
    R_gt = [so3_exp_single(rng.normal(0.0, 0.8, 3)) for _ in range(N)]
    base_edges = []
    for i in range(N):
        for j in range(i + 1, N):
            if j - i <= 2:
                base_edges.append({"a": i, "b": j, "R_ab": R_gt[j] @ R_gt[i].T, "weight": float(100 + 10 * (j - i)), "nvalid": int(100 + 10 * (j - i)), "raw": 200, "nE": 150})
    # 1) exact consistency (no outlier)
    ra_exact = rotation_averaging(list(range(N)), list(base_edges), f_scale=F_SCALE_RAD, max_nfev=MAX_NFEV)
    rots_e = ra_exact["rotations"]
    Q = kabsch_rotation([rots_e[i] for i in range(N)], R_gt)
    errs_e = [geodesic_deg((rots_e[i] @ Q).T @ R_gt[i]) for i in range(N)]
    rel_e = [geodesic_deg((rots_e[e["b"]] @ rots_e[e["a"]].T).T @ e["R_ab"]) for e in base_edges]
    # 2) one gross outlier edge with low weight
    edges_rob = list(base_edges) + [{"a": 0, "b": N - 1, "R_ab": R_gt[0] @ so3_exp_single(np.array([0.0, 0.0, 2.0])), "weight": 20.0, "nvalid": 20, "raw": 40, "nE": 20}]
    ra_rob = rotation_averaging(list(range(N)), edges_rob, f_scale=F_SCALE_RAD, max_nfev=MAX_NFEV)
    rots_r = ra_rob["rotations"]
    Qr = kabsch_rotation([rots_r[i] for i in range(N)], R_gt)
    errs_r = [geodesic_deg((rots_r[i] @ Qr).T @ R_gt[i]) for i in range(N)]
    rel_r_in = [geodesic_deg((rots_r[e["b"]] @ rots_r[e["a"]].T).T @ e["R_ab"]) for e in base_edges]
    out_edge = edges_rob[-1]
    rel_r_out = geodesic_deg((rots_r[out_edge["b"]] @ rots_r[out_edge["a"]].T).T @ out_edge["R_ab"])
    res = {
        "n_nodes": N, "n_edges_exact": len(base_edges), "n_edges_robust": len(edges_rob),
        "exact": {
            "global_rotation_err_median_deg": float(np.median(errs_e)), "global_rotation_err_max_deg": float(np.max(errs_e)),
            "relative_edge_err_median_deg": float(np.median(rel_e)),
            "passed": bool(np.median(errs_e) < 1e-4 and np.max(errs_e) < 1e-3),
        },
        "with_one_outlier_edge": {
            "outlier_edge_residual_deg": float(rel_r_out),
            "inlier_edges_residual_median_deg": float(np.median(rel_r_in)),
            "global_rotation_err_median_deg": float(np.median(errs_r)), "global_rotation_err_max_deg": float(np.max(errs_r)),
            "passed": bool(rel_r_out > 30.0 and np.median(errs_r) < 2.0 and np.median(rel_r_in) < 2.0),
        },
    }
    res["passed"] = bool(res["exact"]["passed"] and res["with_one_outlier_edge"]["passed"])
    return res


def so3_roundtrip_sanity():
    rng = np.random.default_rng(3)
    ws = rng.normal(0.0, 0.8, (50, 3))
    ws[0] = np.array([1e-10, -2e-10, 3e-10])
    ws[1] = np.array([0.0, 0.0, np.pi - 1e-7])
    ws[2] = np.array([0.0, np.pi - 1e-7, 0.0])
    R = so3_exp_batch(ws)
    w2 = so3_log_batch(R)
    errs = []
    for w, v in zip(ws, w2):
        R1 = so3_exp_single(w)
        errs.append(geodesic_deg(R1.T @ so3_exp_single(v)))
    return {"n": 50, "max_roundtrip_angle_err_deg": float(np.max(errs)), "passed": bool(np.max(errs) < 1e-4)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # write fixed pre-registration before any computation
    with open(OUT_PREREG, "w", encoding="utf-8") as f:
        json.dump(sanitize_json(PRE_REG), f, ensure_ascii=False, indent=2)
    prereg_sha = sha256_file(OUT_PREREG)

    # protected snapshot BEFORE
    snap_before = snapshot_protected()
    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns), "size": int(os.stat(exp_log_path).st_size)}

    sampler = ResourceSampler(interval=0.1)
    sampler.start()

    timings = {}
    log("=" * 100)
    log("EXP-033: Global SfM stage A+B (relative pose + SO(3) rotation averaging)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={__import__('scipy').__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"pre-registration: {OUT_PREREG} sha256={prereg_sha}")
    log("=" * 100)

    results = {
        "meta": {
            "experiment_id": "EXP-033",
            "script": os.path.basename(SCRIPT_PATH),
            "script_sha256": sha256_file(SCRIPT_PATH),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "environment": {
                "python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": np.__version__, "cv2": cv2.__version__, "scipy": __import__("scipy").__version__,
                "h5py": h5py.__version__, "psutil": getattr(psutil, "__version__", None),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count(),
            },
            "pre_registration": PRE_REG,
            "pre_registration_file": os.path.basename(OUT_PREREG),
            "pre_registration_sha256": prereg_sha,
        },
        "orientation_validation": {},
        "camera_intrinsics": {},
        "convention_sanity": {},
        "datasets": {},
        "stage_a": {},
        "stage_b": {},
        "stage_c": {},
        "criteria": {},
        "timings_s": timings,
        "resources": {},
        "cleanup": {},
        "integrity": {},
    }

    # ---------------- unit tests / sanity ----------------
    log("\n[1] Unit / convention sanity checks")
    t0 = time.perf_counter()
    unit_or = orientation_unit_test()
    so3_test = so3_roundtrip_sanity()
    syn_e = synthetic_essential_sanity()
    syn_ra = synthetic_rotation_averaging_sanity()
    results["orientation_validation"]["synthetic_h5_unit_test"] = unit_or
    results["convention_sanity"] = {"so3_exp_log_roundtrip": so3_test, "synthetic_essential_recoverPose": syn_e, "synthetic_rotation_averaging": syn_ra}
    timings["unit_sanity_s"] = time.perf_counter() - t0
    log(f"  synthetic h5 direction unit test: passed={unit_or['passed']} (key1>key2 detected={unit_or['stored_order_b_gt_a_detected']}, rows match expected={unit_or['correct_orientation_rows_match_expected']})")
    log(f"  SO(3) exp/log roundtrip: passed={so3_test['passed']} max_err_deg={so3_test['max_roundtrip_angle_err_deg']:.3e}")
    log(f"  synthetic E+recoverPose: passed={syn_e['passed']} err(R_est,R_gt)={syn_e['R_est_vs_R_gt_deg']:.4f} deg, err(R_est^T,R_gt)={syn_e['R_est_transpose_vs_R_gt_deg']:.2f} deg, t.dot={syn_e['t_est_dot_t_gt']:.6f}, cheirality={syn_e['n_cheirality_valid']}/{syn_e['n_points']}")
    log(f"  synthetic rotation averaging: passed={syn_ra['passed']} exact(median_global_err={syn_ra['exact']['global_rotation_err_median_deg']:.3e} deg, max={syn_ra['exact']['global_rotation_err_max_deg']:.3e}, rel_med={syn_ra['exact']['relative_edge_err_median_deg']:.3e}) | with_outlier(inlier_resid_med={syn_ra['with_one_outlier_edge']['inlier_edges_residual_median_deg']:.4f} deg, outlier_resid={syn_ra['with_one_outlier_edge']['outlier_edge_residual_deg']:.2f} deg, median_global_err={syn_ra['with_one_outlier_edge']['global_rotation_err_median_deg']:.4f} deg)")

    # ---------------- load datasets ----------------
    log("\n[2] Data loading / orientation audit / K")
    datasets = {}
    t0 = time.perf_counter()
    for ds in ("ETs", "stairs"):
        spec = DS_SPECS[ds]
        labels, label_pre = load_labels(ds)
        kp_path = os.path.join(spec["feature_dir"], "keypoints.h5")
        mt_path = os.path.join(spec["feature_dir"], "matches.h5")
        names, kps = load_keypoints_h5(kp_path)
        raw, mstats = load_matches_h5(mt_path, apply_orientation=True)
        raw_noflip = None
        if ds == "ETs":
            raw_noflip, _ = load_matches_h5(mt_path, apply_orientation=False)
        db_cams = read_db_cameras(ds)
        db_dims = {nm: (db_cams[nm]["width"], db_cams[nm]["height"]) for nm in db_cams}
        # consistency: h5 names vs DB names vs labels names
        kp_names = set(names)
        match_nodes = set()
        for (a, b) in raw.keys():
            match_nodes.add(a)
            match_nodes.add(b)
        name_checks = {
            "kp_keys_equal_db_images": bool(set(db_cams.keys()) == kp_names),
            "kp_keys_equal_labels": bool(set(labels.keys()) == kp_names),
            "match_nodes_subset_kp_keys": bool(match_nodes <= kp_names),
            "labels_prefiltered": label_pre,
            "db_camera_model_counts": {str(m): int(sum(1 for c in db_cams.values() if c["model"] == m)) for m in sorted(set(c["model"] for c in db_cams.values()))},
            "db_resolution_groups": {f"{w}x{h}": int(sum(1 for c in db_cams.values() if c["width"] == w and c["height"] == h)) for (w, h) in sorted(set((c["width"], c["height"]) for c in db_cams.values()))},
        }
        val = validate_raw_matches(raw, kps, db_dims)
        scenes_count = {}
        for nm, lab in labels.items():
            scenes_count[lab["scene"]] = scenes_count.get(lab["scene"], 0) + 1
        info = {
            "n_images": len(names), "images": names,
            "scene_counts": scenes_count,
            "n_keypoints_total": int(sum(len(v) for v in kps.values())),
            "keypoints_per_image_min_max": [int(min(len(v) for v in kps.values())), int(max(len(v) for v in kps.values()))],
            "matches_storage": {k: v for k, v in mstats.items() if k != "duplicate_pair_keys"},
            "frac_stored_key1_gt_key2": float(mstats["n_key1_gt_key2"] / max(mstats["n_stored_pairs"], 1)),
            "raw_matches_min_median_max": [int(min(len(v) for v in raw.values())), float(np.median([len(v) for v in raw.values()])), int(max(len(v) for v in raw.values()))],
            "sha256": {"keypoints.h5": sha256_file(kp_path), "matches.h5": sha256_file(mt_path)},
            "name_checks": name_checks,
            "raw_matches_validation": val,
            "category_pair_counts_all_unordered": {
                "same_scene": int(sum(1 for (a, b) in raw if labels[a]["scene"] == labels[b]["scene"] and labels[a]["scene"] != "outliers")),
                "cross_scene": int(sum(1 for (a, b) in raw if labels[a]["scene"] != labels[b]["scene"] and labels[a]["scene"] != "outliers" and labels[b]["scene"] != "outliers")),
                "outlier_involved": int(sum(1 for (a, b) in raw if labels[a]["scene"] == "outliers" or labels[b]["scene"] == "outliers")),
            },
        }
        datasets[ds] = {"labels": labels, "names": names, "kps": kps, "raw": raw, "raw_noflip": raw_noflip, "db_cams": db_cams, "db_dims": db_dims, "info": info}
        results["datasets"][ds] = info
        log(f"  [{ds}] images={len(names)} scenes={scenes_count} kps={info['n_keypoints_total']} stored_pairs={mstats['n_stored_pairs']} unique_pairs={mstats['unique_unordered_pairs']} key1>key2={mstats['n_key1_gt_key2']}/{mstats['n_stored_pairs']} ({info['frac_stored_key1_gt_key2']:.1%}) total_matches={mstats['total_matches']} max_pair={mstats['max_pair_matches']}")
        log(f"  [{ds}] raw validation: out_of_range_pairs={val['pairs_out_of_range']} violations=({val['violations_col0']},{val['violations_col1']}) dup_rows={val['exact_duplicate_rows']} many_to_one=({val['pairs_with_many_to_one_col0']},{val['pairs_with_many_to_one_col1']}) kp_outside_image={val['keypoints_outside_image_bounds']} all_indices_in_range={val['all_indices_in_range']}")
        log(f"  [{ds}] sha256 kp={info['sha256']['keypoints.h5'][:12]}.. matches={info['sha256']['matches.h5'][:12]}.. name_checks={name_checks}")
        if not (val["all_indices_in_range"] and name_checks["kp_keys_equal_db_images"] and name_checks["kp_keys_equal_labels"]):
            raise RuntimeError(f"[{ds}] data validation failed")

    # ---------------- build K variants ----------------
    log("\n[3] Camera intrinsics (K) sources, legality, fallback")
    ds_et = datasets["ETs"]
    ds_st = datasets["stairs"]
    et_rec_cams, et_rec = load_ets_recon_cameras("ETs", ds_et["db_cams"])
    st_rec_cams, st_rec = load_ets_recon_cameras("stairs", ds_st["db_cams"])
    results["camera_intrinsics"]["ETs"] = {}
    results["camera_intrinsics"]["stairs"] = {}
    k_variants = {}
    # ETs primary: recon pinhole
    K, summ = build_k_variant("ETs", "recon_pinhole", ds_et["names"], ds_et["db_cams"], ds_et["db_dims"], rec_cams=et_rec_cams)
    results["camera_intrinsics"]["ETs"]["primary_recon_pinhole"] = summ
    k_variants["ETs_primary"] = ("ETs", "recon_pinhole", K, summ)
    # ETs sensitivity: DB prior pinhole
    Kp, summp = build_k_variant("ETs", "db_prior_pinhole", ds_et["names"], ds_et["db_cams"], ds_et["db_dims"], rec_cams=et_rec_cams)
    results["camera_intrinsics"]["ETs"]["sensitivity_db_prior_pinhole"] = summp
    k_variants["ETs_sens_prior"] = ("ETs", "db_prior_pinhole", Kp, summp)
    # ETs sensitivity: EXP-025 radial BA artifact
    radial_artifact_path = os.path.join(EXP_DIR, "EXP-025_tmp", "artifacts", "ETs_radial_fresh_rep1", "run_summary.json")
    radial_cams = None
    radial_artifact_sha = None
    if os.path.exists(radial_artifact_path):
        radial_artifact_sha = sha256_file(radial_artifact_path)
        with open(radial_artifact_path, "r", encoding="utf-8") as f:
            rsum = json.load(f)
        radial_cams = {}
        for c in rsum["map_diagnostics"]["0"]["cameras"]:
            p = c["params"]
            model = "SIMPLE_RADIAL" if ("RADIAL" in str(c["model"]) and len(p) >= 4) else "SIMPLE_PINHOLE"
            radial_cams[str(c["image_name"])] = {
                "model": model, "width": int(c["width"]), "height": int(c["height"]),
                "f": float(p[0]), "cx": float(p[1]), "cy": float(p[2]),
                "k": float(p[3]) if model == "SIMPLE_RADIAL" else 0.0,
                "source": "EXP-025_ETs_radial_fresh_rep1_run_summary_radial_BA",
            }
        Kr, summr = build_k_variant("ETs", "exp025_radial", ds_et["names"], ds_et["db_cams"], ds_et["db_dims"], rec_cams=et_rec_cams, recon_cams=radial_cams)
        results["camera_intrinsics"]["ETs"]["sensitivity_exp025_radial"] = summr
        results["camera_intrinsics"]["ETs"]["sensitivity_exp025_radial"]["artifact_path"] = "work/experiments/EXP-025_tmp/artifacts/ETs_radial_fresh_rep1/run_summary.json"
        results["camera_intrinsics"]["ETs"]["sensitivity_exp025_radial"]["artifact_sha256"] = radial_artifact_sha
        k_variants["ETs_sens_radial"] = ("ETs", "exp025_radial", Kr, summr)
    # stairs primary: DB prior pinhole
    Ks, summs = build_k_variant("stairs", "db_prior_pinhole", ds_st["names"], ds_st["db_cams"], ds_st["db_dims"], rec_cams=st_rec_cams)
    results["camera_intrinsics"]["stairs"]["primary_db_prior_pinhole"] = summs
    k_variants["stairs_primary"] = ("stairs", "db_prior_pinhole", Ks, summs)
    # record reconstruction camera legitimacy for context (esp. stairs)
    for ds_name, rec_c, dbc, dims in (("ETs", et_rec_cams, ds_et["db_cams"], ds_et["db_dims"]), ("stairs", st_rec_cams, ds_st["db_cams"], ds_st["db_dims"])):
        legal_cnt = 0
        rows = []
        for nm, c in rec_c.items():
            ok, reasons = check_camera_legal(c, dims_ref=dims[nm])
            legal_cnt += int(ok)
            rows.append({"image": nm, "f": c["f"], "f_ratio": c["f"] / (1.2 * max(c["width"], c["height"])), "k": c.get("k", 0.0), "legal": ok, "reasons": reasons})
        results["camera_intrinsics"][ds_name]["reconstruction_cameras_audit"] = {
            "n_images_in_recon": len(rec_c), "n_legal": int(legal_cnt),
            "n_non_outlier_legal": int(sum(1 for r in rows if r["legal"] and ds_name != "ETs" or (ds_name == "ETs" and r["legal"] and "outliers" not in r["image"]))),
            "sample_or_illegal": [r for r in rows if not r["legal"]][:15],
            "f_range": [float(min(r["f"] for r in rows)), float(max(r["f"] for r in rows))] if rows else None,
        }
    for key, (ds, vname, K, summ) in k_variants.items():
        log(f"  [{ds}/{vname}] images={summ['n_images']} primary={summ['n_primary_source']} fallback={summ['n_fallback']} models={summ['models']} res={summ['resolution_groups']} f=[{summ['f_range_px'][0]:.1f},{summ['f_range_px'][1]:.1f}] f_ratio=[{summ['f_ratio_range'][0]:.3f},{summ['f_ratio_range'][1]:.3f}] k=[{summ['k_range'][0]:.4f},{summ['k_range'][1]:.4f}] all_legal={summ['all_legal_after_fallback']}")
        if summ["illegal_candidates"]:
            log(f"    illegal source candidates / fallbacks: {[(x['image'], x.get('reasons')) for x in summ['illegal_candidates']]}")
    log(f"  reconstruction cameras audit: ETs {results['camera_intrinsics']['ETs']['reconstruction_cameras_audit']['n_legal']}/{results['camera_intrinsics']['ETs']['reconstruction_cameras_audit']['n_images_in_recon']} legal (f_range={[round(x,1) for x in results['camera_intrinsics']['ETs']['reconstruction_cameras_audit']['f_range']]}); stairs {results['camera_intrinsics']['stairs']['reconstruction_cameras_audit']['n_legal']}/{results['camera_intrinsics']['stairs']['reconstruction_cameras_audit']['n_images_in_recon']} legal (partial map, f_range={[round(x,1) for x in results['camera_intrinsics']['stairs']['reconstruction_cameras_audit']['f_range']]}); stairs primary uses DB prior K for all 51 images")
    timings["load_data_K_s"] = time.perf_counter() - t0

    # ---------------- run pipelines per K variant ----------------
    all_pair_rows = []
    run_results = {}
    dataset_runs = [
        ("ETs_primary", "ETs", "recon_pinhole", "primary", True),
        ("ETs_sens_prior", "ETs", "db_prior_pinhole", "sensitivity", False),
        ("ETs_sens_radial", "ETs", "exp025_radial", "sensitivity", False),
        ("stairs_primary", "stairs", "db_prior_pinhole", "primary_hard_control", True),
    ]
    for run_key, ds, vname, role, is_primary in dataset_runs:
        if run_key not in k_variants:
            continue
        _, _, Kinfo, _ = k_variants[run_key]
        ds_data = datasets[ds]
        names = ds_data["names"]
        labels = ds_data["labels"]
        raw = ds_data["raw"]
        log(f"\n[4] RUN {run_key} ({ds}, K={vname}, role={role})")
        t_k0 = time.perf_counter()
        kp_norm = normalise_keypoints(ds_data["kps"], Kinfo, names)
        pair_rows, edges, a_summary, a_dt = stage_a_run(ds, vname, kp_norm, Kinfo, raw, labels)
        all_pair_rows.extend(pair_rows)
        log(f"  Stage A: pairs={a_summary['n_pairs_considered']} degenerate={a_summary['n_degenerate_E']} reliable_edges={a_summary['n_reliable_edges']}/{len(edges)} time={a_dt:.3f}s")
        for cat in ("same_scene", "cross_scene", "outlier_involved"):
            c = a_summary["categories"][cat]
            e = c["rel_rot_err_deg_reliable"]
            ea = c["rel_rot_err_deg_all"]
            log(f"    {cat:16s} all={c['n_all_pairs']:3d} reliable={c['n_reliable_edges']:3d} | all rel err med={ea['median'] if ea['median'] is None else round(ea['median'],2)} p90={ea['p90'] if ea['p90'] is None else round(ea['p90'],2)} | reliable rel err med={e['median'] if e['median'] is None else round(e['median'],2)} mean={e['mean'] if e['mean'] is None else round(e['mean'],2)} p90={e['p90'] if e['p90'] is None else round(e['p90'],2)} max={e['max'] if e['max'] is None else round(e['max'],2)} | reliable inlier_ratio med={c['inlier_ratio_stats_reliable']['median'] if c['inlier_ratio_stats_reliable']['median'] is None else round(c['inlier_ratio_stats_reliable']['median'],2)} cheir_ratio med={c['cheirality_ratio_stats_reliable']['median'] if c['cheirality_ratio_stats_reliable']['median'] is None else round(c['cheirality_ratio_stats_reliable']['median'],2)}")
        if a_summary["worst_reliable_same_scene_edges"]:
            log("    worst reliable same-scene edges (GT eval only): " + "; ".join(
                f"{w['img_i'][-18:]}<->{w['img_j'][-18:]} raw={w['raw']} nE={w['nE']} ch={w['nvalid']} err={w['rel_rot_err_deg']:.1f}deg" for w in a_summary["worst_reliable_same_scene_edges"][:6]))
        results["stage_a"][run_key] = a_summary
        # Stage B
        rel_edges = [e for e in edges if e["reliable"]]
        t_b0 = time.perf_counter()
        ra = rotation_averaging(names, rel_edges, loss=LOSS, f_scale=F_SCALE_RAD, max_nfev=MAX_NFEV)
        b_dt = time.perf_counter() - t_b0
        comp_scene = component_scene_summary(ra, labels)
        # attach RA residuals to pair rows for this run
        for row in pair_rows:
            key = (row["img_i"], row["img_j"])
            matched = [e for e in rel_edges if e["a"] == row["img_i"] and e["b"] == row["img_j"]]
            if matched:
                sol = ra["edge_solution"].get(id(matched[0]), {})
                row["ra_init_resid_deg"] = sol.get("residual_before_deg")
                row["ra_final_resid_deg"] = sol.get("residual_after_deg")
                row["ra_edge_outlier_5deg"] = sol.get("edge_outlier")
        # evaluation
        t_e0 = time.perf_counter()
        colmap_R = None
        try:
            rec = et_rec if ds == "ETs" else st_rec
            colmap_R = {}
            for iid, im in rec.images.items():
                try:
                    Rm = np.asarray(im.cam_from_world.rotation.matrix(), dtype=np.float64)
                except Exception:
                    Rm = np.asarray(im.cam_from_world().rotation.matrix(), dtype=np.float64) if callable(im.cam_from_world) else None
                if Rm is not None:
                    colmap_R[str(im.name)] = project_so3(Rm)
        except Exception as ex:
            colmap_R = None
            log(f"  COLMAP rotation load failed: {ex}")
        eval_global = eval_global_rotations(ra["rotations"], labels, DS_SPECS[ds]["scene_order"], colmap_R=colmap_R)
        eval_edges, per_edge = eval_edges_after_ra(edges, ra, labels)
        # attach node rotation errors (per-scene aligned) to pair rows
        per_img_err = eval_global["overall_per_scene_aligned"]["per_image"]
        for row in pair_rows:
            row["est_node_rot_err_i_deg"] = per_img_err.get(row["img_i"])
            row["est_node_rot_err_j_deg"] = per_img_err.get(row["img_j"])
        b_eval = {
            "dataset": ds, "k_variant": vname, "role": role,
            "time_s": float(b_dt), "eval_time_s": float(time.perf_counter() - t_e0),
            "components": comp_scene,
            "full_components": ra["components"],
            "global_rotation_eval": eval_global,
            "edge_eval": eval_edges,
            "rotations_root_gauge": {nm: (np.round(R, 9).tolist() if R is not None else None) for nm, R in ra["rotations"].items()},
            "isolated_or_unevaluated_images": [nm for nm, R in ra["rotations"].items() if R is None],
        }
        results["stage_b"][run_key] = b_eval
        run_results[run_key] = {"Kinfo": Kinfo, "kp_norm": kp_norm, "edges": edges, "ra": ra, "eval_global": eval_global, "eval_edges": eval_edges, "labels": labels, "names": names, "a_summary": a_summary, "b_eval": b_eval, "per_edge": per_edge}
        log(f"  Stage B: reliable_edges={len(rel_edges)} components={[(c['n_nodes'], c['n_edges'], c['is_isolated'], c['scene_composition']) for c in comp_scene]} time={b_dt:.3f}s")
        for ci in ra["components"]:
            if ci["is_isolated"]:
                continue
            o = ci["optimization"]
            log(f"    comp{ci['component_id']} nodes={ci['n_nodes']} edges={ci['n_edges']} tree={ci['n_tree_edges']} root={ci['root']} success={o['success']} nfev={o['nfev']} cost {o['cost_initial_computed']:.4g}->{o['cost_final_computed']:.4g} (decreased={o['cost_decreased']}) resid_deg med {o['edge_residual_deg_before']['median']:.3f}->{o['edge_residual_deg_after']['median']:.3f} p90 {o['edge_residual_deg_before']['p90']:.3f}->{o['edge_residual_deg_after']['p90']:.3f} max {o['edge_residual_deg_before']['max']:.2f}->{o['edge_residual_deg_after']['max']:.2f} outliers(>5deg)={o['n_edges_residual_after_gt_5deg']}/{ci['n_edges']}")
        for scene, sc in eval_global["per_scene"].items():
            e = sc["errors_deg"]
            log(f"    global rot err [{scene}] estimated={sc['n_estimated']}/{sc['n_gt_in_scene']} median={e['median'] if e['median'] is None else round(e['median'],3)} mean={e['mean'] if e['mean'] is None else round(e['mean'],3)} p90={e['p90'] if e['p90'] is None else round(e['p90'],3)} max={e['max'] if e['max'] is None else round(e['max'],3)} deg")
        ov = eval_global["overall_per_scene_aligned"]["errors_deg"]
        log(f"    global rot err [overall per-scene aligned] n={ov['n']} median={ov['median'] if ov['median'] is None else round(ov['median'],3)} p90={ov['p90'] if ov['p90'] is None else round(ov['p90'],3)} max={ov['max'] if ov['max'] is None else round(ov['max'],3)} deg")
        sr = eval_global.get("single_reference_alignment", {})
        if sr:
            e = sr["errors_deg"]
            log(f"    global rot err [single-reference alignment, ref={sr['reference_image'][-22:]}] median={e['median']:.3f} p90={e['p90']:.3f} max={e['max']:.3f} deg")
        for cat, ce in eval_edges["by_category"].items():
            if ce.get("n_reliable", 0) == 0:
                continue
            ra_err = ce["ra_implied_rel_rot_err_deg"]
            log(f"    edges[{cat}] reliable={ce['n_reliable']} residual before med={ce['residual_before_deg']['median']:.3f} after med={ce['residual_after_deg']['median']:.3f} p90={ce['residual_after_deg']['p90']:.3f} | edge outliers(>5deg)={ce['n_edge_outliers_gt_5deg']}/{ce['n_reliable']} | RA-implied vs GT med={None if ra_err['median'] is None else round(ra_err['median'],3)} p90={None if ra_err['p90'] is None else round(ra_err['p90'],3)}")
        cc = eval_global.get("colmap_comparison", {})
        for scene, c in cc.items():
            if c.get("n_common", 0) > 0:
                log(f"    COLMAP compare [{scene}] common={c['n_common']}: RA vs COLMAP med={c['ra_vs_colmap_deg']['median']:.3f} deg; COLMAP vs GT med={c['colmap_vs_gt_deg']['median']:.3f} deg; RA vs GT(same subset) med={c['ra_vs_gt_deg_same_subset']['median']:.3f} deg")
        isolated = b_eval["isolated_or_unevaluated_images"]
        if isolated:
            log(f"    isolated images without reliable edges (no rotation): {isolated}")
        # outlier images status
        outl_imgs = [nm for nm, lab in labels.items() if lab["is_outlier"]]
        if outl_imgs:
            est_outl = [nm for nm in outl_imgs if ra["rotations"].get(nm) is not None]
            log(f"    GT-outlier images: total={len(outl_imgs)} estimated_rotation={len(est_outl)} ({est_outl}); no GT rotation available for them")
        timings[f"run_{run_key}_stage_a_s"] = float(a_dt)
        timings[f"run_{run_key}_stage_b_opt_s"] = float(b_dt)
        timings[f"run_{run_key}_eval_s"] = float(b_eval["eval_time_s"])
        timings[f"run_{run_key}_total_s"] = float(a_dt + b_dt + b_eval["eval_time_s"])

    # ---------------- orientation no-flip audit (ETs primary, eval only) ----------------
    log("\n[5] Orientation no-flip audit (ETs primary K; GT eval only)")
    t0 = time.perf_counter()
    _, _, K_et_primary, _ = k_variants["ETs_primary"]
    kp_norm_et_primary = normalise_keypoints(ds_et["kps"], K_et_primary, ds_et["names"])
    audit_correct = run_results["ETs_primary"]["a_summary"]["categories"]["same_scene"]["rel_rot_err_deg_all"]
    audit_noflip = noflip_audit("ETs", K_et_primary, kp_norm_et_primary, ds_et["raw_noflip"], ds_et["labels"])
    results["orientation_validation"]["real_data_noflip_audit_ETs"] = {
        "correct_orientation_same_scene_all_pairs_rel_rot_err_deg": audit_correct,
        "no_flip_same_scene_pairs_rel_rot_err_deg": audit_noflip,
        "note": "no-flip = EXP-031 bug simulation (do not swap columns when stored key_1 > key_2); eval only",
    }
    log(f"  correct orientation same-scene all-pairs rel rot err median={audit_correct['median']:.2f} deg vs no-flip median={audit_noflip['rel_rot_err_deg_median']:.2f} deg (no-flip pairs evaluated={audit_noflip['n_same_scene_pairs_evaluated']}, skipped bounds/degenerate={audit_noflip['n_skipped_or_degenerate']})")
    timings["orientation_noflip_audit_s"] = time.perf_counter() - t0

    # ---------------- criteria ----------------
    log("\n[6] Pre-registered criteria")
    et_primary = run_results["ETs_primary"]
    a_et = et_primary["a_summary"]
    c_same = a_et["categories"]["same_scene"]
    med_rel = c_same["rel_rot_err_deg_reliable"]["median"]
    med_ir = c_same["inlier_ratio_stats_reliable"]["median"]
    med_ch = c_same["cheirality_ratio_stats_reliable"]["median"]
    sanity_all = bool(unit_or["passed"] and so3_test["passed"] and syn_e["passed"] and syn_ra["passed"])
    crit_a = bool(sanity_all and c_same["n_reliable_edges"] >= 20 and med_rel is not None and med_ir is not None and med_ch is not None and med_rel < STAGE_A_MEDIAN_ERR_DEG and med_ir >= 0.5 and med_ch >= 0.9)
    # stage B criterion on ETs primary max connected component non-outlier estimated images
    comps = et_primary["ra"]["components"]
    # choose max component by number of non-outlier nodes (eval only)
    def comp_nonoutlier_count(ci):
        return sum(1 for n in ci["nodes"] if not et_primary["labels"][n]["is_outlier"])
    largest = sorted([ci for ci in comps if not ci["is_isolated"]], key=lambda ci: (-comp_nonoutlier_count(ci), -ci["n_nodes"], ci["component_id"]))[0]
    largest_nodes = set(largest["nodes"])
    b_glob = et_primary["eval_global"]
    # per-scene aligned errors restricted to largest component (per-scene Kabsch on largest comp images per scene)
    large_errs = []
    large_per_scene = {}
    for scene in DS_SPECS["ETs"]["scene_order"]:
        imgs = sorted([nm for nm in largest_nodes if et_primary["labels"][nm]["scene"] == scene and et_primary["ra"]["rotations"].get(nm) is not None])
        if not imgs:
            continue
        Q = kabsch_rotation([et_primary["ra"]["rotations"][nm] for nm in imgs], [et_primary["labels"][nm]["R"] for nm in imgs])
        errs = [geodesic_deg((et_primary["ra"]["rotations"][nm] @ Q).T @ et_primary["labels"][nm]["R"]) for nm in imgs]
        large_per_scene[scene] = {"n": len(imgs), "errors_deg": stats(errs), "per_image": {nm: float(e) for nm, e in zip(imgs, errs)}}
        large_errs.extend(errs)
    large_stats = stats(large_errs)
    opt_ok_all = all(ci["optimization"]["success"] and ci["optimization"]["cost_decreased"] for ci in comps if not ci["is_isolated"])
    ra_same = et_primary["eval_edges"]["reliable_same_scene_ra_implied_vs_gt"]
    rel_ok = bool(ra_same["median"] is not None and ra_same["median"] <= max(STAGE_B_MEDIAN_ERR_DEG, (med_rel or 0.0) + 2.0))
    crit_b = bool(large_stats["median"] is not None and large_stats["median"] < STAGE_B_MEDIAN_ERR_DEG and opt_ok_all and rel_ok)
    # stage B secondary "no worse than stage A" check
    crit_b_rel_not_worse = bool(ra_same["median"] is not None and med_rel is not None and ra_same["median"] <= med_rel + 2.0)
    results["criteria"] = {
        "stage_a": {
            "sanity_all_passed": sanity_all,
            "n_reliable_same_scene_edges": int(c_same["n_reliable_edges"]),
            "median_rel_rot_err_reliable_same_scene_deg": med_rel,
            "median_inlier_ratio_reliable_same_scene": med_ir,
            "median_cheirality_ratio_reliable_same_scene": med_ch,
            "thresholds": {"median_rel_rot_err_lt_deg": STAGE_A_MEDIAN_ERR_DEG, "min_reliable_same_scene_edges": 20, "median_inlier_ratio_ge": 0.5, "median_cheirality_ratio_ge": 0.9},
            "passed": crit_a,
        },
        "stage_b": {
            "primary_run": "ETs_primary",
            "largest_component_id": largest["component_id"],
            "largest_component_n_nodes": largest["n_nodes"],
            "largest_component_n_nonoutlier_nodes": comp_nonoutlier_count(largest),
            "largest_component_nodes_estimated_with_gt": int(large_stats["n"]),
            "largest_component_global_rot_err_deg_per_scene_aligned": large_stats,
            "largest_component_per_scene": large_per_scene,
            "overall_et_primary_global_rot_err_deg_per_scene_aligned": b_glob["overall_per_scene_aligned"]["errors_deg"],
            "optimizer_all_components_success_and_cost_decreased": opt_ok_all,
            "ra_implied_reliable_same_scene_rel_rot_err_deg": ra_same,
            "stage_a_reliable_same_scene_rel_rot_err_deg": c_same["rel_rot_err_deg_reliable"],
            "median_global_lt_deg": STAGE_B_MEDIAN_ERR_DEG,
            "ra_implied_rel_not_worse_than_stage_a_plus_2deg": crit_b_rel_not_worse,
            "passed": crit_b,
        },
    }
    log(f"  Stage A criterion: passed={crit_a} (sanity={sanity_all}, n_reliable_same={c_same['n_reliable_edges']}, median_rel_err={med_rel:.3f} deg < {STAGE_A_MEDIAN_ERR_DEG}, median_inlier_ratio={med_ir:.3f}, median_cheirality_ratio={med_ch:.3f})")
    log(f"  Stage B criterion: passed={crit_b} (largest comp non-outlier estimated={large_stats['n']}, median_global_rot_err={large_stats['median']:.3f} deg < {STAGE_B_MEDIAN_ERR_DEG}, opt_ok={opt_ok_all}, RA-implied rel err med={ra_same['median']:.3f} deg vs stageA med={med_rel:.3f} deg, rel_ok={rel_ok})")
    # stairs hard control summary numbers
    if "stairs_primary" in run_results:
        st = run_results["stairs_primary"]
        stb = st["eval_global"]["overall_per_scene_aligned"]["errors_deg"]
        log(f"  stairs hard control: reliable_edges={st['a_summary']['n_reliable_edges']}, reliable same/cross={st['a_summary']['categories']['same_scene']['n_reliable_edges']}/{st['a_summary']['categories']['cross_scene']['n_reliable_edges']}, overall global rot err med={stb['median']:.2f} p90={stb['p90']:.2f} deg")

    # ---------------- Stage C (conditional) ----------------
    log("\n[7] Stage C (optional, conditionally triggered)")
    stage_c_trigger_metric = large_stats["median"] if large_stats["median"] is not None else b_glob["overall_per_scene_aligned"]["errors_deg"]["median"]
    stage_c_triggered = bool(stage_c_trigger_metric is not None and stage_c_trigger_metric < STAGE_B_MEDIAN_ERR_DEG)
    results["stage_c"] = {
        "triggered": stage_c_triggered,
        "trigger_rule": "ETs primary stage B median global rotation error (per-scene Kabsch aligned, non-outlier estimated images) < 10.0 deg",
        "trigger_metric_deg": stage_c_trigger_metric,
    }
    if stage_c_triggered:
        log(f"  trigger metric={stage_c_trigger_metric:.3f} deg < 10 deg -> running simple translation averaging on ETs primary reliable edges")
        t_c0 = time.perf_counter()
        c_res = stage_c_translation_averaging(et_primary["ra"], [e for e in et_primary["edges"] if e["reliable"]], et_primary["labels"], K_et_primary, "ETs")
        c_dt = time.perf_counter() - t_c0
        results["stage_c"].update({
            "time_s": float(c_dt),
            "edge_filter": c_res["edge_filter"],
            "pruned_nodes": c_res["pruned_nodes"],
            "images_without_centers": c_res["images_without_centers"],
            "components": [{k: v for k, v in cc.items() if k != "centers"} for cc in c_res["components"]],
            "centers_root_gauge": {nm: (np.round(c, 9).tolist() if c is not None else None) for nm, c in c_res["centers"].items()},
            "evaluation": c_res["evaluation"],
        })
        timings["stage_c_s"] = float(c_dt)
        log(f"  Stage C edge filter: reliable={c_res['edge_filter']['n_reliable_edges']} -> rotation-consistent(<5deg)={c_res['edge_filter']['n_keep_residual_lt_5deg']} (by GT category eval only={c_res['edge_filter']['keep_by_gt_category_eval_only']}); 2-core pruned nodes={c_res['pruned_nodes']}; images without centers={c_res['images_without_centers']}")
        for cc in c_res["components"]:
            log(f"  Stage C comp{cc['component_id']}: nodes {cc['n_nodes_original']}->{cc['n_nodes_2core']} edges {cc['n_edges_original']}->{cc['n_edges_2core']} scenes={cc['scene_composition']} root={cc['root']} smallest_eigs={[round(x,6) for x in cc['smallest_eigenvalues']]} edge_dir_resid_deg med={cc['edge_dir_residual_deg_after']['median']:.3f} p90={cc['edge_dir_residual_deg_after']['p90']:.3f} max={cc['edge_dir_residual_deg_after']['max']:.2f}")
        for scene, sc in c_res["evaluation"]["per_scene"].items():
            if "umeyama_center_err_abs" in sc:
                e = sc["umeyama_center_err_abs"]
                rel = sc["umeyama_center_err_rel_to_scene_rms"]
                log(f"  Stage C [{scene}] centers estimated={sc['n_estimated']}/{sc['n_gt_in_scene']} umeyama err med={e['median']:.4g} p90={e['p90']:.4g} (rel_rms med={rel['median']:.4f} p90={rel['p90']:.4f}) metric_style_mAA={sc.get('metric_style_register_by_Horn_mAA')} hit_counts={sc.get('threshold_hit_counts_all_cameras_umeyama')}")
            else:
                log(f"  Stage C [{scene}] {sc}")
    else:
        log(f"  Stage C NOT triggered: trigger metric={stage_c_trigger_metric} deg >= 10 deg or missing")
        results["stage_c"]["reason"] = "stage B median global rotation error did not reach < 10 deg"

    # ---------------- write CSV ----------------
    fieldnames = ["dataset", "k_variant", "img_i", "img_j", "scene_i", "scene_j", "category", "raw_matches",
                  "n_E_inliers", "inlier_ratio", "n_cheirality_valid", "cheirality_ratio", "reliable_edge",
                  "weight_n_valid", "rel_rot_err_deg", "rel_rot_err_transpose_deg", "t_dir_err_deg", "t_cos",
                  "ra_init_resid_deg", "ra_final_resid_deg", "ra_edge_outlier_5deg",
                  "est_node_rot_err_i_deg", "est_node_rot_err_j_deg"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in all_pair_rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
    results["pairs_csv"] = {"path": os.path.basename(OUT_CSV), "n_rows": len(all_pair_rows), "columns": fieldnames}

    # ---------------- cleanup tmp ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-033_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    results["cleanup"] = cleanup
    timings["cleanup_s"] = time.perf_counter() - t_clean0

    # ---------------- integrity AFTER + resources ----------------
    snap_after = snapshot_protected()
    integrity = compare_snapshots(snap_before, snap_after)
    exp_log_after = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns), "size": int(os.stat(exp_log_path).st_size)}
    results["integrity"] = {
        "protected_targets": PROTECTED_TARGETS,
        "protected_snapshot_compare": integrity,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after),
        "experiment_log_before": exp_log_before,
        "experiment_log_after_script": exp_log_after,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change).",
    }

    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    results["resources"] = res_summary
    results["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["ok"] = True

    # log summary
    log("\n[8] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; stage timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(sanitize_json(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: protected files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added']} removed={integrity['removed']} changed={integrity['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {results['integrity']['experiment_log_untouched_by_script']}")
    log("\n[9] Done. Results JSON: work/experiments/EXP-033_results.json")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(sanitize_json(results), f, ensure_ascii=False, indent=1)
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
