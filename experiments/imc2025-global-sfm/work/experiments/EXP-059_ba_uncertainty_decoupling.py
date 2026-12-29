#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-059: BA local uncertainty / Schur-complement analysis + rotation-center decoupled fusion probe (ETs).

Frozen preregistration: EXP-059_preregistration.json (must exist BEFORE this script runs; never edited here).

Part A (diagnostic, no GT tuning): reproduce SBW_det state (EXP-048/049) fresh, build the IRLS/Gauss-Newton
Hessian H = J_eff^T diag(w_rob) J_eff at x* with soft_l1 f_scale=4px and frozen SBW weights, eliminate
3D points by Schur complement S = H_cc - sum_k H_cp_k H_pp_k^-1 H_pc_k under the exact fixed model gauge,
compute covariance/uncertainty per camera (fixed-gauge and gauge-covariant recentered blocks), intrinsics
delta-method f/k variance, per-camera/global block coupling & MI proxy, weakest/strongest normalized modes,
and correlate predicted uncertainties with archived 5-seed GT-free spread, GT errors (eval only) and obs count.

Part B (algorithm probe): recover EXP-058 RadialK-Reinit det rotations, GT-free Kabsch world rotation alignment
to SBW_det world frame, build hybrid RotTransfer state (R=aligned radial, C/X/k/f/weights from SBW_det),
evaluate preBA; B1 fixed-rotation weighted S4 (centers+points+f/k only, same frozen SBW weights, loss/solver/cap);
B2 unfreeze all non-root rotations joint weighted S4 from B1. Evaluate all with official metric + GT eval-only.

Read-only reuse: EXP-056 module (loads EXP-048/046/045/044/041/040/039/038/037/035/034/033), featureout ETs,
archived EXP-033..058 results/CSV. Writes only EXP-059_* and EXP-059_tmp (cleaned). Pure CPU 4 threads, no GPU,
no Kaggle submission.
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
import scipy
import scipy.sparse as sp
from scipy.stats import spearmanr, pearsonr
import cv2
import h5py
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-059_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E56_PATH = os.path.join(EXP_DIR, "EXP-056_consensus_init_sbw_ba.py")
E48_JSON_PATH = os.path.join(EXP_DIR, "EXP-048_results.json")
E49_JSON_PATH = os.path.join(EXP_DIR, "EXP-049_results.json")
E51_JSON_PATH = os.path.join(EXP_DIR, "EXP-051_results.json")
E57_JSON_PATH = os.path.join(EXP_DIR, "EXP-057_results.json")
E58_JSON_PATH = os.path.join(EXP_DIR, "EXP-058_results.json")
E58_CSV_PATH = os.path.join(EXP_DIR, "EXP-058_submission_RadialKReinit_det.csv")
E48_CSV_PATH = os.path.join(EXP_DIR, "EXP-048_submission_SBW_det.csv")
OUT_JSON = os.path.join(EXP_DIR, "EXP-059_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-059_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-059_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-059_runs_summary.csv")
OUT_UNC_PER_CAM_CSV = os.path.join(EXP_DIR, "EXP-059_uncertainty_per_camera.csv")
OUT_UNC_COUPLING_CSV = os.path.join(EXP_DIR, "EXP-059_uncertainty_coupling_global.csv")
OUT_UNC_MODES_CSV = os.path.join(EXP_DIR, "EXP-059_uncertainty_eigenmodes.csv")
OUT_UNC_CORR_CSV = os.path.join(EXP_DIR, "EXP-059_uncertainty_correlations.csv")
OUT_UNC_COMP_CSV = os.path.join(EXP_DIR, "EXP-059_uncertainty_components.csv")

SUBS = {
    "SBW_det_repro": "EXP-059_submission_SBW_det_repro.csv",
    "RotTransfer_preBA": "EXP-059_submission_RotTransfer_preBA.csv",
    "B1_fixedR": "EXP-059_submission_B1_fixedR.csv",
    "B2_jointR": "EXP-059_submission_B2_jointR.csv",
}

# ---------------------------------------------------------------------------
# Load EXP-056 module read-only and redirect all temp dirs to EXP-059_tmp
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("exp056_ref_for_exp059", E56_PATH)
M56 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M56)
M48, M46, M45, M44, M41, M40, M39, M38, M37 = (
    M56.M48, M56.M46, M56.M45, M56.M44, M56.M41, M56.M40, M56.M39, M56.M38, M56.M37)
E33, E34, E35 = M56.E33, M56.E34, M56.E35
_MODS = [M56, M48, M46, M45, M44, M41, M40, M39, M38, M37, getattr(M37, "M", None), E33, E34, E35]
for _mod in _MODS:
    if _mod is not None:
        if hasattr(_mod, "TMP_ROOT"):
            _mod.TMP_ROOT = TMP_ROOT
        if hasattr(_mod, "TMP_DIR"):
            _mod.TMP_DIR = TMP_DIR

PRIMARY_CFG = dict(M46.PRIMARY_CFG)
S4_CAP = 4800
FD_TOL = 5e-8
LOW_SUPPORT_6 = list(M56.LOW_SUPPORT_6)
SEEDS5 = [101, 202, 303, 404, 505]
WEAK_EIG_FLOOR_REL = 1e-10
ZERO_EIG_ABS = 1e-12

BASE_DET = {
    "score": 57.53424657534247, "mAA": 40.38461538461539, "cluster": 100.0, "A": [21, 52],
    "abs_med": 0.024952741203119688, "abs_rms": 0.03567433107999918,
    "rel_med": 0.00588681224166533, "rel_rms": 0.00861048296622649,
    "rot_med": 0.3281729150568714,
    "sha": "81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33",
    "s4_nfev": {"comp0": 150, "comp1": 1475},
    "s4_cost": {"comp0": 6471.6538, "comp1": 6480.3970},
}
BASE_RADIAL = {
    "score": 34.920634920634924, "mAA": 21.153846153846153, "cluster": 100.0, "A": [11, 52],
    "abs_med": 0.029001406268592767, "abs_rms": 0.037617045109168345,
    "rel_med": 0.006593852816685837, "rel_rms": 0.009081799226184091,
    "rot_med": 0.15587609874487054,
    "sha": "41b79b092e9867d44011086514924a3285e12ba6da8b334cf9aac89f02804f6a",
    "csv": "EXP-058_submission_RadialKReinit_det.csv",
}
BASE_EXP057 = {"score": 57.53424657534247, "mAA": 40.38461538461539, "rel_rms": 0.008446241351210699, "rot_med": 0.34832386266767945}
COLMAP_REF = {"exp051_3attempt_mean": {"score": 60.6238, "mAA": 43.5897, "rel_rms": 0.008416, "rot_med": 0.1508},
              "historical_simple_radial": {"score": 61.94, "mAA": 44.87},
              "pinhole": {"score": 42.42, "mAA": 26.92}}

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


def write_csv_rows(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, (dict, list, tuple)):
            return json.dumps(M37.sanitize(v), ensure_ascii=False)
        if isinstance(v, (np.floating, float)):
            return repr(float(v))
        if isinstance(v, (np.integer,)):
            return str(int(v))
        if isinstance(v, (np.bool_, bool)):
            return str(bool(v))
        return str(v)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in fieldnames})


# ---------------------------------------------------------------------------
# Integrity snapshot
# ---------------------------------------------------------------------------
BASE_PROTECTED = [
    "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
    "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
]


def build_integrity_targets_059():
    extra = []
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn == "__pycache__":
            extra.append(fn)
            continue
        if any(fn.startswith(f"EXP-{n:03d}") for n in range(33, 59)):
            extra.append(fn)
    extra += ["EXP-059_preregistration.json", "EXP-059_ba_uncertainty_decoupling.py"]
    extra = sorted(set(extra))
    paths = [os.path.join(ROOT, t) for t in BASE_PROTECTED] + [os.path.join(EXP_DIR, t) for t in extra]
    return BASE_PROTECTED, extra, paths


def snapshot_targets(paths):
    snap = {}
    for p in paths:
        if os.path.isfile(p):
            files = [p]
        elif os.path.isdir(p):
            files = []
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames.sort()
                for fn in sorted(filenames):
                    files.append(os.path.join(dirpath, fn))
        else:
            snap[os.path.relpath(p, ROOT).replace("\\", "/") + "::MISSING"] = {"exists": False}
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
            "all_unchanged": bool(not (ka - kb) and not (kb - ka) and not changed)}


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------
def stable_geodesic_deg(R1, R2):
    """Accurate geodesic angle between two rotation matrices via atan2 (no arccos quantization)."""
    D = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    vee = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]], dtype=np.float64)
    s = 0.5 * float(np.linalg.norm(vee))
    c = 0.5 * (float(np.trace(D)) - 1.0)
    return float(np.degrees(math.atan2(s, c)))


def vec_stats_059(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "min": float(a.min()), "max": float(a.max()), "median": float(np.median(a)),
            "mean": float(a.mean()), "std": float(a.std(ddof=0)),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def solve_world_rotation_kabsch(R_sbw_list, R_rad_list):
    """Proper rotation Q maximizing tr(Q^T A), A=sum_i (R_i^SBW)^T R_i^rad; aligned R_i = R_i^rad Q^T."""
    A = np.zeros((3, 3), dtype=np.float64)
    for Rs, Rr in zip(R_sbw_list, R_rad_list):
        A += np.asarray(Rs, dtype=np.float64).T @ np.asarray(Rr, dtype=np.float64)
    U, sv, Vt = np.linalg.svd(A)
    d = float(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    Q = U @ D @ Vt
    return Q, {"A": A, "singular_values": [float(v) for v in sv], "det_UVt": d,
               "det_Q": float(np.linalg.det(Q)), "frob_residual_Q": float(np.linalg.norm(Q.T @ Q - np.eye(3)))}


def rot_alignment_unit_test_059():
    rng = np.random.default_rng(20261229)
    R_sbw = [E33.so3_exp_single(rng.normal(0.0, 0.8, 3)) for _ in range(7)]
    Q_true = E33.so3_exp_single(np.array([0.4, -0.7, 0.3]))
    # R_rad = R_sbw Q_true  => aligned R_rad Q_true^T = R_sbw
    R_rad = [R @ Q_true for R in R_sbw]
    Q_est, info = solve_world_rotation_kabsch(R_sbw, R_rad)
    err_Q = stable_geodesic_deg(Q_est, Q_true)
    aligned_err = max(stable_geodesic_deg(Rr @ Q_est.T, Rs) for Rs, Rr in zip(R_sbw, R_rad))
    return {"passed": bool(err_Q < 1e-9 and aligned_err < 1e-9 and abs(info["det_Q"] - 1.0) < 1e-12),
            "Q_err_deg": float(err_Q), "aligned_err_deg": float(aligned_err), "det_Q": float(info["det_Q"])}


def safe_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    out = {"n": n, "spearman_rho": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    if n < 3 or float(np.std(x[m])) < 1e-15 or float(np.std(y[m])) < 1e-15:
        return out
    try:
        rs = spearmanr(x[m], y[m])
        out["spearman_rho"] = float(rs.statistic) if hasattr(rs, "statistic") else float(rs[0])
        out["spearman_p"] = float(rs.pvalue) if hasattr(rs, "pvalue") else float(rs[1])
    except Exception:
        pass
    try:
        rp = pearsonr(x[m], y[m])
        out["pearson_r"] = float(rp.statistic) if hasattr(rp, "statistic") else float(rp[0])
        out["pearson_p"] = float(rp.pvalue) if hasattr(rp, "pvalue") else float(rp[1])
    except Exception:
        pass
    return out


def block_coupling_059(Cov, idxA, idxB):
    idxA = list(idxA)
    idxB = list(idxB)
    dA, dB = len(idxA), len(idxB)
    if dA == 0 or dB == 0:
        return {"dA": dA, "dB": dB, "defined": False, "frob_rms": None, "max_abs_corr": None,
                "max_canonical": None, "canonical_corrs": [], "mi_proxy": None}
    CovAA = Cov[np.ix_(idxA, idxA)]
    CovBB = Cov[np.ix_(idxB, idxB)]
    va = np.diag(CovAA).copy()
    vb = np.diag(CovBB).copy()
    if np.any(va <= 0.0) or np.any(vb <= 0.0):
        return {"dA": dA, "dB": dB, "defined": False, "frob_rms": None, "max_abs_corr": None,
                "max_canonical": None, "canonical_corrs": [], "mi_proxy": None}
    sa = np.sqrt(va)
    sb = np.sqrt(vb)
    CorrAB = Cov[np.ix_(idxA, idxB)] / np.outer(sa, sb)
    frob = float(np.linalg.norm(CorrAB) / math.sqrt(dA * dB))
    maxabs = float(np.max(np.abs(CorrAB)))
    sv = np.linalg.svd(CorrAB, compute_uv=False)
    rho = np.clip(sv.astype(np.float64), 0.0, 1.0 - 1e-12)
    mi = float(-0.5 * np.sum(np.log(1.0 - rho * rho)))
    return {"dA": dA, "dB": dB, "defined": True, "frob_rms": frob, "max_abs_corr": maxabs,
            "max_canonical": float(np.max(sv)) if sv.size else None,
            "canonical_corrs": [float(v) for v in sv], "mi_proxy": mi}


def build_weighted_model_059(pc, state, sqrt_w, joint, r0_sq):
    obs = pc["obs"]
    comp = pc["comp"]
    f_nodes = pc["f_nodes"]
    root_idx = comp["root_idx"]
    gauge_fixed = pc["gauge_fixed"]
    kw = dict(joint=bool(joint), k_mode=PRIMARY_CFG["k_mode"], f_mode=PRIMARY_CFG["f_mode"],
              param_mode=PRIMARY_CFG["param_mode"], gauge_fixed=gauge_fixed,
              reg_w_k=PRIMARY_CFG.get("reg_w_k", 0.0), reg_w_s=PRIMARY_CFG.get("reg_w_s", 0.0),
              r0_sq=float(r0_sq))
    return M40.WeightedRadialModel(state["C"], state["R"], root_idx,
                                   obs[0], obs[1], obs[2], obs[3], obs[4], obs[5],
                                   f_nodes, obs_sqrt_w=sqrt_w, **kw)


def copy_state_059(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


def add_rot_rms_059(sm):
    vals = [float(v["gt_rot_err_deg"]) for v in sm["per_camera"].values() if v.get("gt_rot_err_deg") is not None]
    sm["rot_rms_deg"] = float(np.sqrt(np.mean(np.square(vals)))) if vals else None
    return sm


def archived_summary_059(rec):
    """Compact + per_gt_scene + per_camera summary from an archived run record (GT eval-only)."""
    sm = M56.summarize_eval_056(rec)
    per = {}
    try:
        b = rec["metric"]["breakdown"]
        for pg in b["per_gt_scene"]:
            sel = pg["selected"]
            per[pg["gt_scene"]] = {"user_scene": sel.get("user_scene"), "n_common": sel.get("n_common"),
                                   "mAA": sel.get("mAA"), "hits_beyond_to_dec": sel.get("hits_beyond_to_dec"),
                                   "hits_by_threshold": sel.get("hits_by_threshold")}
    except Exception:
        per = {}
    sm["per_gt_scene"] = per
    return add_rot_rms_059(sm)


# ---------------------------------------------------------------------------
# Part A: Hessian / Schur / uncertainty analysis at x*
# ---------------------------------------------------------------------------
def analyze_hessian_schur_059(model, x_star, state, pc, weights, nodes, r0_sq, tag):
    t0 = time.perf_counter()
    n = int(model.n)
    P = int(model.P)
    m = int(model.m)
    r_eff = np.asarray(model.residual(x_star), dtype=np.float64).reshape(-1)
    r_px = np.asarray(M37.StagedRadialBAModel.data_residual(model, x_star), dtype=np.float64).reshape(-1)
    sw = np.repeat(np.sqrt(np.asarray(weights, dtype=np.float64)), 2)
    reff_check_max = float(np.max(np.abs(r_eff[:2 * m] - sw * r_px)))
    if r_eff.size != 2 * m:
        raise RuntimeError(f"[{tag}] unexpected residual size {r_eff.size} != {2*m}")
    J_eff = model.jacobian(x_star).tocsr()
    if J_eff.shape != (2 * m, model.n_params):
        raise RuntimeError(f"[{tag}] unexpected jacobian shape {J_eff.shape}")
    fs = 4.0
    z = (r_eff / fs) ** 2
    w_rob = 1.0 / np.sqrt(1.0 + z)
    robust_cost = float(E33.robust_cost_soft_l1(r_eff, fs))
    grad = np.asarray(J_eff.T @ (w_rob * r_eff), dtype=np.float64).reshape(-1)
    grad_inf = float(np.max(np.abs(grad))) if grad.size else 0.0
    grad_l2 = float(np.linalg.norm(grad))

    H = (J_eff.T @ sp.diags(w_rob, format="csr") @ J_eff).tocsr()
    H_asym = (H - H.T).tocsr()
    h_asym_abs = float(np.max(np.abs(H_asym.data))) if H_asym.nnz else 0.0
    h_scale = float(np.max(np.abs(H.data))) if H.nnz else 1.0
    h_asym_rel = float(h_asym_abs / max(h_scale, 1e-300))
    H_sym = ((H + H.T) * 0.5).tocsr()

    # camera parameter mapping (order: free centers, free non-root rotations, per-camera s_col/q_col interleaved)
    cam_model_cols = []
    cam_meta = []
    for i in range(n):
        for c in range(3):
            col = int(model.col_center[i, c])
            if col >= 0:
                cam_model_cols.append(col)
                cam_meta.append({"node_idx": i, "node": nodes[i], "type": "center", "axis": c})
    if model.joint:
        for i in range(n):
            rr = int(model.rot_local[i])
            if rr >= 0:
                for c in range(3):
                    cam_model_cols.append(int(model.rot_offset + 3 * rr + c))
                    cam_meta.append({"node_idx": i, "node": nodes[i], "type": "rot", "axis": c})
    for i in range(n):
        cam_model_cols.append(int(model.s_col_node[i]))
        cam_meta.append({"node_idx": i, "node": nodes[i], "type": "intr_s", "axis": 0})
        cam_model_cols.append(int(model.q_col_node[i]))
        cam_meta.append({"node_idx": i, "node": nodes[i], "type": "intr_q", "axis": 0})
    cam_model_cols = np.asarray(cam_model_cols, dtype=np.int64)
    n_cc = int(cam_model_cols.size)

    H_cc = H_sym[cam_model_cols, :][:, cam_model_cols].toarray()
    H_cp = H_sym[cam_model_cols, :][:, model.point_offset:model.rot_offset].toarray()
    H_pp = H_sym[model.point_offset:model.rot_offset, model.point_offset:model.rot_offset].tocsr()
    if H_cp.shape != (n_cc, 3 * P):
        raise RuntimeError(f"[{tag}] H_cp shape {H_cp.shape}")

    S = H_cc.copy()
    recon = np.zeros_like(H_cc)
    n_direct = 0
    n_reg = 0
    n_sing = 0
    pb_conds = []
    pb_min_eigs = []
    pb_max_eigs = []
    reg_details = []
    for k in range(P):
        sl = slice(3 * k, 3 * k + 3)
        Hk = H_pp[sl, sl].toarray()
        Hk = 0.5 * (Hk + Hk.T)
        ev, V = np.linalg.eigh(Hk)
        lmin = float(ev[0]); lmax = float(ev[-1])
        pb_min_eigs.append(lmin); pb_max_eigs.append(lmax)
        if lmax <= ZERO_EIG_ABS:
            inv = np.zeros((3, 3), dtype=np.float64)
            n_sing += 1
            pb_conds.append(float("inf"))
        elif lmin > WEAK_EIG_FLOOR_REL * lmax:
            inv = (V * (1.0 / ev)) @ V.T
            inv = 0.5 * (inv + inv.T)
            n_direct += 1
            pb_conds.append(float(lmax / max(lmin, 1e-300)))
        else:
            floor = max(WEAK_EIG_FLOOR_REL * lmax, 1e-30)
            ev_f = np.maximum(ev, floor)
            inv = (V * (1.0 / ev_f)) @ V.T
            inv = 0.5 * (inv + inv.T)
            n_reg += 1
            pb_conds.append(float(lmax / max(lmin, 1e-300)))
            reg_details.append({"k": int(k), "lambda_min": lmin, "lambda_max": lmax, "cond": float(lmax / max(lmin, 1e-300))})
        Hpk = H_cp[:, sl]
        Ck = (Hpk @ inv) @ Hpk.T
        S -= Ck
        recon += Ck
    pb_conds = np.asarray(pb_conds, dtype=np.float64)
    pb_min_eigs = np.asarray(pb_min_eigs, dtype=np.float64)
    pb_max_eigs = np.asarray(pb_max_eigs, dtype=np.float64)

    recon_rel_frob = float(np.linalg.norm(H_cc - (S + recon), "fro") / max(np.linalg.norm(H_cc, "fro"), 1e-300))
    recon_max_abs = float(np.max(np.abs(H_cc - (S + recon))))
    S_asym_rel = float(np.linalg.norm(S - S.T, "fro") / max(np.linalg.norm(S, "fro"), 1e-300))
    S_sym = 0.5 * (S + S.T)
    evS, US = np.linalg.eigh(S_sym)
    s_lmin = float(evS[0]); s_lmax = float(evS[-1])
    s_pd = bool(s_lmin > 0.0)
    cond_raw = float(s_lmax / max(s_lmin, 1e-300))
    Cov_raw = np.linalg.inv(S_sym)
    Cov_raw = 0.5 * (Cov_raw + Cov_raw.T)
    inv_consistency = float(np.linalg.norm(S_sym @ Cov_raw - np.eye(n_cc), "fro") / math.sqrt(n_cc))

    diagS = np.diag(S_sym).copy()
    d_scale = np.sqrt(np.maximum(diagS, 0.0))
    norm_ok = bool(np.all(diagS > 0.0))
    d_safe = np.where(d_scale > 0.0, d_scale, 1.0)
    S_norm = S_sym / np.outer(d_safe, d_safe)
    S_norm = 0.5 * (S_norm + S_norm.T)
    evN, UN = np.linalg.eigh(S_norm)
    n_lmin = float(evN[0]); n_lmax = float(evN[-1])
    cond_norm = float(n_lmax / max(n_lmin, 1e-300))

    n_free = int(model.n_params)
    dof = int(2 * m - n_free)
    sigma2_hat = float(np.dot(r_eff, w_rob * r_eff) / max(dof, 1))
    sigma_hat = float(math.sqrt(max(sigma2_hat, 0.0)))
    Cov = sigma2_hat * Cov_raw
    Cov = 0.5 * (Cov + Cov.T)

    # positions in cam vector
    pos_center = {}
    pos_rot = {}
    pos_s = {}
    pos_q = {}
    for j, mt in enumerate(cam_meta):
        i = int(mt["node_idx"])
        if mt["type"] == "center":
            pos_center[(i, int(mt["axis"]))] = j
        elif mt["type"] == "rot":
            pos_rot[(i, int(mt["axis"]))] = j
        elif mt["type"] == "intr_s":
            pos_s[i] = j
        elif mt["type"] == "intr_q":
            pos_q[i] = j
    idxC_all = [j for j, mt in enumerate(cam_meta) if mt["type"] == "center"]
    idxR_all = [j for j, mt in enumerate(cam_meta) if mt["type"] == "rot"]
    idxI_all = [j for j, mt in enumerate(cam_meta) if mt["type"] in ("intr_s", "intr_q")]

    # block condition numbers in normalized S (center / rotation / intrinsic-sqc)
    block_conds = {}
    for bname, idxs in (("center", idxC_all), ("rotation", idxR_all), ("intrinsics_sqc", idxI_all)):
        if len(idxs) > 0:
            sub = S_norm[np.ix_(idxs, idxs)]
            evb = np.linalg.eigvalsh(0.5 * (sub + sub.T))
            block_conds[bname] = {"dim": int(len(idxs)), "lambda_min": float(evb[0]), "lambda_max": float(evb[-1]),
                                  "cond": float(evb[-1] / max(evb[0], 1e-300))}
        else:
            block_conds[bname] = {"dim": 0, "lambda_min": None, "lambda_max": None, "cond": None}

    # eigenmode loadings
    def mode_info(u, lam):
        u = np.asarray(u, dtype=np.float64)
        load = u * u
        type_load = {"center": 0.0, "rot": 0.0, "intr_s": 0.0, "intr_q": 0.0}
        cam_load = {nm: 0.0 for nm in nodes}
        for j, mt in enumerate(cam_meta):
            type_load[mt["type"]] = type_load.get(mt["type"], 0.0) + float(load[j])
            cam_load[mt["node"]] = cam_load.get(mt["node"], 0.0) + float(load[j])
        w = u / d_safe
        wmax = float(np.max(np.abs(w))) if w.size else 1.0
        w = w / max(wmax, 1e-300)
        top_idx = sorted(range(n_cc), key=lambda j: -abs(float(u[j])))[:10]
        top = []
        for j in top_idx:
            mt = cam_meta[j]
            top.append({"j": int(j), "camera": mt["node"], "type": mt["type"], "axis": int(mt["axis"]),
                        "u_j": float(u[j]), "u_j2": float(load[j]), "w_j_scaled": float(w[j])})
        top_cams = sorted(cam_load.items(), key=lambda kv: -kv[1])[:10]
        return {"eigenvalue": float(lam), "type_loadings_u2": type_load,
                "type_fractions": {k: float(v / max(float(np.sum(load)), 1e-300)) for k, v in type_load.items()},
                "top_cameras_u2": [{"camera": k, "loading_u2": float(v)} for k, v in top_cams],
                "top_parameters": top}
    weakest_mode = mode_info(UN[:, 0], n_lmin)
    strongest_mode = mode_info(UN[:, -1], n_lmax)

    # covariance in coordinates [center free, rotation free, (f_i,k_i) interleaved] via delta method
    T = np.eye(n_cc, dtype=np.float64)
    J_fk_per_cam = {}
    for i in range(n):
        f0 = float(pc["f_nodes"][i])
        s_val = float(state["f"][i]) / f0
        k_val = float(state["k"][i])
        q_col = s_val * k_val
        s_col = s_val + q_col * float(r0_sq)
        J = np.array([[f0, -f0 * float(r0_sq)],
                      [-q_col / (s_val * s_val), s_col / (s_val * s_val)]], dtype=np.float64)
        J_fk_per_cam[i] = J
        ps, pq = pos_s[i], pos_q[i]
        T[ps, ps] = J[0, 0]; T[ps, pq] = J[0, 1]
        T[pq, ps] = J[1, 0]; T[pq, pq] = J[1, 1]
    Cov_CRI = T @ Cov @ T.T
    Cov_CRI = 0.5 * (Cov_CRI + Cov_CRI.T)

    # embed fixed-gauge covariance to full center/rotation vectors (fixed coords zero) then recenter contrast
    Cov_C_full = np.zeros((3 * n, 3 * n), dtype=np.float64)
    idx_full_c = []
    idx_cam_c = []
    for j, mt in enumerate(cam_meta):
        if mt["type"] == "center":
            idx_full_c.append(3 * mt["node_idx"] + mt["axis"])
            idx_cam_c.append(j)
    if idx_cam_c:
        Cov_C_full[np.ix_(idx_full_c, idx_full_c)] = Cov[np.ix_(idx_cam_c, idx_cam_c)]
    Cov_R_full = np.zeros((3 * n, 3 * n), dtype=np.float64)
    idx_full_r = []
    idx_cam_r = []
    for j, mt in enumerate(cam_meta):
        if mt["type"] == "rot":
            idx_full_r.append(3 * mt["node_idx"] + mt["axis"])
            idx_cam_r.append(j)
    if idx_cam_r:
        Cov_R_full[np.ix_(idx_full_r, idx_full_r)] = Cov[np.ix_(idx_cam_r, idx_cam_r)]
    Acent = np.eye(n) - np.ones((n, n)) / float(n)
    Pcent = np.kron(Acent, np.eye(3))
    Cov_C_rel = Pcent @ Cov_C_full @ Pcent.T
    Cov_R_rel = Pcent @ Cov_R_full @ Pcent.T

    def _blk_stats(B):
        B = 0.5 * (B + B.T)
        evb = np.linalg.eigvalsh(B)
        evb = np.maximum(evb, 0.0)
        tr = float(np.trace(B))
        mx = float(evb[-1]) if evb.size else 0.0
        return {"trace": tr, "max_eig": mx, "eigs": [float(v) for v in evb],
                "sqrt_trace": float(math.sqrt(max(tr, 0.0))), "sqrt_max_eig": float(math.sqrt(max(mx, 0.0)))}

    per_camera = {}
    for i, nm in enumerate(nodes):
        # fixed gauge center / rot
        blk_C_fix = Cov_C_full[3 * i:3 * i + 3, 3 * i:3 * i + 3]
        blk_R_fix = Cov_R_full[3 * i:3 * i + 3, 3 * i:3 * i + 3]
        st_C_fix = _blk_stats(blk_C_fix)
        st_R_fix = _blk_stats(blk_R_fix)
        # relative-centered primary
        blk_C_rel = Cov_C_rel[3 * i:3 * i + 3, 3 * i:3 * i + 3]
        blk_R_rel = Cov_R_rel[3 * i:3 * i + 3, 3 * i:3 * i + 3]
        st_C_rel = _blk_stats(blk_C_rel)
        st_R_rel = _blk_stats(blk_R_rel)
        # intrinsic s/q and f/k
        ps, pq = pos_s[i], pos_q[i]
        cov_sq = Cov[np.ix_([ps, pq], [ps, pq])]
        J = J_fk_per_cam[i]
        cov_fk = J @ cov_sq @ J.T
        std_s = float(math.sqrt(max(cov_sq[0, 0], 0.0)))
        std_q = float(math.sqrt(max(cov_sq[1, 1], 0.0)))
        std_f = float(math.sqrt(max(cov_fk[0, 0], 0.0)))
        std_k = float(math.sqrt(max(cov_fk[1, 1], 0.0)))
        corr_sq = float(cov_sq[0, 1] / max(std_s * std_q, 1e-300))
        corr_fk = float(cov_fk[0, 1] / max(std_f * std_k, 1e-300))
        # coupling blocks for this camera
        idxC_i = [pos_center[(i, c)] for c in range(3) if (i, c) in pos_center]
        idxR_i = [pos_rot[(i, c)] for c in range(3) if (i, c) in pos_rot]
        idxF_i = [ps, pq]
        coup = {
            "center_rotation": block_coupling_059(Cov_CRI, idxC_i, idxR_i),
            "center_intrinsics": block_coupling_059(Cov_CRI, idxC_i, idxF_i),
            "rotation_intrinsics": block_coupling_059(Cov_CRI, idxR_i, idxF_i),
        }
        s_val_i = float(state["f"][i]) / float(pc["f_nodes"][i])
        k_val_i = float(state["k"][i])
        q_col_i = s_val_i * k_val_i
        s_col_i = s_val_i + q_col_i * float(r0_sq)
        per_camera[nm] = {
            "component": None, "node_index": int(i),
            "n_free_center_coords": int(len(idxC_i)), "n_free_rot_coords": int(len(idxR_i)),
            "fixed_gauge_center": {**st_C_fix, "cov": blk_C_fix.tolist(),
                                   "sqrt_trace_mm": float(1000.0 * st_C_fix["sqrt_trace"]),
                                   "sqrt_max_eig_mm": float(1000.0 * st_C_fix["sqrt_max_eig"])},
            "fixed_gauge_rotation": {**st_R_fix, "cov": blk_R_fix.tolist(),
                                     "sqrt_trace_deg": float(math.degrees(st_R_fix["sqrt_trace"])),
                                     "sqrt_max_eig_deg": float(math.degrees(st_R_fix["sqrt_max_eig"]))},
            "relative_center": {**st_C_rel, "cov": blk_C_rel.tolist(),
                                "sqrt_trace_mm": float(1000.0 * st_C_rel["sqrt_trace"]),
                                "sqrt_max_eig_mm": float(1000.0 * st_C_rel["sqrt_max_eig"])},
            "relative_rotation": {**st_R_rel, "cov": blk_R_rel.tolist(),
                                  "sqrt_trace_deg": float(math.degrees(st_R_rel["sqrt_trace"])),
                                  "sqrt_max_eig_deg": float(math.degrees(st_R_rel["sqrt_max_eig"]))},
            "intrinsics": {"std_s": std_s, "std_q": std_q, "std_f_px": std_f, "std_k": std_k,
                           "var_s": float(cov_sq[0, 0]), "var_q": float(cov_sq[1, 1]),
                           "var_f_px2": float(cov_fk[0, 0]), "var_k": float(cov_fk[1, 1]),
                           "cov_sq": cov_sq.tolist(), "cov_fk": cov_fk.tolist(),
                           "corr_sq": corr_sq, "corr_fk": corr_fk,
                           "s_col": float(s_col_i), "q_col": float(q_col_i),
                           "f_px": float(state["f"][i]), "k": float(state["k"][i])},
            "coupling": coup,
        }

    # global block coupling
    idxF_all = []
    for i in range(n):
        idxF_all.extend([pos_s[i], pos_q[i]])
    global_coupling = {
        "center_rotation": block_coupling_059(Cov_CRI, idxC_all, idxR_all),
        "center_intrinsics": block_coupling_059(Cov_CRI, idxC_all, idxF_all),
        "rotation_intrinsics": block_coupling_059(Cov_CRI, idxR_all, idxF_all),
    }
    # global block correlation summaries in S_norm / covariance diagonals
    sd_CRI = np.sqrt(np.maximum(np.diag(Cov_CRI), 0.0))
    corr_cri_ok = bool(np.all(sd_CRI > 0.0))
    corr_cri = (Cov_CRI / np.outer(np.where(sd_CRI > 0, sd_CRI, 1.0), np.where(sd_CRI > 0, sd_CRI, 1.0))) if corr_cri_ok else None

    # PSD / sanity summary
    checks = {
        "r_eff_weight_check_max_abs": reff_check_max,
        "fd_check": None,  # filled by caller
        "robust_cost": robust_cost,
        "grad_inf": grad_inf, "grad_l2": grad_l2,
        "H_asym_max_abs": h_asym_abs, "H_asym_rel": h_asym_rel,
        "point_blocks_n_direct": int(n_direct), "point_blocks_n_regularized": int(n_reg),
        "point_blocks_n_singular": int(n_sing),
        "point_blocks_lambda_min_min": float(pb_min_eigs.min()), "point_blocks_lambda_max_max": float(pb_max_eigs.max()),
        "point_blocks_cond_min": float(np.min(pb_conds)), "point_blocks_cond_median": float(np.median(pb_conds)),
        "point_blocks_cond_max": float(np.max(pb_conds)), "point_block_reg_details": reg_details[:20],
        "S_asym_rel_before_sym": S_asym_rel,
        "S_reconstruction_rel_frob": recon_rel_frob, "S_reconstruction_max_abs": recon_max_abs,
        "S_lambda_min": s_lmin, "S_lambda_max": s_lmax, "S_cond_raw": cond_raw, "S_positive_definite": s_pd,
        "S_inverse_consistency_rel_frob": inv_consistency,
        "S_norm_diag_positive": norm_ok, "S_norm_lambda_min": n_lmin, "S_norm_lambda_max": n_lmax,
        "S_norm_cond": cond_norm,
        "n_obs": int(m), "n_tracks": int(P), "n_params": int(n_free), "n_cam_params": int(n_cc),
        "dof": int(dof), "sigma2_hat": sigma2_hat, "sigma_hat": sigma_hat,
        "w_rob_stats": {"min": float(w_rob.min()), "median": float(np.median(w_rob)), "mean": float(w_rob.mean()),
                        "max": float(w_rob.max()), "p1": float(np.percentile(w_rob, 1)),
                        "p10": float(np.percentile(w_rob, 10)), "p90": float(np.percentile(w_rob, 90))},
        "H_overall_psd_by_construction": True,
    }
    out = {
        "tag": tag, "checks": checks, "block_conditions_S_norm": block_conds,
        "weakest_mode": weakest_mode, "strongest_mode": strongest_mode,
        "global_coupling": global_coupling, "per_camera": per_camera,
        "cam_param_meta": cam_meta, "n_cam_params": n_cc,
        "S_sym": S_sym.tolist(), "Cov_raw_sigma1": Cov_raw.tolist(), "Cov_scaled": Cov.tolist(),
        "S_norm": S_norm.tolist(), "eigenvalues_S_norm": [float(v) for v in evN],
        "sigma2_hat": sigma2_hat, "time_s": float(time.perf_counter() - t0),
        "r0_sq": float(r0_sq),
    }
    return out


# ---------------------------------------------------------------------------
# Solve B1/B2 weighted stage with custom joint flag, frozen weights
# ---------------------------------------------------------------------------
def solve_weighted_custom_059(stage_name, pc, state_init, weights, r0_sq, cap, joint, trace_on=True):
    t0 = time.perf_counter()
    comp = pc["comp"]
    nodes = list(comp["nodes"])
    obs = pc["obs"]
    f_nodes = pc["f_nodes"]
    root_idx = comp["root_idx"]
    root = int(root_idx)
    gauge_fixed = pc["gauge_fixed"]
    g, a, gval = gauge_fixed
    sqrt_w = np.sqrt(np.asarray(weights, dtype=np.float64))
    model = build_weighted_model_059(pc, state_init, sqrt_w, joint, r0_sq)
    x_base = model.initial_x(state_init["X"], k_init=state_init["k"], f_init=state_init["f"])
    active = np.arange(model.n_params, dtype=np.int64)
    fd = M37.directional_jacobian_check(model, x_base, seed=int(getattr(M37, "SEED", 20261222)) + 303, n_random=4)
    fs = 4.0
    r_eff0 = model.residual(x_base)
    cost0 = float(E33.robust_cost_soft_l1(r_eff0, fs))
    err0, z0 = model.obs_errors_px(x_base)
    stats0 = E35.reproj_stats(err0, obs[0], len(pc["sel"]))
    statsw0 = E35.reproj_stats(err0 * sqrt_w, obs[0], len(pc["sel"]))
    trace = None
    if trace_on:
        trace = {"accepted": [], "fun_costs": [], "n_fun_calls": 0, "n_jac_calls": 0, "prev_u": None, "grad_stride": 20}
    x_new, rinfo, trace = M41.solve_subset_041(
        model, x_base, active, int(cap), "soft_l1", fs,
        x_scale=M41.BA_TOLS["x_scale"], xtol=M41.BA_TOLS["xtol"],
        ftol=M41.BA_TOLS["ftol"], gtol=M41.BA_TOLS["gtol"], trace=trace)
    r_eff1 = model.residual(x_new)
    cost1 = float(E33.robust_cost_soft_l1(r_eff1, fs))
    err1, z1 = model.obs_errors_px(x_new)
    stats1 = E35.reproj_stats(err1, obs[0], len(pc["sel"]))
    statsw1 = E35.reproj_stats(err1 * sqrt_w, obs[0], len(pc["sel"]))
    C, X, R_cur, delta, k_vec, f_vec, s_vec = model.unpack(x_new)
    R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
    state_new = {"C": C, "R": R_fin, "X": X, "k": k_vec, "f": f_vec}
    # final gradient / IRLS weights sanity
    J_fin = model.jacobian(x_new).tocsr()
    zf = (r_eff1 / fs) ** 2
    wrob_f = 1.0 / np.sqrt(1.0 + zf)
    gfin = np.asarray(J_fin.T @ (wrob_f * r_eff1), dtype=np.float64).reshape(-1)
    fr = f_vec / f_nodes
    k_bound_hit = int(sum(1 for kv in k_vec if abs(abs(float(kv)) - M37.K_BOUND) <= 1e-6))
    f_bound_hit = int(sum(1 for v in fr if (v <= 1.0 - M37.DF_BOUND + 1e-6 or v >= 1.0 + M37.DF_BOUND - 1e-6)))
    constraints_ok = bool(np.all(np.abs(k_vec) <= M37.K_BOUND + 1e-9)
                          and np.all(fr >= 1.0 - M37.DF_BOUND - 1e-9) and np.all(fr <= 1.0 + M37.DF_BOUND + 1e-9))
    finite_ok = bool(np.all(np.isfinite(C)) and np.all(np.isfinite(X)) and np.all(np.isfinite(R_fin))
                     and np.all(np.isfinite(k_vec)) and np.all(np.isfinite(f_vec)))
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", R_fin, R_fin) - np.eye(3)[None])))
    root_center_max_abs = float(np.max(np.abs(C[root])))
    gauge_coord_abs_err = float(abs(C[g, a] - gval))
    root_rot_stable = stable_geodesic_deg(R_fin[root], model.R0[root])
    rot_change_init = [stable_geodesic_deg(R_fin[i], state_init["R"][i]) for i in range(len(nodes))]
    nonroot_idx = [i for i in range(len(nodes)) if i != root]
    trace_sum = M41.summarize_trace(trace, rinfo, model, x_new, active, fs=fs) if trace is not None else None
    rec = {
        "stage": stage_name, "joint": bool(joint), "n_active": int(active.size), "max_nfev": int(cap),
        "loss": "soft_l1", "f_scale_px": fs, "weighted": True,
        "n_tracks": int(len(pc["sel"])), "n_obs": int(len(obs[0])),
        "n_params": int(model.n_params), "n_center_free_params": int(model.n_center_free),
        "n_point_params": int(3 * model.P), "n_rot_free_params": int(3 * model.n_rot_free),
        "n_intr_free_params": int(model.n_intr_free), "n_k_free_params": int(model.n_k_free),
        "n_f_free_params": int(model.n_f_free),
        "success": bool(rinfo["success"]), "status": int(rinfo["status"]), "message": str(rinfo["message"]),
        "nfev": int(rinfo["nfev"]), "njev": int(rinfo["njev"]), "optimality": float(rinfo["optimality"]),
        "time_s": float(time.perf_counter() - t0), "optim_time_s": float(rinfo["time_s"]),
        "scipy_cost": float(rinfo["cost"]), "robust_cost_before": cost0, "robust_cost_after": cost1,
        "scipy_cost_minus_cost_after": float(abs(float(rinfo["cost"]) - cost1)),
        "final_grad_inf": float(np.max(np.abs(gfin))) if gfin.size else 0.0,
        "final_grad_l2": float(np.linalg.norm(gfin)),
        "obs_median_before_px": float(stats0["obs"]["median_px"]), "obs_median_after_px": float(stats1["obs"]["median_px"]),
        "obs_rms_before_px": float(stats0["obs"]["rms_px"]), "obs_rms_after_px": float(stats1["obs"]["rms_px"]),
        "obs_p90_after_px": float(stats1["obs"]["p90_px"]), "obs_max_after_px": float(stats1["obs"]["max_px"]),
        "obs_rms_unweighted_after_px": float(stats1["obs"]["rms_px"]),
        "track_rms_before_px": float(stats0["track_rms"]["rms_px"]), "track_rms_after_px": float(stats1["track_rms"]["rms_px"]),
        "weighted_obs_median_before_px": float(statsw0["obs"]["median_px"]), "weighted_obs_median_after_px": float(statsw1["obs"]["median_px"]),
        "weighted_obs_rms_before_px": float(statsw0["obs"]["rms_px"]), "weighted_obs_rms_after_px": float(statsw1["obs"]["rms_px"]),
        "weighted_track_rms_before_px": float(statsw0["track_rms"]["rms_px"]), "weighted_track_rms_after_px": float(statsw1["track_rms"]["rms_px"]),
        "min_depth_before": float(np.min(z0)), "min_depth_after": float(np.min(z1)),
        "n_nonpositive_depth_after": int(np.sum(z1 <= 1e-9)),
        "all_depths_positive_after": bool(np.all(z1 > 1e-9)),
        "k_min": float(np.min(k_vec)), "k_max": float(np.max(k_vec)), "k_max_abs": float(np.max(np.abs(k_vec))),
        "f_ratio_min": float(np.min(fr)), "f_ratio_max": float(np.max(fr)),
        "f_final_min_px": float(np.min(f_vec)), "f_final_max_px": float(np.max(f_vec)),
        "k_bound_hit_count": int(k_bound_hit), "f_bound_hit_count": int(f_bound_hit),
        "constraints_ok": constraints_ok, "finite_ok": finite_ok,
        "root_center_max_abs": root_center_max_abs, "gauge_coord_abs_err": gauge_coord_abs_err,
        "root_rotation_change_stable_deg": float(root_rot_stable),
        "rotation_orthogonality_err": ortho_err,
        "rotation_change_vs_init_deg": {"median": float(np.median(rot_change_init)),
                                        "max": float(np.max(rot_change_init)),
                                        "root": float(rot_change_init[root]),
                                        "nonroot_median": float(np.median([rot_change_init[i] for i in nonroot_idx])) if nonroot_idx else 0.0,
                                        "nonroot_max": float(np.max([rot_change_init[i] for i in nonroot_idx])) if nonroot_idx else 0.0},
        "jacobian_check": fd, "fd_passed_strict_5e-8": bool(fd["max_rel_err"] <= FD_TOL),
        "solver_trace": trace_sum,
        "weights_used_stats": {"n_obs": int(len(weights)), "min": float(np.min(weights)), "max": float(np.max(weights)),
                               "mean": float(np.mean(weights)), "sha256": hashlib.sha256(
                                   np.asarray(weights, dtype=np.float64).tobytes()).hexdigest()},
        "x_new_finite": bool(np.all(np.isfinite(x_new))),
    }
    return rec, state_new, model, x_base, x_new


# ---------------------------------------------------------------------------
# Gate / criteria helpers
# ---------------------------------------------------------------------------
def gate_stage_059(stage_key, recs, ev_summary, csv_verify, pc_by_comp, weights_by_comp,
                   nodes_by_comp, sbw_cov_ref, r_aligned_by_comp=None):
    reasons = []
    comps_out = {}
    if not csv_verify.get("passed", False):
        reasons.append("csv_verify_failed")
    if not (float(ev_summary.get("clusterness_percent", 0.0)) >= 100.0 - 1e-9):
        reasons.append("clusterness_not_100")
    for cid in (0, 1):
        r = recs[f"comp{cid}"]
        nodes = nodes_by_comp[cid]
        pc = pc_by_comp[cid]
        obs = pc["obs"]
        P = len(pc["sel"])
        m = len(obs[0])
        w = np.asarray(weights_by_comp[cid], dtype=np.float64)
        cov = M40.coverage_stats_040(nodes, obs[1], obs[0], P, sqrt_w=np.sqrt(w))
        ref = sbw_cov_ref[cid]
        cchecks = {
            "success": bool(r["success"]),
            "status==2": bool(int(r["status"]) == 2),
            "nfev<cap": bool(int(r["nfev"]) < int(r["max_nfev"])),
            "fd<=5e-8": bool(float(r["jacobian_check"]["max_rel_err"]) <= FD_TOL),
            "finite": bool(r["finite_ok"]),
            "all_depths_positive": bool(r["all_depths_positive_after"] and float(r["min_depth_after"]) > 1e-9),
            "constraints_ok": bool(r["constraints_ok"] and int(r["k_bound_hit_count"]) == 0 and int(r["f_bound_hit_count"]) == 0),
            "root_center_max_abs<1e-9": bool(float(r["root_center_max_abs"]) < 1e-9),
            "gauge_coord_abs_err<1e-7": bool(float(r["gauge_coord_abs_err"]) < 1e-7),
            "root_rotation_stable<1e-9deg": bool(float(r["root_rotation_change_stable_deg"]) < 1e-9),
            "rotation_ortho_err<1e-9": bool(float(r["rotation_orthogonality_err"]) < 1e-9),
            "tracks_retained": bool(int(cov["n_tracks"]) == 2000 and int(len(pc["sel"])) == 2000 and int(cov["n_tracks"]) == int(ref["n_tracks"])),
            "obs_retained": bool(int(cov["n_obs"]) == int(m) and int(m) == int(ref["n_obs"])),
            "zero_obs_images==0": bool(len(cov["zero_obs_images"]) == 0),
            "min_obs_image>=50": bool(int(cov["min_obs_image"]) >= 50),
            "pair_coverage_same_as_baseline": bool(int(cov["pair_covered"]) == int(ref["pair_covered"])
                                                    and int(cov["pair_possible"]) == int(ref["pair_possible"])
                                                    and int(cov["pairs_lt5"]) == int(ref["pairs_lt5"])
                                                    and cov["per_image_obs"] == ref["per_image_obs"]),
        }
        if stage_key == "B1_fixedR":
            cchecks["B1_rotations_fixed"] = bool(float(r["rotation_change_vs_init_deg"]["max"]) <= 1e-12)
        failed = [k for k, v in cchecks.items() if not v]
        for k in failed:
            reasons.append(f"comp{cid}:{k}")
        comps_out[f"comp{cid}"] = {
            "checks": cchecks, "passed": bool(not failed),
            "coverage": {k: cov[k] for k in ("n_images", "n_obs", "n_tracks", "zero_obs_images", "n_zero_obs_images",
                                              "min_obs_image", "median_obs_image", "max_obs_image",
                                              "pair_possible", "pair_covered", "pairs_lt5")},
            "baseline_coverage_ref": {k: ref[k] for k in ("n_obs", "n_tracks", "pair_possible", "pair_covered",
                                                           "pairs_lt5", "min_obs_image")},
        }
    return {"stage": stage_key, "gate_ok": bool(len(reasons) == 0), "reasons": reasons,
            "components": comps_out, "csv_verify": csv_verify,
            "clusterness_percent": float(ev_summary.get("clusterness_percent", 0.0))}


def stage_criteria_059(stage_key, gate_ok, summary):
    score = float(summary["score_percent"])
    mAA = float(summary["mAA_percent"])
    rel = float(summary["rel_rms"])
    rot = float(summary["rot_median_deg"])
    strong = bool(gate_ok and score >= BASE_DET["score"] - 1e-9 and mAA >= BASE_DET["mAA"] - 1e-9
                  and rot <= 0.20 + 1e-12 and rel <= BASE_DET["rel_rms"] + 1e-12)
    part_a = bool(score >= 55.0 - 1e-9 and mAA >= 38.0 - 1e-9 and rel <= 0.0090 + 1e-12)
    part_b = bool(score >= BASE_DET["score"] - 1e-9 and mAA >= BASE_DET["mAA"] - 1e-9
                  and rel <= BASE_DET["rel_rms"] + 1e-12)
    partial = bool(gate_ok and (not strong) and rot <= 0.25 + 1e-12 and (part_a or part_b))
    negative = bool(not strong and not partial)
    return {
        "stage": stage_key, "gate_ok": bool(gate_ok), "score_percent": score, "mAA_percent": mAA,
        "rel_rms": rel, "rot_median_deg": rot,
        "strong_positive": strong, "partial_positive": partial, "negative": negative,
        "verdict": ("strong_positive" if strong else ("partial_positive" if partial else "negative")),
        "subchecks": {
            "score_ge_SBW": bool(score >= BASE_DET["score"] - 1e-9),
            "mAA_ge_SBW": bool(mAA >= BASE_DET["mAA"] - 1e-9),
            "rot_le_0.20": bool(rot <= 0.20 + 1e-12),
            "rot_le_0.25": bool(rot <= 0.25 + 1e-12),
            "relRMS_le_SBW": bool(rel <= BASE_DET["rel_rms"] + 1e-12),
            "partial_branch_a_score55_mAA38_relRMS0.90": part_a,
            "partial_branch_b_center_metric_not_worse_than_SBW": part_b,
        },
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    if os.path.isdir(TMP_ROOT):
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    for _mod in _MODS:
        if _mod is not None:
            if hasattr(_mod, "TMP_ROOT"):
                _mod.TMP_ROOT = TMP_ROOT
            if hasattr(_mod, "TMP_DIR"):
                _mod.TMP_DIR = TMP_DIR

    if not os.path.isfile(OUT_PREREG):
        raise RuntimeError("EXP-059_preregistration.json missing; must be frozen before running")
    prereg = json.load(open(OUT_PREREG, "r", encoding="utf-8"))
    prereg_sha_start = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    ref_hashes = {k: sha256_file(os.path.join(EXP_DIR, f)) for k, f in (
        ("EXP-056", "EXP-056_consensus_init_sbw_ba.py"),
        ("EXP-058", "EXP-058_radial_k_reinit_sbw.py"),
        ("EXP-057", "EXP-057_consensus_direct_sbw.py"),
        ("EXP-048", "EXP-048_support_balanced_weighting.py"),
        ("EXP-047", "EXP-047_local_irls_hit_diag.py"),
        ("EXP-046", "EXP-046_high_tail_reweight_replication.py"),
        ("EXP-045", "EXP-045_targeted_track_augmentation.py"),
        ("EXP-044", "EXP-044_irls_local_ba.py"),
        ("EXP-041", "EXP-041_v2_convergence.py"),
        ("EXP-040", "EXP-040_robust_ba_replication.py"),
        ("EXP-039", "EXP-039_robust_track_ba.py"),
        ("EXP-038", "EXP-038_ba_repeatability.py"),
        ("EXP-037", "EXP-037_staged_radial_ba.py"),
        ("EXP-033", "EXP-033_rotation_averaging.py"),
        ("EXP-034", "EXP-034_global_translation_averaging.py"),
        ("EXP-035", "EXP-035_triangulation_ba.py"))}
    base_targets, extra_rel, integ_paths = build_integrity_targets_059()
    snap_before = snapshot_targets(integ_paths)
    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 118)
    log("EXP-059: BA local uncertainty / Schur complement + rotation-center decoupled fusion probe (ETs)")
    log(f"started UTC: {started_utc} | prereg sha256={prereg_sha_start}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} scipy={scipy.__version__} cv2={cv2.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} cv2={cv2.getNumThreads()} | refs: " +
        " ".join(f"{k}={v[:12]}.." for k, v in ref_hashes.items()))
    log("=" * 118)

    res = {
        "meta": {"experiment_id": "EXP-059", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start, "started_utc": started_utc,
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "scipy": scipy.__version__, "cv2": cv2.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                 "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": ref_hashes, "pre_registration_file": os.path.basename(OUT_PREREG),
                 "pre_registration_sha256": prereg_sha_start, "pre_registration": prereg},
        "sanity": {}, "baseline": {}, "sbw_reproduction": {}, "part_a_uncertainty": {}, "uncertainty_tables": {},
        "part_a_correlations": {}, "part_a_hypothesis_flags": {},
        "part_b_alignment": {}, "rot_transfer_preba": {}, "B1_fixedR": {}, "B2_jointR": {},
        "gates": {}, "criteria": {}, "comparisons": {}, "horn_diagnostics": {}, "per_camera_tables": {},
        "runs_summary": [], "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity (EXP-033/037/036 reused read-only) + rotation alignment unit test")
    t0 = time.perf_counter()
    unit_or = M37.orientation_unit_test_037()
    formula = M37.M.pycolmap_simple_radial_validation()
    syn_rad = M37.M.synthetic_radial_ba_sanity()
    equiv = M37.M.pinhole_model_equivalence_check()
    rot_ut = rot_alignment_unit_test_059()
    static_ok = bool(unit_or["passed"] and formula["passed"] and syn_rad["passed"] and equiv["passed"] and rot_ut["passed"])
    res["sanity"] = {"orientation_h5_unit_test": unit_or, "simple_radial_pycolmap_validation": formula,
                     "synthetic_radial_ba_reuse": syn_rad, "radial_model_pinhole_equivalence_reuse": equiv,
                     "rotation_alignment_synthetic_unit_test": rot_ut, "static_sanity_passed": static_ok}
    log(f"  orientation={unit_or['passed']} pycolmap RADIAL max_diff={formula['max_abs_diff_px']:.2e}px synthetic={syn_rad['passed']} pinhole_equiv={equiv['passed']} rot_align_ut={rot_ut['passed']} ({rot_ut['Q_err_deg']:.2e}deg) -> static_ok={static_ok}")
    timings["static_sanity_s"] = float(time.perf_counter() - t0)

    # ---------------- 1. load data, pipeline, archive refs, reproduce SBW_det ----------------
    log("\n[1] Baseline data load + primary RA/TA/pools + archived references + fresh SBW_det reproduction")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    nodes_by_comp_base = {int(c["component_id"]): list(c["nodes"]) for c in pipe["comp_records"]}
    all_nodes = []
    for cid in sorted(nodes_by_comp_base):
        all_nodes.extend(nodes_by_comp_base[cid])
    valid_names = set(all_nodes)
    scene_map_base = pipe["scene_map"]
    r48 = json.load(open(E48_JSON_PATH, "r", encoding="utf-8"))
    r49 = json.load(open(E49_JSON_PATH, "r", encoding="utf-8"))
    r51 = json.load(open(E51_JSON_PATH, "r", encoding="utf-8"))
    r57 = json.load(open(E57_JSON_PATH, "r", encoding="utf-8"))
    r58 = json.load(open(E58_JSON_PATH, "r", encoding="utf-8"))
    res["baseline"] = {
        "flow_reproduction": pipe["repro"], "flow_repro_ok": flow_repro_ok,
        "nodes_by_comp": {str(cid): nodes_by_comp_base[cid] for cid in sorted(nodes_by_comp_base)},
        "n_valid_nodes": len(all_nodes), "scene_map": scene_map_base,
        "Ksumm": base["Ksumm"],
        "archived_sha": {"SBW_det_csv": sha256_file(E48_CSV_PATH), "RadialK_det_csv": sha256_file(E58_CSV_PATH)},
    }
    log(f"  load: images={len(base['names'])} kps={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} nodes comp0={len(nodes_by_comp_base[0])} comp1={len(nodes_by_comp_base[1])} | flow_repro={flow_repro_ok} RA_med={pipe['repro']['ra_median_err_deg']:.4f}deg keep_edges={pipe['repro']['stage_c_keep_edges']}")
    log(f"  archived CSV sha: SBW_det={res['baseline']['archived_sha']['SBW_det_csv'][:16]}.. (expected {BASE_DET['sha'][:16]}..) RadialK_det={res['baseline']['archived_sha']['RadialK_det_csv'][:16]}.. (expected {BASE_RADIAL['sha'][:16]}..)")

    # fresh SBW_det: selection + pinhole jointR + S1-S3 + V2 + SBW + weighted S4
    t_prep0 = time.perf_counter()
    shared = M46.prepare_s3_046("baseline_top2000", None, base, pipe)
    t_prep = float(time.perf_counter() - t_prep0)
    t_s4 = time.perf_counter()
    states_sbw, ba_infos_sbw, per_comp_sbw_s, branch_sbw_s = M48.solve_branch_sbw_048(shared, base)
    t_branch = float(time.perf_counter() - t_s4)
    timings["sbw_prepare_s3_s"] = t_prep
    timings["sbw_s4_branch_s"] = t_branch
    log(f"  fresh SBW prepare S1-S3={t_prep:.2f}s | S4 branch={t_branch:.2f}s (per comp {per_comp_sbw_s})")

    # recompute frozen w_sbw from same S3 state and verify vs fresh sbw_diag
    pc_by_comp = {}
    w_sbw_by_comp = {}
    sbw_weight_meta = {}
    sbw_cov_ref = {}
    for cid in (0, 1):
        s3 = shared["s3_by_comp"][cid]
        pc = s3["pc"]
        nodes = s3["nodes"]
        w_sbw, meta = M48.make_sbw_weights_048(pc, s3["err_s3"], nodes, s3["w_v2"], s3["rw_v2"], s3["wd_s3_v2"])
        info = ba_infos_sbw[f"comp{cid}"]
        diag = info["sbw_diag"]
        da = max(abs(float(meta["alpha_per_camera"][nm]) - float(diag["alpha_per_camera"][nm])) for nm in nodes)
        dw = max(abs(float(meta["W_scaled_per_camera"][nm]) - float(diag["W_scaled_per_camera"][nm])) for nm in nodes)
        dWb = abs(float(meta["W_base_total"]) - float(diag["W_base_total"]))
        pc_by_comp[cid] = pc
        w_sbw_by_comp[cid] = w_sbw
        sbw_weight_meta[cid] = {"alpha_max_abs_diff_vs_fresh_sbw_diag": float(da),
                                "W_scaled_max_abs_diff_vs_fresh_sbw_diag": float(dw),
                                "W_base_total_diff": float(dWb),
                                "n_obs": int(len(w_sbw)), "n_tracks": int(len(pc["sel"])),
                                "w_min": float(w_sbw.min()), "w_max": float(w_sbw.max()), "w_mean": float(w_sbw.mean()),
                                "w_sha256": hashlib.sha256(np.asarray(w_sbw, dtype=np.float64).tobytes()).hexdigest(),
                                "alpha_per_camera": meta["alpha_per_camera"],
                                "W_scaled_per_camera": meta["W_scaled_per_camera"]}
        sbw_cov_ref[cid] = info["coverage_after"]
    log(f"  frozen w_sbw recompute check: max|dalpha|={max(v['alpha_max_abs_diff_vs_fresh_sbw_diag'] for v in sbw_weight_meta.values()):.2e} max|dW|={max(v['W_scaled_max_abs_diff_vs_fresh_sbw_diag'] for v in sbw_weight_meta.values()):.2e}")

    # fresh SBW_det eval + CSV + archive comparison
    t_ev = time.perf_counter()
    ev_sbw = M39.evaluate_states_039(base, scene_map_base, states_sbw, nodes_by_comp_base,
                                     "SBW_det_repro", os.path.join(EXP_DIR, SUBS["SBW_det_repro"]))
    summ_sbw = add_rot_rms_059(M56.summarize_ev_056(ev_sbw, nodes_by_comp_base))
    low_sbw = M56.low_support_summary_056(summ_sbw)
    csv_sbw = M56.verify_submission_csv_056(os.path.join(EXP_DIR, SUBS["SBW_det_repro"]), base["imc_metric"], base["names"], scene_map_base)
    sha_sbw_fresh = sha256_file(os.path.join(EXP_DIR, SUBS["SBW_det_repro"]))
    timings["sbw_eval_s"] = float(time.perf_counter() - t_ev)

    arch_sbw = r48["runs"]["SBW_det"]
    sbw_repro_checks = {}
    s4_nfev_fresh = {}
    s4_cost_fresh = {}
    s4_status_fresh = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        info = ba_infos_sbw[ck]
        stages = info["stages"]
        s4 = stages[-1]
        s4_nfev_fresh[ck] = int(s4["nfev"])
        s4_cost_fresh[ck] = float(info["cost_final_final_dataset_final_objective"])
        s4_status_fresh[ck] = int(s4["status"])
        arch_ba = arch_sbw["ba"][ck]
        sbw_repro_checks[ck] = {
            "stages": [{"stage": h["stage"], "nfev": int(h["nfev"]), "status": int(h["status"]),
                        "success": bool(h["success"]), "max_nfev": int(h["max_nfev"])} for h in stages],
            "all_stages_success": bool(all(h["success"] for h in stages)),
            "all_stages_status2_noncap": bool(all(int(h["status"]) == 2 and int(h["nfev"]) < int(h["max_nfev"]) for h in stages)),
            "s4_nfev_fresh": int(s4["nfev"]), "s4_nfev_archive": int(arch_ba["final_stage_nfev"]),
            "s4_nfev_match": bool(int(s4["nfev"]) == int(arch_ba["final_stage_nfev"]) == BASE_DET["s4_nfev"][ck]),
            "s4_cost_fresh": float(info["cost_final_final_dataset_final_objective"]),
            "s4_cost_archive": float(arch_ba["cost_final_final_dataset_final_objective"]),
            "s4_cost_abs_diff": float(abs(float(info["cost_final_final_dataset_final_objective"]) - float(arch_ba["cost_final_final_dataset_final_objective"]))),
            "s4_cost_rel_diff": float(abs(float(info["cost_final_final_dataset_final_objective"]) - float(arch_ba["cost_final_final_dataset_final_objective"])) / max(abs(float(arch_ba["cost_final_final_dataset_final_objective"])), 1e-30)),
            "jacobian_checks": info.get("jacobian_checks"),
            "f_final_stats_fresh": info["f_final_stats"], "f_final_stats_archive": arch_ba["f_final_stats"],
            "k_per_node_fresh": {nm: float(v) for nm, v in info["k_per_node"].items()},
            "f_ratio_per_node_fresh": {nm: float(v) for nm, v in info["f_ratio_per_node"].items()},
            "k_per_node_archive": {nm: float(v) for nm, v in arch_ba["k_per_node"].items()},
            "f_ratio_per_node_archive": {nm: float(v) for nm, v in arch_ba["f_ratio_per_node"].items()},
        }
    archive_summary = {k: arch_sbw[k] for k in ("metric_summary", "centers_summary", "rotation_global_median_deg", "per_camera")}
    sbw_repro = {
        "s4_nfev": s4_nfev_fresh, "s4_status": s4_status_fresh, "s4_cost": s4_cost_fresh,
        "checks_per_comp": sbw_repro_checks,
        "fresh_summary": {k: v for k, v in summ_sbw.items() if k != "per_camera"},
        "fresh_low_support": low_sbw,
        "fresh_csv_sha256": sha_sbw_fresh, "archive_csv_sha256": BASE_DET["sha"],
        "sha_match": bool(sha_sbw_fresh == BASE_DET["sha"]),
        "metric_match": bool(abs(summ_sbw["score_percent"] - BASE_DET["score"]) < 1e-6 and abs(summ_sbw["mAA_percent"] - BASE_DET["mAA"]) < 1e-6
                             and summ_sbw["A_over_52"] == BASE_DET["A"]),
        "rel_rms_diff": float(abs(summ_sbw["rel_rms"] - BASE_DET["rel_rms"])),
        "abs_rms_diff": float(abs(summ_sbw["abs_rms_m"] - BASE_DET["abs_rms"])),
        "rot_med_diff": float(abs(summ_sbw["rot_median_deg"] - BASE_DET["rot_med"])),
        "csv_verify": csv_sbw,
        "weight_recompute_vs_sbw_diag": sbw_weight_meta,
        "archive_summary": archive_summary,
    }
    # per-camera fresh vs archive cross-check
    pc_cross_max = {"abs": 0.0, "rel": 0.0, "rot": 0.0}
    for nm in all_nodes:
        a = summ_sbw["per_camera"][nm]; b = arch_sbw["per_camera"][nm]
        pc_cross_max["abs"] = max(pc_cross_max["abs"], abs(float(a["gt_abs_err_m"]) - float(b["gt_abs_err_m"])))
        pc_cross_max["rel"] = max(pc_cross_max["rel"], abs(float(a["gt_rel_err"]) - float(b["gt_rel_err"])))
        pc_cross_max["rot"] = max(pc_cross_max["rot"], abs(float(a["gt_rot_err_deg"]) - float(b["gt_rot_err_deg"])))
    sbw_repro["per_camera_crosscheck_max_abs_diff"] = pc_cross_max
    sbw_repro_ok = bool(
        flow_repro_ok and csv_sbw["passed"] and sbw_repro["sha_match"]
        and all(v["all_stages_success"] and v["all_stages_status2_noncap"] and v["s4_nfev_match"]
                and v["s4_cost_rel_diff"] <= 1e-5 for v in sbw_repro_checks.values())
        and sbw_repro["metric_match"] and sbw_repro["rel_rms_diff"] < 1e-6 and sbw_repro["abs_rms_diff"] < 1e-6
        and sbw_repro["rot_med_diff"] < 1e-6 and max(pc_cross_max.values()) < 1e-6
        and all(v["alpha_max_abs_diff_vs_fresh_sbw_diag"] < 1e-9 for v in sbw_weight_meta.values()))
    sbw_repro["sbw_repro_ok"] = sbw_repro_ok
    res["sbw_reproduction"] = sbw_repro
    log(f"  fresh SBW_det: S4 nfev={s4_nfev_fresh} status={s4_status_fresh} cost={ {k: round(v, 4) for k, v in s4_cost_fresh.items()} } | sha_match={sbw_repro['sha_match']} metric={summ_sbw['score_percent']:.4f}/{summ_sbw['mAA_percent']:.4f}/A{summ_sbw['A_over_52'][0]} relRMS={summ_sbw['rel_rms']*100:.4f}% rotMed={summ_sbw['rot_median_deg']:.4f}deg | pc_cross_max={pc_cross_max} -> sbw_repro_ok={sbw_repro_ok}")
    log(f"    SBW_det fresh: absMed={summ_sbw['abs_median_m']*1000:.3f}mm absRMS={summ_sbw['abs_rms_m']*1000:.3f}mm relMed={summ_sbw['rel_median']*100:.4f}% low6={low_sbw['low_support_6_mean_abs_mm']:.3f}mm all19={low_sbw['all19_mean_abs_mm']:.3f}mm")

    # ---------------- 2. Part A: Hessian / Schur / uncertainty ----------------
    log("\n[2] Part A: IRLS/GN Hessian + Schur complement + per-camera uncertainty / coupling / modes at SBW_det x*")
    t0 = time.perf_counter()
    unc_per_comp = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        pc = pc_by_comp[cid]
        nodes = list(pc["comp"]["nodes"])
        state = states_sbw[cid]
        w = w_sbw_by_comp[cid]
        r0_sq = float(shared["s3_by_comp"][cid]["r0_sq"])
        sqrt_w = np.sqrt(w)
        model = M40.build_model_040(PRIMARY_CFG, state, pc, pc["obs"], pc["f_nodes"], pc["comp"]["root_idx"],
                                    pc["gauge_fixed"], r0_sq, sqrt_w=sqrt_w)
        x_star = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
        C_chk, X_chk, R_chk, delta_chk, k_chk, f_chk, s_chk = model.unpack(x_star)
        repr_err = {"C": float(np.max(np.abs(C_chk - state["C"]))), "X": float(np.max(np.abs(X_chk - state["X"]))),
                    "R": float(np.max(np.abs(R_chk - state["R"]))), "k": float(np.max(np.abs(k_chk - state["k"]))),
                    "f": float(np.max(np.abs(f_chk - state["f"])))}
        fd = M37.directional_jacobian_check(model, x_star, seed=int(getattr(M37, "SEED", 20261222)) + 303, n_random=4)
        unc = analyze_hessian_schur_059(model, x_star, state, pc, w, nodes, r0_sq, tag=f"SBW_det_{ck}")
        unc["checks"]["fd_check"] = fd
        unc["checks"]["fd_max_rel_err"] = float(fd["max_rel_err"])
        unc["checks"]["fd_passed_strict_5e-8"] = bool(fd["max_rel_err"] <= FD_TOL)
        unc["checks"]["x_star_repr_max_abs_err"] = repr_err
        unc["checks"]["x_star_repr_ok"] = bool(max(repr_err.values()) < 1e-9)
        unc["checks"]["fresh_s4_cost_archive"] = float(BASE_DET["s4_cost"][ck])
        unc["checks"]["robust_cost_rel_diff_vs_fresh"] = float(abs(unc["checks"]["robust_cost"] - s4_cost_fresh[ck]) / max(abs(s4_cost_fresh[ck]), 1e-30))
        unc["checks"]["robust_cost_match_fresh"] = bool(unc["checks"]["robust_cost_rel_diff_vs_fresh"] <= 1e-5)
        unc["checks"]["hessian_checks_all_pass"] = bool(
            fd["max_rel_err"] <= FD_TOL and unc["checks"]["robust_cost_match_fresh"]
            and unc["checks"]["H_asym_rel"] <= 1e-12 and unc["checks"]["S_reconstruction_rel_frob"] <= 1e-8
            and unc["checks"]["S_positive_definite"] and unc["checks"]["S_inverse_consistency_rel_frob"] <= 1e-8
            and unc["checks"]["x_star_repr_ok"] and unc["checks"]["S_norm_diag_positive"]
            and unc["checks"]["r_eff_weight_check_max_abs"] < 1e-12)
        for nm, d in unc["per_camera"].items():
            d["component"] = int(cid)
        unc_per_comp[cid] = unc
        c = unc["checks"]
        log(f"  [{ck}] m={c['n_obs']} P={c['n_tracks']} n_params={c['n_params']} (cam {c['n_cam_params']}) dof={c['dof']} | FD={c['fd_max_rel_err']:.2e} cost={c['robust_cost']:.4f} (rel diff {c['robust_cost_rel_diff_vs_fresh']:.1e}) grad_inf={c['grad_inf']:.3e} H_asym_rel={c['H_asym_rel']:.1e} | point blocks direct/reg/sing={c['point_blocks_n_direct']}/{c['point_blocks_n_regularized']}/{c['point_blocks_n_singular']} cond min/med/max={c['point_blocks_cond_min']:.3g}/{c['point_blocks_cond_median']:.3g}/{c['point_blocks_cond_max']:.3g}")
        log(f"    Schur: recon_rel_frob={c['S_reconstruction_rel_frob']:.2e} S_asym_pre={c['S_asym_rel_before_sym']:.2e} lambda_min={c['S_lambda_min']:.4e} lambda_max={c['S_lambda_max']:.4e} PD={c['S_positive_definite']} cond_raw={c['S_cond_raw']:.3e} | S_norm lambda_min={c['S_norm_lambda_min']:.4e} lambda_max={c['S_norm_lambda_max']:.4e} cond_norm={c['S_norm_cond']:.3e} | sigma2_hat={c['sigma2_hat']:.4f} sigma={c['sigma_hat']:.4f} | w_rob[{c['w_rob_stats']['min']:.4f},{c['w_rob_stats']['max']:.4f}]")
        wm = unc["weakest_mode"]; sm = unc["strongest_mode"]
        log(f"    weakest mode: lambda={wm['eigenvalue']:.4e} type_frac={ {k: round(v, 3) for k, v in wm['type_fractions'].items()} } top_cam={[(x['camera'].replace('.png',''), round(x['loading_u2'],3)) for x in wm['top_cameras_u2'][:4]]}")
        log(f"    strongest mode: lambda={sm['eigenvalue']:.4e} type_frac={ {k: round(v, 3) for k, v in sm['type_fractions'].items()} } top_cam={[(x['camera'].replace('.png',''), round(x['loading_u2'],3)) for x in sm['top_cameras_u2'][:4]]}")
        log(f"    block cond (S_norm): center={unc['block_conditions_S_norm']['center']['cond']:.3e} rot={unc['block_conditions_S_norm']['rotation']['cond']:.3e} intr_sqc={unc['block_conditions_S_norm']['intrinsics_sqc']['cond']:.3e}")
        for pair in ("center_rotation", "center_intrinsics", "rotation_intrinsics"):
            gp = unc["global_coupling"][pair]
            log(f"    global coupling {pair}: frob_rms={gp['frob_rms']:.4f} max|corr|={gp['max_abs_corr']:.4f} max_canon={gp['max_canonical']:.4f} MI_proxy={gp['mi_proxy']:.4f} (dims {gp['dA']}x{gp['dB']})")
    timings["part_a_hessian_schur_s"] = float(time.perf_counter() - t0)
    res["part_a_uncertainty"] = {"per_component": {f"comp{cid}": unc_per_comp[cid] for cid in (0, 1)}}

    # ---------------- 3. Part A correlations with spread / GT error / obs / intrinsics spread ----------------
    log("\n[3] Part A: predicted uncertainty vs 5-seed spread / GT errors / obs support / seed f,k spread")
    t0 = time.perf_counter()
    spread_arch = r49["spread"]["sbw_5seed_per_camera"]
    # 5-seed f/k spread from archived SBW runs
    seed_runs = {}
    for sd in SEEDS5:
        seed_runs[sd] = r48["runs"][f"SBW_seed{sd}"] if sd in (101, 202, 303) else r49["runs"][f"SBW_seed{sd}"]
    seed_fk = {}
    for nm in all_nodes:
        cid = 0 if nm in nodes_by_comp_base[0] else 1
        ck = f"comp{cid}"
        f0 = float(base["Kinfo"][nm]["f"])
        fs = [float(seed_runs[sd]["ba"][ck]["f_ratio_per_node"][nm]) * f0 for sd in SEEDS5]
        ks = [float(seed_runs[sd]["ba"][ck]["k_per_node"][nm]) for sd in SEEDS5]
        seed_fk[nm] = {"seed_f_std_px": float(np.std(fs, ddof=0)), "seed_k_std": float(np.std(ks, ddof=0)),
                       "seed_f_mean_px": float(np.mean(fs)), "seed_k_mean": float(np.mean(ks))}
    unc_rows = []
    for cid in (0, 1):
        ck = f"comp{cid}"
        for nm in nodes_by_comp_base[cid]:
            ud = unc_per_comp[cid]["per_camera"][nm]
            arch = arch_sbw["per_camera"][nm]
            sp = spread_arch[nm]
            wm = sbw_weight_meta[cid]
            row = {
                "component": int(cid), "camera": nm, "in_low_support_6": bool(nm in LOW_SUPPORT_6),
                "n_obs": int(arch["n_obs"]), "alpha": float(arch["alpha"]), "W_scaled": float(arch["W_scaled"]),
                "gt_abs_mm": float(arch["gt_abs_err_m"]) * 1000.0, "gt_rel_pct": float(arch["gt_rel_err"]) * 100.0,
                "gt_rot_deg": float(arch["gt_rot_err_deg"]),
                "spread_center_mm": float(sp["center_spread_rms_mm"]),
                "spread_center_rel_pct": float(sp["center_spread_rel_pct"]),
                "spread_rot_deg": float(sp["rot_spread_rms_deg"]),
                **seed_fk[nm],
                "pred_center_rel_trace_sqrt_mm": ud["relative_center"]["sqrt_trace_mm"],
                "pred_center_rel_maxeig_sqrt_mm": ud["relative_center"]["sqrt_max_eig_mm"],
                "pred_rot_rel_trace_sqrt_deg": ud["relative_rotation"]["sqrt_trace_deg"],
                "pred_rot_rel_maxeig_sqrt_deg": ud["relative_rotation"]["sqrt_max_eig_deg"],
                "pred_center_fixed_trace_sqrt_mm": ud["fixed_gauge_center"]["sqrt_trace_mm"],
                "pred_center_fixed_maxeig_sqrt_mm": ud["fixed_gauge_center"]["sqrt_max_eig_mm"],
                "pred_rot_fixed_trace_sqrt_deg": ud["fixed_gauge_rotation"]["sqrt_trace_deg"],
                "pred_rot_fixed_maxeig_sqrt_deg": ud["fixed_gauge_rotation"]["sqrt_max_eig_deg"],
                "n_free_center_coords": ud["n_free_center_coords"], "n_free_rot_coords": ud["n_free_rot_coords"],
                "std_s": ud["intrinsics"]["std_s"], "std_q": ud["intrinsics"]["std_q"],
                "std_f_px": ud["intrinsics"]["std_f_px"], "std_k": ud["intrinsics"]["std_k"],
                "corr_fk": ud["intrinsics"]["corr_fk"], "corr_sq": ud["intrinsics"]["corr_sq"],
                "f_px_det": ud["intrinsics"]["f_px"], "k_det": ud["intrinsics"]["k"],
            }
            for pair in ("center_rotation", "center_intrinsics", "rotation_intrinsics"):
                cp = ud["coupling"][pair]
                row[f"{pair}_frob_rms"] = cp["frob_rms"]
                row[f"{pair}_max_abs_corr"] = cp["max_abs_corr"]
                row[f"{pair}_max_canonical"] = cp["max_canonical"]
                row[f"{pair}_mi_proxy"] = cp["mi_proxy"]
            unc_rows.append(row)
    # correlations
    pairs = [tuple(p) for p in prereg["fixed_design"]["part_A_uncertainty"]["correlation_pairs"]]
    scopes = {"pooled19": unc_rows,
              "comp0": [r for r in unc_rows if r["component"] == 0],
              "comp1": [r for r in unc_rows if r["component"] == 1]}
    corr_rows = []
    corr_store = {}
    for scname, rows in scopes.items():
        xs = {k: [r[k] for r in rows] for k in rows[0].keys() if k not in ("camera", "in_low_support_6")}
        if "gt_rot_deg" in rows[0]:
            xs["gt_rot_err_deg"] = [r["gt_rot_deg"] for r in rows]
        corr_store[scname] = {}
        for xk, yk in pairs:
            cs = safe_corr(xs[xk], xs[yk])
            corr_store[scname][f"{xk}__vs__{yk}"] = cs
            corr_rows.append({"scope": scname, "x": xk, "y": yk, **cs})
    def _rho(sc, xk, yk):
        return corr_store[sc][f"{xk}__vs__{yk}"]["spearman_rho"]
    pr = "pooled19"
    flags = {
        "HA1_center_spread_positive": bool((_rho(pr, "pred_center_rel_trace_sqrt_mm", "spread_center_mm") or 0.0) > 0),
        "HA2_center_error_positive": bool((_rho(pr, "pred_center_rel_trace_sqrt_mm", "gt_abs_mm") or 0.0) > 0),
        "HA3_rot_spread_positive": bool((_rho(pr, "pred_rot_rel_trace_sqrt_deg", "spread_rot_deg") or 0.0) > 0),
        "HA4_rot_error_positive": bool((_rho(pr, "pred_rot_rel_trace_sqrt_deg", "gt_rot_err_deg") or 0.0) > 0),
        "HA5_obs_negative": bool((_rho(pr, "pred_center_rel_trace_sqrt_mm", "n_obs") or 0.0) < 0
                                 and (_rho(pr, "pred_rot_rel_trace_sqrt_deg", "n_obs") or 0.0) < 0),
        "HA_intrinsics_seed_spread_positive": bool((_rho(pr, "std_f_px", "seed_f_std_px") or 0.0) > 0
                                                   and (_rho(pr, "std_k", "seed_k_std") or 0.0) > 0),
        "values_pooled19": {
            "center_spread_rho": _rho(pr, "pred_center_rel_trace_sqrt_mm", "spread_center_mm"),
            "center_error_rho": _rho(pr, "pred_center_rel_trace_sqrt_mm", "gt_abs_mm"),
            "center_obs_rho": _rho(pr, "pred_center_rel_trace_sqrt_mm", "n_obs"),
            "rot_spread_rho": _rho(pr, "pred_rot_rel_trace_sqrt_deg", "spread_rot_deg"),
            "rot_error_rho": _rho(pr, "pred_rot_rel_trace_sqrt_deg", "gt_rot_err_deg"),
            "rot_obs_rho": _rho(pr, "pred_rot_rel_trace_sqrt_deg", "n_obs"),
            "f_seed_spread_rho": _rho(pr, "std_f_px", "seed_f_std_px"),
            "k_seed_spread_rho": _rho(pr, "std_k", "seed_k_std"),
        },
    }
    res["part_a_correlations"] = {"correlations": corr_store, "rows": corr_rows,
                                  "definition": "Spearman/Pearson two-sided; scopes pooled19/comp0/comp1"}
    res["part_a_hypothesis_flags"] = flags
    log(f"  pooled19 Spearman: predC vs spreadC={flags['values_pooled19']['center_spread_rho']:.3f}, vs GTabs={flags['values_pooled19']['center_error_rho']:.3f}, vs obs={flags['values_pooled19']['center_obs_rho']:.3f} | predR vs spreadR={flags['values_pooled19']['rot_spread_rho']:.3f}, vs GTrot={flags['values_pooled19']['rot_error_rho']:.3f}, vs obs={flags['values_pooled19']['rot_obs_rho']:.3f} | std_f vs seedF={flags['values_pooled19']['f_seed_spread_rho']:.3f}, std_k vs seedK={flags['values_pooled19']['k_seed_spread_rho']:.3f}")
    log(f"  flags: HA1={flags['HA1_center_spread_positive']} HA2={flags['HA2_center_error_positive']} HA3={flags['HA3_rot_spread_positive']} HA4={flags['HA4_rot_error_positive']} HA5={flags['HA5_center_obs_negative'] if 'HA5_center_obs_negative' in flags else flags['HA5_obs_negative']} HA_intr={flags['HA_intrinsics_seed_spread_positive']}")
    timings["part_a_correlations_s"] = float(time.perf_counter() - t0)

    # ---------------- 4. Part B: radial rotation alignment + hybrid preBA + B1 + B2 ----------------
    log("\n[4] Part B: RadialK rotation recovery + GT-free Kabsch world alignment + RotTransfer preBA")
    t0 = time.perf_counter()
    radial_poses = r58["runs"]["RadialKReinit_det"]["poses_final"]
    csv_centers_rad, csv_rots_rad = M56.read_poses_from_csv_056(E58_CSV_PATH, base["imc_metric"], valid_names)
    csv_rad_diff = 0.0
    for nm in all_nodes:
        Rj = np.asarray(radial_poses[nm]["R"], dtype=np.float64)
        csv_rad_diff = max(csv_rad_diff, float(np.max(np.abs(Rj - csv_rots_rad[nm]))))
    Q_by_comp = {}
    R_aligned_by_comp = {}
    alignment_info = {}
    hybrid_states = {}
    for cid in (0, 1):
        nodes = nodes_by_comp_base[cid]
        R_sbw_list = [states_sbw[cid]["R"][i] for i in range(len(nodes))]
        R_rad_list = [np.asarray(radial_poses[nm]["R"], dtype=np.float64) for nm in nodes]
        Q, qinfo = solve_world_rotation_kabsch(R_sbw_list, R_rad_list)
        R_al = [E33.project_so3(Rr @ Q.T) for Rr in R_rad_list]
        diff_sbw = [stable_geodesic_deg(Ra, Rs) for Ra, Rs in zip(R_al, R_sbw_list)]
        # relative rotation preservation check (proper gauge-invariant relative rotation R_i R_j^T, cam j -> cam i)
        rel_pres = 0.0
        world_frame_diff = 0.0
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                A0 = R_rad_list[i] @ R_rad_list[j].T
                A1 = R_al[i] @ R_al[j].T
                rel_pres = max(rel_pres, float(np.max(np.abs(A0 - A1))))
                B0 = R_rad_list[i].T @ R_rad_list[j]
                B1 = R_al[i].T @ R_al[j]
                world_frame_diff = max(world_frame_diff, float(np.max(np.abs(B0 - B1))))
        nonzero = [(i, j) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if
                   abs(float(np.trace(R_sbw_list[i].T @ R_sbw_list[j])) - 3.0) > 1e-6]
        rel_sbw_pres = 0.0
        for i, j in nonzero:
            rel_sbw_pres = max(rel_sbw_pres, stable_geodesic_deg(R_al[i] @ R_al[j].T, R_sbw_list[i] @ R_sbw_list[j].T))
        Q_by_comp[cid] = Q
        R_aligned_by_comp[cid] = R_al
        alignment_info[f"comp{cid}"] = {
            "kabsch": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in qinfo.items()},
            "Q": Q.tolist(),
            "det_Q": float(np.linalg.det(Q)), "Q_orthogonality_err": float(np.max(np.abs(Q.T @ Q - np.eye(3)))),
            "aligned_vs_sbw_geodesic_deg": {"median": float(np.median(diff_sbw)), "max": float(np.max(diff_sbw)),
                                            "per_camera": {nodes[i]: float(diff_sbw[i]) for i in range(len(nodes))}},
            "relative_rotation_preservation_RiRjT_max_abs": float(rel_pres),
            "world_frame_RiTRj_diff_max_abs_gauge_dependent": float(world_frame_diff),
            "relative_rotation_preservation_max_abs": float(rel_pres),
            "aligned_vs_sbw_rel_rot_geodesic_max_deg": float(rel_sbw_pres),
        }
        hybrid_states[cid] = {"C": states_sbw[cid]["C"].copy(), "R": np.stack(R_al, axis=0),
                              "X": states_sbw[cid]["X"].copy(), "k": states_sbw[cid]["k"].copy(),
                              "f": states_sbw[cid]["f"].copy()}
    res["part_b_alignment"] = {"radial_source": "EXP-058_results.json runs.RadialKReinit_det.poses_final + CSV cross-check",
                               "radial_csv_rotation_max_abs_diff": float(csv_rad_diff),
                               "archived_radial_summary": {k: v for k, v in archived_summary_059(r58["runs"]["RadialKReinit_det"]).items() if k not in ("per_camera", "per_gt_scene")},
                               "alignment": alignment_info,
                               "synthetic_unit_test": rot_ut}
    for cid in (0, 1):
        al = alignment_info[f"comp{cid}"]
        log(f"  comp{cid} align: det(Q)={al['det_Q']:.6f} ortho_err={al['Q_orthogonality_err']:.1e} | aligned-vs-SBW geodesic med/max={al['aligned_vs_sbw_geodesic_deg']['median']:.4f}/{al['aligned_vs_sbw_geodesic_deg']['max']:.4f}deg | rel-rot (RiRjT) preservation max={al['relative_rotation_preservation_RiRjT_max_abs']:.2e} | rel-rot vs SBW max={al['aligned_vs_sbw_rel_rot_geodesic_max_deg']:.4f}deg")

    # preBA diagnostics + evaluation (GT eval only, diagnostic)
    preba_recs = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        pc = pc_by_comp[cid]
        state = hybrid_states[cid]
        w = w_sbw_by_comp[cid]
        r0_sq = float(shared["s3_by_comp"][cid]["r0_sq"])
        sqrt_w = np.sqrt(w)
        model = M40.build_model_040(PRIMARY_CFG, state, pc, pc["obs"], pc["f_nodes"], pc["comp"]["root_idx"],
                                    pc["gauge_fixed"], r0_sq, sqrt_w=sqrt_w)
        x0 = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
        fd = M37.directional_jacobian_check(model, x0, seed=int(getattr(M37, "SEED", 20261222)) + 303, n_random=4)
        r_eff0 = model.residual(x0)
        cost0 = float(E33.robust_cost_soft_l1(r_eff0, 4.0))
        err0, z0 = model.obs_errors_px(x0)
        stats_u = E35.reproj_stats(err0, pc["obs"][0], len(pc["sel"]))
        stats_w = E35.reproj_stats(err0 * sqrt_w, pc["obs"][0], len(pc["sel"]))
        g, a, gval = pc["gauge_fixed"]
        root = int(pc["comp"]["root_idx"])
        preba_recs[f"comp{cid}"] = {
            "weighted_robust_cost_fs4": cost0,
            "obs_unweighted": stats_u["obs"], "track_unweighted": stats_u["track_rms"],
            "obs_weighted": stats_w["obs"], "track_weighted": stats_w["track_rms"],
            "min_depth": float(np.min(z0)), "n_nonpositive_depth": int(np.sum(z0 <= 1e-9)),
            "k_min": float(np.min(state["k"])), "k_max": float(np.max(state["k"])),
            "f_ratio_min": float(np.min(state["f"] / pc["f_nodes"])), "f_ratio_max": float(np.max(state["f"] / pc["f_nodes"])),
            "root_center_max_abs": float(np.max(np.abs(state["C"][root]))),
            "gauge_coord_abs_err": float(abs(state["C"][g, a] - gval)),
            "root_rotation_vs_aligned_deg": float(stable_geodesic_deg(state["R"][root], R_aligned_by_comp[cid][root])),
            "fd_check": fd, "fd_passed_strict_5e-8": bool(fd["max_rel_err"] <= FD_TOL),
        }
    t_pre_eval = time.perf_counter()
    ev_pre = M39.evaluate_states_039(base, scene_map_base, hybrid_states, nodes_by_comp_base,
                                     "RotTransfer_preBA", os.path.join(EXP_DIR, SUBS["RotTransfer_preBA"]))
    summ_pre = add_rot_rms_059(M56.summarize_ev_056(ev_pre, nodes_by_comp_base))
    low_pre = M56.low_support_summary_056(summ_pre)
    csv_pre = M56.verify_submission_csv_056(os.path.join(EXP_DIR, SUBS["RotTransfer_preBA"]), base["imc_metric"], base["names"], scene_map_base)
    sha_pre = sha256_file(os.path.join(EXP_DIR, SUBS["RotTransfer_preBA"]))
    res["rot_transfer_preba"] = {
        "per_component": preba_recs,
        "summary": {k: v for k, v in summ_pre.items() if k != "per_camera"},
        "low_support": low_pre, "csv_verify": csv_pre, "submission_file": SUBS["RotTransfer_preBA"], "submission_sha256": sha_pre,
        "note": "pre-BA initialization diagnostic only (C/X/k/f are SBW_det, R is aligned RadialK); not a candidate result",
    }
    log(f"  RotTransfer preBA: score={summ_pre['score_percent']:.4f}% mAA={summ_pre['mAA_percent']:.4f}% A={summ_pre['A_over_52'][0]} | absMed={summ_pre['abs_median_m']*1000:.3f}mm relRMS={summ_pre['rel_rms']*100:.4f}% rotMed={summ_pre['rot_median_deg']:.4f}deg | low6={low_pre['low_support_6_mean_abs_mm']:.3f}mm | csv_verify={csv_pre['passed']}")
    for cid in (0, 1):
        pr = preba_recs[f"comp{cid}"]
        log(f"    comp{cid} preBA: wObsRMS={pr['obs_weighted']['rms_px']:.4f}px unwObsRMS={pr['obs_unweighted']['rms_px']:.4f}px median={pr['obs_unweighted']['median_px']:.4f}px max={pr['obs_unweighted']['max_px']:.2f}px | minDepth={pr['min_depth']:.4f} nonposDepth={pr['n_nonpositive_depth']} | cost={pr['weighted_robust_cost_fs4']:.3f} | FD={pr['fd_check']['max_rel_err']:.2e} | k[{pr['k_min']:+.5f},{pr['k_max']:+.5f}] f/f0[{pr['f_ratio_min']:.5f},{pr['f_ratio_max']:.5f}]")
    timings["part_b_alignment_preba_s"] = float(time.perf_counter() - t0)

    # ---------------- B1 fixed-rotation weighted S4 ----------------
    log("\n[5] B1 fixed-rotation weighted S4 (R=R_aligned fixed; free centers+points+f/k; frozen SBW weights; cap 4800)")
    t0 = time.perf_counter()
    b1_recs = {}
    b1_states = {}
    for cid in (0, 1):
        pc = pc_by_comp[cid]
        w = w_sbw_by_comp[cid]
        r0_sq = float(shared["s3_by_comp"][cid]["r0_sq"])
        rec, st_new, model, x_base, x_new = solve_weighted_custom_059(
            "S4_B1_fixedR_weighted_SBW", pc, hybrid_states[cid], w, r0_sq, S4_CAP, joint=False, trace_on=True)
        b1_recs[f"comp{cid}"] = rec
        b1_states[cid] = st_new
        log(f"  B1 comp{cid}: nfev={rec['nfev']}/{rec['max_nfev']} status={rec['status']} success={rec['success']} cost {rec['robust_cost_before']:.3f}->{rec['robust_cost_after']:.3f} ({rec['time_s']:.2f}s) | FD={rec['jacobian_check']['max_rel_err']:.2e} | wObsRMS {rec['weighted_obs_rms_before_px']:.4f}->{rec['weighted_obs_rms_after_px']:.4f}px unwObsRMS {rec['obs_rms_before_px']:.4f}->{rec['obs_rms_after_px']:.4f}px | minDepth={rec['min_depth_after']:.4f} | rot_fixed_max={rec['rotation_change_vs_init_deg']['max']:.2e}deg | gauge(rootC={rec['root_center_max_abs']:.1e},gauge={rec['gauge_coord_abs_err']:.1e},rootR={rec['root_rotation_change_stable_deg']:.2e}) | k[{rec['k_min']:+.5f},{rec['k_max']:+.5f}] f/f0[{rec['f_ratio_min']:.5f},{rec['f_ratio_max']:.5f}]")
    t_b1_eval = time.perf_counter()
    ev_b1 = M39.evaluate_states_039(base, scene_map_base, b1_states, nodes_by_comp_base,
                                    "B1_fixedR", os.path.join(EXP_DIR, SUBS["B1_fixedR"]))
    summ_b1 = add_rot_rms_059(M56.summarize_ev_056(ev_b1, nodes_by_comp_base))
    low_b1 = M56.low_support_summary_056(summ_b1)
    csv_b1 = M56.verify_submission_csv_056(os.path.join(EXP_DIR, SUBS["B1_fixedR"]), base["imc_metric"], base["names"], scene_map_base)
    sha_b1 = sha256_file(os.path.join(EXP_DIR, SUBS["B1_fixedR"]))
    gate_b1 = gate_stage_059("B1_fixedR", b1_recs, summ_b1, csv_b1, pc_by_comp, w_sbw_by_comp,
                             nodes_by_comp_base, sbw_cov_ref, R_aligned_by_comp)
    crit_b1 = stage_criteria_059("B1_fixedR", gate_b1["gate_ok"], summ_b1)
    timings["B1_fixedR_s"] = float(time.perf_counter() - t0)
    timings["B1_solve_s"] = float(t_b1_eval - t0)
    res["B1_fixedR"] = {
        "records": b1_recs, "summary": {k: v for k, v in summ_b1.items() if k != "per_camera"},
        "low_support": low_b1, "csv_verify": csv_b1, "gate": gate_b1, "criteria": crit_b1,
        "submission_file": SUBS["B1_fixedR"], "submission_sha256": sha_b1,
        "rot_preserved_check": {
            "max_rotation_change_vs_aligned_deg": max(float(b1_recs[f"comp{cid}"]["rotation_change_vs_init_deg"]["max"]) for cid in (0, 1)),
            "rot_med_fresh": float(summ_b1["rot_median_deg"]),
            "rot_med_archived_radial": float(BASE_RADIAL["rot_med"]),
            "rot_med_abs_diff_vs_radial": float(abs(summ_b1["rot_median_deg"] - BASE_RADIAL["rot_med"])),
        },
    }
    log(f"  B1 eval: score={summ_b1['score_percent']:.4f}% mAA={summ_b1['mAA_percent']:.4f}% cluster={summ_b1['clusterness_percent']:.1f}% A={summ_b1['A_over_52'][0]}/{summ_b1['A_over_52'][1]} | absMed={summ_b1['abs_median_m']*1000:.3f}mm absRMS={summ_b1['abs_rms_m']*1000:.3f}mm relMed={summ_b1['rel_median']*100:.4f}% relRMS={summ_b1['rel_rms']*100:.4f}% rotMed={summ_b1['rot_median_deg']:.4f}deg (radial {BASE_RADIAL['rot_med']:.4f}, diff {res['B1_fixedR']['rot_preserved_check']['rot_med_abs_diff_vs_radial']:.2e}) | low6={low_b1['low_support_6_mean_abs_mm']:.3f}mm all19={low_b1['all19_mean_abs_mm']:.3f}mm | gate={gate_b1['gate_ok']} reasons={gate_b1['reasons']} | verdict={crit_b1['verdict']} | csv_verify={csv_b1['passed']}")

    # ---------------- B2 unfrozen joint weighted S4 from B1 ----------------
    log("\n[6] B2 joint refinement from B1 final state (release all non-root rotations; same frozen SBW weights/loss/solver/cap 4800)")
    t0 = time.perf_counter()
    b2_recs = {}
    b2_states = {}
    for cid in (0, 1):
        pc = pc_by_comp[cid]
        w = w_sbw_by_comp[cid]
        r0_sq = float(shared["s3_by_comp"][cid]["r0_sq"])
        state_init = {"C": b1_states[cid]["C"].copy(), "R": b1_states[cid]["R"].copy(),
                      "X": b1_states[cid]["X"].copy(), "k": b1_states[cid]["k"].copy(),
                      "f": b1_states[cid]["f"].copy()}
        rec, st_new, model, x_base, x_new = solve_weighted_custom_059(
            "S4_B2_jointR_weighted_SBW", pc, state_init, w, r0_sq, S4_CAP, joint=True, trace_on=True)
        # rotation changes vs B1 = init; also vs SBW rotations
        nodes = nodes_by_comp_base[cid]
        rec["rotation_change_vs_B1_deg"] = dict(rec["rotation_change_vs_init_deg"])
        rot_vs_sbw = [stable_geodesic_deg(st_new["R"][i], states_sbw[cid]["R"][i]) for i in range(len(nodes))]
        rec["rotation_change_vs_SBW_deg"] = {"median": float(np.median(rot_vs_sbw)), "max": float(np.max(rot_vs_sbw)),
                                             "per_camera": {nodes[i]: float(rot_vs_sbw[i]) for i in range(len(nodes))}}
        center_vs_sbw = np.linalg.norm(st_new["C"] - states_sbw[cid]["C"], axis=1)
        rec["center_change_vs_SBW_mm"] = {"median": float(np.median(center_vs_sbw) * 1000.0),
                                          "max": float(np.max(center_vs_sbw) * 1000.0),
                                          "per_camera": {nodes[i]: float(center_vs_sbw[i] * 1000.0) for i in range(len(nodes))}}
        center_vs_b1 = np.linalg.norm(st_new["C"] - b1_states[cid]["C"], axis=1)
        rec["center_change_vs_B1_mm"] = {"median": float(np.median(center_vs_b1) * 1000.0),
                                         "max": float(np.max(center_vs_b1) * 1000.0)}
        b2_recs[f"comp{cid}"] = rec
        b2_states[cid] = st_new
        log(f"  B2 comp{cid}: nfev={rec['nfev']}/{rec['max_nfev']} status={rec['status']} success={rec['success']} cost {rec['robust_cost_before']:.3f}->{rec['robust_cost_after']:.3f} ({rec['time_s']:.2f}s) | FD={rec['jacobian_check']['max_rel_err']:.2e} | wObsRMS {rec['weighted_obs_rms_before_px']:.4f}->{rec['weighted_obs_rms_after_px']:.4f}px unwObsRMS {rec['obs_rms_before_px']:.4f}->{rec['obs_rms_after_px']:.4f}px | minDepth={rec['min_depth_after']:.4f} | rot_vs_B1 med/max={rec['rotation_change_vs_init_deg']['nonroot_median']:.4f}/{rec['rotation_change_vs_init_deg']['nonroot_max']:.4f}deg rot_vs_SBW med/max={rec['rotation_change_vs_SBW_deg']['median']:.4f}/{rec['rotation_change_vs_SBW_deg']['max']:.4f}deg | gauge(rootC={rec['root_center_max_abs']:.1e},gauge={rec['gauge_coord_abs_err']:.1e},rootR={rec['root_rotation_change_stable_deg']:.2e}) | k[{rec['k_min']:+.5f},{rec['k_max']:+.5f}] f/f0[{rec['f_ratio_min']:.5f},{rec['f_ratio_max']:.5f}]")
    t_b2_eval = time.perf_counter()
    ev_b2 = M39.evaluate_states_039(base, scene_map_base, b2_states, nodes_by_comp_base,
                                    "B2_jointR", os.path.join(EXP_DIR, SUBS["B2_jointR"]))
    summ_b2 = add_rot_rms_059(M56.summarize_ev_056(ev_b2, nodes_by_comp_base))
    low_b2 = M56.low_support_summary_056(summ_b2)
    csv_b2 = M56.verify_submission_csv_056(os.path.join(EXP_DIR, SUBS["B2_jointR"]), base["imc_metric"], base["names"], scene_map_base)
    sha_b2 = sha256_file(os.path.join(EXP_DIR, SUBS["B2_jointR"]))
    gate_b2 = gate_stage_059("B2_jointR", b2_recs, summ_b2, csv_b2, pc_by_comp, w_sbw_by_comp,
                             nodes_by_comp_base, sbw_cov_ref, None)
    crit_b2 = stage_criteria_059("B2_jointR", gate_b2["gate_ok"], summ_b2)
    timings["B2_jointR_s"] = float(time.perf_counter() - t0)
    timings["B2_solve_s"] = float(t_b2_eval - t0)
    res["B2_jointR"] = {
        "records": b2_recs, "summary": {k: v for k, v in summ_b2.items() if k != "per_camera"},
        "low_support": low_b2, "csv_verify": csv_b2, "gate": gate_b2, "criteria": crit_b2,
        "submission_file": SUBS["B2_jointR"], "submission_sha256": sha_b2,
    }
    log(f"  B2 eval: score={summ_b2['score_percent']:.4f}% mAA={summ_b2['mAA_percent']:.4f}% cluster={summ_b2['clusterness_percent']:.1f}% A={summ_b2['A_over_52'][0]}/{summ_b2['A_over_52'][1]} | absMed={summ_b2['abs_median_m']*1000:.3f}mm absRMS={summ_b2['abs_rms_m']*1000:.3f}mm relMed={summ_b2['rel_median']*100:.4f}% relRMS={summ_b2['rel_rms']*100:.4f}% rotMed={summ_b2['rot_median_deg']:.4f}deg | low6={low_b2['low_support_6_mean_abs_mm']:.3f}mm all19={low_b2['all19_mean_abs_mm']:.3f}mm | gate={gate_b2['gate_ok']} reasons={gate_b2['reasons']} | verdict={crit_b2['verdict']} | csv_verify={csv_b2['passed']}")

    # ---------------- 5. per-camera tables, comparisons, Horn diagnostics ----------------
    log("\n[7] Per-camera tables, comparisons vs SBW/RadialK/Direct/COLMAP, Horn diagnostics")
    t0 = time.perf_counter()
    rad_arch = r58["runs"]["RadialKReinit_det"]
    rad_summ = archived_summary_059(rad_arch)
    # per-camera table for SBW/RadialK/preBA/B1/B2
    per_cam_table = {}
    for nm in all_nodes:
        cid = 0 if nm in nodes_by_comp_base[0] else 1
        arch = arch_sbw["per_camera"][nm]
        ent = {
            "component": int(cid), "in_low_support_6": bool(nm in LOW_SUPPORT_6),
            "n_obs": int(arch["n_obs"]), "alpha": float(arch["alpha"]),
            "sbw_arch": {"abs_mm": float(arch["gt_abs_err_m"]) * 1000.0, "rel_pct": float(arch["gt_rel_err"]) * 100.0,
                         "rot_deg": float(arch["gt_rot_err_deg"])},
            "radial_arch": {"abs_mm": float(rad_arch["per_camera"][nm]["gt_abs_err_m"]) * 1000.0,
                            "rel_pct": float(rad_arch["per_camera"][nm]["gt_rel_err"]) * 100.0,
                            "rot_deg": float(rad_arch["per_camera"][nm]["gt_rot_err_deg"])},
        }
        for key, sm in (("sbw_fresh", summ_sbw), ("preBA", summ_pre), ("B1", summ_b1), ("B2", summ_b2)):
            pcam = sm["per_camera"][nm]
            ent[key] = {"abs_mm": float(pcam["gt_abs_err_m"]) * 1000.0, "rel_pct": float(pcam["gt_rel_err"]) * 100.0,
                        "rot_deg": float(pcam["gt_rot_err_deg"])}
        ent["delta_B1_minus_SBW"] = {k: float(ent["B1"][k] - ent["sbw_fresh"][k]) for k in ("abs_mm", "rel_pct", "rot_deg")}
        ent["delta_B2_minus_SBW"] = {k: float(ent["B2"][k] - ent["sbw_fresh"][k]) for k in ("abs_mm", "rel_pct", "rot_deg")}
        ent["delta_B1_minus_radial"] = {k: float(ent["B1"][k] - ent["radial_arch"][k]) for k in ("abs_mm", "rel_pct", "rot_deg")}
        per_cam_table[nm] = ent
    res["per_camera_tables"] = per_cam_table
    improved_counts = {}
    for key in ("preBA", "B1", "B2"):
        improved_counts[key] = {
            "abs_vs_SBW": int(sum(1 for nm in all_nodes if per_cam_table[nm][key]["abs_mm"] < per_cam_table[nm]["sbw_fresh"]["abs_mm"] - 1e-9)),
            "rot_vs_SBW": int(sum(1 for nm in all_nodes if per_cam_table[nm][key]["rot_deg"] < per_cam_table[nm]["sbw_fresh"]["rot_deg"] - 1e-9)),
            "abs_vs_radial": int(sum(1 for nm in all_nodes if per_cam_table[nm][key]["abs_mm"] < per_cam_table[nm]["radial_arch"]["abs_mm"] - 1e-9)),
            "rot_vs_radial": int(sum(1 for nm in all_nodes if per_cam_table[nm][key]["rot_deg"] < per_cam_table[nm]["radial_arch"]["rot_deg"] - 1e-9)),
        }
    res["per_camera_improved_counts"] = improved_counts
    worst = {}
    for key, sm in (("sbw_fresh", summ_sbw), ("radial_arch", rad_summ), ("preBA", summ_pre), ("B1", summ_b1), ("B2", summ_b2)):
        pcam = sm["per_camera"]
        wa = max(all_nodes, key=lambda nm: pcam[nm]["gt_abs_err_m"])
        wr = max(all_nodes, key=lambda nm: pcam[nm]["gt_rot_err_deg"])
        worst[key] = {"worst_center_camera": wa, "worst_center_abs_mm": float(pcam[wa]["gt_abs_err_m"]) * 1000.0,
                      "worst_rot_camera": wr, "worst_rot_deg": float(pcam[wr]["gt_rot_err_deg"]),
                      "low_support_6_mean_abs_mm": M56.low_support_summary_056(sm)["low_support_6_mean_abs_mm"],
                      "all19_mean_abs_mm": M56.low_support_summary_056(sm)["all19_mean_abs_mm"]}
    res["worst_cameras"] = worst

    # Horn per-scene threshold hits
    def horn_hits(sm):
        out = {}
        for sc, v in sm["per_gt_scene"].items():
            out[sc] = {"hits_by_threshold": v["hits_by_threshold"], "hits_beyond_to_dec": int(v["hits_beyond_to_dec"]),
                       "mAA": v.get("mAA"), "n_common": v.get("n_common")}
        return out
    horn = {}
    for key, sm in (("sbw_fresh", summ_sbw), ("radial_arch", rad_summ), ("preBA", summ_pre), ("B1", summ_b1), ("B2", summ_b2)):
        horn[key] = {"A_over_52": [int(sm["A_over_52"][0]), int(sm["A_over_52"][1])],
                     "score_percent": float(sm["score_percent"]), "mAA_percent": float(sm["mAA_percent"]),
                     "per_gt_scene": horn_hits(sm)}
    horn["delta_A"] = {k: int(horn[k]["A_over_52"][0] - horn["sbw_fresh"]["A_over_52"][0]) for k in ("preBA", "B1", "B2")}
    horn["delta_A_vs_radial"] = {k: int(horn[k]["A_over_52"][0] - horn["radial_arch"]["A_over_52"][0]) for k in ("preBA", "B1", "B2")}
    horn["interpretation"] = ("Per EXP-047 caliber: 1 beyond hit = 1.9231 pp on ETs (denominator 52); single-threshold hit flips can come from "
                              "Horn RANSAC triple/model changes at threshold boundaries; continuous center/rotation metrics are primary. "
                              "Horn residuals/cross-camera events were not recomputed here; per-scene threshold hits and delta A are reported.")
    res["horn_diagnostics"] = horn

    # comparisons table
    def row_from_summary(label, sm, source, csv_sha=None):
        return {"label": label, "source": source, "score_percent": float(sm["score_percent"]), "mAA_percent": float(sm["mAA_percent"]),
                "clusterness_percent": float(sm["clusterness_percent"]), "A_over_52": [int(sm["A_over_52"][0]), int(sm["A_over_52"][1])],
                "abs_median_mm": float(sm["abs_median_m"]) * 1000.0, "abs_rms_mm": float(sm["abs_rms_m"]) * 1000.0,
                "rel_median_pct": float(sm["rel_median"]) * 100.0, "rel_rms_pct": float(sm["rel_rms"]) * 100.0,
                "rot_median_deg": float(sm["rot_median_deg"]), "rot_rms_deg": float(sm.get("rot_rms_deg")),
                "low_support_6_mean_abs_mm": M56.low_support_summary_056(sm)["low_support_6_mean_abs_mm"],
                "all19_mean_abs_mm": M56.low_support_summary_056(sm)["all19_mean_abs_mm"],
                "submission_sha256": csv_sha}
    comp_rows = [
        row_from_summary("SBW_det (EXP-048 archived, fresh repro)", summ_sbw, "EXP-048 archived / fresh", sha_sbw_fresh),
        row_from_summary("RadialK-Reinit det (EXP-058 archived)", rad_summ, "EXP-058 archived", BASE_RADIAL["sha"]),
        row_from_summary("RotTransfer preBA (diagnostic init)", summ_pre, "EXP-059 init", sha_pre),
        row_from_summary("B1 fixed-rotation weighted S4", summ_b1, "EXP-059 B1", sha_b1),
        row_from_summary("B2 joint weighted S4 from B1", summ_b2, "EXP-059 B2", sha_b2),
        {"label": "EXP-057 Consensus-Direct-SBW det (archived ref)", "source": "EXP-057 archived", "score_percent": BASE_EXP057["score"],
         "mAA_percent": BASE_EXP057["mAA"], "rel_rms_pct": BASE_EXP057["rel_rms"] * 100.0, "rot_median_deg": BASE_EXP057["rot_med"]},
        {"label": "EXP-051 COLMAP simple-radial 3-attempt mean (ref)", "source": "EXP-051 archived", "score_percent": COLMAP_REF["exp051_3attempt_mean"]["score"],
         "mAA_percent": COLMAP_REF["exp051_3attempt_mean"]["mAA"], "rel_rms_pct": COLMAP_REF["exp051_3attempt_mean"]["rel_rms"] * 100.0,
         "rot_median_deg": COLMAP_REF["exp051_3attempt_mean"]["rot_med"], "note": "center branch-dependent"},
    ]
    res["comparisons"] = {"rows": comp_rows, "deltas_vs_SBW": {},
                          "deltas_vs_radial": {},
                          "reference_COLMAP": COLMAP_REF, "reference_EXP057": BASE_EXP057}
    for key, sm in (("preBA", summ_pre), ("B1", summ_b1), ("B2", summ_b2)):
        res["comparisons"]["deltas_vs_SBW"][key] = {
            "score_pp": float(sm["score_percent"] - summ_sbw["score_percent"]),
            "mAA_pp": float(sm["mAA_percent"] - summ_sbw["mAA_percent"]),
            "A_hits": int(sm["A_over_52"][0] - summ_sbw["A_over_52"][0]),
            "abs_median_mm": float((sm["abs_median_m"] - summ_sbw["abs_median_m"]) * 1000.0),
            "abs_rms_mm": float((sm["abs_rms_m"] - summ_sbw["abs_rms_m"]) * 1000.0),
            "rel_median_pp": float((sm["rel_median"] - summ_sbw["rel_median"]) * 100.0),
            "rel_rms_pp": float((sm["rel_rms"] - summ_sbw["rel_rms"]) * 100.0),
            "rot_median_deg": float(sm["rot_median_deg"] - summ_sbw["rot_median_deg"]),
            "low_support_6_mean_abs_mm": float(worst[key]["low_support_6_mean_abs_mm"] - worst["sbw_fresh"]["low_support_6_mean_abs_mm"]),
        }
        res["comparisons"]["deltas_vs_radial"][key] = {
            "score_pp": float(sm["score_percent"] - rad_summ["score_percent"]),
            "mAA_pp": float(sm["mAA_percent"] - rad_summ["mAA_percent"]),
            "A_hits": int(sm["A_over_52"][0] - rad_summ["A_over_52"][0]),
            "rel_rms_pp": float((sm["rel_rms"] - rad_summ["rel_rms"]) * 100.0),
            "rot_median_deg": float(sm["rot_median_deg"] - rad_summ["rot_median_deg"]),
        }
    timings["analysis_tables_s"] = float(time.perf_counter() - t0)

    # ---------------- 6. write uncertainty CSVs / results summary / criteria ----------------
    t0 = time.perf_counter()
    write_csv_rows(OUT_UNC_PER_CAM_CSV, unc_rows)
    comp_rows_csv = []
    for cid in (0, 1):
        c = unc_per_comp[cid]["checks"]; bc = unc_per_comp[cid]["block_conditions_S_norm"]
        comp_rows_csv.append({
            "component": int(cid), "n_obs": c["n_obs"], "n_tracks": c["n_tracks"], "n_params": c["n_params"],
            "n_cam_params": c["n_cam_params"], "dof": c["dof"], "robust_cost": c["robust_cost"],
            "grad_inf": c["grad_inf"], "grad_l2": c["grad_l2"], "H_asym_rel": c["H_asym_rel"],
            "fd_max_rel_err": c["fd_max_rel_err"], "robust_cost_rel_diff_vs_fresh": c["robust_cost_rel_diff_vs_fresh"],
            "point_blocks_n_direct": c["point_blocks_n_direct"], "point_blocks_n_regularized": c["point_blocks_n_regularized"],
            "point_blocks_n_singular": c["point_blocks_n_singular"], "point_blocks_cond_min": c["point_blocks_cond_min"],
            "point_blocks_cond_median": c["point_blocks_cond_median"], "point_blocks_cond_max": c["point_blocks_cond_max"],
            "S_reconstruction_rel_frob": c["S_reconstruction_rel_frob"], "S_reconstruction_max_abs": c["S_reconstruction_max_abs"],
            "S_asym_rel_before_sym": c["S_asym_rel_before_sym"], "S_lambda_min": c["S_lambda_min"], "S_lambda_max": c["S_lambda_max"],
            "S_positive_definite": c["S_positive_definite"], "S_cond_raw": c["S_cond_raw"],
            "S_inverse_consistency_rel_frob": c["S_inverse_consistency_rel_frob"],
            "S_norm_lambda_min": c["S_norm_lambda_min"], "S_norm_lambda_max": c["S_norm_lambda_max"], "S_norm_cond": c["S_norm_cond"],
            "block_cond_center": bc["center"]["cond"], "block_cond_rotation": bc["rotation"]["cond"],
            "block_cond_intrinsics_sqc": bc["intrinsics_sqc"]["cond"],
            "sigma2_hat": c["sigma2_hat"], "sigma_hat": c["sigma_hat"],
            "w_rob_min": c["w_rob_stats"]["min"], "w_rob_median": c["w_rob_stats"]["median"],
            "w_rob_mean": c["w_rob_stats"]["mean"], "w_rob_max": c["w_rob_stats"]["max"],
            "hessian_checks_all_pass": c["hessian_checks_all_pass"],
        })
    write_csv_rows(OUT_UNC_COMP_CSV, comp_rows_csv)
    coupling_rows = []
    for cid in (0, 1):
        gc = unc_per_comp[cid]["global_coupling"]
        for pair in ("center_rotation", "center_intrinsics", "rotation_intrinsics"):
            coupling_rows.append({"scope": "global", "component": int(cid), "pair": pair, **gc[pair]})
        for nm in nodes_by_comp_base[cid]:
            for pair in ("center_rotation", "center_intrinsics", "rotation_intrinsics"):
                cp = unc_per_comp[cid]["per_camera"][nm]["coupling"][pair]
                coupling_rows.append({"scope": "per_camera", "component": int(cid), "camera": nm, "pair": pair, **cp})
    write_csv_rows(OUT_UNC_COUPLING_CSV, coupling_rows)
    mode_rows = []
    for cid in (0, 1):
        for mname, mk in (("weakest", "weakest_mode"), ("strongest", "strongest_mode")):
            md = unc_per_comp[cid][mk]
            mode_rows.append({
                "component": int(cid), "mode": mname, "eigenvalue": md["eigenvalue"],
                "type_frac_center": md["type_fractions"]["center"], "type_frac_rot": md["type_fractions"]["rot"],
                "type_frac_intr_s": md["type_fractions"]["intr_s"], "type_frac_intr_q": md["type_fractions"]["intr_q"],
                "top_cameras": md["top_cameras_u2"][:6], "top_parameters": md["top_parameters"][:10],
            })
    write_csv_rows(OUT_UNC_MODES_CSV, mode_rows)
    write_csv_rows(OUT_UNC_CORR_CSV, corr_rows)
    res["uncertainty_tables"] = {
        "per_camera_csv": os.path.basename(OUT_UNC_PER_CAM_CSV), "per_camera_rows": len(unc_rows),
        "components_csv": os.path.basename(OUT_UNC_COMP_CSV), "components_rows": len(comp_rows_csv),
        "coupling_csv": os.path.basename(OUT_UNC_COUPLING_CSV), "coupling_rows": len(coupling_rows),
        "eigenmodes_csv": os.path.basename(OUT_UNC_MODES_CSV), "eigenmodes_rows": len(mode_rows),
        "correlations_csv": os.path.basename(OUT_UNC_CORR_CSV), "correlations_rows": len(corr_rows),
    }

    # runs summary CSV rows
    def summarize_stage_record(recs):
        c0 = recs["comp0"]; c1 = recs["comp1"]
        return {"comp0_nfev": c0["nfev"], "comp1_nfev": c1["nfev"], "comp0_cap": c0["max_nfev"], "comp1_cap": c1["max_nfev"],
                "comp0_status": c0["status"], "comp1_status": c1["status"], "comp0_success": c0["success"], "comp1_success": c1["success"],
                "strict_all": bool(all(recs[ck]["success"] and recs[ck]["status"] == 2 and recs[ck]["nfev"] < recs[ck]["max_nfev"] for ck in ("comp0", "comp1"))),
                "fd_max": max(c0["jacobian_check"]["max_rel_err"], c1["jacobian_check"]["max_rel_err"]),
                "min_depth": min(c0["min_depth_after"], c1["min_depth_after"]),
                "k_min": min(c0["k_min"], c1["k_min"]), "k_max": max(c0["k_max"], c1["k_max"]),
                "f_ratio_min": min(c0["f_ratio_min"], c1["f_ratio_min"]), "f_ratio_max": max(c0["f_ratio_max"], c1["f_ratio_max"]),
                "cost_after_total": c0["robust_cost_after"] + c1["robust_cost_after"],
                "weighted_obs_rms_after_comp0": c0["weighted_obs_rms_after_px"], "weighted_obs_rms_after_comp1": c1["weighted_obs_rms_after_px"]}
    summary_rows = []
    sbw_rec_synth = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        info = ba_infos_sbw[ck]
        s4 = info["stages"][-1]
        jc = s4.get("jacobian_check_this_stage")
        if not isinstance(jc, dict) or "max_rel_err" not in jc:
            jcs = info.get("jacobian_checks") or []
            jc = jcs[-1] if jcs else {"max_rel_err": 0.0}
        sbw_rec_synth[ck] = {
            "nfev": int(s4["nfev"]), "max_nfev": int(s4["max_nfev"]), "status": int(s4["status"]), "success": bool(s4["success"]),
            "jacobian_check": jc,
            "min_depth_after": float(info["min_depth_after"]), "k_min": float(info["k_stats"]["min"]), "k_max": float(info["k_stats"]["max"]),
            "f_ratio_min": float(info["f_ratio_stats"]["min"]), "f_ratio_max": float(info["f_ratio_stats"]["max"]),
            "robust_cost_after": float(info["cost_final_final_dataset_final_objective"]),
            "weighted_obs_rms_after_px": float(info["weighted_reproj_after"]["obs"]["rms_px"]),
        }
    def row_base(tag, stage, source, sm, lo, strict_info, gate, crit, sha, subfile):
        return {"tag": tag, "stage": stage, "source": source, "score_pct": float(sm["score_percent"]), "mAA_pct": float(sm["mAA_percent"]),
                "clusterness_pct": float(sm["clusterness_percent"]), "A_over_52": f"{int(sm['A_over_52'][0])}/{int(sm['A_over_52'][1])}",
                "abs_median_mm": float(sm["abs_median_m"]) * 1000.0, "abs_rms_mm": float(sm["abs_rms_m"]) * 1000.0,
                "rel_median_pct": float(sm["rel_median"]) * 100.0, "rel_rms_pct": float(sm["rel_rms"]) * 100.0,
                "rot_median_deg": float(sm["rot_median_deg"]), "rot_rms_deg": float(sm.get("rot_rms_deg")),
                "low_support_6_mean_abs_mm": float(lo["low_support_6_mean_abs_mm"]), "all19_mean_abs_mm": float(lo["all19_mean_abs_mm"]),
                "gate_ok": gate, "verdict": crit, "submission_file": subfile, "submission_sha256": sha, **strict_info}
    summary_rows.append(row_base("SBW_det_repro", "SBW_repro", "fresh exact repro", summ_sbw, low_sbw, summarize_stage_record(sbw_rec_synth), True, "reference", sha_sbw_fresh, SUBS["SBW_det_repro"]))
    summary_rows.append(row_base("RotTransfer_preBA", "preBA_init", "diagnostic only", summ_pre, low_pre, {}, None, "diagnostic_init", sha_pre, SUBS["RotTransfer_preBA"]))
    summary_rows.append(row_base("B1_fixedR", "S4_fixedR_weighted", "EXP-059", summ_b1, low_b1, summarize_stage_record(b1_recs), gate_b1["gate_ok"], crit_b1["verdict"], sha_b1, SUBS["B1_fixedR"]))
    summary_rows.append(row_base("B2_jointR", "S4_joint_weighted", "EXP-059", summ_b2, low_b2, summarize_stage_record(b2_recs), gate_b2["gate_ok"], crit_b2["verdict"], sha_b2, SUBS["B2_jointR"]))
    write_csv_rows(OUT_SUMMARY_CSV, summary_rows)
    res["runs_summary"] = summary_rows

    # Part A criteria / Part B overall verdicts
    part_a_complete = bool(
        static_ok and flow_repro_ok and sbw_repro_ok
        and all(unc_per_comp[cid]["checks"]["hessian_checks_all_pass"] for cid in (0, 1))
        and len(unc_rows) == 19 and all(r["pred_center_rel_trace_sqrt_mm"] is not None and
                                         r["pred_rot_rel_trace_sqrt_deg"] is not None for r in unc_rows)
        and len(corr_rows) == len(pairs) * 3)
    overall_alg = ("strong_positive" if (crit_b1["strong_positive"] or crit_b2["strong_positive"])
                   else ("partial_positive" if (crit_b1["partial_positive"] or crit_b2["partial_positive"]) else "negative"))
    criteria = {
        "part_A": {
            "static_sanity_passed": bool(static_ok), "flow_repro_ok": bool(flow_repro_ok), "sbw_repro_ok": bool(sbw_repro_ok),
            "hessian_checks_per_comp": {f"comp{cid}": bool(unc_per_comp[cid]["checks"]["hessian_checks_all_pass"]) for cid in (0, 1)},
            "diagnostic_complete": part_a_complete,
            "hypothesis_sign_flags": flags,
            "tables_rows": {"per_camera": len(unc_rows), "coupling": len(coupling_rows), "eigenmodes": len(mode_rows), "correlations": len(corr_rows)},
        },
        "part_B": {
            "gate_B1_ok": bool(gate_b1["gate_ok"]), "gate_B2_ok": bool(gate_b2["gate_ok"]),
            "B1_criteria": crit_b1, "B2_criteria": crit_b2,
            "strong_positive": bool(crit_b1["strong_positive"] or crit_b2["strong_positive"]),
            "partial_positive": bool(overall_alg == "partial_positive"),
            "negative": bool(overall_alg == "negative"),
            "algorithm_probe_verdict": overall_alg,
            "algorithm_probe_per_stage": {"B1_fixedR": crit_b1["verdict"], "B2_jointR": crit_b2["verdict"]},
        },
        "diagnostic_complete": bool(part_a_complete),
        "algorithm_probe_verdict": overall_alg,
        "combined_verdict": f"diagnostic_complete={part_a_complete}; algorithm_probe_verdict={overall_alg}",
    }
    res["criteria"] = criteria
    res["gates"] = {"B1_fixedR": gate_b1, "B2_jointR": gate_b2}
    log(f"  Part A diagnostic_complete={part_a_complete} | tables rows: per_cam={len(unc_rows)} coupling={len(coupling_rows)} modes={len(mode_rows)} corr={len(corr_rows)}")
    log(f"  Part B gates: B1={gate_b1['gate_ok']} B2={gate_b2['gate_ok']} | B1 verdict={crit_b1['verdict']} B2 verdict={crit_b2['verdict']} -> algorithm_probe_verdict={overall_alg}")
    timings["write_outputs_criteria_s"] = float(time.perf_counter() - t0)

    # ---------------- 7. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-059_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    res["integrity"] = {"base_targets": base_targets, "extra_readonly_targets": extra_rel,
                        "snapshot_compare": integrity,
                        "note": "Protected source/data/learning files (including EXPERIMENT_LOG.md, untouched by script) + read-only EXP-033..058 artifacts + EXP-059 prereg/script are checked; EXP-059 results/log/CSV excluded; log row appended after script by session."}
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
    log("\n[8] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added'][:5]} removed={integrity['removed'][:5]} changed={integrity['changed'][:5]}")
    log(f"  prereg unchanged={res['meta']['preregistration_unchanged']} script unchanged={res['meta']['script_unchanged']} ok={res['ok']}")
    log("\n[9] Done. Results JSON: work/experiments/EXP-059_results.json")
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
