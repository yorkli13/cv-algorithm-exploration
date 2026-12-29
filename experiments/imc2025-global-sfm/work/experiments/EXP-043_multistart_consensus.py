#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-043: Multi-seed BA solution difference diagnosis and GT-free multi-start
consensus/aggregation validation (ETs; EXP-041 C1 V2 soft-reweighting radial BA).

Reads EXP-043_preregistration.json (written BEFORE this script's real-data computation).
Restores EXP-041 C1 submissions (deterministic + seeds 101/202/303) from CSV using
third_party/metric.py convention; optionally reruns EXP-041 C1 for seeds 404/505 using
in-memory EXP-041 code (read-only). All alignment / consensus / selection is GT-free.
GT labels are used only for final evaluation, reproduction checks and clearly labeled
oracle diagnostics.

Pure CPU 4 threads, no GPU, no Kaggle, no core/source/protected edits.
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
from datetime import datetime, timezone

import numpy as np
import cv2
import h5py
import scipy
from scipy import sparse as sp
import pycolmap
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

SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")
TMP_DIR = os.path.join(EXP_DIR, "EXP-043_tmp")
E41_PATH = os.path.join(EXP_DIR, "EXP-041_v2_convergence.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E42_JSON_PATH = os.path.join(EXP_DIR, "EXP-042_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-043_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-043_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-043_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-043_runs_summary.csv")

# archived EXP-041 C1 deterministic constants (also re-read from stored JSON)
ARCH_SCORE = 57.53424657534247
ARCH_MAA = 40.38461538461539
ARCH_RELRMS = 0.008717218715371483

LOG_LINES = []


def log(msg=""):
    print(msg, flush=True)
    LOG_LINES.append(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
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
        json.dump(sanitize(obj), f, indent=1, ensure_ascii=False)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Integrity snapshot
# ---------------------------------------------------------------------------
def _collect_files(path, out):
    if os.path.isfile(path):
        out.append(path)
    elif os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for fn in sorted(filenames):
                out.append(os.path.join(dirpath, fn))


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
    add = sorted(ka - kb)
    rem = sorted(kb - ka)
    changed = []
    for k in sorted(kb & ka):
        if before[k] != after[k]:
            fields = [f for f in ("size", "mtime_ns", "sha256") if before[k].get(f) != after[k].get(f)]
            changed.append({"path": k, "fields": fields})
    return {"n_files_before": len(kb), "n_files_after": len(ka), "added": add, "removed": rem,
            "changed": changed, "all_unchanged": bool(not add and not rem and not changed)}


def build_integrity_targets():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra = []
    # read-only EXP-030..EXP-042 artifacts + __pycache__ under work/experiments
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-043"):
            continue
        if fn == "__pycache__":
            extra.append(os.path.join(EXP_DIR, fn))
            continue
        if any(fn.startswith(f"EXP-{n:03d}") for n in range(30, 43)):
            extra.append(os.path.join(EXP_DIR, fn))
    return base_targets, paths, extra


# ---------------------------------------------------------------------------
# Math helpers (GT-free)
# ---------------------------------------------------------------------------
def project_so3(M):
    M = np.asarray(M, dtype=np.float64)
    U, s, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    return U @ D @ Vt


def geodesic_deg(R1, R2):
    c = (np.trace(np.asarray(R1, float).T @ np.asarray(R2, float)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def chordal_mean_so3(Rs):
    A = np.sum(np.stack([np.asarray(R, dtype=np.float64) for R in Rs], axis=0), axis=0)
    return project_so3(A)


def markley_quat_mean_so3(Rs):
    qs = [SciRotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat() for R in Rs]
    M = np.zeros((4, 4))
    for q in qs:
        q = q / np.linalg.norm(q)
        M += np.outer(q, q)
    w, V = np.linalg.eigh(M)
    q = V[:, int(np.argmax(w))]
    q = q / np.linalg.norm(q)
    return SciRotation.from_quat(q).as_matrix()


def medoid_rotation(Rs):
    Rs = [np.asarray(R, dtype=np.float64) for R in Rs]
    n = len(Rs)
    means = []
    for i in range(n):
        s = sum(geodesic_deg(Rs[i], Rs[j]) for j in range(n) if j != i)
        means.append(s / max(n - 1, 1))
    idx = int(np.argmin(means))
    return Rs[idx].copy(), idx, [float(x) for x in means]


def umeyama_similarity(src, dst, with_scale=True):
    """Umeyama similarity (or rigid when with_scale=False): dst ~= s * Q @ src + t, det(Q)=+1.
    src, dst: (3, n). Returns (s, Q, t)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[1]
    mu_s = src.mean(axis=1, keepdims=True)
    mu_d = dst.mean(axis=1, keepdims=True)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs * xs, axis=0)))
    if var_s < 1e-18:
        return 1.0, np.eye(3), (mu_d - mu_s).ravel()
    cov = (xd @ xs.T) / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.ones(3)
    D[2] = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    Q = U @ np.diag(D) @ Vt
    if with_scale:
        s = float(np.sum(S * D) / var_s)
    else:
        s = 1.0
    t = (mu_d - s * (Q @ mu_s)).ravel()
    return s, Q, t


umbrella_align = umeyama_similarity


def scene_scales(sol, nodes_by_comp):
    out = {}
    for cid, nodes in nodes_by_comp.items():
        pts = np.stack([sol["centers"][nm] for nm in nodes], axis=0)
        out[cid] = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
    return out


def align_solution(sol, ref, nodes_by_comp, with_scale=True, ref_is_self=False):
    c_out, R_out, comp_info = {}, {}, {}
    for cid, nodes in nodes_by_comp.items():
        src = np.stack([sol["centers"][nm] for nm in nodes], axis=1)
        dst = np.stack([ref["centers"][nm] for nm in nodes], axis=1)
        if ref_is_self:
            s, Q, t = 1.0, np.eye(3), np.zeros(3)
        else:
            s, Q, t = umeyama_similarity(src, dst, with_scale=with_scale)
        aligned_pts = s * (Q @ src) + t[:, None]
        err = np.linalg.norm(aligned_pts - dst, axis=0)
        for i, nm in enumerate(nodes):
            c_out[nm] = s * (Q @ sol["centers"][nm]) + t
            R_out[nm] = project_so3(sol["rotations"][nm] @ Q.T)
        comp_info[cid] = {
            "scale_s": float(s), "Q": Q, "t": t,
            "align_resid_rms_m": float(np.sqrt(np.mean(err ** 2))),
            "align_resid_rel_rms": float(np.sqrt(np.mean((err / max(scene_scales(ref, {cid: nodes})[cid], 1e-12)) ** 2))),
        }
    return c_out, R_out, comp_info


def pairwise_one(solA, solB, nodes_by_comp, with_scale=True, same=False):
    """Align B(solB) to A(solA) per component; return center/rotation difference summary."""
    if same:
        cB = {nm: solA["centers"][nm].copy() for nm in solA["centers"]}
        RB = {nm: project_so3(solA["rotations"][nm]) for nm in solA["rotations"]}
        info = {cid: {"scale_s": 1.0} for cid in nodes_by_comp}
    else:
        cB, RB, info = align_solution(solB, solA, nodes_by_comp, with_scale=with_scale)
    scaleA = scene_scales(solA, nodes_by_comp)
    errs, rels, rots, per_cam = [], [], [], {}
    for cid, nodes in nodes_by_comp.items():
        for nm in nodes:
            e = float(np.linalg.norm(cB[nm] - solA["centers"][nm]))
            rel = e / max(scaleA[cid], 1e-12)
            rd = geodesic_deg(solA["rotations"][nm], RB[nm])
            errs.append(e); rels.append(rel); rots.append(rd)
            per_cam[nm] = {"component": cid, "center_err_m": e, "center_rel_err": rel, "rot_err_deg": rd}
    errs = np.asarray(errs); rels = np.asarray(rels); rots = np.asarray(rots)
    return {
        "center_abs_rms_m": float(np.sqrt(np.mean(errs ** 2))),
        "center_abs_median_m": float(np.median(errs)),
        "center_abs_max_m": float(np.max(errs)),
        "center_rel_rms": float(np.sqrt(np.mean(rels ** 2))),
        "center_rel_median": float(np.median(rels)),
        "center_rel_max": float(np.max(rels)),
        "rotation_rms_deg": float(np.sqrt(np.mean(rots ** 2))),
        "rotation_median_deg": float(np.median(rots)),
        "rotation_max_deg": float(np.max(rots)),
        "scales_s": {cid: float(info[cid]["scale_s"]) for cid in info},
        "per_camera": per_cam,
    }


def build_consensus(member_keys, ref_key, solutions, nodes_by_comp, center_mode="median", rot_mode="chordal"):
    ref = solutions[ref_key]
    aligned = {}
    align_infos = {}
    for k in member_keys:
        c, R, info = align_solution(solutions[k], ref, nodes_by_comp, with_scale=True, ref_is_self=(k == ref_key))
        aligned[k] = (c, R)
        align_infos[k] = {cid: {"scale_s": info[cid]["scale_s"], "align_resid_rms_m": info[cid]["align_resid_rms_m"],
                                "align_resid_rel_rms": info[cid]["align_resid_rel_rms"]} for cid in info}
    centers, rotations = {}, {}
    diagnostics = {"quat_vs_chordal_max_deg": 0.0, "quat_vs_chordal_mean_deg": 0.0}
    for cid, nodes in nodes_by_comp.items():
        for nm in nodes:
            cs = np.stack([aligned[k][0][nm] for k in member_keys], axis=0)
            Rs = [aligned[k][1][nm] for k in member_keys]
            if center_mode == "median":
                c = np.median(cs, axis=0)
            elif center_mode == "mean":
                c = np.mean(cs, axis=0)
            else:
                raise ValueError(center_mode)
            if rot_mode == "chordal":
                R = chordal_mean_so3(Rs)
            elif rot_mode == "quat":
                R = markley_quat_mean_so3(Rs)
            elif rot_mode == "medoid":
                R, idx, _ = medoid_rotation(Rs)
            else:
                raise ValueError(rot_mode)
            centers[nm] = np.asarray(c, dtype=np.float64)
            rotations[nm] = project_so3(R)
            if rot_mode == "chordal":
                Rq = markley_quat_mean_so3(Rs)
                d = geodesic_deg(rotations[nm], project_so3(Rq))
                diagnostics["quat_vs_chordal_max_deg"] = max(diagnostics["quat_vs_chordal_max_deg"], d)
                diagnostics["quat_vs_chordal_mean_deg"] += d / len([n for ns in nodes_by_comp.values() for n in ns])
    # rotations legal check
    ortho_err = max(float(np.max(np.abs(R.T @ R - np.eye(3)))) for R in rotations.values())
    det_err = max(abs(float(np.linalg.det(R)) - 1.0) for R in rotations.values())
    return {
        "centers": centers, "rotations": rotations,
        "meta": {"members": list(member_keys), "reference": ref_key, "center_mode": center_mode,
                 "rot_mode": rot_mode, "alignment": {k: align_infos[k] for k in member_keys},
                 "rotation_orthogonality_err": ortho_err, "rotation_det_abs_err": det_err,
                 "quat_vs_chordal_diag": diagnostics},
    }


def verify_submission_csv(csv_path, metric_mod, expected_names, scene_map):
    ud = metric_mod.read_csv(csv_path)
    if "ETs" not in ud:
        return {"passed": False, "error": "dataset ETs missing"}
    rows = {}
    for sc, imgs in ud["ETs"].items():
        for nm, d in imgs.items():
            rows[nm] = {"scene": sc, "R": d["R"], "t": d["t"], "c": d["c"]}
    missing = [nm for nm in expected_names if nm not in rows]
    extra = [nm for nm in rows if nm not in expected_names]
    valid, outliers = [], []
    ortho_max, det_err_max, roundtrip_t_max, roundtrip_c_max, finite_ok = 0.0, 0.0, 0.0, 0.0, True
    scene_ok = True
    for nm in expected_names:
        if nm not in rows:
            continue
        r = rows[nm]
        if scene_map.get(nm, "outliers") != r["scene"]:
            scene_ok = False
        if r["scene"] == "outliers":
            outliers.append(nm)
            if not (np.all(np.isnan(r["R"])) and np.all(np.isnan(r["t"]))):
                finite_ok = False
        else:
            valid.append(nm)
            R, t, c = r["R"], r["t"], r["c"]
            if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
                finite_ok = False
                continue
            ortho_max = max(ortho_max, float(np.max(np.abs(R.T @ R - np.eye(3)))))
            det_err_max = max(det_err_max, abs(float(np.linalg.det(R)) - 1.0))
            roundtrip_c_max = max(roundtrip_c_max, float(np.max(np.abs((-R.T @ t) - c))))
            roundtrip_t_max = max(roundtrip_t_max, float(np.max(np.abs((-R @ c) - t))))
    passed = bool(not missing and not extra and len(valid) == 19 and len(outliers) == 3 and scene_ok
                  and finite_ok and ortho_max < 1e-6 and det_err_max < 1e-6
                  and roundtrip_t_max < 1e-7 and roundtrip_c_max < 1e-12)
    return {"passed": passed, "n_rows": len(rows), "n_valid": len(valid), "n_outliers": len(outliers),
            "missing": missing, "extra": extra, "scene_ok": bool(scene_ok), "finite_ok": bool(finite_ok),
            "max_orthogonality_err": ortho_max, "max_det_abs_err": det_err_max,
            "max_roundtrip_t_minus_Rc": roundtrip_t_max, "max_roundtrip_c_minus_RtT": roundtrip_c_max,
            "valid_names": valid, "outlier_names": outliers}


def read_poses_from_submission(csv_path, metric_mod, valid_names, scene_map):
    ud = metric_mod.read_csv(csv_path)
    centers, rotations, raw, checks = {}, {}, {}, {"valid": True}
    ortho_max, det_err_max, roundtrip_t_max, roundtrip_c_max = 0.0, 0.0, 0.0, 0.0
    for sc, imgs in ud["ETs"].items():
        for nm, d in imgs.items():
            raw[nm] = {"scene": sc, "R": d["R"], "t": d["t"], "c": d["c"]}
            if nm in valid_names:
                R, t, c = d["R"], d["t"], d["c"]
                if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
                    checks["valid"] = False
                    continue
                centers[nm] = np.asarray(c, dtype=np.float64).copy()
                rotations[nm] = np.asarray(R, dtype=np.float64).copy()
                ortho_max = max(ortho_max, float(np.max(np.abs(R.T @ R - np.eye(3)))))
                det_err_max = max(det_err_max, abs(float(np.linalg.det(R)) - 1.0))
                roundtrip_c_max = max(roundtrip_c_max, float(np.max(np.abs((-R.T @ t) - c))))
                roundtrip_t_max = max(roundtrip_t_max, float(np.max(np.abs((-R @ c) - t))))
    checks.update({"n_valid_poses": len(centers), "n_expected_valid": len(valid_names),
                   "complete": bool(set(centers.keys()) == set(valid_names)),
                   "max_orthogonality_err": ortho_max, "max_det_abs_err": det_err_max,
                   "max_roundtrip_t_minus_Rc": roundtrip_t_max, "max_roundtrip_c_minus_RtT": roundtrip_c_max})
    checks["valid"] = bool(checks["valid"] and checks["complete"] and ortho_max < 1e-6 and det_err_max < 1e-6)
    return centers, rotations, raw, checks


# ---------------------------------------------------------------------------
# Static & dynamic sanity
# ---------------------------------------------------------------------------
def static_sanity():
    out = {}
    rng = np.random.default_rng(20261223)
    # 1. Umeyama planted similarity & reflection handling
    src = rng.normal(size=(3, 12))
    Q_true = SciRotation.from_rotvec([0.3, -0.4, 0.2]).as_matrix()
    s_true = 1.37
    t_true = np.array([0.5, -0.2, 1.1])
    dst = s_true * (Q_true @ src) + t_true[:, None]
    s_est, Q_est, t_est = umeyama_similarity(src, dst, with_scale=True)
    fit_err = float(np.max(np.abs(s_est * (Q_est @ src) + t_est[:, None] - dst)))
    rec_ok = bool(abs(s_est - s_true) < 1e-9 and np.max(np.abs(Q_est - Q_true)) < 1e-9
                  and np.max(np.abs(t_est - t_true)) < 1e-9 and fit_err < 1e-8)
    # reflection test: dst_ref = -src (mirror); proper rotation must have det +1 and residual > 0
    dst_ref = src.copy(); dst_ref[0] *= -1.0
    s_r, Q_r, t_r = umeyama_similarity(src, dst_ref, with_scale=True)
    det_qr = float(np.linalg.det(Q_r))
    resid_ref = float(np.sqrt(np.mean(np.sum((s_r * (Q_r @ src) + t_r[:, None] - dst_ref) ** 2, axis=0))))
    refl_ok = bool(abs(det_qr - 1.0) < 1e-9 and resid_ref > 1e-3)
    # rigid planted
    s_rig, Q_rig, t_rig = umeyama_similarity(src, Q_true @ src + t_true[:, None], with_scale=False)
    rig_ok = bool(abs(s_rig - 1.0) < 1e-12 and np.max(np.abs(Q_rig - Q_true)) < 1e-9)
    out["umeyama"] = {"planted_fit_err": fit_err, "recovered_s": float(s_est), "det_Q_est": float(np.linalg.det(Q_est)),
                      "passed": bool(rec_ok and refl_ok and rig_ok), "reflection_det_Q": det_qr,
                      "reflection_resid_rms": resid_ref, "rigid_s": float(s_rig)}
    # 2. chordal / Markley quaternion mean
    Rs = [SciRotation.from_rotvec(0.05 * rng.normal(size=3)).as_matrix() for _ in range(6)]
    R_ch = chordal_mean_so3(Rs)
    R_q = markley_quat_mean_so3(Rs)
    R_m, idx, scores = medoid_rotation(Rs)
    diff_q = geodesic_deg(R_ch, R_q)
    ident_ok = bool(np.max(np.abs(chordal_mean_so3([np.eye(3)] * 4) - np.eye(3))) < 1e-12)
    # equivariance: transform all R -> R Q^T; mean -> mean Q^T
    Qg = SciRotation.from_rotvec([0.2, 0.1, -0.3]).as_matrix()
    R_ch_tr = chordal_mean_so3([R @ Qg.T for R in Rs])
    equiv_ok = bool(np.max(np.abs(R_ch_tr - R_ch @ Qg.T)) < 1e-10)
    # antipodal quaternions: sign flip doesn't change matrices -> identical result
    qs = [SciRotation.from_matrix(R).as_quat() for R in Rs]
    qs_neg = [(-q if i % 2 == 0 else q) for i, q in enumerate(qs)]
    Rs_neg = [SciRotation.from_quat(q).as_matrix() for q in qs_neg]
    antipodal_ok = bool(np.max(np.abs(chordal_mean_so3(Rs_neg) - R_ch)) < 1e-10)
    det_ok = bool(abs(np.linalg.det(R_ch) - 1.0) < 1e-12 and abs(np.linalg.det(R_q) - 1.0) < 1e-12
                  and abs(np.linalg.det(R_m) - 1.0) < 1e-12)
    ortho_ok = bool(np.max(np.abs(R_ch.T @ R_ch - np.eye(3))) < 1e-12)
    out["so3_mean"] = {"chordal_vs_markley_deg": diff_q, "passed": bool(diff_q < 1e-6 and ident_ok and equiv_ok
                      and antipodal_ok and det_ok and ortho_ok), "identity_ok": ident_ok, "equivariance_ok": equiv_ok,
                      "antipodal_ok": antipodal_ok, "det_ok": det_ok, "ortho_ok": ortho_ok,
                      "medoid_idx": int(idx), "medoid_det": float(np.linalg.det(R_m))}
    # 3. pose / ray convention under similarity
    R0 = SciRotation.from_rotvec([0.2, -0.1, 0.3]).as_matrix()
    c0 = np.array([0.7, -0.4, 1.2])
    X0 = np.array([1.5, 0.3, 3.0])
    Qs = SciRotation.from_rotvec([-0.3, 0.2, 0.5]).as_matrix()
    ss, ts = 1.25, np.array([-0.3, 0.8, 0.2])
    y0 = R0 @ (X0 - c0)
    c1 = ss * (Qs @ c0) + ts
    R1 = R0 @ Qs.T
    X1 = ss * (Qs @ X0) + ts
    y1 = R1 @ (X1 - c1)
    dir0 = y0 / np.linalg.norm(y0); dir1 = y1 / np.linalg.norm(y1)
    ray_ok = bool(np.max(np.abs(y1 - ss * y0)) < 1e-12 and np.max(np.abs(dir0 - dir1)) < 1e-12)
    R_wrong = R0 @ Qs
    y_wrong = R_wrong @ (X1 - c1)
    wrong_ok = bool(np.max(np.abs(y_wrong / np.linalg.norm(y_wrong) - dir0)) > 1e-2)
    out["pose_convention"] = {"passed": bool(ray_ok and wrong_ok), "ray_scale_err": float(np.max(np.abs(y1 - ss * y0))),
                              "ray_dir_err": float(np.max(np.abs(dir0 - dir1))),
                              "wrong_rightmult_angle_diff_rad": float(np.arccos(np.clip(abs(np.dot(y_wrong / np.linalg.norm(y_wrong), dir0)), -1, 1)))}
    return out


def synthetic_csv_roundtrip_sanity(metric_mod):
    rng = np.random.default_rng(77)
    tmp = os.path.join(TMP_DIR, "_synthetic_roundtrip.csv")
    rows = []
    for i in range(5):
        R = SciRotation.from_rotvec(0.2 * rng.normal(size=3)).as_matrix()
        c = rng.normal(size=3)
        rows.append(("cluster0" if i < 3 else "cluster1", f"cam{i}.png", R, c))
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "scene", "image", "rotation_matrix", "translation_vector"])
        for sc, nm, R, c in rows:
            t = -R @ c
            w.writerow(["ETs", sc, nm, ";".join(f"{x:.9f}" for x in R.flatten()), ";".join(f"{x:.9f}" for x in t)])
    ud = metric_mod.read_csv(tmp)
    max_err = 0.0
    for sc, nm, R, c in rows:
        d = ud["ETs"][sc][nm]
        max_err = max(max_err, float(np.max(np.abs(d["c"] - c))), float(np.max(np.abs(-d["R"].T @ d["t"] - c))))
    os.remove(tmp)
    return {"passed": bool(max_err < 1e-7), "max_center_roundtrip_err_m": max_err, "n_rows": len(rows)}


# ---------------------------------------------------------------------------
# Evaluation summary helpers
# ---------------------------------------------------------------------------
def summarize_components(metric_score, breakdown, centers_eval, rotation_eval, crosscheck_diff, sub_sha):
    bd = breakdown
    ce = centers_eval
    re = rotation_eval
    ov = ce["overall"]
    rot_per = re["overall_per_scene_aligned"]["per_image"]
    rot_vals = np.asarray(list(rot_per.values()), dtype=np.float64)
    per_scene = {}
    for sc, scd in ce["per_scene"].items():
        if "umeyama_center_err_abs" not in scd:
            per_scene[sc] = {"n_estimated": scd.get("n_estimated"), "n_gt_in_scene": scd.get("n_gt_in_scene"),
                             "note": scd.get("note")}
            continue
        horn = scd.get("metric_style_horn", {})
        rsc = re["per_scene"].get(sc, {}).get("errors_deg", {})
        per_scene[sc] = {
            "n_estimated": scd["n_estimated"], "n_gt_in_scene": scd["n_gt_in_scene"],
            "abs_median_m": scd["umeyama_center_err_abs"]["median"],
            "abs_rms_m": scd["umeyama_center_err_abs_rms"],
            "abs_max_m": scd["umeyama_center_err_abs"]["max"],
            "rel_median": scd["umeyama_center_err_rel_median"],
            "rel_rms": scd["umeyama_center_err_rel_rms"],
            "scene_gt_rms": scd.get("scene_gt_rms"),
            "horn_mAA": horn.get("mAA"),
            "horn_hits": horn.get("hits_by_threshold"),
            "horn_beyond": horn.get("threshold_hits_beyond_to_dec"),
            "umeyama_hits": scd.get("threshold_hits_umeyama"),
            "rotation_median_deg": rsc.get("median"), "rotation_mean_deg": rsc.get("mean"),
            "rotation_max_deg": rsc.get("max"),
        }
    metric_per_gt_scene = {}
    for item in bd["per_gt_scene"]:
        sel = item["selected"]
        metric_per_gt_scene[item["gt_scene"]] = {
            "user_scene": sel["user_scene"], "mAA": sel["mAA"],
            "hits_beyond_to_dec": sel["hits_beyond_to_dec"],
            "hits_by_threshold": sel["hits_by_threshold"],
            "err_min": sel["err_min"], "err_median": sel["err_median"],
        }
    return {
        "score_percent": float(metric_score),
        "mAA_percent": float(bd["mAA_percent"]),
        "clusterness_percent": float(bd["clusterness_percent"]),
        "A_over_52": [int(bd["numerator_hits_beyond_to_dec"]), int(bd["mAA_denominator"])],
        "score_breakdown_crosscheck_abs_diff_percent": float(crosscheck_diff),
        "abs_median_m": float(ov["abs_err"]["median"]), "abs_rms_m": float(ov["abs_err_rms"]),
        "abs_min_m": float(ov["abs_err"]["min"]), "abs_max_m": float(ov["abs_err"]["max"]),
        "rel_median": float(ov["rel_err_median"]), "rel_rms": float(ov["rel_err_rms"]),
        "rel_min": float(ov["rel_err"]["min"]), "rel_max": float(ov["rel_err"]["max"]),
        "rotation_median_deg": float(np.median(rot_vals)),
        "rotation_mean_deg": float(np.mean(rot_vals)),
        "rotation_rms_deg": float(np.sqrt(np.mean(rot_vals ** 2))),
        "rotation_max_deg": float(np.max(rot_vals)),
        "per_scene": per_scene,
        "metric_per_gt_scene": metric_per_gt_scene,
        "per_image_center": ce["per_image"],
        "per_image_rotation_deg": rot_per,
        "submission_sha256": sub_sha,
    }


def judge_criteria(summary, sanity_ok):
    strong = bool(sanity_ok and abs(summary["clusterness_percent"] - 100.0) < 1e-9
                  and summary["score_percent"] > ARCH_SCORE + 1e-9
                  and summary["mAA_percent"] > ARCH_MAA + 1e-9
                  and summary["rel_rms"] <= ARCH_RELRMS + 1e-12)
    partial = bool(sanity_ok and abs(summary["clusterness_percent"] - 100.0) < 1e-9
                   and summary["score_percent"] >= ARCH_SCORE - 1e-9
                   and summary["mAA_percent"] >= ARCH_MAA - 1e-9
                   and summary["rel_rms"] < ARCH_RELRMS - 1e-12)
    return strong, partial


def main():
    t_script0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    if os.path.isdir(TMP_DIR):
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # ---------------- prereg / integrity ----------------
    assert os.path.isfile(OUT_PREREG), "preregistration file missing"
    prereg = json.load(open(OUT_PREREG, "r", encoding="utf-8"))
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    extra_seeds_env = os.environ.get("EXP043_EXTRA_SEEDS", "404,505").strip()
    if extra_seeds_env.lower() in ("", "0", "none"):
        extra_seeds = []
    else:
        extra_seeds = [int(x) for x in extra_seeds_env.split(",") if x.strip()]

    base_targets, base_paths, extra_paths = build_integrity_targets()
    snap_prot_before = snapshot_targets(base_paths)
    snap_all_before = snapshot_targets(base_paths + extra_paths)

    # load modules
    M41 = _load_module("exp043_ref_exp041", E41_PATH)
    M40, M39, M38, M37 = M41.M40, M41.M39, M41.M38, M41.M37
    E33 = M41.E33
    E34 = M41.E34
    E35 = M41.E35
    for mod in (M41, M40, M39, M38, M37, getattr(M37, "M", None), E33, E34, E35):
        if mod is not None and hasattr(mod, "TMP_DIR"):
            mod.TMP_DIR = TMP_DIR
    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()

    timings = {}
    log("=" * 112)
    log("EXP-043: Multi-seed BA solution difference diagnosis + GT-free multi-start consensus/aggregation (ETs; EXP-041 C1)")
    log(f"started UTC: {started_utc} | prereg sha256={prereg_sha} | script sha256={script_sha_start}")
    log(f"extra seeds requested: {extra_seeds} (env EXP043_EXTRA_SEEDS={extra_seeds_env!r})")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} scipy={scipy.__version__} cv2={cv2.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2={cv2.getNumThreads()} CPU only")
    log("=" * 112)

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity (similarity/Umeyama, SO(3) chordal/quaternion mean, pose convention, CSV roundtrip)")
    t0 = time.perf_counter()
    san_static = static_sanity()
    log(f"  umeyama: passed={san_static['umeyama']['passed']} fit_err={san_static['umeyama']['planted_fit_err']:.2e} refl_det={san_static['umeyama']['reflection_det_Q']:.6f} rigid_s={san_static['umeyama']['rigid_s']}")
    log(f"  so3_mean: passed={san_static['so3_mean']['passed']} chordal_vs_markley_deg={san_static['so3_mean']['chordal_vs_markley_deg']:.2e} equiv={san_static['so3_mean']['equivariance_ok']} antipodal={san_static['so3_mean']['antipodal_ok']} det={san_static['so3_mean']['det_ok']}")
    log(f"  pose_convention: passed={san_static['pose_convention']['passed']} ray_scale_err={san_static['pose_convention']['ray_scale_err']:.2e} dir_err={san_static['pose_convention']['ray_dir_err']:.2e}")
    # prepare static data + pipeline (also needed for metric module and nodes)
    t_prep0 = time.perf_counter()
    base = M38.prepare_static()
    metric_mod = base["imc_metric"]
    pipe = M38.run_pipeline_datasets(base)
    san_csv_rt = synthetic_csv_roundtrip_sanity(metric_mod)
    log(f"  csv_roundtrip: passed={san_csv_rt['passed']} max_center_err={san_csv_rt['max_center_roundtrip_err_m']:.2e}")
    log(f"  RA/TA/tracks reproduction: ra_ok={pipe['repro']['ra_ok']} ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} ra_med={pipe['repro']['ra_median_err_deg']:.4f}deg")
    timings["static_sanity_and_setup_s"] = float(time.perf_counter() - t_prep0)
    nodes_by_comp = {int(c["component_id"]): list(c["nodes"]) for c in pipe["comp_records"]}
    valid_names = [nm for cid in sorted(nodes_by_comp) for nm in nodes_by_comp[cid]]
    outlier_names = [nm for nm in base["names"] if nm not in set(valid_names)]
    scene_map = pipe["scene_map"]
    log(f"  components: comp0={len(nodes_by_comp[0])} cams, comp1={len(nodes_by_comp[1])} cams, valid={len(valid_names)}, outliers={len(outlier_names)}")

    # ---------------- 1. restore core solutions from archived CSV ----------------
    log("\n[1] Restore EXP-041 C1 solutions from archived submission CSVs; recompute official metric/centers/rotations")
    res41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    CORE = [("det_C1", "C1_v2_budget4800"), ("seed101_C1", "seed_101_C1"),
            ("seed202_C1", "seed_202_C1"), ("seed303_C1", "seed_303_C1")]
    solutions = {}
    member_repro = {}
    core_repro_all_passed = True
    for key, run_tag in CORE:
        r = res41["runs"][run_tag]
        fn = r["submission_file"]
        csv_path = os.path.join(EXP_DIR, fn)
        sha = sha256_file(csv_path)
        centers, rotations, raw, checks = read_poses_from_submission(csv_path, metric_mod, valid_names, scene_map)
        vsub = verify_submission_csv(csv_path, metric_mod, base["names"], scene_map)
        # official metric directly on archived CSV
        ret = metric_mod.score(gt_csv=base["tmp_gt"], user_csv=csv_path, thresholds_csv=base["tmp_th"],
                               inl_cf=0, strict_cf=-1, verbose=False)
        score_direct = float(ret[0][0])
        bd = E34.metric_breakdown(metric_mod, base["tmp_gt"], csv_path, base["tmp_th"], dataset="ETs")
        ce = E34.evaluate_centers(centers, base["labels"], base["names"], base["ths"], metric_mod, base["scene_order"])
        re = E33.eval_global_rotations(rotations, base["labels"], base["scene_order"])
        summ = summarize_components(score_direct, bd, ce, re, abs(score_direct - bd["score_percent"]), sha)
        # stored values
        cs = r["centers_summary"]
        exp = {
            "score_percent": float(r["metric"]["metric_score_percent"]),
            "mAA_percent": float(r["metric"]["breakdown"]["mAA_percent"]),
            "clusterness_percent": float(r["metric"]["breakdown"]["clusterness_percent"]),
            "A_hits": int(r["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]),
            "abs_median_m": float(cs["abs_median"]), "abs_rms_m": float(cs["abs_rms"]),
            "rel_median": float(cs["rel_median"]), "rel_rms": float(cs["rel_rms"]),
            "rotation_median_deg": float(r["rotation_global_median_deg"]),
            "submission_sha256": r["submission_sha256"],
        }
        diffs = {
            "score_absdiff": abs(summ["score_percent"] - exp["score_percent"]),
            "mAA_absdiff": abs(summ["mAA_percent"] - exp["mAA_percent"]),
            "clusterness_absdiff": abs(summ["clusterness_percent"] - exp["clusterness_percent"]),
            "A_equal": bool(summ["A_over_52"][0] == exp["A_hits"]),
            "abs_median_absdiff_m": abs(summ["abs_median_m"] - exp["abs_median_m"]),
            "abs_rms_absdiff_m": abs(summ["abs_rms_m"] - exp["abs_rms_m"]),
            "rel_median_absdiff": abs(summ["rel_median"] - exp["rel_median"]),
            "rel_rms_absdiff": abs(summ["rel_rms"] - exp["rel_rms"]),
            "rotation_median_absdiff_deg": abs(summ["rotation_median_deg"] - exp["rotation_median_deg"]),
            "sha_equal": bool(sha == exp["submission_sha256"]),
        }
        passed = bool(vsub["passed"] and checks["valid"] and diffs["sha_equal"]
                      and diffs["score_absdiff"] < 1e-6 and diffs["mAA_absdiff"] < 1e-6
                      and diffs["clusterness_absdiff"] < 1e-6 and diffs["A_equal"]
                      and diffs["abs_median_absdiff_m"] < 1e-4 and diffs["abs_rms_absdiff_m"] < 1e-4
                      and diffs["rel_median_absdiff"] < 1e-5 and diffs["rel_rms_absdiff"] < 1e-5
                      and diffs["rotation_median_absdiff_deg"] < 0.01
                      and summ["score_breakdown_crosscheck_abs_diff_percent"] < 1e-6)
        core_repro_all_passed = core_repro_all_passed and passed
        # stored BA/selection compact metadata
        ba_meta = {}
        for ck in ("comp0", "comp1"):
            b = r["ba"][ck]
            ba_meta[ck] = {
                "final_stage": b["final_stage"], "final_stage_nfev": int(b["final_stage_nfev"]),
                "final_stage_max_nfev": int(b["final_stage_max_nfev"]), "final_stage_status": int(b["final_stage_status"]),
                "final_stage_success": bool(b["final_stage_success"]), "cap_hit": bool(b["final_stage_iteration_cap_hit"]),
                "all_stages_success": bool(b["all_stages_success"]), "ok_ba_converged": bool(b["ok_ba_converged"]),
                "strict_converged_all_stages": bool(b["strict_converged_all_stages"]),
                "cost_final_objective": float(b["cost_final_final_dataset_final_objective"]),
                "cost_initial_objective": float(b["cost_initial_final_dataset_final_objective"]),
                "cost_final_fs4": float(b["cost_final_final_dataset_fs4"]),
                "unweighted_cost_final_fs4": float(b["unweighted_cost_fs4_final_final_dataset"]),
                "weighted_obs_rms_after_px": float(b["weighted_reproj_after"]["obs"]["rms_px"]),
                "weighted_track_rms_after_px": float(b["weighted_reproj_after"]["track_rms"]["rms_px"]),
                "unweighted_obs_rms_after_px": float(b["reproj_after"]["obs"]["rms_px"]),
                "obs_median_after_px": float(b["reproj_after"]["obs"]["median_px"]),
                "n_obs": int(b["n_obs"]), "n_points": int(b["n_points"]),
                "k_min": float(b["k_stats"]["min"]), "k_max": float(b["k_stats"]["max"]),
                "f_ratio_min": float(b["f_ratio_stats"]["min"]), "f_ratio_max": float(b["f_ratio_stats"]["max"]),
                "min_depth_after": float(b["min_depth_after"]),
                "weight_loss_fraction": float(b["weight_diag_final"]["weight_loss_fraction"]),
                "n_obs_gt_8px": int(b["weight_diag_s3"]["n_obs_gt_8px"]),
                "n_downweighted_lt1": int(b["weight_diag_final"]["n_downweighted_lt1"]),
                "min_retained_weight_frac": float(b["coverage_integrity"]["min_retained_weight_frac"]),
                "all_tracks_and_obs_retained": bool(b["coverage_integrity"]["all_tracks_and_obs_retained"]),
                "zero_obs_images": list(b["coverage_integrity"]["zero_obs_images"]),
                "pair_covered": int(b["coverage_after"]["pair_covered"]), "pair_possible": int(b["coverage_after"]["pair_possible"]),
                "nfev_stages": [int(h["nfev"]) for h in b["stages"]],
                "status_stages": [int(h["status"]) for h in b["stages"]],
                "jacobian_checks_passed": bool(all(j["passed"] for j in b["jacobian_checks"])),
            }
        sel_meta = {}
        for ck in ("comp0", "comp1"):
            s = r["selection"][ck]
            sel_meta[ck] = {"n_selected_tracks": int(s["n_selected_tracks"]),
                            "n_selected_observations": int(s["n_selected_observations"]),
                            "selected_mean_length": float(s["selected_mean_length"]),
                            "selected_track_ids_sha256_16": s["selected_track_ids_sha256_16"]}
        total_cost = ba_meta["comp0"]["cost_final_objective"] + ba_meta["comp1"]["cost_final_objective"]
        total_obs = ba_meta["comp0"]["n_obs"] + ba_meta["comp1"]["n_obs"]
        solutions[key] = {
            "key": key, "run_tag": run_tag, "role": "core",
            "centers": centers, "rotations": rotations,
            "csv_file": fn, "csv_sha256": sha,
            "selection": sel_meta, "ba": ba_meta,
            "cost": {"comp0": ba_meta["comp0"]["cost_final_objective"], "comp1": ba_meta["comp1"]["cost_final_objective"],
                     "total": float(total_cost), "total_obs": int(total_obs),
                     "mean_cost_per_obs": float(total_cost / total_obs)},
        }
        member_repro[key] = {"run_tag": run_tag, "csv_file": fn, "csv_sha256": sha, "csv_verify": vsub,
                             "pose_checks": checks, "recomputed_vs_csv": summ, "stored_expected": exp,
                             "diffs": diffs, "passed": passed}
        log(f"  [{key}] csv={fn} sha={sha[:16]}.. rows_valid={vsub['n_valid']} outliers={vsub['n_outliers']} ortho_err={vsub['max_orthogonality_err']:.1e} det_err={vsub['max_det_abs_err']:.1e}")
        log(f"    metric={summ['score_percent']:.4f}/{summ['mAA_percent']:.4f}/{summ['clusterness_percent']:.1f} A={summ['A_over_52'][0]}/{summ['A_over_52'][1]} (stored {exp['score_percent']:.4f}/{exp['mAA_percent']:.4f}, d={diffs['score_absdiff']:.2e}/{diffs['mAA_absdiff']:.2e})")
        log(f"    centers absMed={summ['abs_median_m']:.6f} absRMS={summ['abs_rms_m']:.6f} relMed={summ['rel_median']*100:.4f}% relRMS={summ['rel_rms']*100:.4f}% (stored diff absMed {diffs['abs_median_absdiff_m']:.2e} absRMS {diffs['abs_rms_absdiff_m']:.2e} relRMS {diffs['rel_rms_absdiff']:.2e}) rotMed={summ['rotation_median_deg']:.4f}deg (diff {diffs['rotation_median_absdiff_deg']:.2e}) -> passed={passed}")
    # 3-seed mean check
    seed_keys = ["seed101_C1", "seed202_C1", "seed303_C1"]
    mean3 = {
        "score_percent_mean": float(np.mean([member_repro[k]["recomputed_vs_csv"]["score_percent"] for k in seed_keys])),
        "mAA_percent_mean": float(np.mean([member_repro[k]["recomputed_vs_csv"]["mAA_percent"] for k in seed_keys])),
        "rel_rms_mean": float(np.mean([member_repro[k]["recomputed_vs_csv"]["rel_rms"] for k in seed_keys])),
        "abs_median_m_mean": float(np.mean([member_repro[k]["recomputed_vs_csv"]["abs_median_m"] for k in seed_keys])),
        "abs_rms_m_mean": float(np.mean([member_repro[k]["recomputed_vs_csv"]["abs_rms_m"] for k in seed_keys])),
    }
    mean3["passed"] = bool(abs(mean3["score_percent_mean"] - 54.8395) < 5e-3 and abs(mean3["mAA_percent_mean"] - 37.8205) < 5e-3
                           and abs(mean3["rel_rms_mean"] * 100 - 0.7885) < 5e-3)
    log(f"  3-seed mean: score={mean3['score_percent_mean']:.4f}% mAA={mean3['mAA_percent_mean']:.4f}% relRMS={mean3['rel_rms_mean']*100:.4f}% absMed={mean3['abs_median_m_mean']:.6f} -> passed={mean3['passed']}")

    # EXP-042 cross-reference (format/name check only; not members)
    exp42_ref = {"note": "EXP-042 S1/S2 not included in consensus (different sampling distribution)"}
    try:
        res42 = json.load(open(E42_JSON_PATH, "r", encoding="utf-8"))
        exp42_base = res42["runs"]["baseline_C1_repro"]
        p42 = os.path.join(EXP_DIR, exp42_base["submission_file"])
        exp42_ref.update({"baseline_file": exp42_base["submission_file"], "baseline_exists": os.path.isfile(p42),
                          "baseline_sha256": sha256_file(p42) if os.path.isfile(p42) else None,
                          "baseline_sha_matches_exp041_C1": bool(os.path.isfile(p42) and sha256_file(p42) == solutions["det_C1"]["csv_sha256"]),
                          "submission_files": [f for f in sorted(os.listdir(EXP_DIR)) if f.startswith("EXP-042_submission")]})
        if os.path.isfile(p42):
            exp42_ref["baseline_csv_verify"] = verify_submission_csv(p42, metric_mod, base["names"], scene_map)
    except Exception as ex:
        exp42_ref["error"] = str(ex)
    log(f"  EXP-042 cross-ref: baseline_C1_repro sha matches EXP-041 C1={exp42_ref.get('baseline_sha_matches_exp041_C1')}; files={len(exp42_ref.get('submission_files', []))}")

    # ---------------- 1b. alignment invariance sanity on det_C1 ----------------
    log("\n[1b] Alignment invariance sanity: apply random per-component similarity to det_C1, rebuild submission, verify metric/centers/rotations invariant")
    rng_al = np.random.default_rng(4301)
    sol_det = solutions["det_C1"]
    tr_centers, tr_rots, tr_info = {}, {}, {}
    for cid in sorted(nodes_by_comp):
        Qs = SciRotation.from_rotvec(rng_al.uniform(-0.5, 0.5, 3)).as_matrix()
        ss = 1.07
        ts = rng_al.uniform(-1.0, 1.0, 3)
        for nm in nodes_by_comp[cid]:
            tr_centers[nm] = ss * (Qs @ sol_det["centers"][nm]) + ts
            tr_rots[nm] = project_so3(sol_det["rotations"][nm] @ Qs.T)
        tr_info[cid] = {"scale": ss, "det_Q": float(np.linalg.det(Qs))}
    tmp_al_csv = os.path.join(TMP_DIR, "_align_invariance_transformed_detC1.csv")
    states_al = {cid: {"C": np.stack([tr_centers[nm] for nm in nodes], axis=0),
                       "R": np.stack([tr_rots[nm] for nm in nodes], axis=0)} for cid, nodes in nodes_by_comp.items()}
    ev_al = M39.evaluate_states_039(base, scene_map, states_al, nodes_by_comp, "align_invariance", tmp_al_csv)
    summ_al = summarize_components(ev_al["metric"]["metric_score_percent"], ev_al["metric"]["breakdown"],
                                   ev_al["centers_eval"], ev_al["rotation_eval"],
                                   ev_al["metric"]["crosscheck_abs_diff_percent"], ev_al["submission_sha256"])
    summ_det = member_repro["det_C1"]["recomputed_vs_csv"]
    inv_diffs = {
        "score_absdiff_pp": abs(summ_al["score_percent"] - summ_det["score_percent"]),
        "mAA_absdiff_pp": abs(summ_al["mAA_percent"] - summ_det["mAA_percent"]),
        "clusterness_absdiff_pp": abs(summ_al["clusterness_percent"] - summ_det["clusterness_percent"]),
        "A_equal": bool(summ_al["A_over_52"][0] == summ_det["A_over_52"][0]),
        "abs_median_absdiff_m": abs(summ_al["abs_median_m"] - summ_det["abs_median_m"]),
        "abs_rms_absdiff_m": abs(summ_al["abs_rms_m"] - summ_det["abs_rms_m"]),
        "rel_median_absdiff": abs(summ_al["rel_median"] - summ_det["rel_median"]),
        "rel_rms_absdiff": abs(summ_al["rel_rms"] - summ_det["rel_rms"]),
        "rotation_median_absdiff_deg": abs(summ_al["rotation_median_deg"] - summ_det["rotation_median_deg"]),
        "rotation_rms_absdiff_deg": abs(summ_al["rotation_rms_deg"] - summ_det["rotation_rms_deg"]),
        "max_per_image_absdiff_m": float(max(abs(summ_al["per_image_center"][nm]["abs"] - summ_det["per_image_center"][nm]["abs"]) for nm in valid_names)),
    }
    inv_passed = bool(inv_diffs["score_absdiff_pp"] < 1e-6 and inv_diffs["mAA_absdiff_pp"] < 1e-6 and inv_diffs["A_equal"]
                      and inv_diffs["abs_median_absdiff_m"] < 1e-6 and inv_diffs["abs_rms_absdiff_m"] < 1e-6
                      and inv_diffs["rel_median_absdiff"] < 1e-7 and inv_diffs["rel_rms_absdiff"] < 1e-7
                      and inv_diffs["rotation_median_absdiff_deg"] < 1e-4 and inv_diffs["rotation_rms_absdiff_deg"] < 1e-4)
    log(f"  transformed det_C1 ({tr_info}): score={summ_al['score_percent']:.4f} (diff {inv_diffs['score_absdiff_pp']:.2e}) A={summ_al['A_over_52'][0]} relRMS={summ_al['rel_rms']*100:.4f}% (diff {inv_diffs['rel_rms_absdiff']:.2e}) rotMed diff={inv_diffs['rotation_median_absdiff_deg']:.2e}deg -> passed={inv_passed}")

    # ---------------- 2. extra seeds 404/505 (pre-registered extension) ----------------
    extra_runs = {}
    extension_keys = []
    if extra_seeds:
        log(f"\n[2] Extra EXP-041 C1 seeds (extension robustness): {extra_seeds}")
        variant = M41.VARIANTS["C1_v2_budget4800"]
        stages = [dict(s) for s in variant["stages"]]
        for seed in extra_seeds:
            t_seed0 = time.perf_counter()
            key = f"seed{seed}_C1"
            tag = f"seed_{seed}_C1"
            log(f"  --- running {key} (same C1 pipeline/config/rule) ---")
            selected, sel_stats = {}, {}
            for comp in pipe["comp_records"]:
                cid = comp["component_id"]
                sel, sst = M39.select_tracks_039(pipe["pools"][cid], "random_uniform_multiview_2000", seed, cid)
                selected[cid] = sel
                sel_stats[f"comp{cid}"] = sst
            pinhole = M39.build_pinhole_context(base, pipe, selected)
            states, ba_infos, r0_info, nodes_run = {}, {}, {}, {}
            for cid in sorted(pinhole):
                pc = pinhole[cid]
                nodes = pc["comp"]["nodes"]
                nodes_run[cid] = list(nodes)
                init_state = M39.make_init_state_jointR(pc)
                r0_used, mean_r2 = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
                rr = M41.run_radial_variant_041(M41.PRIMARY_CFG, pc, init_state, r0_used, nodes, base["Kinfo"], stages,
                                                robust_mode=variant["robust_mode"], kps=base["kps"],
                                                trace_stage_names=(), do_cond=False)
                states[cid] = rr["state"]
                ba_infos[f"comp{cid}"] = rr["info"]
                r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": float(mean_r2)}
            out_sub = os.path.join(EXP_DIR, f"EXP-043_member_seed{seed}_C1.csv")
            ev = M39.evaluate_states_039(base, scene_map, states, nodes_run, tag, out_sub)
            summ = summarize_components(ev["metric"]["metric_score_percent"], ev["metric"]["breakdown"],
                                        ev["centers_eval"], ev["rotation_eval"],
                                        ev["metric"]["crosscheck_abs_diff_percent"], ev["submission_sha256"])
            sha = sha256_file(out_sub)
            centers, rotations = {}, {}
            for cid in sorted(nodes_run):
                for i, nm in enumerate(nodes_run[cid]):
                    centers[nm] = np.asarray(states[cid]["C"][i], dtype=np.float64).copy()
                    rotations[nm] = np.asarray(states[cid]["R"][i], dtype=np.float64).copy()
            vsub = verify_submission_csv(out_sub, metric_mod, base["names"], scene_map)
            ba_meta = {}
            for ck in ("comp0", "comp1"):
                b = ba_infos[ck]
                ba_meta[ck] = {
                    "final_stage": b["final_stage"], "final_stage_nfev": int(b["final_stage_nfev"]),
                    "final_stage_max_nfev": int(b["final_stage_max_nfev"]), "final_stage_status": int(b["final_stage_status"]),
                    "final_stage_success": bool(b["final_stage_success"]), "cap_hit": bool(b["final_stage_iteration_cap_hit"]),
                    "all_stages_success": bool(b["all_stages_success"]), "ok_ba_converged": bool(b["ok_ba_converged"]),
                    "strict_converged_all_stages": bool(b["strict_converged_all_stages"]),
                    "cost_final_objective": float(b["cost_final_final_dataset_final_objective"]),
                    "cost_initial_objective": float(b["cost_initial_final_dataset_final_objective"]),
                    "cost_final_fs4": float(b["cost_final_final_dataset_fs4"]),
                    "unweighted_cost_final_fs4": float(b["unweighted_cost_fs4_final_final_dataset"]),
                    "weighted_obs_rms_after_px": float(b["weighted_reproj_after"]["obs"]["rms_px"]),
                    "weighted_track_rms_after_px": float(b["weighted_reproj_after"]["track_rms"]["rms_px"]),
                    "unweighted_obs_rms_after_px": float(b["reproj_after"]["obs"]["rms_px"]),
                    "obs_median_after_px": float(b["reproj_after"]["obs"]["median_px"]),
                    "n_obs": int(b["n_obs"]), "n_points": int(b["n_points"]),
                    "k_min": float(b["k_stats"]["min"]), "k_max": float(b["k_stats"]["max"]),
                    "f_ratio_min": float(b["f_ratio_stats"]["min"]), "f_ratio_max": float(b["f_ratio_stats"]["max"]),
                    "min_depth_after": float(b["min_depth_after"]),
                    "weight_loss_fraction": float(b["weight_diag_final"]["weight_loss_fraction"]),
                    "n_obs_gt_8px": int(b["weight_diag_s3"]["n_obs_gt_8px"]),
                    "n_downweighted_lt1": int(b["weight_diag_final"]["n_downweighted_lt1"]),
                    "min_retained_weight_frac": float(b["coverage_integrity"]["min_retained_weight_frac"]),
                    "all_tracks_and_obs_retained": bool(b["coverage_integrity"]["all_tracks_and_obs_retained"]),
                    "zero_obs_images": list(b["coverage_integrity"]["zero_obs_images"]),
                    "pair_covered": int(b["coverage_after"]["pair_covered"]), "pair_possible": int(b["coverage_after"]["pair_possible"]),
                    "nfev_stages": [int(h["nfev"]) for h in b["stages"]],
                    "status_stages": [int(h["status"]) for h in b["stages"]],
                    "jacobian_checks_passed": bool(all(j["passed"] for j in b["jacobian_checks"])),
                    "n_stages": len(b["stages"]), "jacobian_checks": [{"stage": j["stage"], "passed": bool(j["passed"]), "max_rel_err": float(j["max_rel_err"])} for j in b["jacobian_checks"]],
                }
            sel_meta = {}
            for ck in ("comp0", "comp1"):
                s = sel_stats[ck]
                sel_meta[ck] = {"n_selected_tracks": int(s["n_selected_tracks"]),
                                "n_selected_observations": int(s["n_selected_observations"]),
                                "selected_mean_length": float(s["selected_mean_length"]),
                                "selected_track_ids_sha256_16": s["selected_track_ids_sha256_16"]}
            total_cost = ba_meta["comp0"]["cost_final_objective"] + ba_meta["comp1"]["cost_final_objective"]
            total_obs = ba_meta["comp0"]["n_obs"] + ba_meta["comp1"]["n_obs"]
            solutions[key] = {"key": key, "run_tag": tag, "role": "extension",
                              "centers": centers, "rotations": rotations,
                              "csv_file": os.path.basename(out_sub), "csv_sha256": sha,
                              "selection": sel_meta, "ba": ba_meta,
                              "cost": {"comp0": ba_meta["comp0"]["cost_final_objective"], "comp1": ba_meta["comp1"]["cost_final_objective"],
                                       "total": float(total_cost), "total_obs": int(total_obs),
                                       "mean_cost_per_obs": float(total_cost / total_obs)}}
            elapsed = float(time.perf_counter() - t_seed0)
            extension_keys.append(key)
            conv = {ck: {"final_stage_status": ba_meta[ck]["final_stage_status"],
                         "final_stage_nfev": ba_meta[ck]["final_stage_nfev"],
                         "strict_status2_noncap": bool(ba_meta[ck]["final_stage_success"] and ba_meta[ck]["final_stage_status"] == 2 and not ba_meta[ck]["cap_hit"]),
                         "all_stages_success": ba_meta[ck]["all_stages_success"],
                         "ok_ba_converged": ba_meta[ck]["ok_ba_converged"],
                         "jacobian_checks_passed": ba_meta[ck]["jacobian_checks_passed"],
                         "coverage_ok": bool(ba_meta[ck]["all_tracks_and_obs_retained"] and len(ba_meta[ck]["zero_obs_images"]) == 0)}
                    for ck in ("comp0", "comp1")}
            extra_runs[key] = {"tag": tag, "seed": int(seed), "timings_s": {"total_s": elapsed}, "selection": sel_meta,
                               "r0_sq": r0_info, "ba": ba_meta, "convergence": conv,
                               "eval": summ, "csv_file": os.path.basename(out_sub), "csv_sha256": sha,
                               "csv_verify": vsub, "pinhole_ba_summary": {
                                   ck: {"fixedR": M39.compact_pinhole_info(pinhole[int(ck[-1])]["rF"]["info"]),
                                        "jointR": M39.compact_pinhole_info(pinhole[int(ck[-1])]["rJ"]["info"])}
                                   for ck in ("comp0", "comp1")}}
            timings[f"extra_run_{key}_s"] = elapsed
            log(f"    selection: comp0 {sel_meta['comp0']['n_selected_tracks']} tracks/{sel_meta['comp0']['n_selected_observations']} obs (sha16 {sel_meta['comp0']['selected_track_ids_sha256_16']}); comp1 {sel_meta['comp1']['n_selected_tracks']}/{sel_meta['comp1']['n_selected_observations']} (sha16 {sel_meta['comp1']['selected_track_ids_sha256_16']})")
            for ck in ("comp0", "comp1"):
                bm = ba_meta[ck]
                log(f"    {ck}: final={bm['final_stage']} nfev={bm['final_stage_nfev']}/{bm['final_stage_max_nfev']} status={bm['final_stage_status']} success={bm['final_stage_success']} cap_hit={bm['cap_hit']} ok={bm['ok_ba_converged']} strict={bm['strict_converged_all_stages']} stages_nfev={bm['nfev_stages']} cost={bm['cost_final_objective']:.4f} wRMS={bm['weighted_obs_rms_after_px']:.4f} uRMS={bm['unweighted_obs_rms_after_px']:.4f} jac={bm['jacobian_checks_passed']} cov={bm['all_tracks_and_obs_retained'] and len(bm['zero_obs_images'])==0}")
            log(f"    EVAL {key}: score={summ['score_percent']:.4f}% mAA={summ['mAA_percent']:.4f}% cluster={summ['clusterness_percent']:.1f}% A={summ['A_over_52'][0]}/{summ['A_over_52'][1]} relRMS={summ['rel_rms']*100:.4f}% absMed={summ['abs_median_m']:.6f} rotMed={summ['rotation_median_deg']:.4f}deg | time={elapsed:.2f}s | csv_verify={vsub['passed']} | sha={sha[:16]}..")
        # verify selection rule reproduces stored seeds 101/202/303 ids (no BA)
        sel_rule_checks = {}
        for sd, key in zip([101, 202, 303], ["seed101_C1", "seed202_C1", "seed303_C1"]):
            ok_all = True
            got = {}
            for comp in pipe["comp_records"]:
                cid = comp["component_id"]
                _, sst = M39.select_tracks_039(pipe["pools"][cid], "random_uniform_multiview_2000", sd, cid)
                got[f"comp{cid}"] = sst["selected_track_ids_sha256_16"]
                ok_all = ok_all and (sst["selected_track_ids_sha256_16"] == solutions[key]["selection"][f"comp{cid}"]["selected_track_ids_sha256_16"])
            sel_rule_checks[str(sd)] = {"ok": bool(ok_all), "ids_sha16": got}
        log(f"  selection rule reproduction for stored seeds 101/202/303: {sel_rule_checks}")
    else:
        log("\n[2] Extra seeds skipped (EXP043_EXTRA_SEEDS empty/0)")
        sel_rule_checks = {}

    all_keys = [k for k, _ in CORE] + extension_keys
    S4 = [k for k, _ in CORE]
    S6 = list(all_keys) if extension_keys else None

    # parse projection delta for consensus (CSV 9-decimal rounding)
    proj_diag = {}
    for k in all_keys:
        mx = 0.0
        for nm in valid_names:
            R = solutions[k]["rotations"][nm]
            Rp = project_so3(R)
            mx = max(mx, geodesic_deg(R, Rp))
        proj_diag[k] = float(mx)

    # ---------------- 3. pairwise diagnostics ----------------
    log("\n[3] GT-free per-component Umeyama alignment & pairwise diagnostics")
    ordered_pairs = {}
    pair_summary_rows = []
    for A in all_keys:
        for B in all_keys:
            if A == B:
                continue
            ps = pairwise_one(solutions[A], solutions[B], nodes_by_comp, with_scale=True, same=False)
            pr = pairwise_one(solutions[A], solutions[B], nodes_by_comp, with_scale=False, same=False)
            ordered_pairs[f"{A}<-{B}"] = {"similarity": ps, "rigid": {kk: vv for kk, vv in pr.items() if kk != "per_camera"}}
            pair_summary_rows.append((A, B, ps, pr))
    # per pair (unordered A<B) print concise using target=A (earlier in order) <- B
    log("  ordered pairs (target <- source): center absRMS(mm)/relRMS(%)/rotRMS(deg) | scale s (sim) | rigid absRMS(mm)")
    for i, A in enumerate(all_keys):
        for j, B in enumerate(all_keys):
            if A == B:
                continue
            ps = ordered_pairs[f"{A}<-{B}"]["similarity"]
            pr = ordered_pairs[f"{A}<-{B}"]["rigid"]
            if i < j:
                log(f"    {A:<12} <- {B:<12}: absRMS={ps['center_abs_rms_m']*1000:7.2f}mm med={ps['center_abs_median_m']*1000:7.2f}mm relRMS={ps['center_rel_rms']*100:6.3f}% rotRMS={ps['rotation_rms_deg']:6.3f}deg rotMed={ps['rotation_median_deg']:6.3f}deg | s={ps['scales_s'][0]:.5f}/{ps['scales_s'][1]:.5f} | rigid absRMS={pr['center_abs_rms_m']*1000:7.2f}mm rotRMS={pr['rotation_rms_deg']:6.3f}deg")
            else:
                # store reverse direction only in compact form? already in ordered_pairs
                pass
    # pairwise summary stats over all ordered pairs / unordered pairs
    pair_stats = {}
    for subset_name, keys in [("S4", S4)] + ([("S6", S6)] if S6 else []):
        vals = []
        for i, A in enumerate(keys):
            for j, B in enumerate(keys):
                if i >= j:
                    continue
                ps = ordered_pairs[f"{A}<-{B}"]["similarity"]
                pr = ordered_pairs[f"{A}<-{B}"]["rigid"]
                vals.append({"A": A, "B": B, "abs_rms_mm": ps["center_abs_rms_m"] * 1000.0,
                             "abs_med_mm": ps["center_abs_median_m"] * 1000.0,
                             "rel_rms_pct": ps["center_rel_rms"] * 100.0,
                             "rot_rms_deg": ps["rotation_rms_deg"], "rot_med_deg": ps["rotation_median_deg"],
                             "scales_s": ps["scales_s"], "rigid_abs_rms_mm": pr["center_abs_rms_m"] * 1000.0,
                             "rigid_rel_rms_pct": pr["center_rel_rms"] * 100.0, "rigid_rot_rms_deg": pr["rotation_rms_deg"]})
        pair_stats[subset_name] = {
            "n_unordered_pairs": len(vals),
            "abs_rms_mm_min_median_max": [float(np.min([v["abs_rms_mm"] for v in vals])), float(np.median([v["abs_rms_mm"] for v in vals])), float(np.max([v["abs_rms_mm"] for v in vals]))],
            "rel_rms_pct_min_median_max": [float(np.min([v["rel_rms_pct"] for v in vals])), float(np.median([v["rel_rms_pct"] for v in vals])), float(np.max([v["rel_rms_pct"] for v in vals]))],
            "rot_rms_deg_min_median_max": [float(np.min([v["rot_rms_deg"] for v in vals])), float(np.median([v["rot_rms_deg"] for v in vals])), float(np.max([v["rot_rms_deg"] for v in vals]))],
            "rigid_abs_rms_mm_min_median_max": [float(np.min([v["rigid_abs_rms_mm"] for v in vals])), float(np.median([v["rigid_abs_rms_mm"] for v in vals])), float(np.max([v["rigid_abs_rms_mm"] for v in vals]))],
            "pairs": vals,
        }
        log(f"  {subset_name} pairwise (earlier<-later): absRMS mm min/med/max={pair_stats[subset_name]['abs_rms_mm_min_median_max']}; relRMS% {pair_stats[subset_name]['rel_rms_pct_min_median_max']}; rotRMS deg {pair_stats[subset_name]['rot_rms_deg_min_median_max']}; rigid absRMS {pair_stats[subset_name]['rigid_abs_rms_mm_min_median_max']}")

    # per-camera spread across all members after alignment to det_C1 reference
    spread = {"per_camera": {}, "component_summary": {}}
    aligned_to_det = {}
    for k in all_keys:
        if k == "det_C1":
            c_a = {nm: solutions[k]["centers"][nm].copy() for nm in valid_names}
            R_a = {nm: project_so3(solutions[k]["rotations"][nm]) for nm in valid_names}
            align_inf = {cid: {"scale_s": 1.0, "align_resid_rms_m": 0.0} for cid in nodes_by_comp}
        else:
            c_a, R_a, info = align_solution(solutions[k], solutions["det_C1"], nodes_by_comp, with_scale=True)
            align_inf = {cid: {"scale_s": info[cid]["scale_s"], "align_resid_rms_m": info[cid]["align_resid_rms_m"]} for cid in info}
        aligned_to_det[k] = {"centers": c_a, "rotations": R_a, "align_info": align_inf}
    scales_det = scene_scales(solutions["det_C1"], nodes_by_comp)
    for cid, nodes in nodes_by_comp.items():
        for nm in nodes:
            cs = np.stack([aligned_to_det[k]["centers"][nm] for k in all_keys], axis=0)
            mean_c = cs.mean(axis=0)
            center_rms_about_mean = float(np.sqrt(np.mean(np.sum((cs - mean_c) ** 2, axis=1))))
            center_rel_rms = center_rms_about_mean / max(scales_det[cid], 1e-12)
            Rs = [aligned_to_det[k]["rotations"][nm] for k in all_keys]
            rot_spread = float(np.sqrt(np.mean([geodesic_deg(Rs[0], Rs[i]) ** 2 for i in range(len(Rs))])))
            per_member_dev = {}
            for k in all_keys:
                per_member_dev[k] = {"center_dev_m": float(np.linalg.norm(aligned_to_det[k]["centers"][nm] - solutions["det_C1"]["centers"][nm])),
                                     "rot_dev_deg": float(geodesic_deg(aligned_to_det[k]["rotations"][nm], project_so3(solutions["det_C1"]["rotations"][nm])))}
            spread["per_camera"][nm] = {"component": cid, "center_spread_rms_m": center_rms_about_mean,
                                        "center_spread_rel_rms": center_rel_rms, "rot_spread_rms_deg": rot_spread,
                                        "per_member_dev": per_member_dev}
    for cid in sorted(nodes_by_comp):
        items = [spread["per_camera"][nm] for nm in nodes_by_comp[cid]]
        spread["component_summary"][f"comp{cid}"] = {
            "mean_center_spread_rms_m": float(np.mean([x["center_spread_rms_m"] for x in items])),
            "mean_center_spread_rel_rms": float(np.mean([x["center_spread_rel_rms"] for x in items])),
            "mean_rot_spread_rms_deg": float(np.mean([x["rot_spread_rms_deg"] for x in items])),
            "max_center_spread_rms_m": float(np.max([x["center_spread_rms_m"] for x in items])),
            "max_rot_spread_rms_deg": float(np.max([x["rot_spread_rms_deg"] for x in items])),
        }
    top_center = sorted(valid_names, key=lambda nm: -spread["per_camera"][nm]["center_spread_rms_m"])[:6]
    top_rot = sorted(valid_names, key=lambda nm: -spread["per_camera"][nm]["rot_spread_rms_deg"])[:6]
    log(f"  cross-member spread (aligned to det_C1): comp0 mean center {spread['component_summary']['comp0']['mean_center_spread_rms_m']*1000:.2f}mm ({spread['component_summary']['comp0']['mean_center_spread_rel_rms']*100:.3f}%), rot {spread['component_summary']['comp0']['mean_rot_spread_rms_deg']:.3f}deg | comp1 center {spread['component_summary']['comp1']['mean_center_spread_rms_m']*1000:.2f}mm ({spread['component_summary']['comp1']['mean_center_spread_rel_rms']*100:.3f}%), rot {spread['component_summary']['comp1']['mean_rot_spread_rms_deg']:.3f}deg")
    log("  top center-spread cameras: " + ", ".join(f"{nm}={spread['per_camera'][nm]['center_spread_rms_m']*1000:.2f}mm({spread['per_camera'][nm]['center_spread_rel_rms']*100:.2f}%)" for nm in top_center))
    log("  top rotation-spread cameras: " + ", ".join(f"{nm}={spread['per_camera'][nm]['rot_spread_rms_deg']:.3f}deg" for nm in top_rot))

    # ---------------- 4. member evaluation & cost diagnostics ----------------
    log("\n[4] Member solutions: BA objective/cost, convergence, GT evaluation, cost-vs-error diagnostics")
    member_eval = {}
    member_overall_rows = []
    for key in all_keys:
        sol = solutions[key]
        if key in member_repro:
            summ = member_repro[key]["recomputed_vs_csv"]
            csvf = sol["csv_file"]
            csv_sha = sol["csv_sha256"]
        else:
            summ = extra_runs[key]["eval"]
            csvf = sol["csv_file"]
            csv_sha = sol["csv_sha256"]
        member_eval[key] = summ
        b0, b1 = sol["ba"]["comp0"], sol["ba"]["comp1"]
        row = {
            "key": key, "role": sol["role"], "csv_file": csvf, "csv_sha256": csv_sha,
            "n_obs_comp0": b0["n_obs"], "n_obs_comp1": b1["n_obs"], "total_obs": sol["cost"]["total_obs"],
            "cost_comp0": sol["cost"]["comp0"], "cost_comp1": sol["cost"]["comp1"], "cost_total": sol["cost"]["total"],
            "mean_cost_per_obs": sol["cost"]["mean_cost_per_obs"],
            "cost_fs4_total": b0["cost_final_fs4"] + b1["cost_final_fs4"],
            "unweighted_cost_fs4_total": b0["unweighted_cost_final_fs4"] + b1["unweighted_cost_final_fs4"],
            "weighted_obs_rms_after_comp0": b0["weighted_obs_rms_after_px"], "weighted_obs_rms_after_comp1": b1["weighted_obs_rms_after_px"],
            "unweighted_obs_rms_after_comp0": b0["unweighted_obs_rms_after_px"], "unweighted_obs_rms_after_comp1": b1["unweighted_obs_rms_after_px"],
            "conv_comp0": {"nfev": b0["final_stage_nfev"], "status": b0["final_stage_status"], "success": b0["final_stage_success"],
                           "cap_hit": b0["cap_hit"], "ok": b0["ok_ba_converged"], "strict": b0["strict_converged_all_stages"],
                           "all_stages_success": b0["all_stages_success"], "nfev_stages": b0["nfev_stages"], "status_stages": b0["status_stages"]},
            "conv_comp1": {"nfev": b1["final_stage_nfev"], "status": b1["final_stage_status"], "success": b1["final_stage_success"],
                           "cap_hit": b1["cap_hit"], "ok": b1["ok_ba_converged"], "strict": b1["strict_converged_all_stages"],
                           "all_stages_success": b1["all_stages_success"], "nfev_stages": b1["nfev_stages"], "status_stages": b1["status_stages"]},
            "weight_loss_frac_comp0": b0["weight_loss_fraction"], "weight_loss_frac_comp1": b1["weight_loss_fraction"],
            "frac_obs_gt_8px_comp0": b0["n_obs_gt_8px"] / b0["n_obs"], "frac_obs_gt_8px_comp1": b1["n_obs_gt_8px"] / b1["n_obs"],
            "score_percent": summ["score_percent"], "mAA_percent": summ["mAA_percent"], "clusterness_percent": summ["clusterness_percent"],
            "A_over_52": summ["A_over_52"], "abs_median_m": summ["abs_median_m"], "abs_rms_m": summ["abs_rms_m"],
            "rel_median": summ["rel_median"], "rel_rms": summ["rel_rms"],
            "rotation_median_deg": summ["rotation_median_deg"], "rotation_rms_deg": summ["rotation_rms_deg"],
            "per_scene_rel_median": {sc: per_scene.get("rel_median") for sc, per_scene in summ["per_scene"].items()},
            "per_scene_metric_mAA": {sc: md["mAA"] for sc, md in summ["metric_per_gt_scene"].items()},
        }
        member_overall_rows.append(row)
        log(f"  [{key}] role={sol['role']} obs={row['total_obs']} cost={row['cost_total']:.2f} ({row['mean_cost_per_obs']:.4f}/obs) | conv c0 {row['conv_comp0']['nfev']}/{row['conv_comp0']['status']} ok={row['conv_comp0']['ok']} c1 {row['conv_comp1']['nfev']}/{row['conv_comp1']['status']} ok={row['conv_comp1']['ok']} | wRMS c0/c1={row['weighted_obs_rms_after_comp0']:.3f}/{row['weighted_obs_rms_after_comp1']:.3f}")
        log(f"      eval: score={summ['score_percent']:.4f}% mAA={summ['mAA_percent']:.4f}% cluster={summ['clusterness_percent']:.1f} A={summ['A_over_52'][0]}/52 | absMed={summ['abs_median_m']:.6f} absRMS={summ['abs_rms_m']:.6f} relMed={summ['rel_median']*100:.4f}% relRMS={summ['rel_rms']*100:.4f}% | rotMed={summ['rotation_median_deg']:.4f}deg rotRMS={summ['rotation_rms_deg']:.4f}deg | ET mAA={summ['metric_per_gt_scene']['ET']['mAA']*100:.2f}% another_ET mAA={summ['metric_per_gt_scene']['another_ET']['mAA']*100:.2f}%")

    # cost vs error correlations (eval-only diagnostic)
    def corr_dict(xs, ys):
        xs = np.asarray(xs, float); ys = np.asarray(ys, float)
        if len(xs) < 3 or np.std(xs) < 1e-15 or np.std(ys) < 1e-15:
            return None
        return float(np.corrcoef(xs, ys)[0, 1])
    def rankdata(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), float)
        # average ties
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks
    def spearman(xs, ys):
        return corr_dict(rankdata(xs), rankdata(ys))
    corr_sets = {}
    for subset_name, keys in [("S4", S4)] + ([("S6", S6)] if S6 else []):
        mrows = [r for r in member_overall_rows if r["key"] in keys]
        corr_sets[subset_name] = {}
        for metric_name in ["rel_rms", "abs_rms_m", "score_percent", "mAA_percent", "rotation_rms_deg"]:
            yv = [r[metric_name] for r in mrows]
            corr_sets[subset_name][f"cost_total_vs_{metric_name}"] = {"pearson": corr_dict([r["cost_total"] for r in mrows], yv),
                                                                       "spearman": spearman([r["cost_total"] for r in mrows], yv)}
            corr_sets[subset_name][f"mean_cost_per_obs_vs_{metric_name}"] = {"pearson": corr_dict([r["mean_cost_per_obs"] for r in mrows], yv),
                                                                              "spearman": spearman([r["mean_cost_per_obs"] for r in mrows], yv)}
        corr_sets[subset_name]["cost_total_vs_total_obs"] = {"pearson": corr_dict([r["cost_total"] for r in mrows], [r["total_obs"] for r in mrows]),
                                                             "spearman": spearman([r["cost_total"] for r in mrows], [r["total_obs"] for r in mrows])}
    log(f"  cost diagnostics (S4): cost_total vs relRMS pearson={corr_sets['S4']['cost_total_vs_rel_rms']['pearson']} spearman={corr_sets['S4']['cost_total_vs_rel_rms']['spearman']}; mean_cost/obs vs relRMS spearman={corr_sets['S4']['mean_cost_per_obs_vs_rel_rms']['spearman']}; cost_total vs total_obs spearman={corr_sets['S4']['cost_total_vs_total_obs']['spearman']}")

    # ---------------- 5. GT-free candidates: M1/M2/M3 ----------------
    log("\n[5] GT-free selection / consensus methods (posed using only restored/aligned poses and BA costs)")
    # symmetric pairwise distances for M1 over all_keys
    n_keys = len(all_keys)
    d_center = np.zeros((n_keys, n_keys)); d_rot = np.zeros((n_keys, n_keys))
    for i, A in enumerate(all_keys):
        for j in range(i + 1, n_keys):
            B = all_keys[j]
            pBA = pairwise_one(solutions[A], solutions[B], nodes_by_comp, with_scale=True)  # target A, source B
            pAB = pairwise_one(solutions[B], solutions[A], nodes_by_comp, with_scale=True)  # target B, source A
            d_center[i, j] = d_center[j, i] = 0.5 * (pBA["center_rel_rms"] + pAB["center_rel_rms"])
            d_rot[i, j] = d_rot[j, i] = 0.5 * (pBA["rotation_rms_deg"] + pAB["rotation_rms_deg"])
    d_comb = np.sqrt((100.0 * d_center) ** 2 + d_rot ** 2)
    np.fill_diagonal(d_center, 0.0); np.fill_diagonal(d_rot, 0.0); np.fill_diagonal(d_comb, 0.0)

    def medoid_choice(keys, D):
        idxs = [all_keys.index(k) for k in keys]
        rows = []
        for k in keys:
            i = all_keys.index(k)
            others = [j for j in idxs if j != i]
            mean_d = float(np.mean([D[i, j] for j in others]))
            med_d = float(np.median([D[i, j] for j in others]))
            rows.append({"key": k, "mean_distance": mean_d, "median_distance": med_d, "index": i})
        best = sorted(rows, key=lambda r: (r["mean_distance"], r["median_distance"], r["index"]))[0]
        return best["key"], rows

    def make_copy_solution(sol, label, meta):
        return {"centers": {nm: sol["centers"][nm].copy() for nm in valid_names},
                "rotations": {nm: sol["rotations"][nm].copy() for nm in valid_names},
                "meta": {"kind": "member_copy", "label": label, **meta}}

    candidates = {}  # (subset, method) -> dict with solution, meta
    sub_meta = {}
    for subset_name, keys in [("S4", S4)] + ([("S6", S6)] if S6 else []):
        sub_meta[subset_name] = {}
        # M1 center medoid
        choice_center, rows_center = medoid_choice(keys, d_center)
        sub_meta[subset_name]["M1_medoid_center"] = {"chosen": choice_center, "candidate_distances": rows_center}
        candidates[(subset_name, "M1_medoid_center")] = make_copy_solution(solutions[choice_center], "M1_medoid_center", {"selected_member": choice_center})
        # M1 combined medoid
        choice_comb, rows_comb = medoid_choice(keys, d_comb)
        sub_meta[subset_name]["M1_medoid_center_rot"] = {"chosen": choice_comb, "candidate_distances": rows_comb}
        candidates[(subset_name, "M1_medoid_center_rot")] = make_copy_solution(solutions[choice_comb], "M1_medoid_center_rot", {"selected_member": choice_comb})
        # M2 variants
        ref_key = "det_C1" if "det_C1" in keys else keys[0]
        cons_med = build_consensus(keys, ref_key, solutions, nodes_by_comp, center_mode="median", rot_mode="chordal")
        candidates[(subset_name, "M2_median_center_chordal_rot")] = cons_med
        cons_mean = build_consensus(keys, ref_key, solutions, nodes_by_comp, center_mode="mean", rot_mode="chordal")
        candidates[(subset_name, "M2_mean_center_chordal_rot")] = cons_mean
        cons_medrot = build_consensus(keys, ref_key, solutions, nodes_by_comp, center_mode="median", rot_mode="medoid")
        candidates[(subset_name, "M2_median_center_medoid_rot")] = cons_medrot
        # M3 raw cost
        choice_cost = sorted(keys, key=lambda k: (solutions[k]["cost"]["total"], all_keys.index(k)))[0]
        candidates[(subset_name, "M3_raw_cost")] = make_copy_solution(solutions[choice_cost], "M3_raw_cost", {"selected_member": choice_cost})
        # M3 mean cost per obs
        choice_meanobs = sorted(keys, key=lambda k: (solutions[k]["cost"]["mean_cost_per_obs"], all_keys.index(k)))[0]
        candidates[(subset_name, "M3_mean_cost_per_obs")] = make_copy_solution(solutions[choice_meanobs], "M3_mean_cost_per_obs", {"selected_member": choice_meanobs})
        sub_meta[subset_name]["M3_raw_cost"] = {"chosen": choice_cost, "cost_total": {k: solutions[k]["cost"]["total"] for k in keys}}
        sub_meta[subset_name]["M3_mean_cost_per_obs"] = {"chosen": choice_meanobs, "mean_cost_per_obs": {k: solutions[k]["cost"]["mean_cost_per_obs"] for k in keys}}
        log(f"  [{subset_name}] M1 center -> {choice_center}; M1 center+rot -> {choice_comb}; M3 raw cost -> {choice_cost} (total {solutions[choice_cost]['cost']['total']:.2f}); M3 mean cost/obs -> {choice_meanobs} ({solutions[choice_meanobs]['cost']['mean_cost_per_obs']:.4f}/obs)")
        log(f"  [{subset_name}] M2 alignment scales to ref {ref_key}: " + "; ".join(f"{k}: s0/s1={cons_med['meta']['alignment'][k][0]['scale_s']:.5f}/{cons_med['meta']['alignment'][k][1]['scale_s']:.5f} resid_c0/c1={cons_med['meta']['alignment'][k][0]['align_resid_rms_m']*1000:.2f}/{cons_med['meta']['alignment'][k][1]['align_resid_rms_m']*1000:.2f}mm" for k in keys))
        log(f"  [{subset_name}] M2 chordal vs Markley quaternion mean max angle diff = {cons_med['meta']['quat_vs_chordal_diag']['quat_vs_chordal_max_deg']:.3e} deg; rotation ortho_err={cons_med['meta']['rotation_orthogonality_err']:.2e} det_err={cons_med['meta']['rotation_det_abs_err']:.2e}")

    # ---------------- 6. evaluate candidates ----------------
    log("\n[6] Evaluate no-GT candidates with official metric / centers / rotations (GT used here for evaluation only)")
    eval_results = {}
    for (subset_name, method), cand in candidates.items():
        out_name = f"EXP-043_submission_{method}_{subset_name}.csv"
        out_path = os.path.join(EXP_DIR, out_name)
        states = {cid: {"C": np.stack([cand["centers"][nm] for nm in nodes], axis=0),
                        "R": np.stack([cand["rotations"][nm] for nm in nodes], axis=0)} for cid, nodes in nodes_by_comp.items()}
        ev = M39.evaluate_states_039(base, scene_map, states, nodes_by_comp, f"{method}_{subset_name}", out_path)
        summ = summarize_components(ev["metric"]["metric_score_percent"], ev["metric"]["breakdown"],
                                    ev["centers_eval"], ev["rotation_eval"],
                                    ev["metric"]["crosscheck_abs_diff_percent"], ev["submission_sha256"])
        vsub = verify_submission_csv(out_path, metric_mod, base["names"], scene_map)
        meta = cand["meta"]
        eval_results[f"{subset_name}:{method}"] = {
            "subset": subset_name, "method": method, "submission_file": out_name,
            "submission_sha256": ev["submission_sha256"], "summary": summ, "submission_verify": vsub,
            "selected_member": meta.get("selected_member"), "meta": meta,
        }
        log(f"  [{subset_name}] {method:<32} score={summ['score_percent']:7.4f}% mAA={summ['mAA_percent']:7.4f}% cluster={summ['clusterness_percent']:5.1f}% A={summ['A_over_52'][0]:2d}/52 | absMed={summ['abs_median_m']:.6f} absRMS={summ['abs_rms_m']:.6f} relMed={summ['rel_median']*100:.4f}% relRMS={summ['rel_rms']*100:.4f}% | rotMed={summ['rotation_median_deg']:.4f} rotRMS={summ['rotation_rms_deg']:.4f}deg | csv_ok={vsub['passed']} sha={ev['submission_sha256'][:12]}.." + (f" (member={meta.get('selected_member')})" if meta.get("selected_member") else ""))

    # ---------------- 7. leave-one-out consensus ----------------
    log("\n[7] Leave-one-out stability of primary M2 consensus")
    loo_results = {}
    loo_ranges = {}
    for subset_name, keys in [("S4", S4)] + ([("S6", S6)] if S6 else []):
        rows = []
        for drop in keys:
            members = [k for k in keys if k != drop]
            ref_key = "det_C1" if "det_C1" in members else members[0]
            cons = build_consensus(members, ref_key, solutions, nodes_by_comp, center_mode="median", rot_mode="chordal")
            tmp_csv = os.path.join(TMP_DIR, f"loo_{subset_name}_drop_{drop}.csv")
            states = {cid: {"C": np.stack([cons["centers"][nm] for nm in nodes], axis=0),
                            "R": np.stack([cons["rotations"][nm] for nm in nodes], axis=0)} for cid, nodes in nodes_by_comp.items()}
            ev = M39.evaluate_states_039(base, scene_map, states, nodes_by_comp, f"LOO_{subset_name}_drop_{drop}", tmp_csv)
            summ = summarize_components(ev["metric"]["metric_score_percent"], ev["metric"]["breakdown"],
                                        ev["centers_eval"], ev["rotation_eval"],
                                        ev["metric"]["crosscheck_abs_diff_percent"], ev["submission_sha256"])
            strong, partial = judge_criteria(summ, True)  # apply against sanity later; judge refined below
            rows.append({"dropped": drop, "members": members, "reference": ref_key, "summary": summ,
                         "quat_vs_chordal_max_deg": cons["meta"]["quat_vs_chordal_diag"]["quat_vs_chordal_max_deg"],
                         "rotation_orthogonality_err": cons["meta"]["rotation_orthogonality_err"]})
        loo_results[subset_name] = rows
        log(f"  [{subset_name}] LOO M2 consensus (drop -> score/mAA/cluster/A relRMS% absMed rotMed):")
        for r in rows:
            s = r["summary"]
            log(f"      drop {r['dropped']:<12}: {s['score_percent']:.4f}/{s['mAA_percent']:.4f}/{s['clusterness_percent']:.1f} A={s['A_over_52'][0]}/52 relRMS={s['rel_rms']*100:.4f}% absMed={s['abs_median_m']:.6f} rotMed={s['rotation_median_deg']:.4f}deg | members={r['members']}")
        for field in ["score_percent", "mAA_percent", "rel_rms", "abs_median_m", "abs_rms_m", "rotation_median_deg"]:
            vals = [r["summary"][field] for r in rows]
            loo_ranges[subset_name + "_range_" + field] = [float(np.min(vals)), float(np.max(vals))]

    # ---------------- 8. oracle diagnostics (GT used, clearly labeled) ----------------
    log("\n[8] ORACLE diagnostics (GT used for selection only; NOT no-GT methods / NOT in criteria)")
    oracle = {}
    # best member by metric, by center
    best_metric_key = sorted(S4, key=lambda k: (-member_eval[k]["score_percent"], -member_eval[k]["mAA_percent"], member_eval[k]["rel_rms"], all_keys.index(k)))[0]
    best_center_key = sorted(S4, key=lambda k: (member_eval[k]["rel_rms"], member_eval[k]["abs_rms_m"], all_keys.index(k)))[0]
    oracle["best_member_by_metric_S4"] = {"chosen": best_metric_key, "summary": member_eval[best_metric_key]}
    oracle["best_member_by_center_S4"] = {"chosen": best_center_key, "summary": member_eval[best_center_key]}
    # oracle per-camera center: aligned members to det_C1; pick member center min GT abs error per camera; chordal mean rotations
    gt_centers = {nm: np.asarray(-base["labels"][nm]["R"].T @ base["labels"][nm]["t"], dtype=np.float64) for nm in valid_names}
    oracle_centers, oracle_rots = {}, {}
    oracle_choice = {}
    for cid, nodes in nodes_by_comp.items():
        # per GT scene Umeyama align reference for fair per-camera error measurement (similarity)
        pts_al = np.stack([np.stack([aligned_to_det[k]["centers"][nm] for nm in nodes], axis=1) for k in S4], axis=0)  # (n_sol,3,n_node)
        g = np.stack([gt_centers[nm] for nm in nodes], axis=1)
        # evaluate each aligned solution's per-camera error after its own Umeyama to GT (same as eval protocol)
        errs_by_sol = {}
        for k in S4:
            u = np.stack([aligned_to_det[k]["centers"][nm] for nm in nodes], axis=1)
            # align aligned_to_det[k] to GT via Umeyama
            s_g, Q_g, t_g = umeyama_similarity(u, g, with_scale=True)
            ua = s_g * (Q_g @ u) + t_g[:, None]
            errs_by_sol[k] = np.linalg.norm(ua - g, axis=0)
        for ii, nm in enumerate(nodes):
            best_k = min(S4, key=lambda k: (errs_by_sol[k][ii], all_keys.index(k)))
            oracle_choice[nm] = best_k
            # use raw GT-aligned position of chosen member in common frame: choose its aligned_to_det center + rotate all rotations? 
            # For an honest oracle center upper bound in the det_C1 frame: use aligned_to_det[best_k] center (consistent common frame)
            oracle_centers[nm] = aligned_to_det[best_k]["centers"][nm].copy()
        # rotations: chordal mean of aligned members
        for nm in nodes:
            oracle_rots[nm] = project_so3(chordal_mean_so3([aligned_to_det[k]["rotations"][nm] for k in S4]))
    tmp_oracle = os.path.join(TMP_DIR, "oracle_per_camera_center.csv")
    states_or = {cid: {"C": np.stack([oracle_centers[nm] for nm in nodes], axis=0),
                       "R": np.stack([oracle_rots[nm] for nm in nodes], axis=0)} for cid, nodes in nodes_by_comp.items()}
    ev_or = M39.evaluate_states_039(base, scene_map, states_or, nodes_by_comp, "oracle_per_camera_center_S4", tmp_oracle)
    summ_or = summarize_components(ev_or["metric"]["metric_score_percent"], ev_or["metric"]["breakdown"],
                                   ev_or["centers_eval"], ev_or["rotation_eval"],
                                   ev_or["metric"]["crosscheck_abs_diff_percent"], ev_or["submission_sha256"])
    oracle["per_camera_center_oracle_S4"] = {"chosen_member_per_camera": oracle_choice, "summary": summ_or}
    log(f"  ORACLE best member by metric (S4): {best_metric_key} -> {member_eval[best_metric_key]['score_percent']:.4f}/{member_eval[best_metric_key]['mAA_percent']:.4f}/100 relRMS={member_eval[best_metric_key]['rel_rms']*100:.4f}% (diagnostic only)")
    log(f"  ORACLE best member by center (S4): {best_center_key} -> relRMS={member_eval[best_center_key]['rel_rms']*100:.4f}% score={member_eval[best_center_key]['score_percent']:.4f} (diagnostic only)")
    log(f"  ORACLE per-camera GT-best center + chordal mean rot (S4, in det_C1 frame): score={summ_or['score_percent']:.4f}% mAA={summ_or['mAA_percent']:.4f}% A={summ_or['A_over_52'][0]}/52 relRMS={summ_or['rel_rms']*100:.4f}% absMed={summ_or['abs_median_m']:.6f} rotMed={summ_or['rotation_median_deg']:.4f}deg (diagnostic only)")

    # ---------------- 9. criteria / verdict ----------------
    san_all = bool(san_static["umeyama"]["passed"] and san_static["so3_mean"]["passed"]
                   and san_static["pose_convention"]["passed"] and san_csv_rt["passed"]
                   and core_repro_all_passed and inv_passed)
    # per-candidate criteria
    criteria = {"sanity_all_passed": san_all, "sanity_components": {
        "static_umeyama": san_static["umeyama"]["passed"], "static_so3_mean": san_static["so3_mean"]["passed"],
        "static_pose_convention": san_static["pose_convention"]["passed"], "synthetic_csv_roundtrip": san_csv_rt["passed"],
        "core_reproduction": core_repro_all_passed, "alignment_invariance": inv_passed,
        "ra_ta_pools_reproduction": bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])},
        "thresholds": {"score_percent": ARCH_SCORE, "mAA_percent": ARCH_MAA, "rel_rms": ARCH_RELRMS, "clusterness_percent": 100.0},
        "candidates": {}, "primary": {}, "oracle_diagnostic": {}, "extension_check": {}}
    for key, item in eval_results.items():
        strong, partial = judge_criteria(item["summary"], san_all)
        criteria["candidates"][key] = {"strong_positive": strong, "partial_positive": partial,
                                       "any_positive": bool(strong or partial)}
    prim_key = "S4:M2_median_center_chordal_rot"
    prim_summ = eval_results[prim_key]["summary"]
    prim_strong, prim_partial = judge_criteria(prim_summ, san_all)
    criteria["primary"] = {
        "method": "M2_median_center_chordal_rot", "subset": "S4",
        "strong_positive": prim_strong, "partial_positive": prim_partial,
        "rel_rms_improved_vs_baseline": bool(prim_summ["rel_rms"] < ARCH_RELRMS - 1e-12),
        "metric_not_lower_vs_baseline": bool(prim_summ["score_percent"] >= ARCH_SCORE - 1e-9 and prim_summ["mAA_percent"] >= ARCH_MAA - 1e-9),
        "clusterness_100": bool(abs(prim_summ["clusterness_percent"] - 100.0) < 1e-9),
        "verdict": "positive_strong" if prim_strong else ("positive_partial" if prim_partial else "negative_or_partial"),
    }
    # other methods on S4
    other_pos = [k for k, v in criteria["candidates"].items() if k.startswith("S4:") and not k.endswith("M2_median_center_chordal_rot") and v["any_positive"]]
    other_strong = [k for k in other_pos if criteria["candidates"][k]["strong_positive"]]
    other_partial = [k for k in other_pos if criteria["candidates"][k]["partial_positive"] and not criteria["candidates"][k]["strong_positive"]]
    criteria["other_no_gt_methods_S4"] = {"positive_methods": other_pos, "strong": other_strong, "partial": other_partial}
    # extension checks
    if S6:
        for method in ["M1_medoid_center", "M1_medoid_center_rot", "M2_median_center_chordal_rot", "M2_mean_center_chordal_rot",
                       "M2_median_center_medoid_rot", "M3_raw_cost", "M3_mean_cost_per_obs"]:
            key = f"S6:{method}"
            if key in criteria["candidates"]:
                criteria["extension_check"][key] = dict(criteria["candidates"][key])
    # LOO dependence flags
    loo_report = {}
    for subset_name, rows in loo_results.items():
        # evaluate LOO rows against thresholds using san_all
        row_flags = []
        for r in rows:
            s, p = judge_criteria(r["summary"], san_all)
            row_flags.append({"dropped": r["dropped"], "strong_positive": s, "partial_positive": p, "any_positive": bool(s or p),
                              "rel_rms_improved_vs_baseline": bool(r["summary"]["rel_rms"] < ARCH_RELRMS - 1e-12),
                              "metric_not_lower_vs_baseline": bool(r["summary"]["score_percent"] >= ARCH_SCORE - 1e-9 and r["summary"]["mAA_percent"] >= ARCH_MAA - 1e-9)})
        full_any = criteria["candidates"].get(f"{subset_name}:M2_median_center_chordal_rot", {}).get("any_positive", False)
        loo_pos = [x["dropped"] for x in row_flags if x["any_positive"]]
        loo_report[subset_name] = {
            "flags": row_flags,
            "loo_positive_dropped_list": loo_pos,
            "gain_only_by_excluding_member": bool((not full_any) and len(loo_pos) > 0),
            "depends_on_member": bool(full_any and len(loo_pos) < len(row_flags)),
        }
        log(f"  LOO {subset_name} criteria: full_any={full_any} loo_positive_when_dropping={loo_pos} gain_only_by_excluding_member={loo_report[subset_name]['gain_only_by_excluding_member']}")
    criteria["leave_one_out"] = loo_report
    criteria["overall"] = {
        "primary_verdict": criteria["primary"]["verdict"],
        "primary_strong_positive": bool(prim_strong), "primary_partial_positive": bool(prim_partial),
        "other_methods_positive_on_S4": other_pos,
        "any_no_gt_method_positive_on_S4": bool(prim_strong or prim_partial or len(other_pos) > 0),
        "exploratory_note": "Other pre-registered no-GT methods passing criteria are exploratory (not primary). Oracle diagnostics excluded." if (other_pos and not (prim_strong or prim_partial)) else "",
    }
    log("\n[9] Pre-registered criteria summary")
    log(f"  sanity_all_passed={san_all} {criteria['sanity_components']}")
    log(f"  PRIMARY S4 M2_median_center_chordal_rot: strong={prim_strong} partial={prim_partial} -> {criteria['primary']['verdict']}")
    for key in [k for k in eval_results if k.startswith("S4:")]:
        c = criteria["candidates"][key]
        s = eval_results[key]["summary"]
        log(f"    S4 {key.split(':',1)[1]:<32}: score={s['score_percent']:.4f} mAA={s['mAA_percent']:.4f} relRMS={s['rel_rms']*100:.4f}% strong={c['strong_positive']} partial={c['partial_positive']}")
    if S6:
        for key in [k for k in eval_results if k.startswith("S6:")]:
            c = criteria["candidates"][key]
            s = eval_results[key]["summary"]
            log(f"    S6 {key.split(':',1)[1]:<32}: score={s['score_percent']:.4f} mAA={s['mAA_percent']:.4f} relRMS={s['rel_rms']*100:.4f}% strong={c['strong_positive']} partial={c['partial_positive']} (robustness check only)")
    log(f"  other no-GT methods positive on S4: {other_pos}")

    # ---------------- 10. summary CSV ----------------
    def row_from_summary(section, method, subset, s, selected="", oracle=False, extra=None):
        et_m = s["metric_per_gt_scene"].get("ET", {}).get("mAA")
        an_m = s["metric_per_gt_scene"].get("another_ET", {}).get("mAA")
        r = {
            "section": section, "method": method, "subset": subset, "selected_member": selected, "oracle_diagnostic": bool(oracle),
            "clusterness_percent": s["clusterness_percent"], "score_percent": s["score_percent"], "mAA_percent": s["mAA_percent"],
            "A_over_52": f"{s['A_over_52'][0]}/{s['A_over_52'][1]}",
            "abs_median_m": s["abs_median_m"], "abs_rms_m": s["abs_rms_m"],
            "rel_median": s["rel_median"], "rel_rms": s["rel_rms"],
            "rotation_median_deg": s["rotation_median_deg"], "rotation_mean_deg": s["rotation_mean_deg"],
            "rotation_rms_deg": s["rotation_rms_deg"],
            "ET_mAA_percent": None if et_m is None else et_m * 100.0,
            "another_ET_mAA_percent": None if an_m is None else an_m * 100.0,
            "submission_file": "", "submission_sha256": s.get("submission_sha256"),
            "strong_positive": "", "partial_positive": "", "notes": "",
        }
        if extra:
            r.update(extra)
        return r
    summary_rows = []
    for k in all_keys:
        s = member_eval[k]
        summary_rows.append(row_from_summary("member_core_repro" if k in S4 else "member_extension_seed", k, "S4" if k in S4 else "S6", s,
                                             extra={"submission_file": solutions[k]["csv_file"]}))
    for key, item in eval_results.items():
        subset, method = key.split(":", 1)
        s = item["summary"]
        c = criteria["candidates"][key]
        summary_rows.append(row_from_summary(f"candidate_{subset}", method, subset, s,
                                             selected=item.get("selected_member") or "",
                                             extra={"submission_file": item["submission_file"],
                                                    "submission_sha256": item["submission_sha256"],
                                                    "strong_positive": c["strong_positive"], "partial_positive": c["partial_positive"]}))
    for subset_name, rows in loo_results.items():
        for r in rows:
            summary_rows.append(row_from_summary(f"LOO_{subset_name}", "M2_median_center_chordal_rot", subset_name, r["summary"],
                                                 selected=f"drop={r['dropped']}", extra={"submission_file": "", "submission_sha256": r["summary"].get("submission_sha256")}))
    summary_rows.append(row_from_summary("ORACLE_diagnostic", "oracle_best_member_metric_S4", "S4", oracle["best_member_by_metric_S4"]["summary"],
                                         selected=oracle["best_member_by_metric_S4"]["chosen"], oracle=True))
    summary_rows.append(row_from_summary("ORACLE_diagnostic", "oracle_best_member_center_S4", "S4", oracle["best_member_by_center_S4"]["summary"],
                                         selected=oracle["best_member_by_center_S4"]["chosen"], oracle=True))
    summary_rows.append(row_from_summary("ORACLE_diagnostic", "oracle_per_camera_center_S4", "S4", oracle["per_camera_center_oracle_S4"]["summary"],
                                         selected="per-camera GT-best", oracle=True))
    csv_fields = ["section", "method", "subset", "selected_member", "oracle_diagnostic", "clusterness_percent", "score_percent",
                  "mAA_percent", "A_over_52", "abs_median_m", "abs_rms_m", "rel_median", "rel_rms", "rotation_median_deg",
                  "rotation_mean_deg", "rotation_rms_deg", "ET_mAA_percent", "another_ET_mAA_percent", "submission_file",
                  "submission_sha256", "strong_positive", "partial_positive", "notes"]
    with open(OUT_SUMMARY_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in csv_fields})

    # ---------------- 11. cleanup / integrity / results JSON ----------------
    log("\n[10] Cleanup / integrity / resources")
    t_clean0 = time.perf_counter()
    removed = []
    removed_bytes = 0
    if os.path.isdir(TMP_DIR):
        for dirpath, dirnames, filenames in os.walk(TMP_DIR):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    sz = os.path.getsize(fp)
                except Exception:
                    sz = 0
                removed.append(os.path.relpath(fp, EXP_DIR).replace("\\", "/"))
                removed_bytes += sz
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    timings["cleanup_s"] = float(time.perf_counter() - t_clean0)
    tmp_removed = not os.path.exists(TMP_DIR)
    sn_prot_after = snapshot_targets(base_paths)
    sn_all_after = snapshot_targets(base_paths + extra_paths)
    cmp_prot = compare_snapshots(snap_prot_before, sn_prot_after)
    cmp_all = compare_snapshots(snap_all_before, sn_all_after)
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    script_sha_end = sha256_file(SCRIPT_PATH)
    log(f"  cleanup: removed={len(removed)} files {removed_bytes} B, tmp_dir_removed={tmp_removed}")
    log(f"  integrity protected files: {cmp_prot['n_files_before']}->{cmp_prot['n_files_after']} all_unchanged={cmp_prot['all_unchanged']} changed={cmp_prot['changed']}")
    log(f"  integrity all targets incl EXP-030..042: {cmp_all['n_files_before']}->{cmp_all['n_files_after']} all_unchanged={cmp_all['all_unchanged']} added={len(cmp_all['added'])} removed={len(cmp_all['removed'])} changed={len(cmp_all['changed'])}")
    log(f"  timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items()))
    log(f"  resources: {json.dumps(sanitize(res_summary))}")
    log(f"  script_sha start==end: {script_sha_start == script_sha_end} ({script_sha_start[:16]}..)")
    log(f"  finished UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} | total wall {timings['total_script_s']:.2f}s")

    results = {
        "meta": {
            "experiment_id": "EXP-043", "title": prereg.get("title"),
            "script": os.path.basename(SCRIPT_PATH), "script_sha256_at_start": script_sha_start,
            "script_sha256_at_end": script_sha_end,
            "started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                            "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                            "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                            "psutil": getattr(psutil, "__version__", None),
                            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                            "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
            "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
            "pre_registration": prereg, "extra_seeds_enabled": extra_seeds,
            "core_set": S4, "extension_set": S6, "all_members_order": all_keys,
            "ref_scripts_sha256": {"EXP-041": sha256_file(E41_PATH), "EXP-041_results": sha256_file(E41_JSON_PATH),
                                   "EXP-042_results": sha256_file(E42_JSON_PATH) if os.path.isfile(E42_JSON_PATH) else None},
            "projection_to_SO3_max_delta_deg_after_9dec_csv": proj_diag,
        },
        "sanity": {"static": san_static, "synthetic_csv_roundtrip": san_csv_rt,
                   "alignment_invariance_detC1": {"transform_info": tr_info, "diffs": inv_diffs, "passed": inv_passed,
                                                   "transformed_summary": summ_al, "original_det_summary": summ_det},
                   "ra_ta_pools_reproduction": pipe["repro"],
                   "core_reproduction": member_repro, "core_reproduction_3seed_mean": mean3,
                   "selection_rule_reproduction_101_202_303": sel_rule_checks,
                   "exp042_cross_reference": exp42_ref},
        "members": {
            "solutions_meta": {k: {"key": k, "run_tag": solutions[k]["run_tag"], "role": solutions[k]["role"],
                                   "csv_file": solutions[k]["csv_file"], "csv_sha256": solutions[k]["csv_sha256"],
                                   "selection": solutions[k]["selection"], "cost": solutions[k]["cost"],
                                   "ba": solutions[k]["ba"]} for k in all_keys},
            "extra_seed_runs": extra_runs,
            "member_eval": member_eval,
            "overall_table": member_overall_rows,
            "cost_error_correlations": corr_sets,
        },
        "pairwise": {
            "ordered_pairs": ordered_pairs,
            "pair_stats": pair_stats,
            "cross_member_spread_to_detC1": spread,
        },
        "candidates": {
            "method_subset_meta": sub_meta,
            "evaluations": eval_results,
            "leave_one_out": loo_results,
            "leave_one_out_ranges": loo_ranges,
            "oracle_diagnostics": oracle,
        },
        "criteria": criteria,
        "summary_csv": os.path.basename(OUT_SUMMARY_CSV),
        "summary_rows": summary_rows,
        "timings_s": timings,
        "resources": res_summary,
        "cleanup": {"tmp_dir": "work/experiments/EXP-043_tmp", "removed_files": removed, "removed_bytes": removed_bytes, "tmp_dir_removed": tmp_removed},
        "integrity": {"protected_targets": base_targets,
                      "extra_readonly_targets_count": len(extra_paths),
                      "protected_snapshot_compare": cmp_prot, "all_targets_snapshot_compare": cmp_all,
                      "note": "EXPERIMENT_LOG.md included in protected targets; untouched by script; appended by session after run."},
        "ok": True,
    }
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
