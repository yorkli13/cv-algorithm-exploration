#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-056: Consensus-Init SBW -- 5-seed GT-free consensus initialization + SBW-2000 radial BA refinement (ETs).
Pure CPU 4 threads; no GPU; no external weights; no Kaggle submission.

Primary variant (frozen in EXP-056_preregistration.json BEFORE any EXP-056 BA/metric computation):
  - Recover 5 archived SBW-2000 seed solutions (101/202/303 from EXP-048, 404/505 from EXP-049):
    poses (centers/rotations) and per-image k/f (k_per_node, f_ratio_per_node * f0).
  - GT-free consensus: per component Umeyama Sim(3) (proper rotation) alignment of each seed to
    reference = deterministic SBW-2000 archived poses; center = per-camera median of 5 aligned centers;
    rotation = SO(3) chordal mean; intrinsics = per-camera median f and median k (cx/cy fixed prior).
  - Gauge normalization to unchanged pc.gauge_fixed: root center=0, gauge coordinate=gval, root rotation
    fixed at consensus root rotation.
  - Initial 3D points = deterministic SBW-2000 fresh-reproduction final points X_det (same top2000 tracks/obs);
    fixed pre-registered geometry check + deterministic DLT fallback if triggered.
  - Identical deterministic SBW-2000 pipeline (baseline_top2000 tracks/obs, sqc per-image f+k, soft_l1 4px,
    trf x_scale=jac, S1 60 / S2 150 / S3 1500 / V2 weights / SBW alpha / S4 weighted cap4800); ONLY S1 init
    state replaced by consensus init (r0_sq recomputed from consensus init state via unchanged formula).
  - Pre-BA consensus init evaluated for reporting only; optional pre-fixed LOO robustness folds drop404/drop505.

Read-only reuse: EXP-048 module (loads EXP-046/045/044/041/040/039/038/037/035/034/033), ETs featureout,
stored EXP-041/043/048/049 results/CSV. Writes only EXP-056_* and EXP-056_tmp (cleaned).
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-056_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E48_PATH = os.path.join(EXP_DIR, "EXP-048_support_balanced_weighting.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E43_JSON_PATH = os.path.join(EXP_DIR, "EXP-043_results.json")
E48_JSON_PATH = os.path.join(EXP_DIR, "EXP-048_results.json")
E49_JSON_PATH = os.path.join(EXP_DIR, "EXP-049_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-056_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-056_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-056_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-056_runs_summary.csv")

SUB_DET_REPRO = "EXP-056_submission_SBW_det_repro.csv"
SUB_CONS_PREBA = "EXP-056_submission_ConsensusInit_preBA.csv"
SUB_MAIN = "EXP-056_submission_ConsensusInit_SBW_det.csv"
SUB_LOO = {"drop404": "EXP-056_submission_LOO_drop404.csv", "drop505": "EXP-056_submission_LOO_drop505.csv"}

# ---------------------------------------------------------------------------
# Load EXP-048 module (read-only) and bind submodules; redirect all TMP_DIR to EXP-056_tmp
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("exp048_ref_for_exp056", E48_PATH)
M48 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M48)
M46, M45, M44, M41, M40, M39, M38, M37 = M48.M46, M48.M45, M48.M44, M48.M41, M48.M40, M48.M39, M48.M38, M48.M37
E33, E34, E35 = M48.E33, M48.E34, M48.E35
for _mod in (M48, M46, M45, M44, M41, M40, M39, M38, M37, getattr(M37, "M", None), E33, E34, E35):
    if _mod is not None and hasattr(_mod, "TMP_DIR"):
        _mod.TMP_DIR = TMP_DIR

SEEDS5 = [101, 202, 303, 404, 505]
MEMBERS5 = [f"SBW_seed{sd}" for sd in SEEDS5]
REF_KEY = "SBW_det"
PRIMARY_CFG = dict(M46.PRIMARY_CFG)
S4_CAP = 4800
ALPHA_MIN, ALPHA_MAX = 0.5, 2.0
STAGE_S4_NAME = M48.STAGE_S4_NAME
SBW_RULE_STR = M48.SBW_RULE_STR

# Archived CSV sha256 (frozen)
SHA = {
    "SBW_det": "81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33",
    "SBW_seed101": "63730a19cad44b4a3ea729895cfb71f734508c57faee763cb9e19424eb33d261",
    "SBW_seed202": "e0b894dd808a71f1d0fb22be2b35fa73b14be4d29cbb48ee9c88eb630b0610cd",
    "SBW_seed303": "1474d78513acc286b176d474426189b22729fbdf1b06a35976eb8e7db96e9cc9",
    "SBW_seed404": "080f13fce5d0335129a70d1b8da83223391254f8c3a97dbd5155d97432174941",
    "SBW_seed505": "b2e6fc67bb562dd617ad38bdba2d1c80193d90cefffc1fd9518c9135104a105f",
    "C1_det": "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a",
}

# Frozen baseline thresholds (exact archive values)
BASE = {
    "score": 57.53424657534247,
    "mAA": 40.38461538461539,
    "rel_rms": 0.00861048296622649,
    "rot_med": 0.3281729150568714,
    "abs_med": 0.024952741203119688,
    "abs_rms": 0.03567433107999918,
    "rel_med": 0.00588681224166533,
}
FALLBACK_MEDIAN_PX = 3.0
FALLBACK_GT8_FRAC = 0.05
FALLBACK_DLT_MAX_PX = 20.0
FALLBACK_DLT_DEPTH_MIN = 1e-6
LOW_SUPPORT_6 = ["another_et_another_et008.png", "another_et_another_et009.png", "another_et_another_et010.png",
                 "et_et000.png", "et_et003.png", "et_et004.png"]
COLMAP_REF = {"historical_simple_radial": {"score_percent": 61.94, "mAA_percent": 44.87},
              "exp051_3attempt_mean": {"score_percent": 60.6238, "mAA_percent": 43.5897, "rel_rms_pct": 0.8416,
                                       "rot_median_deg": 0.1508}}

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


def build_integrity_targets_056():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    pat = re.compile(r"^EXP-0(3[3-9]|4[0-9]|5[0-5])_")
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn == "__pycache__":
            extra_rel.append("work/experiments/__pycache__")
            continue
        if pat.match(fn):
            extra_rel.append("work/experiments/" + fn)
    for fn in ("EXP-056_preregistration.json", "EXP-056_consensus_init_sbw_ba.py"):
        if os.path.isfile(os.path.join(EXP_DIR, fn)):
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
# CSV helpers
# ---------------------------------------------------------------------------
def verify_submission_csv_056(csv_path, metric_mod, expected_names, scene_map):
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
    ortho_max, det_err_max, rt_t, rt_c, finite_ok, scene_ok = 0.0, 0.0, 0.0, 0.0, True, True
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
            rt_c = max(rt_c, float(np.max(np.abs((-R.T @ t) - c))))
            rt_t = max(rt_t, float(np.max(np.abs((-R @ c) - t))))
    passed = bool(not missing and not extra and len(valid) == 19 and len(outliers) == 3 and scene_ok
                  and finite_ok and ortho_max < 1e-6 and det_err_max < 1e-6 and rt_t < 1e-7 and rt_c < 1e-12)
    return {"passed": passed, "n_rows": len(rows), "n_valid": len(valid), "n_outliers": len(outliers),
            "missing": missing, "extra": extra, "scene_ok": bool(scene_ok), "finite_ok": bool(finite_ok),
            "max_orthogonality_err": ortho_max, "max_det_abs_err": det_err_max,
            "max_roundtrip_t_minus_Rc": rt_t, "max_roundtrip_c_minus_RtT": rt_c}


def read_poses_from_csv_056(csv_path, metric_mod, valid_names):
    ud = metric_mod.read_csv(csv_path)
    centers, rotations = {}, {}
    for sc, imgs in ud["ETs"].items():
        for nm, d in imgs.items():
            if nm in valid_names:
                centers[nm] = np.asarray(d["c"], dtype=np.float64).copy()
                rotations[nm] = np.asarray(d["R"], dtype=np.float64).copy()
    return centers, rotations


def stats_vec(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "min": float(a.min()), "max": float(a.max()), "median": float(np.median(a)),
            "mean": float(a.mean()), "std": float(a.std(ddof=0))}


def summarize_eval_056(rec):
    return {
        "score_percent": float(rec["metric_summary"]["score_percent"]),
        "mAA_percent": float(rec["metric_summary"]["mAA_percent"]),
        "clusterness_percent": float(rec["metric_summary"]["clusterness_percent"]),
        "A_over_52": [int(rec["metric_summary"]["A_over_52"][0]), int(rec["metric_summary"]["A_over_52"][1])],
        "abs_median_m": float(rec["centers_summary"]["abs_median"]),
        "abs_rms_m": float(rec["centers_summary"]["abs_rms"]),
        "rel_median": float(rec["centers_summary"]["rel_median"]),
        "rel_rms": float(rec["centers_summary"]["rel_rms"]),
        "rot_median_deg": float(rec["rotation_global_median_deg"]),
        "per_camera": rec["per_camera"],
    }


def summarize_ev_056(ev, nodes_by_comp):
    """Eval-only summary from evaluate_states_039 output (for pre-BA/initial states)."""
    ce, re = ev["centers_eval"], ev["rotation_eval"]
    rot_pi = re["overall_per_scene_aligned"]["per_image"]
    per_cam = {}
    for nm in sorted([n for ns in nodes_by_comp.values() for n in ns]):
        gpi = ce.get("per_image", {}).get(nm) or {}
        per_cam[nm] = {"gt_abs_err_m": (float(gpi["abs"]) if gpi.get("abs") is not None else None),
                       "gt_rel_err": (float(gpi["rel"]) if gpi.get("rel") is not None else None),
                       "gt_rot_err_deg": (float(rot_pi[nm]) if nm in rot_pi else None)}
    ov = ce["overall"]
    b = ev["metric"]["breakdown"]
    per = {}
    for pg in b["per_gt_scene"]:
        sel = pg["selected"]
        per[pg["gt_scene"]] = {"user_scene": sel["user_scene"], "n_common": sel["n_common"], "mAA": sel["mAA"],
                               "hits_beyond_to_dec": sel["hits_beyond_to_dec"],
                               "hits_by_threshold": sel["hits_by_threshold"]}
    rot_vals = [v for v in rot_pi.values()]
    return {
        "score_percent": float(ev["metric"]["metric_score_percent"]),
        "mAA_percent": float(b["mAA_percent"]),
        "clusterness_percent": float(b["clusterness_percent"]),
        "A_over_52": [int(b["numerator_hits_beyond_to_dec"]), int(b["mAA_denominator"])],
        "abs_median_m": float(ov["abs_err"]["median"]), "abs_rms_m": float(ov["abs_err_rms"]),
        "rel_median": float(ov["rel_err_median"]), "rel_rms": float(ov["rel_err_rms"]),
        "rot_median_deg": float(np.median(rot_vals)), "rot_rms_deg": float(np.sqrt(np.mean(np.square(rot_vals)))),
        "per_gt_scene": per, "per_camera": per_cam,
    }


def low_support_summary_056(summary):
    pc = summary["per_camera"]
    vals = [pc[nm]["gt_abs_err_m"] for nm in LOW_SUPPORT_6 if pc.get(nm, {}).get("gt_abs_err_m") is not None]
    allv = [v["gt_abs_err_m"] for v in pc.values() if v.get("gt_abs_err_m") is not None]
    return {"low_support_6_mean_abs_mm": float(np.mean(vals) * 1000.0) if vals else None,
            "low_support_6_n": len(vals), "all19_mean_abs_mm": float(np.mean(allv) * 1000.0)}


# ---------------------------------------------------------------------------
# GT-free consensus geometry (same formulas as EXP-043)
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
    from scipy.spatial.transform import Rotation as SciRotation
    M = np.zeros((4, 4))
    for R in Rs:
        q = SciRotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
        q = q / np.linalg.norm(q)
        M += np.outer(q, q)
    w, V = np.linalg.eigh(M)
    q = V[:, int(np.argmax(w))]
    q = q / np.linalg.norm(q)
    return SciRotation.from_quat(q).as_matrix()


def umeyama_similarity(src, dst, with_scale=True):
    """dst ~= s * Q @ src + t, det(Q)=+1; src,dst: (3,n)."""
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
    s = float(np.sum(S * D) / var_s) if with_scale else 1.0
    t = (mu_d - s * (Q @ mu_s)).ravel()
    return s, Q, t


def scene_scales_056(centers, nodes_by_comp):
    out = {}
    for cid, nodes in nodes_by_comp.items():
        pts = np.stack([centers[nm] for nm in nodes], axis=0)
        out[cid] = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
    return out


def align_solution_056(sol, ref, nodes_by_comp, with_scale=True, ref_is_self=False):
    c_out, R_out, comp_info = {}, {}, {}
    for cid, nodes in nodes_by_comp.items():
        src = np.stack([sol["centers"][nm] for nm in nodes], axis=1)
        dst = np.stack([ref["centers"][nm] for nm in nodes], axis=1)
        if ref_is_self:
            s, Q, t = 1.0, np.eye(3), np.zeros(3)
        else:
            s, Q, t = umeyama_similarity(src, dst, with_scale=with_scale)
        aligned = s * (Q @ src) + t[:, None]
        err = np.linalg.norm(aligned - dst, axis=0)
        scale_ref = scene_scales_056(ref["centers"], {cid: nodes})[cid]
        for i, nm in enumerate(nodes):
            c_out[nm] = s * (Q @ sol["centers"][nm]) + t
            R_out[nm] = project_so3(sol["rotations"][nm] @ Q.T)
        comp_info[cid] = {
            "scale_s": float(s), "Q": Q, "t": t, "det_Q": float(np.linalg.det(Q)),
            "proper_rotation": bool(np.linalg.det(Q) > 0.0),
            "align_resid_rms_m": float(np.sqrt(np.mean(err ** 2))),
            "align_resid_max_m": float(np.max(err)),
            "align_resid_rel_rms": float(np.sqrt(np.mean((err / max(scale_ref, 1e-12)) ** 2))),
        }
    return c_out, R_out, comp_info


def build_consensus_056(member_keys, ref_key, solutions, nodes_by_comp, center_mode="median", rot_mode="chordal"):
    ref = solutions[ref_key]
    centers, rotations, aligned_c, aligned_R = {}, {}, {}, {}
    all_keys = list(member_keys) + ([ref_key] if ref_key not in member_keys else [])
    for k in all_keys:
        c, R, info = align_solution_056(solutions[k], ref, nodes_by_comp, with_scale=True, ref_is_self=(k == ref_key))
        aligned_c[k], aligned_R[k] = c, R
        aligned_c.setdefault("_info", {})[k] = info
    align_infos = aligned_c.pop("_info")
    rot_stats_per_cam, disp_per_cam, quat_diag = {}, {}, {"max_deg": 0.0, "mean_deg": 0.0}
    ortho_err, det_err = 0.0, 0.0
    for cid, nodes in nodes_by_comp.items():
        for nm in nodes:
            cs = np.stack([aligned_c[k][nm] for k in member_keys], axis=0)
            Rs = [aligned_R[k][nm] for k in member_keys]
            c = np.median(cs, axis=0) if center_mode == "median" else np.mean(cs, axis=0)
            R = chordal_mean_so3(Rs) if rot_mode == "chordal" else markley_quat_mean_so3(Rs)
            R = project_so3(R)
            centers[nm] = np.asarray(c, dtype=np.float64)
            rotations[nm] = R
            ortho_err = max(ortho_err, float(np.max(np.abs(R.T @ R - np.eye(3)))))
            det_err = max(det_err, abs(float(np.linalg.det(R)) - 1.0))
            Rq = project_so3(markley_quat_mean_so3(Rs))
            dq = geodesic_deg(R, Rq)
            quat_diag["max_deg"] = max(quat_diag["max_deg"], dq)
            quat_diag["mean_deg"] += dq
            disp_per_cam[nm] = {
                "component": int(cid),
                "center_spread_rms_m": float(np.sqrt(np.mean(np.sum((cs - cs.mean(axis=0)) ** 2, axis=1)))),
                "center_spread_max_m": float(np.max(np.linalg.norm(cs - c[None, :], axis=1))),
                "rot_geodesic_to_det_deg": float(geodesic_deg(R, ref["rotations"][nm])),
                "center_diff_to_det_m": float(np.linalg.norm(c - ref["centers"][nm])),
                "member_rot_deg": {k: float(geodesic_deg(R, aligned_R[k][nm])) for k in member_keys},
                "member_rot_to_det_deg": {k: float(geodesic_deg(aligned_R[k][nm], ref["rotations"][nm])) for k in member_keys},
                "member_center_diff_to_cons_m": {k: float(np.linalg.norm(aligned_c[k][nm] - c)) for k in member_keys},
                "member_rot_to_cons_deg": {k: float(geodesic_deg(aligned_R[k][nm], R)) for k in member_keys},
            }
    quat_diag["mean_deg"] /= float(len(disp_per_cam))
    return {"centers": centers, "rotations": rotations,
            "meta": {"members": list(member_keys), "reference": ref_key, "center_mode": center_mode,
                     "rot_mode": rot_mode, "alignment": {k: align_infos[k] for k in all_keys},
                     "members_alignment": {k: align_infos[k] for k in member_keys},
                     "rotation_orthogonality_err": ortho_err, "rotation_det_abs_err": det_err,
                     "quat_vs_chordal_diag": quat_diag, "per_camera_dispersion": disp_per_cam}}


def normalize_gauge_056(C_raw, R_raw, nodes, comp, gauge_fixed):
    root = int(comp["root_idx"])
    g, a, gval = int(gauge_fixed[0]), int(gauge_fixed[1]), float(gauge_fixed[2])
    C = np.asarray(C_raw, dtype=np.float64)
    R = np.stack([project_so3(x) for x in np.asarray(R_raw, dtype=np.float64)], axis=0)
    shift = C[root].copy()
    Cs = C - shift[None, :]
    s_g = float(gval / Cs[g, a])
    Cn = s_g * Cs
    info = {
        "root_idx": root, "root_node": nodes[root], "gauge_node": nodes[g], "gauge_axis": a,
        "gauge_value_target": float(gval), "shift_vector_m": shift.tolist(), "uniform_scale_s_g": s_g,
        "root_center_max_abs": float(np.max(np.abs(Cn[root]))),
        "gauge_coord_abs_err": float(abs(Cn[g, a] - gval)),
        "root_rotation_geodesic_vs_consensus_deg": float(geodesic_deg(R[root], project_so3(np.asarray(R_raw)[root]))),
        "rotation_orthogonality_err": float(max(np.max(np.abs(x.T @ x - np.eye(3))) for x in R)),
        "rotation_det_abs_err": float(max(abs(np.linalg.det(x) - 1.0) for x in R)),
        "gauge_ok": bool(np.max(np.abs(Cn[root])) < 1e-9 and abs(Cn[g, a] - gval) < 1e-7),
    }
    return Cn, R, info


# ---------------------------------------------------------------------------
# Initial state geometry diagnostics + DLT fallback
# ---------------------------------------------------------------------------
def init_forward_diag_056(pc, state, r0_sq, base):
    comp = pc["comp"]
    nodes = list(comp["nodes"])
    root = int(comp["root_idx"])
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    g, a, gval = int(gauge_fixed[0]), int(gauge_fixed[1]), float(gauge_fixed[2])
    model = M40.build_model_040(PRIMARY_CFG, state, pc, pc["obs"], f_nodes, root, gauge_fixed, r0_sq, sqrt_w=None)
    x0 = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err, z = model.obs_errors_px(x0)
    ru = model.residual(x0)
    obs_point = pc["obs"][0]
    stats = E35.reproj_stats(err, obs_point, state["X"].shape[0])
    lb, ub = model.bounds()
    finite_lb = lb[np.isfinite(lb)]
    finite_ub = ub[np.isfinite(ub)]
    x0_fin = bool(np.all(np.isfinite(x0)))
    within = bool(x0_fin and np.all(x0 >= lb - 1e-12) and np.all(x0 <= ub + 1e-12))
    lm = float(np.min(x0[np.isfinite(lb)] - finite_lb)) if finite_lb.size else None
    um = float(np.min(finite_ub - x0[np.isfinite(ub)])) if finite_ub.size else None
    C, R, X, k, f = state["C"], state["R"], state["X"], state["k"], state["f"]
    s = f / f_nodes
    q = s * k
    s_col = s + q * r0_sq
    q_col = q
    obs = stats["obs"]
    trk = stats["track_rms"]
    n_pos = int(np.sum(z > 1e-9))
    n_nonpos = int(len(z) - n_pos)
    frac_gt8 = float(1.0 - obs["n_lt_8px"] / max(obs["n_obs"], 1))
    finite_all = bool(np.all(np.isfinite(C)) and np.all(np.isfinite(R)) and np.all(np.isfinite(X))
                      and np.all(np.isfinite(k)) and np.all(np.isfinite(f)))
    out = {
        "n_points": int(X.shape[0]), "n_obs": int(len(obs_point)), "r0_sq": float(r0_sq),
        "obs": dict(obs), "track_rms": dict(trk),
        "obs_median_px": float(obs["median_px"]), "obs_rms_px": float(obs["rms_px"]),
        "obs_p90_px": float(obs["p90_px"]), "obs_max_px": float(obs["max_px"]), "frac_gt_8px": frac_gt8,
        "track_median_px": float(trk["median_px"]), "track_rms_px": float(trk["rms_px"]),
        "unweighted_cost_fs4": float(E33.robust_cost_soft_l1(ru, 4.0)),
        "min_depth": float(np.min(z)), "max_depth": float(np.max(z)),
        "n_depth_positive": n_pos, "n_depth_nonpositive": n_nonpos, "all_depths_positive": bool(n_pos == len(z)),
        "finite_all": finite_all,
        "root_center_max_abs": float(np.max(np.abs(C[root]))), "root_rotation_change_deg": 0.0,
        "gauge_coord_abs_err": float(abs(C[g, a] - gval)),
        "gauge_ok": bool(np.max(np.abs(C[root])) < 1e-9 and abs(C[g, a] - gval) < 1e-7),
        "x0_finite": x0_fin, "x0_within_bounds": within,
        "x0_lower_margin_min": lm, "x0_upper_margin_min": um,
        "k_range": [float(np.min(k)), float(np.max(k))], "s_range": [float(np.min(s)), float(np.max(s))],
        "q_range": [float(np.min(q)), float(np.max(q))],
        "s_col_range": [float(np.min(s_col)), float(np.max(s_col))],
        "q_col_range": [float(np.min(q_col)), float(np.max(q_col))],
        "s_col_bounds": [float(M37.S_MIN_SQC), float(M37.S_MAX_SQC)],
        "q_col_bounds": [-float(M37.Q_BOUND_SQC), float(M37.Q_BOUND_SQC)],
        "denominator_ok": bool(finite_all and n_nonpos == 0),
    }
    return out, model, x0, err, z


def fallback_trigger_056(diag):
    reasons = []
    if not diag["finite_all"]:
        reasons.append("nonfinite_state")
    if not diag["all_depths_positive"]:
        reasons.append(f"depth_nonpositive_obs={diag['n_depth_nonpositive']}")
    if diag["obs_median_px"] > FALLBACK_MEDIAN_PX:
        reasons.append(f"median_gt_{FALLBACK_MEDIAN_PX}")
    if diag["frac_gt_8px"] > FALLBACK_GT8_FRAC:
        reasons.append(f"frac_gt8={diag['frac_gt_8px']:.4f}>{FALLBACK_GT8_FRAC}")
    return bool(len(reasons) > 0), reasons


def _eval_candidate_track_056(X, idx, C, R, k_vec, f_vec, obs_node, obs_px, obs_cx, obs_cy):
    d = X[None, :] - C[obs_node[idx]]
    w = np.einsum("mij,mj->mi", R[obs_node[idx]], d)
    z = w[:, 2]
    n_pos = int(np.sum(z > 1e-9))
    if n_pos == 0:
        return None
    zs = np.maximum(z, 1e-9)
    xn = w[:, 0] / zs
    yn = w[:, 1] / zs
    r2 = xn * xn + yn * yn
    kk = k_vec[obs_node[idx]]
    ff = f_vec[obs_node[idx]]
    u = ff * xn * (1.0 + kk * r2) + obs_cx[idx]
    v = ff * yn * (1.0 + kk * r2) + obs_cy[idx]
    err = np.hypot(u - obs_px[idx, 0], v - obs_px[idx, 1])
    return {"n_obs": int(len(idx)), "n_pos": n_pos, "positive_all": bool(n_pos == len(idx)),
            "median_err": float(np.median(err)), "max_err": float(np.max(err))}


def dlt_fallback_056(pc, C, R, k_vec, f_vec, nodes):
    """Fixed pre-registered DLT re-triangulation fallback under consensus cameras/intrinsics."""
    obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy = pc["obs"]
    C = np.asarray(C, float)
    R = np.asarray(R, float)
    k_vec = np.asarray(k_vec, float)
    f_vec = np.asarray(f_vec, float)
    m = len(obs_point)
    P_tracks = int(obs_point.max()) + 1
    xd = (obs_px[:, 0] - obs_cx) / f_vec[obs_node]
    yd = (obs_px[:, 1] - obs_cy) / f_vec[obs_node]
    kk = k_vec[obs_node]
    xu, yu = xd.copy(), yd.copy()
    for _ in range(10):
        r2 = xu * xu + yu * yu
        rad = 1.0 + kk * r2
        xu = xd / rad
        yu = yd / rad
    P_mats = np.stack([np.hstack([R[i], (-R[i] @ C[i])[:, None]]) for i in range(len(nodes))], axis=0)
    X_out = np.zeros((P_tracks, 3), dtype=np.float64)
    n_all_ok, n_pair_fixed, n_still_bad = 0, 0, 0
    max_err_after = 0.0
    for p in range(P_tracks):
        idx = np.where(obs_point == p)[0]
        obs_norm = [(float(xu[j]), float(yu[j])) for j in idx]
        P_list = [P_mats[obs_node[j]] for j in idx]
        X = E35.dlt_solve_normalized(obs_norm, P_list)
        ev = _eval_candidate_track_056(X, idx, C, R, k_vec, f_vec, obs_node, obs_px, obs_cx, obs_cy) if X is not None else None
        if ev is not None and ev["positive_all"] and ev["max_err"] <= FALLBACK_DLT_MAX_PX:
            X_out[p] = X
            n_all_ok += 1
            max_err_after = max(max_err_after, ev["max_err"])
            continue
        best = None
        for a_i in range(len(idx)):
            for b_i in range(a_i + 1, len(idx)):
                j = [idx[a_i], idx[b_i]]
                Xc = E35.dlt_solve_normalized([(float(xu[j[0]]), float(yu[j[0]])), (float(xu[j[1]]), float(yu[j[1]]))],
                                              [P_mats[obs_node[j[0]]], P_mats[obs_node[j[1]]]])
                if Xc is None:
                    continue
                evc = _eval_candidate_track_056(Xc, idx, C, R, k_vec, f_vec, obs_node, obs_px, obs_cx, obs_cy)
                if evc is None:
                    continue
                key = (0 if evc["positive_all"] else 1, -evc["n_pos"], evc["median_err"], a_i, b_i)
                if best is None or key < best[0]:
                    best = (key, Xc, evc)
        if best is None:
            n_still_bad += 1
            X_out[p] = np.zeros(3) if X is None else X
        else:
            X_out[p] = best[1]
            max_err_after = max(max_err_after, best[2]["max_err"])
            if best[2]["positive_all"]:
                n_pair_fixed += 1
            else:
                n_still_bad += 1
    return X_out, {"fallback_used": True, "n_tracks": int(P_tracks), "n_all_obs_dlt_ok": int(n_all_ok),
                   "n_pair_fixed": int(n_pair_fixed), "n_still_bad": int(n_still_bad),
                   "max_track_err_after_px": float(max_err_after)}


def consensus_intrinsics_056(member_keys, solutions_intr, nodes_by_comp, base):
    out = {cid: {} for cid in nodes_by_comp}
    summary = {}
    for cid, nodes in nodes_by_comp.items():
        k_rng, f_rng = [], []
        for nm in nodes:
            ks = [float(solutions_intr[k]["k"][nm]) for k in member_keys]
            fs = [float(solutions_intr[k]["f"][nm]) for k in member_keys]
            k_med = float(np.median(ks))
            f_med = float(np.median(fs))
            f0 = float(base["Kinfo"][nm]["f"])
            out[cid][nm] = {"k": k_med, "f": f_med, "s": f_med / f0, "f0": f0,
                            "k_list": ks, "f_list": fs, "k_range": [min(ks), max(ks)],
                            "f_range": [min(fs), max(fs)]}
            k_rng.extend(ks)
            f_rng.extend([fs[i] / f0 for i in range(len(fs))])
        summary[f"comp{cid}"] = {"k_min": float(min(k_rng)), "k_max": float(max(k_rng)),
                                 "f_ratio_min": float(min(f_rng)), "f_ratio_max": float(max(f_rng)),
                                 "n_cameras": len(nodes)}
    return out, summary


# ---------------------------------------------------------------------------
# Consensus BA runner (identical S1-S4 SBW pipeline from custom init state)
# ---------------------------------------------------------------------------
def run_consensus_s1_s4_056(pc, init_state, r0_sq, nodes, base, k_info):
    t_var0 = time.perf_counter()
    comp = pc["comp"]
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    t_s3_0 = time.perf_counter()
    state_s3, stages_s3, jac_s3, err_s3, z_s3 = M44.run_s1_s3_044(
        PRIMARY_CFG, pc, M46.copy_state(init_state), r0_sq, nodes)
    t_s3 = float(time.perf_counter() - t_s3_0)
    t_s4_0 = time.perf_counter()
    rw_v2, w_v2 = M40.compute_cov_weights(pc, err_s3, nodes)
    rw_v2 = dict(rw_v2)
    rw_v2["after_stage"] = "S3_joint_all"
    rw_v2["rule"] = getattr(M46, "V2_RULE_STR", "V2")
    wd_s3_v2 = M41.compute_extra_weight_diag(pc, err_s3, nodes, w_v2, fs=4.0, label="s3_unweighted_residual")
    s3_res_diag = M46.s3_residual_per_camera_046(pc, err_s3, nodes)
    w_sbw, meta = M48.make_sbw_weights_048(pc, err_s3, nodes, w_v2, rw_v2, wd_s3_v2)
    winfo = M48.build_sbw_winfo_048(pc, w_sbw, meta, rw_v2, wd_s3_v2, nodes)
    rec4, state4, err1, z1, stats1, statsw1, x_new = M44.solve_weighted_stage_044(
        PRIMARY_CFG, pc, M46.copy_state(state_s3), w_sbw, r0_sq, S4_CAP, STAGE_S4_NAME, round_index=1)
    t_s4 = float(time.perf_counter() - t_s4_0)
    stages_all = [dict(h) for h in stages_s3] + [rec4]
    jac_all = [dict(j) for j in jac_s3] + [
        {"stage": rec4["stage"], "weighted": True, **rec4["jacobian_check_this_stage"]}]
    extra = {
        "robust_mode": "reweight_sbw",
        "weight_diag_s3": wd_s3_v2,
        "s3_v2_residual_diag": s3_res_diag,
        "v2_weights_loss_fraction": float(1.0 - w_v2.mean()),
        "sbw_weights_loss_fraction": float(1.0 - w_sbw.mean()),
        "sbw_rule_full": SBW_RULE_STR,
        "sbw_diag": meta,
    }
    info = M44.finalize_info_044(
        PRIMARY_CFG, pc, init_state, state4, w_sbw, stages_all, [winfo], [], [], None, None,
        extra, r0_sq, nodes, base["Kinfo"], t_var0, jac_all)
    info["reweights"] = [winfo]
    info["weight_diag_s3"] = wd_s3_v2
    info["s3_v2_weight_diag"] = wd_s3_v2
    info["s3_v2_residual_diag"] = s3_res_diag
    info["sbw_diag"] = meta
    info["v2_weights_loss_fraction"] = float(1.0 - w_v2.mean())
    info["sbw_weights_loss_fraction"] = float(1.0 - w_sbw.mean())
    info["init"] = "consensus_init_5seed_SBW"
    info["r0_sq"] = float(r0_sq)
    info["sbw_stage_timings_s"] = {"S1_S3": t_s3, "S4": t_s4}
    s3_entry = {
        "pc": pc, "nodes": nodes, "init_state": init_state, "r0_sq": float(r0_sq),
        "state_s3": state_s3, "stages_s3": stages_s3, "jac_s3": jac_s3, "err_s3": err_s3, "z_s3": z_s3,
        "w_v2": w_v2, "rw_v2": rw_v2, "wd_s3_v2": wd_s3_v2, "s3_residual_diag": s3_res_diag,
        "s3_solve_s": t_s3, "w_sbw": w_sbw, "sbw_meta": meta, "sbw_winfo": winfo,
    }
    return state4, info, s3_entry, t_s3, t_s4


def build_and_run_consensus_variant_056(tag, category, label, init_pack, det_shared, base, pipe,
                                        nodes_by_comp, all_nodes, scene_map, out_sub_name, timings, base_ev_ref):
    """init_pack: {cid: {state, r0_sq, info...}}; runs S1-S4 from consensus init, evaluates, builds record/gates."""
    t0 = time.perf_counter()
    t_states = time.perf_counter()
    states, ba_infos, s3_by_comp = {}, {}, {}
    per_comp_s, s3_times = {}, {}
    for cid in (0, 1):
        pc = det_shared["pinhole"][cid]
        nodes = list(nodes_by_comp[cid])
        pack = init_pack[cid]
        state4, info, s3e, t_s3, t_s4 = run_consensus_s1_s4_056(pc, pack["state"], pack["r0_sq"], nodes, base, base["Kinfo"])
        states[cid] = state4
        ba_infos[f"comp{cid}"] = info
        s3_by_comp[cid] = s3e
        per_comp_s[f"comp{cid}"] = float(t_s3 + t_s4)
        s3_times[f"comp{cid}"] = float(t_s3)
    t_solve = float(time.perf_counter() - t_states)
    shared = {
        "selected": {cid: det_shared["s3_by_comp"][cid]["pc"]["sel"] for cid in (0, 1)},
        "sel_stats": det_shared["sel_stats"],
        "pinhole": det_shared["pinhole"],
        "pin_summary": det_shared["pin_summary"],
        "r0_info": {f"comp{cid}": {"r0_sq_used": float(init_pack[cid]["r0_sq"]),
                                   "true_mean_r2": float(init_pack[cid]["true_mean_r2"]),
                                   "r0_source": "consensus init via unchanged EXP-038/037 compute_r0_exp037_code"}
                    for cid in (0, 1)},
        "s3_by_comp": s3_by_comp,
    }
    out_sub_path = os.path.join(EXP_DIR, out_sub_name)
    t_ev0 = time.perf_counter()
    ev = M39.evaluate_states_039(base, scene_map, states, nodes_by_comp, tag, out_sub_path)
    t_eval = float(time.perf_counter() - t_ev0)
    tim_s = {"selection_aug_s": det_shared["timings"]["selection_s"], "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"],
             "s3_shared_s": float(sum(s3_times.values())), "radial_ba_s": float(t_solve), "s4_branch_s": float(t_solve),
             "eval_s": float(t_eval), "total_s": float(time.perf_counter() - t0), "s4_per_comp_s": per_comp_s,
             "s3_per_comp_s": s3_times}
    rec = M48.build_sbw_record_048(tag, category, label, "baseline_top2000", None, shared, base, pipe,
                                   states, ba_infos, ev, tim_s, out_sub_name)
    rec = M48.finalize_sbw_record_048(rec, shared, states, ba_infos, ev, nodes_by_comp)
    rec["init_diag"] = {f"comp{cid}": {k: v for k, v in init_pack[cid]["init_diag"].items() if k not in ("obs", "track_rms")}
                        for cid in (0, 1)}
    rec["init_diag_full"] = {f"comp{cid}": {"obs": init_pack[cid]["init_diag"]["obs"],
                                             "track_rms": init_pack[cid]["init_diag"]["track_rms"]} for cid in (0, 1)}
    rec["fallback"] = {f"comp{cid}": init_pack[cid]["fallback_info"] for cid in (0, 1)}
    rec["gauge_norm"] = {f"comp{cid}": init_pack[cid]["gauge_norm_info"] for cid in (0, 1)}
    pcv = M46.pair_cov_check_046(rec, pipe, base, "baseline_top2000", None)
    gate = M48.gate_sbw_048(rec, pcv)
    csv_chk = verify_submission_csv_056(out_sub_path, base["imc_metric"], base["names"], scene_map)
    rec["csv_verify"] = csv_chk
    run_gate = bool(gate["run_gate_ok"] and pcv["passed"] and csv_chk["passed"]
                    and float(rec["metric"]["breakdown"]["clusterness_percent"]) >= 100.0 - 1e-9)
    return {"states": states, "ba_infos": ba_infos, "s3_by_comp": s3_by_comp, "shared": shared, "ev": ev,
            "rec": rec, "pair_cov": pcv, "gate": gate, "csv_verify": csv_chk, "run_gate_ok": run_gate,
            "timings_s": tim_s, "t_solve_s": t_solve}


# ---------------------------------------------------------------------------
# Horn hit diagnostics (EXP-047 conventions; GT eval-only)
# ---------------------------------------------------------------------------
def horn_diag_056(csv_a, csv_b, rec_a, rec_b, base, metric_mod, scene_map):
    """Compare run A (candidate) vs run B (reference) per GT scene using metric.register_by_Horn."""
    ud_a = metric_mod.read_csv(csv_a)
    ud_b = metric_mod.read_csv(csv_b)
    gt = metric_mod.read_csv(base["tmp_gt"])
    ths_all, th_n = metric_mod.tth_from_csv(base["tmp_th"])
    ds = "ETs"
    out = {"scenes": {}, "total_delta_beyond_hits_A_minus_B": 0, "thresholds_note": "beyond thresholds = indices 2..5 (0.008,0.01,0.02,0.04 m), each hits-3"}

    def pick_user(ud, gt_cams):
        best = None
        for us, imgs in ud[ds].items():
            if us == "outliers":
                continue
            ov = len(set(imgs.keys()) & set(gt_cams.keys()))
            if best is None or ov > best[0]:
                best = (ov, us, imgs)
        return best[1], best[2]

    for sc in sorted([s for s in gt[ds].keys() if s != "outliers"]):
        ths = np.asarray(ths_all[ds][sc], dtype=np.float64)
        gt_cams = gt[ds][sc]
        us_a, ua = pick_user(ud_a, gt_cams)
        us_b, ub = pick_user(ud_b, gt_cams)
        good = [nm for nm in gt_cams.keys() if nm in ua and nm in ub]
        n = len(good)
        G = np.stack([gt_cams[nm]["c"] for nm in good], axis=1).astype(np.float64)
        Ua = np.stack([ua[nm]["c"] for nm in good], axis=1).astype(np.float64)
        Ub = np.stack([ub[nm]["c"] for nm in good], axis=1).astype(np.float64)
        ma = metric_mod.register_by_Horn(Ua, G, ths, 0, -1)
        mb = metric_mod.register_by_Horn(Ub, G, ths, 0, -1)
        ea = np.asarray(ma["err"], dtype=np.float64)
        eb = np.asarray(mb["err"], dtype=np.float64)
        ta = np.asarray(ma["triplets_used"]).astype(int)
        tb = np.asarray(mb["triplets_used"]).astype(int)
        rows = {}
        delta_a = 0
        for r in range(len(ths)):
            ina = ea[:, r] < ths[r]
            inb = eb[:, r] < ths[r]
            ha, hb = int(ina.sum()), int(inb.sum())
            key = f"{float(ths[r]):g}"
            beyond = r >= 2
            da = (max(ha - 3, 0) - max(hb - 3, 0)) if beyond else 0
            if beyond:
                delta_a += da
            crossings = []
            if beyond and ha != hb:
                for j, nm in enumerate(good):
                    if bool(ina[j]) != bool(inb[j]):
                        pa = rec_a["per_camera"].get(nm, {}) if rec_a is not None else {}
                        pb = rec_b["per_camera"].get(nm, {}) if rec_b is not None else {}
                        crossings.append({
                            "camera": nm, "direction": ("in_A_out_B" if ina[j] else "out_A_in_B"),
                            "horn_resid_A_m": float(ea[j, r]), "horn_resid_B_m": float(eb[j, r]), "threshold_m": float(ths[r]),
                            "gt_abs_mm_A": (float(pa["gt_abs_err_m"]) * 1000.0 if pa.get("gt_abs_err_m") is not None else None),
                            "gt_abs_mm_B": (float(pb["gt_abs_err_m"]) * 1000.0 if pb.get("gt_abs_err_m") is not None else None),
                            "gt_rot_deg_A": pa.get("gt_rot_err_deg"), "gt_rot_deg_B": pb.get("gt_rot_err_deg"),
                        })
            rows[key] = {
                "threshold_m": float(ths[r]), "beyond_threshold_used": bool(beyond), "hits_A": ha, "hits_B": hb,
                "delta_hits_A_minus_B": int(ha - hb), "delta_beyond_hits": int(da),
                "triplet_A": [good[int(t)] for t in ta[:, r]], "triplet_B": [good[int(t)] for t in tb[:, r]],
                "triplet_changed": bool(not np.array_equal(ta[:, r], tb[:, r])),
                "n_crossing_cameras": len(crossings), "crossings": crossings,
            }
        out["scenes"][sc] = {"user_scene_A": us_a, "user_scene_B": us_b, "n_common": n, "cameras": good,
                             "hits_by_threshold_A": {k: v["hits_A"] for k, v in rows.items()},
                             "hits_by_threshold_B": {k: v["hits_B"] for k, v in rows.items()},
                             "thresholds": rows}
        out["total_delta_beyond_hits_A_minus_B"] += int(delta_a)
    return out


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
    for _mod in (M48, M46, M45, M44, M41, M40, M39, M38, M37, getattr(M37, "M", None), E33, E34, E35):
        if _mod is not None and hasattr(_mod, "TMP_DIR"):
            _mod.TMP_DIR = TMP_DIR

    if not os.path.isfile(OUT_PREREG):
        raise RuntimeError("EXP-056_preregistration.json missing; must be written before running")
    prereg = json.load(open(OUT_PREREG, "r", encoding="utf-8"))
    prereg_sha_start = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    ref_hashes = {k: sha256_file(os.path.join(EXP_DIR, f)) for k, f in (
        ("EXP-048", "EXP-048_support_balanced_weighting.py"),
        ("EXP-047", "EXP-047_local_irls_hit_diag.py"),
        ("EXP-046", "EXP-046_high_tail_reweight_replication.py"),
        ("EXP-045", "EXP-045_targeted_track_augmentation.py"),
        ("EXP-044", "EXP-044_irls_local_ba.py"),
        ("EXP-043", "EXP-043_multistart_consensus.py"),
        ("EXP-041", "EXP-041_v2_convergence.py"),
        ("EXP-040", "EXP-040_robust_ba_replication.py"),
        ("EXP-039", "EXP-039_robust_track_ba.py"),
        ("EXP-038", "EXP-038_ba_repeatability.py"),
        ("EXP-037", "EXP-037_staged_radial_ba.py"))}
    base_targets, extra_rel, integ_paths = build_integrity_targets_056()
    snap_before = snapshot_targets(integ_paths)
    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 116)
    log("EXP-056: Consensus-Init SBW -- 5-seed GT-free consensus initialization + SBW-2000 radial BA refinement (ETs)")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha_start}")
    log("=" * 116)

    res = {
        "meta": {"experiment_id": "EXP-056", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start, "started_utc": started_utc,
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                 "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": ref_hashes, "pre_registration_file": os.path.basename(OUT_PREREG),
                 "pre_registration_sha256": prereg_sha_start, "pre_registration": prereg,
                 "consensus_members": MEMBERS5, "reference": REF_KEY, "seed_list": SEEDS5},
        "sanity": {}, "flow_reproduction": {}, "selection_repro": {}, "archive_verification": {},
        "solution_recovery": {}, "consensus": {}, "det_repro": {}, "orig_init_eval": {},
        "consensus_init": {}, "runs": {}, "run_compact": {}, "pair_coverage_checks": {}, "gates": {},
        "decomposition": {}, "per_camera_comparison": {}, "low_support": {}, "spread": {},
        "horn_diagnostics": {}, "loo": {}, "criteria": {}, "comparisons": {},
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

    # ---------------- 1. data load + RA/TA/pools ----------------
    log("\n[1] ETs data load + RA/TA/tracks pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    r43 = json.load(open(E43_JSON_PATH, "r", encoding="utf-8"))
    r48 = json.load(open(E48_JSON_PATH, "r", encoding="utf-8"))
    r49 = json.load(open(E49_JSON_PATH, "r", encoding="utf-8"))
    nodes_by_comp = {int(comp["component_id"]): list(comp["nodes"]) for comp in pipe["comp_records"]}
    all_nodes = sorted([nm for cid in nodes_by_comp for nm in nodes_by_comp[cid]])
    valid_names = set(all_nodes)
    scene_map = pipe["scene_map"]
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")
    log(f"  components: comp0 nodes={len(nodes_by_comp[0])} comp1 nodes={len(nodes_by_comp[1])} (total {len(all_nodes)})")

    # ---------------- 2. selection reproduction ----------------
    log("\n[2] Selection reproduction (fresh, no BA): det + seeds 101/202/303/404/505 vs archived")
    t0 = time.perf_counter()
    sel_checks = {}
    all_sel_ok = True
    arch_sel = {
        "det": r48["runs"]["SBW_det"]["selection"],
        "101": r48["runs"]["SBW_seed101"]["selection"], "202": r48["runs"]["SBW_seed202"]["selection"],
        "303": r48["runs"]["SBW_seed303"]["selection"], "404": r49["runs"]["SBW_seed404"]["selection"],
        "505": r49["runs"]["SBW_seed505"]["selection"]}
    for key, mode, seed in [("det", "baseline_top2000", None)] + [(str(sd), "random_uniform_multiview_2000", sd) for sd in SEEDS5]:
        for cid in (0, 1):
            sel, st = M39.select_tracks_039(pipe["pools"][cid], mode, seed, cid)
            stored = arch_sel[key][f"comp{cid}"]
            stored_b = stored.get("baseline", stored)
            ok = bool(st["selected_track_ids_sha256_16"] == stored_b["selected_track_ids_sha256_16"]
                      and int(st["n_selected_observations"]) == int(stored_b["n_selected_observations"])
                      and int(st["n_selected_tracks"]) == int(stored_b["n_selected_tracks"]))
            all_sel_ok = all_sel_ok and ok
            sel_checks[f"{key}_comp{cid}"] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]),
                                              "n_obs": int(st["n_selected_observations"]),
                                              "sha16": st["selected_track_ids_sha256_16"]}
    res["selection_repro"] = {"all_ok": bool(all_sel_ok), "detail": sel_checks}
    log(f"  selection reproduction all_ok={all_sel_ok} | " + "; ".join(f"{k}:{v['n_obs']}obs ok={v['ok']}" for k, v in sel_checks.items()))
    timings["selection_repro_s"] = float(time.perf_counter() - t0)

    # ---------------- 3. archived verification + solution recovery ----------------
    log("\n[3] Archived verification (7 CSVs: sha+format+official metric+centers/rotations vs stored) + recover 5 SBW seed solutions")
    t0 = time.perf_counter()
    arch_specs = [
        ("SBW_det", r48["runs"]["SBW_det"], "EXP-048_submission_SBW_det.csv", SHA["SBW_det"]),
        ("C1_det", r41["runs"]["C1_v2_budget4800"], "EXP-041_submission_C1_v2_budget4800.csv", SHA["C1_det"]),
        ("SBW_seed101", r48["runs"]["SBW_seed101"], "EXP-048_submission_SBW_seed101.csv", SHA["SBW_seed101"]),
        ("SBW_seed202", r48["runs"]["SBW_seed202"], "EXP-048_submission_SBW_seed202.csv", SHA["SBW_seed202"]),
        ("SBW_seed303", r48["runs"]["SBW_seed303"], "EXP-048_submission_SBW_seed303.csv", SHA["SBW_seed303"]),
        ("SBW_seed404", r49["runs"]["SBW_seed404"], "EXP-049_submission_SBW_seed404.csv", SHA["SBW_seed404"]),
        ("SBW_seed505", r49["runs"]["SBW_seed505"], "EXP-049_submission_SBW_seed505.csv", SHA["SBW_seed505"]),
    ]
    arch_verify = {}
    arch_ok = True
    metric_mod = base["imc_metric"]
    for tag, rec, csv_file, exp_sha in arch_specs:
        csv_path = os.path.join(EXP_DIR, csv_file)
        sha_now = sha256_file(csv_path)
        vsub = verify_submission_csv_056(csv_path, metric_mod, base["names"], scene_map)
        c_csv, R_csv = read_poses_from_csv_056(csv_path, metric_mod, valid_names)
        ret = metric_mod.score(gt_csv=base["tmp_gt"], user_csv=csv_path, thresholds_csv=base["tmp_th"],
                               inl_cf=0, strict_cf=-1, verbose=False)
        score_direct = float(ret[0][0])
        bd = E34.metric_breakdown(metric_mod, base["tmp_gt"], csv_path, base["tmp_th"], dataset="ETs")
        ce = E34.evaluate_centers(c_csv, base["labels"], base["names"], base["ths"], metric_mod, base["scene_order"])
        re = E33.eval_global_rotations(R_csv, base["labels"], base["scene_order"])
        ms, cs = rec["metric_summary"], rec["centers_summary"]
        bd_hits = {pg["gt_scene"]: pg["selected"]["hits_by_threshold"] for pg in bd["per_gt_scene"]}
        st_hits = {sc: ms["per_gt_scene"][sc]["hits_by_threshold"] for sc in ms["per_gt_scene"]}
        hits_ok = all({str(k): int(v) for k, v in bd_hits[sc].items()}.items() == {str(k): int(v) for k, v in st_hits[sc].items()}.items() for sc in st_hits)
        has_poses_final = "poses_final" in rec
        max_c, max_R = 0.0, 0.0
        if has_poses_final:
            for nm in all_nodes:
                sp = rec["poses_final"][nm]
                max_c = max(max_c, float(np.max(np.abs(c_csv[nm] - np.asarray(sp["c"], float)))))
                max_R = max(max_R, float(np.max(np.abs(R_csv[nm] - np.asarray(sp["R"], float)))))
        diffs = {
            "score_direct_vs_breakdown": abs(score_direct - float(bd["score_percent"])),
            "score_vs_stored": abs(score_direct - float(ms["score_percent"])),
            "mAA_vs_stored": abs(float(bd["mAA_percent"]) - float(ms["mAA_percent"])),
            "cluster_vs_stored": abs(float(bd["clusterness_percent"]) - float(ms["clusterness_percent"])),
            "A_equal": bool(int(bd["numerator_hits_beyond_to_dec"]) == int(ms["A_over_52"][0])),
            "hits_by_threshold_equal": bool(hits_ok),
            "abs_median_diff_m": abs(float(ce["overall"]["abs_err"]["median"]) - float(cs["abs_median"])),
            "abs_rms_diff_m": abs(float(ce["overall"]["abs_err_rms"]) - float(cs["abs_rms"])),
            "rel_median_diff": abs(float(ce["overall"]["rel_err_median"]) - float(cs["rel_median"])),
            "rel_rms_diff": abs(float(ce["overall"]["rel_err_rms"]) - float(cs["rel_rms"])),
            "rot_median_diff_deg": abs(float(re["overall_per_scene_aligned"]["errors_deg"]["median"]) - float(rec["rotation_global_median_deg"])),
            "csv_poses_center_max_abs_diff_m": max_c, "csv_poses_rot_max_abs_diff": max_R,
            "poses_final_present_in_record": bool(has_poses_final),
        }
        passed = bool(sha_now == exp_sha == rec["submission_sha256"] and vsub["passed"]
                      and diffs["score_direct_vs_breakdown"] < 1e-6 and diffs["score_vs_stored"] < 1e-6
                      and diffs["mAA_vs_stored"] < 1e-6 and diffs["cluster_vs_stored"] < 1e-6 and diffs["A_equal"]
                      and diffs["hits_by_threshold_equal"] and diffs["abs_median_diff_m"] < 1e-6
                      and diffs["abs_rms_diff_m"] < 1e-6 and diffs["rel_median_diff"] < 1e-8
                      and diffs["rel_rms_diff"] < 1e-8 and diffs["rot_median_diff_deg"] < 1e-4
                      and max_c < 1e-6 and max_R < 1e-6)
        arch_ok = arch_ok and passed
        arch_verify[tag] = {"csv_file": csv_file, "sha256_now": sha_now, "sha_expected": exp_sha, "passed": passed,
                            "csv_verify": vsub, "diffs": diffs, "stored_metric": {
                                "score_percent": float(ms["score_percent"]), "mAA_percent": float(ms["mAA_percent"]),
                                "clusterness_percent": float(ms["clusterness_percent"]), "A_over_52": list(ms["A_over_52"]),
                                "abs_median_m": float(cs["abs_median"]), "abs_rms_m": float(cs["abs_rms"]),
                                "rel_median": float(cs["rel_median"]), "rel_rms": float(cs["rel_rms"]),
                                "rot_median_deg": float(rec["rotation_global_median_deg"])}}
        log(f"  [{tag}] passed={passed} sha_match={sha_now == exp_sha} fmt={vsub['passed']} score={score_direct:.4f} mAA={bd['mAA_percent']:.4f} A={bd['numerator_hits_beyond_to_dec']}/52 relRMS={ce['overall']['rel_err_rms']*100:.4f}% rotMed={re['overall_per_scene_aligned']['errors_deg']['median']:.4f}deg")
    res["archive_verification"] = {"all_passed": bool(arch_ok), "runs": arch_verify}

    # recover 5 seed solutions + reference
    seed_runs = {f"SBW_seed{sd}": (r48["runs"][f"SBW_seed{sd}"] if sd in (101, 202, 303) else r49["runs"][f"SBW_seed{sd}"], sd) for sd in SEEDS5}
    ref_run = r48["runs"]["SBW_det"]
    solutions, intr, recovery = {}, {}, {}
    for key, (run, sd) in [("SBW_det", (ref_run, None))] + [(f"SBW_seed{sd}", seed_runs[f"SBW_seed{sd}"]) for sd in SEEDS5]:
        centers = {nm: np.asarray(run["poses_final"][nm]["c"], float).copy() for nm in all_nodes}
        rotations = {nm: np.asarray(run["poses_final"][nm]["R"], float).copy() for nm in all_nodes}
        solutions[key] = {"centers": centers, "rotations": rotations}
        intr[key] = {"k": {}, "f": {}}
        per_comp = {}
        ok_all = True
        for cid in (0, 1):
            nodes = nodes_by_comp[cid]
            b = run["ba"][f"comp{cid}"]
            kp, frp = b["k_per_node"], b["f_ratio_per_node"]
            keys_ok = set(kp.keys()) == set(nodes) and set(frp.keys()) == set(nodes)
            fvals = np.array([float(frp[nm]) * float(base["Kinfo"][nm]["f"]) for nm in nodes], float)
            kvals = np.array([float(kp[nm]) for nm in nodes], float)
            fs = b["f_final_stats"]
            fstat_diff = max(abs(fvals.min() - fs["min"]), abs(fvals.max() - fs["max"]),
                             abs(float(np.median(fvals)) - fs["median"]), abs(fvals.mean() - fs["mean"]))
            s_ratio = np.array([float(frp[nm]) for nm in nodes], float)
            valid = bool(keys_ok and np.all(np.isfinite(fvals)) and np.all(np.isfinite(kvals))
                         and np.all(np.abs(kvals) <= 1.0 + 1e-9) and np.all((s_ratio >= 0.5) & (s_ratio <= 1.5))
                         and fstat_diff < 1e-6)
            ok_all = ok_all and valid
            for nm in nodes:
                intr[key]["k"][nm] = float(kp[nm])
                intr[key]["f"][nm] = float(frp[nm]) * float(base["Kinfo"][nm]["f"])
            per_comp[f"comp{cid}"] = {"keys_ok": bool(keys_ok), "k_range": [float(kvals.min()), float(kvals.max())],
                                      "f_ratio_range": [float(s_ratio.min()), float(s_ratio.max())],
                                      "f_final_stats_recovered": stats_vec(fvals),
                                      "f_final_stats_diff_vs_stored": float(fstat_diff), "valid": valid,
                                      "source_k": f"{run['tag']}.ba.{cid}.k_per_node",
                                      "source_f": f"{run['tag']}.ba.{cid}.f_ratio_per_node * base.Kinfo.f",
                                      "source_poses": f"{run['tag']}.poses_final (cross-checked vs CSV)"}
        # pose legality
        ortho = max(float(np.max(np.abs(rotations[nm].T @ rotations[nm] - np.eye(3)))) for nm in all_nodes)
        dets = min(float(np.linalg.det(rotations[nm])) for nm in all_nodes)
        ok_all = ok_all and ortho < 1e-9 and dets > 0.0
        recovery[key] = {"seed": sd, "passed": bool(ok_all), "pose_orthogonality_err_max": ortho,
                         "pose_det_min": dets, "components": per_comp}
        log(f"  recover [{key}] passed={ok_all} ortho={ortho:.2e} det_min={dets:.6f} " +
            "; ".join(f"comp{cid}: k[{per_comp[f'comp{cid}']['k_range'][0]:+.4f},{per_comp[f'comp{cid}']['k_range'][1]:+.4f}] s[{per_comp[f'comp{cid}']['f_ratio_range'][0]:.4f},{per_comp[f'comp{cid}']['f_ratio_range'][1]:.4f}] fstat_diff={per_comp[f'comp{cid}']['f_final_stats_diff_vs_stored']:.1e}" for cid in (0, 1)))
    res["solution_recovery"] = {"all_passed": bool(all(v["passed"] for v in recovery.values())), "solutions": recovery,
                                "note": "poses from archived results JSON poses_final (verified against CSV); intrinsics from archived k_per_node and f_ratio_per_node*f0; no points archived -> det fresh run supplies X_det"}
    timings["archive_verify_recovery_s"] = float(time.perf_counter() - t0)

    # ---------------- 4. consensus construction ----------------
    log("\n[4] GT-free consensus construction: 5 SBW seeds aligned to reference SBW_det (per-component Umeyama Sim(3), det(Q)=+1); center=median; rotation=SO(3) chordal mean; f,k=median")
    t0 = time.perf_counter()
    cons5 = build_consensus_056(MEMBERS5, REF_KEY, solutions, nodes_by_comp, center_mode="median", rot_mode="chordal")
    cons_intr5, cons_intr5_summary = consensus_intrinsics_056(MEMBERS5, intr, nodes_by_comp, base)
    ref_scales = scene_scales_056(solutions[REF_KEY]["centers"], nodes_by_comp)
    log("  alignment (seed -> SBW_det ref): " + " | ".join(
        f"{k}: c0 s={cons5['meta']['members_alignment'][k][0]['scale_s']:.6f} resid={cons5['meta']['members_alignment'][k][0]['align_resid_rms_m']*1000:.2f}mm detQ={cons5['meta']['members_alignment'][k][0]['det_Q']:+.3f}; c1 s={cons5['meta']['members_alignment'][k][1]['scale_s']:.6f} resid={cons5['meta']['members_alignment'][k][1]['align_resid_rms_m']*1000:.2f}mm detQ={cons5['meta']['members_alignment'][k][1]['det_Q']:+.3f}"
        for k in MEMBERS5))
    log(f"  chordal mean vs Markley quat mean max/mean diff = {cons5['meta']['quat_vs_chordal_diag']['max_deg']:.3e}/{cons5['meta']['quat_vs_chordal_diag']['mean_deg']:.3e} deg; rotation ortho_err={cons5['meta']['rotation_orthogonality_err']:.2e} det_err={cons5['meta']['rotation_det_abs_err']:.2e}")
    cons_cam_table = {}
    for cid, nodes in nodes_by_comp.items():
        cd = np.array([np.linalg.norm(cons5["centers"][nm] - solutions[REF_KEY]["centers"][nm]) for nm in nodes])
        rd = np.array([cons5["meta"]["per_camera_dispersion"][nm]["rot_geodesic_to_det_deg"] for nm in nodes])
        sp_c = np.array([cons5["meta"]["per_camera_dispersion"][nm]["center_spread_rms_m"] for nm in nodes])
        sp_r = np.array([np.sqrt(np.mean([v ** 2 for v in cons5["meta"]["per_camera_dispersion"][nm]["member_rot_to_cons_deg"].values()])) for nm in nodes])
        log(f"  comp{cid}: consensus vs SBW_det center diff median/max={np.median(cd)*1000:.3f}/{cd.max()*1000:.3f}mm; rot diff median/max={np.median(rd):.4f}/{rd.max():.4f}deg; 5-seed consensus scatter center RMS med/max={np.median(sp_c)*1000:.3f}/{sp_c.max()*1000:.3f}mm rot RMS med/max={np.median(sp_r):.4f}/{sp_r.max():.4f}deg")
        for nm in nodes:
            d = cons5["meta"]["per_camera_dispersion"][nm]
            ci = cons_intr5[cid][nm]
            di = intr[REF_KEY]
            f0 = float(base["Kinfo"][nm]["f"])
            cons_cam_table[nm] = {
                "component": int(cid), "consensus_center": cons5["centers"][nm].tolist(), "consensus_R": cons5["rotations"][nm].tolist(),
                "det_center": solutions[REF_KEY]["centers"][nm].tolist(), "det_R": solutions[REF_KEY]["rotations"][nm].tolist(),
                "center_diff_to_det_m": float(d["center_diff_to_det_m"]), "rot_deg_to_det": float(d["rot_geodesic_to_det_deg"]),
                "center_spread_rms_m": d["center_spread_rms_m"], "member_center_diff_to_cons_m": d["member_center_diff_to_cons_m"],
                "member_rot_to_cons_deg": d["member_rot_to_cons_deg"], "member_rot_to_det_deg": d["member_rot_to_det_deg"],
                "k_cons": ci["k"], "f_cons": ci["f"], "s_cons": ci["s"], "f0": f0, "k_list": ci["k_list"],
                "f_ratio_list": [x / f0 for x in ci["f_list"]], "k_range": ci["k_range"],
                "f_ratio_range": [ci["f_range"][0] / f0, ci["f_range"][1] / f0],
                "k_det": float(di["k"][nm]), "f_ratio_det": float(di["f"][nm] / f0),
                "dk_cons_minus_det": ci["k"] - float(di["k"][nm]),
                "df_ratio_cons_minus_det": ci["s"] - float(di["f"][nm] / f0),
            }
    res["consensus"] = {"members": MEMBERS5, "reference": REF_KEY, "alignment": cons5["meta"]["alignment"],
                        "members_alignment": cons5["meta"]["members_alignment"],
                        "reference_scene_scales_m": ref_scales,
                        "rotation_orthogonality_err": cons5["meta"]["rotation_orthogonality_err"],
                        "rotation_det_abs_err": cons5["meta"]["rotation_det_abs_err"],
                        "quat_vs_chordal_diag": cons5["meta"]["quat_vs_chordal_diag"],
                        "intrinsics_summary": cons_intr5_summary,
                        "per_camera": cons_cam_table}
    timings["consensus_construction_s"] = float(time.perf_counter() - t0)

    # ---------------- 5. fresh deterministic SBW_det reproduction (also supplies X_det) ----------------
    log("\n[5] Fresh deterministic SBW-2000 reproduction (baseline_top2000, unchanged S1-S4/V2/SBW) -> baseline check + X_det points")
    t_det0 = time.perf_counter()
    det_shared = M46.prepare_s3_046("baseline_top2000", None, base, pipe)
    timings["det_prepare_s3_s"] = float(det_shared["timings"]["prepare_total_s"])
    det_s3_check = M46.check_s3_repro_046(det_shared, r41["runs"]["C1_v2_budget4800"], None)
    log(f"  det fresh S1-S3 nfev c0={[h['nfev'] for h in det_shared['s3_by_comp'][0]['stages_s3']]} c1={[h['nfev'] for h in det_shared['s3_by_comp'][1]['stages_s3']]} | S3/V2 repro vs stored C1 det passed={det_s3_check['passed']} prep={det_shared['timings']['prepare_total_s']:.2f}s")
    t_s0 = time.perf_counter()
    states_det, ba_det, per_comp_det, t_s4_det = M48.solve_branch_sbw_048(det_shared, base)
    out_sub_det = os.path.join(EXP_DIR, SUB_DET_REPRO)
    t_ev0 = time.perf_counter()
    ev_det = M39.evaluate_states_039(base, scene_map, states_det, nodes_by_comp, "SBW_det_repro", out_sub_det)
    t_eval_det = float(time.perf_counter() - t_ev0)
    tim_det = {"selection_aug_s": det_shared["timings"]["selection_s"], "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"],
               "s3_shared_s": det_shared["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4_det),
               "s4_branch_s": float(t_s4_det), "eval_s": t_eval_det,
               "total_s": float(time.perf_counter() - t_det0), "s4_per_comp_s": per_comp_det}
    rec_det = M48.build_sbw_record_048("SBW_det_repro", "baseline_reproduction_SBW",
                                       "EXP-048 SBW_det fresh reproduction (baseline_top2000, V2+SBW, S4 cap4800)",
                                       "baseline_top2000", None, det_shared, base, pipe,
                                       states_det, ba_det, ev_det, tim_det, SUB_DET_REPRO)
    rec_det = M48.finalize_sbw_record_048(rec_det, det_shared, states_det, ba_det, ev_det, nodes_by_comp)
    pcv_det = M46.pair_cov_check_046(rec_det, pipe, base, "baseline_top2000", None)
    gate_det = M48.gate_sbw_048(rec_det, pcv_det)
    csv_det = verify_submission_csv_056(out_sub_det, base["imc_metric"], base["names"], scene_map)
    run_gate_det = bool(gate_det["run_gate_ok"] and pcv_det["passed"] and csv_det["passed"])
    arch_det = r48["runs"]["SBW_det"]
    det_diffs = {
        "score_absdiff": abs(rec_det["metric_summary"]["score_percent"] - float(arch_det["metric_summary"]["score_percent"])),
        "mAA_absdiff": abs(rec_det["metric_summary"]["mAA_percent"] - float(arch_det["metric_summary"]["mAA_percent"])),
        "cluster_absdiff": abs(rec_det["metric_summary"]["clusterness_percent"] - float(arch_det["metric_summary"]["clusterness_percent"])),
        "A_equal": bool(list(rec_det["metric_summary"]["A_over_52"]) == list(arch_det["metric_summary"]["A_over_52"])),
        "abs_median_diff_m": abs(rec_det["centers_summary"]["abs_median"] - float(arch_det["centers_summary"]["abs_median"])),
        "abs_rms_diff_m": abs(rec_det["centers_summary"]["abs_rms"] - float(arch_det["centers_summary"]["abs_rms"])),
        "rel_median_diff": abs(rec_det["centers_summary"]["rel_median"] - float(arch_det["centers_summary"]["rel_median"])),
        "rel_rms_diff": abs(rec_det["centers_summary"]["rel_rms"] - float(arch_det["centers_summary"]["rel_rms"])),
        "rot_median_diff_deg": abs(rec_det["rotation_global_median_deg"] - float(arch_det["rotation_global_median_deg"])),
        "csv_sha_equal": bool(rec_det["submission_sha256"] == SHA["SBW_det"]),
        "nfev_comp0_equal": bool([h["nfev"] for h in rec_det["ba"]["comp0"]["stages"]] == [4, 5, 94, 150]),
        "nfev_comp1_equal": bool([h["nfev"] for h in rec_det["ba"]["comp1"]["stages"]] == [4, 21, 474, 1475]),
        "cost_comp0_diff": abs(rec_det["ba"]["comp0"]["cost_final_final_dataset_final_objective"] - float(arch_det["ba"]["comp0"]["cost_final_final_dataset_final_objective"])),
        "cost_comp1_diff": abs(rec_det["ba"]["comp1"]["cost_final_final_dataset_final_objective"] - float(arch_det["ba"]["comp1"]["cost_final_final_dataset_final_objective"])),
    }
    det_repro_ok = bool(det_diffs["score_absdiff"] < 1e-9 and det_diffs["mAA_absdiff"] < 1e-9 and det_diffs["cluster_absdiff"] < 1e-9
                        and det_diffs["A_equal"] and det_diffs["abs_median_diff_m"] < 1e-7 and det_diffs["abs_rms_diff_m"] < 1e-7
                        and det_diffs["rel_median_diff"] < 1e-9 and det_diffs["rel_rms_diff"] < 1e-9
                        and det_diffs["rot_median_diff_deg"] < 1e-6 and det_diffs["csv_sha_equal"]
                        and det_diffs["nfev_comp0_equal"] and det_diffs["nfev_comp1_equal"]
                        and det_diffs["cost_comp0_diff"] < 1e-5 and det_diffs["cost_comp1_diff"] < 1e-5
                        and run_gate_det and det_s3_check["passed"])
    res["det_repro"] = {"passed": det_repro_ok, "diffs": det_diffs, "s3_repro": det_s3_check, "run_gate_ok": run_gate_det,
                        "ev": ev_det, "point_counts": {f"comp{cid}": int(states_det[cid]["X"].shape[0]) for cid in (0, 1)}}
    res["runs"]["SBW_det_repro"] = rec_det
    res["run_compact"]["SBW_det_repro"] = M48.compact_row_048(rec_det, gate_det["run_gate_ok"], pcv_det["passed"], True)
    res["pair_coverage_checks"]["SBW_det_repro"] = pcv_det
    res["gates"]["SBW_det_repro"] = gate_det
    log(f"  SBW_det_repro: S4 nfev c0/c1={rec_det['ba']['comp0']['final_stage_nfev']}/{rec_det['ba']['comp1']['final_stage_nfev']} status={rec_det['ba']['comp0']['final_stage_status']}/{rec_det['ba']['comp1']['final_stage_status']} | score={rec_det['metric_summary']['score_percent']:.4f} mAA={rec_det['metric_summary']['mAA_percent']:.4f} A={rec_det['metric_summary']['A_over_52'][0]} relRMS={rec_det['centers_summary']['rel_rms']*100:.4f}% rotMed={rec_det['rotation_global_median_deg']:.4f}deg | CSV sha equal={det_diffs['csv_sha_equal']} | passed={det_repro_ok} gate={run_gate_det} t={time.perf_counter()-t_det0:.2f}s")
    timings["det_repro_flow_s"] = float(time.perf_counter() - t_det0)

    # original pinhole jointR init evaluation (eval-only; decomposition reference; CSV in tmp)
    orig_states = {cid: {"C": det_shared["s3_by_comp"][cid]["init_state"]["C"].copy(),
                         "R": det_shared["s3_by_comp"][cid]["init_state"]["R"].copy()} for cid in (0, 1)}
    orig_diag = {}
    for cid in (0, 1):
        pc = det_shared["pinhole"][cid]
        s3 = det_shared["s3_by_comp"][cid]
        st0 = s3["init_state"]
        r0_orig = float(s3["r0_sq"])
        d0, model0, x00, err00, z00 = init_forward_diag_056(pc, st0, r0_orig, base)
        orig_diag[f"comp{cid}"] = {"obs": d0["obs"], "track_rms": d0["track_rms"], "min_depth": d0["min_depth"],
                                   "all_depths_positive": d0["all_depths_positive"], "n_depth_nonpositive": d0["n_depth_nonpositive"],
                                   "gauge_ok": d0["gauge_ok"], "x0_within_bounds": d0["x0_within_bounds"], "r0_sq": r0_orig}
    ev_orig = M39.evaluate_states_039(base, scene_map, orig_states, nodes_by_comp, "orig_pinhole_jointR_init_evalonly",
                                      os.path.join(TMP_DIR, "EXP-056_orig_pinhole_init_tmp.csv"))
    sum_orig = summarize_ev_056(ev_orig, nodes_by_comp)
    sum_orig["low_support"] = low_support_summary_056(sum_orig)
    callback = None  # placeholder to keep structure explicit
    res["orig_init_eval"] = {"note": "eval-only summary of original pinhole jointR initial state (from fresh det shared prep); CSV in tmp (cleaned)",
                             "summary": sum_orig, "init_geometry": orig_diag}

    # ---------------- 6. consensus init state (gauge norm + X_det + fallback check + pre-BA eval) ----------------
    log("\n[6] Consensus init: gauge normalization, X_det points, geometry sanity, pre-registered fallback check, pre-BA eval")
    t0 = time.perf_counter()
    init_pack = {}
    init_summary = {}
    for cid in (0, 1):
        pc = det_shared["pinhole"][cid]
        nodes = list(nodes_by_comp[cid])
        comp = pc["comp"]
        C_cons = np.stack([cons5["centers"][nm] for nm in nodes], axis=0)
        R_cons = np.stack([cons5["rotations"][nm] for nm in nodes], axis=0)
        k_cons = np.array([cons_intr5[cid][nm]["k"] for nm in nodes], float)
        f_cons = np.array([cons_intr5[cid][nm]["f"] for nm in nodes], float)
        C_norm, R_norm, ginfo = normalize_gauge_056(C_cons, R_cons, nodes, comp, pc["gauge_fixed"])
        X_det = np.asarray(states_det[cid]["X"], dtype=np.float64).copy()
        state = {"C": C_norm.copy(), "R": R_norm.copy(), "X": X_det.copy(), "k": k_cons.copy(), "f": f_cons.copy()}
        r0_used, mean_r2 = M38.compute_r0_exp037_code(pc, state, base["Kinfo"])
        diag, model, x0, err, z = init_forward_diag_056(pc, state, r0_used, base)
        trig, reasons = fallback_trigger_056(diag)
        fb_info = {"triggered": bool(trig), "reasons": reasons, "rule": prereg["initial_points_rule"]["fallback_rule"],
                   "fallback_used": False, "x_source": "det_SBW_final_X"}
        if trig:
            X_dlt, dlt_info = dlt_fallback_056(pc, C_norm, R_norm, k_cons, f_cons, nodes)
            state["X"] = X_dlt
            r0_used, mean_r2 = M38.compute_r0_exp037_code(pc, state, base["Kinfo"])
            diag, model, x0, err, z = init_forward_diag_056(pc, state, r0_used, base)
            fb_info.update(dlt_info)
            fb_info["x_source"] = "dlt_fallback_consensus_cameras_intrinsics"
            diag_after_fb, _ = fallback_trigger_056(diag)
            fb_info["post_fallback_trigger_remaining"] = bool(diag_after_fb)
        log(f"  comp{cid}: gauge_norm shift={np.round(np.asarray(ginfo['shift_vector_m']) * 1000.0, 3).tolist()}mm s_g={ginfo['uniform_scale_s_g']:.6f} gauge_err={ginfo['gauge_coord_abs_err']:.1e} root0={ginfo['root_center_max_abs']:.1e} | r0_sq={r0_used:.6f} (true_mean_r2={mean_r2:.6f})")
        log(f"  comp{cid}: consensus init ({fb_info['x_source']}) geometry: obs median={diag['obs_median_px']:.4f}px RMS={diag['obs_rms_px']:.4f}px p90={diag['obs_p90_px']:.4f}px max={diag['obs_max_px']:.2f}px (>8px {diag['frac_gt_8px']*100:.3f}%) | track RMS med={diag['track_median_px']:.4f}px | minDepth={diag['min_depth']:.4f} nonpos={diag['n_depth_nonpositive']} | unweighted_cost_fs4={diag['unweighted_cost_fs4']:.3f}")
        log(f"  comp{cid}: gauge_ok={diag['gauge_ok']} x0_within_bounds={diag['x0_within_bounds']} (lower margin={diag['x0_lower_margin_min']:.4f}, upper={diag['x0_upper_margin_min']:.4f}) k=[{diag['k_range'][0]:+.5f},{diag['k_range'][1]:+.5f}] s=[{diag['s_range'][0]:.5f},{diag['s_range'][1]:.5f}] | fallback triggered={trig} reasons={reasons} used={fb_info['fallback_used']}")
        init_pack[cid] = {"state": state, "r0_sq": float(r0_used), "true_mean_r2": float(mean_r2), "init_diag": diag,
                          "gauge_norm_info": ginfo, "fallback_info": fb_info,
                          "C_cons_raw": C_cons, "R_cons_raw": R_cons, "k_cons": k_cons, "f_cons": f_cons}
        init_summary[f"comp{cid}"] = {"gauge_norm": ginfo, "fallback": fb_info, "r0_sq": float(r0_used),
                                      "true_mean_r2": float(mean_r2), "init_diag": {k: v for k, v in diag.items() if k not in ("obs", "track_rms")},
                                      "init_diag_full": {"obs": diag["obs"], "track_rms": diag["track_rms"]}}
        # meta
        init_pack[cid]["gauge_norm_info"] = ginfo
        init_pack[cid]["fallback_info"] = fb_info
    states_pre = {cid: {"C": init_pack[cid]["state"]["C"].copy(), "R": init_pack[cid]["state"]["R"].copy()} for cid in (0, 1)}
    ev_pre = M39.evaluate_states_039(base, scene_map, states_pre, nodes_by_comp, "ConsensusInit_preBA",
                                     os.path.join(EXP_DIR, SUB_CONS_PREBA))
    sum_pre = summarize_ev_056(ev_pre, nodes_by_comp)
    sum_pre["low_support"] = low_support_summary_056(sum_pre)
    sum_pre["csv_verify"] = verify_submission_csv_056(os.path.join(EXP_DIR, SUB_CONS_PREBA), metric_mod, base["names"], scene_map)
    res["consensus_init"] = {"per_component": init_summary, "pre_BA_eval": sum_pre,
                             "all_fallback_triggered": bool(any(init_pack[cid]["fallback_info"]["triggered"] for cid in (0, 1))),
                             "fallback_used_any": bool(any(init_pack[cid]["fallback_info"]["fallback_used"] for cid in (0, 1)))}
    log(f"  consensus init pre-BA EVAL (report only): score={sum_pre['score_percent']:.4f}% mAA={sum_pre['mAA_percent']:.4f}% A={sum_pre['A_over_52'][0]}/52 | absMed={sum_pre['abs_median_m']*1000:.3f}mm absRMS={sum_pre['abs_rms_m']*1000:.3f}mm relMed={sum_pre['rel_median']*100:.4f}% relRMS={sum_pre['rel_rms']*100:.4f}% | rotMed={sum_pre['rot_median_deg']:.4f}deg | low6={sum_pre['low_support']['low_support_6_mean_abs_mm']:.3f}mm")
    timings["consensus_init_s"] = float(time.perf_counter() - t0)

    # ---------------- 7. main variant: Consensus-Init SBW (deterministic) ----------------
    log("\n[7] MAIN VARIANT ConsensusInit_SBW_det: S1-S4 from consensus init (identical SBW-2000 pipeline; only init changed)")
    t_main0 = time.perf_counter()
    main_run = build_and_run_consensus_variant_056(
        "ConsensusInit_SBW_det", "primary_consensus_init_SBW",
        "Consensus-init SBW deterministic: 5-seed GT-free consensus init -> S1-S4 SBW cap4800 (baseline_top2000)",
        init_pack, det_shared, base, pipe, nodes_by_comp, all_nodes, scene_map, SUB_MAIN, timings, None)
    t_main = float(time.perf_counter() - t_main0)
    timings["main_variant_flow_s"] = t_main
    rec_main = main_run["rec"]
    res["runs"]["ConsensusInit_SBW_det"] = rec_main
    res["run_compact"]["ConsensusInit_SBW_det"] = M48.compact_row_048(rec_main, main_run["gate"]["run_gate_ok"], main_run["pair_cov"]["passed"], True)
    res["pair_coverage_checks"]["ConsensusInit_SBW_det"] = main_run["pair_cov"]
    res["gates"]["ConsensusInit_SBW_det"] = main_run["gate"]
    for ck in ("comp0", "comp1"):
        b = rec_main["ba"][ck]
        log(f"  [{ck}] stages nfev={[h['nfev'] for h in b['stages']]} status={[h['status'] for h in b['stages']]} success={[h['success'] for h in b['stages']]} cap_hit={b['any_stage_cap_hit']} final_status={b['final_stage_status']} final_nfev={b['final_stage_nfev']}/{b['final_stage_max_nfev']} ok_ba={b['ok_ba_converged']} strict_all={b['strict_converged_all_stages']}")
        for h in b["stages"]:
            log(f"      [{h['stage']}] w={h['weighted']} status={h['status']} nfev={h['nfev']}/{h['max_nfev']} cost {h['data_cost_before']:.4f}->{h['data_cost_after']:.4f} | obs med {h['obs_median_before_px']:.4f}->{h['obs_median_after_px']:.4f} rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} | w_obs rms {h['weighted_obs_rms_before_px']:.4f}->{h['weighted_obs_rms_after_px']:.4f} | track rms {h['track_rms_before_px']:.4f}->{h['track_rms_after_px']:.4f} | k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] minDepth={h['min_depth_after']:.4f} jac_fd={h['jacobian_check_this_stage']['max_rel_err']:.2e} pass={h['jacobian_check_this_stage']['passed']} t={h['time_s']:.2f}s")
        meta = b["sbw_diag"]
        ast = meta["alpha_stats"]
        log(f"      SBW: alpha [{ast['min']:.4f},{ast['max']:.4f}] mean={ast['mean']:.4f} up/down={ast['n_alpha_gt_1']}/{ast['n_alpha_lt_1']} clip={ast['n_clipped_lo_0p5']}/{ast['n_clipped_hi_2p0']} n_ref={meta['n_ref_median_W_base']:.2f} W {meta['W_base_total']:.1f}->{meta['W_scaled_total']:.1f}; base frac min={meta['min_base_retained_weight_frac_image']:.5f} scaled frac min={meta['min_scaled_retained_weight_frac_image']:.5f}; guard={meta['continuity_checks']['base_v2_n_guard_binding_images']} track active min base/scaled={meta['track_activity']['min_base_active_ge_0p5_per_track']}/{meta['track_activity']['min_scaled_active_ge_0p5_per_track']} scaled pos min={meta['track_activity']['min_scaled_positive_per_track']}")
        log(f"      final: weighted obs RMS={b['weighted_reproj_after']['obs']['rms_px']:.4f}px unweighted obs RMS={b['reproj_after']['obs']['rms_px']:.4f}px track RMS={b['reproj_after']['track_rms']['rms_px']:.4f}px | minDepth={b['min_depth_after']:.4f} gauge={b['gauge']['gauge_coord_abs_err']:.1e} gauge_ok={b['gauge_ok']} depths_ok={b['all_depths_positive_after']} bounds_ok={b['constraints_ok']} FD_max={max(j['max_rel_err'] for j in b['jacobian_checks']):.2e} | center_disp_vs_init_max={b['center_disp_vs_variant_init_max']*1000:.3f}mm rot_change_vs_init_nonroot_med={b['rotation_change_vs_variant_init_nonroot_deg']['median']:.4f}deg")
    log(f"  MAIN gate: run_gate_ok={main_run['run_gate_ok']} (M48_gate={main_run['gate']['run_gate_ok']} conv={main_run['gate']['convergence_ok']} cov={main_run['gate']['coverage_ok']} pair={main_run['pair_cov']['passed']} csv={main_run['csv_verify']['passed']}) reasons={main_run['gate']['coverage']['reasons']}")
    log(f"  MAIN EVAL: score={rec_main['metric_summary']['score_percent']:.4f}% mAA={rec_main['metric_summary']['mAA_percent']:.4f}% cluster={rec_main['metric_summary']['clusterness_percent']:.1f}% A={rec_main['metric_summary']['A_over_52'][0]}/{rec_main['metric_summary']['A_over_52'][1]} | absMed={rec_main['centers_summary']['abs_median']*1000:.3f}mm absRMS={rec_main['centers_summary']['abs_rms']*1000:.3f}mm relMed={rec_main['centers_summary']['rel_median']*100:.4f}% relRMS={rec_main['centers_summary']['rel_rms']*100:.4f}% rotMed={rec_main['rotation_global_median_deg']:.4f}deg | sha={rec_main['submission_sha256'][:16]}.. t_main={t_main:.2f}s")

    # ---------------- 8. decomposition + per-camera + low support + spread + Horn diagnostics ----------------
    log("\n[8] Decomposition, per-camera/low-support/spread, Horn diagnostics (GT eval-only)")
    t0 = time.perf_counter()
    sum_det_arch = summarize_eval_056(arch_det)
    sum_det_fresh = summarize_eval_056(rec_det)
    sum_main = summarize_eval_056(rec_main)
    for s in (sum_det_arch, sum_main):
        s["low_support"] = low_support_summary_056(s)

    def _worst(s):
        ab = {k: v["gt_abs_err_m"] for k, v in s["per_camera"].items() if v.get("gt_abs_err_m") is not None}
        ro = {k: v["gt_rot_err_deg"] for k, v in s["per_camera"].items() if v.get("gt_rot_err_deg") is not None}
        ka = max(ab, key=ab.get)
        kr = max(ro, key=ro.get)
        return {"worst_abs_camera": ka, "worst_abs_mm": float(ab[ka] * 1000.0), "worst_rot_camera": kr, "worst_rot_deg": float(ro[kr])}

    decomp_states = {}
    for key, s in (("orig_pinhole_jointR_init_preBA", sum_orig), ("SBW_det_archive_final", sum_det_arch),
                   ("SBW_det_fresh_final", sum_det_fresh), ("consensus_init_preBA", sum_pre),
                   ("consensus_BA_final", sum_main)):
        s["low_support"] = low_support_summary_056(s)
        d = {k: v for k, v in s.items() if k not in ("per_camera", "csv_verify")}
        d.update(_worst(s))
        decomp_states[key] = d
    # effect decomposition (deltas)
    def _delta(a, b, fields=("score_percent", "mAA_percent", "abs_median_m", "abs_rms_m", "rel_median", "rel_rms", "rot_median_deg")):
        return {f: float(decomp_states[a][f] - decomp_states[b][f]) for f in fields}
    decomposition = {
        "states": decomp_states,
        "init_effect_consensus_init_vs_orig_init": _delta("consensus_init_preBA", "orig_pinhole_jointR_init_preBA"),
        "init_effect_consensus_init_vs_SBW_det_final": _delta("consensus_init_preBA", "SBW_det_archive_final"),
        "BA_refinement_effect_orig_init_to_SBW_det": _delta("SBW_det_archive_final", "orig_pinhole_jointR_init_preBA"),
        "BA_refinement_effect_consensus_init_to_BA": _delta("consensus_BA_final", "consensus_init_preBA"),
        "total_effect_consensus_BA_vs_SBW_det": _delta("consensus_BA_final", "SBW_det_archive_final"),
    }
    res["decomposition"] = decomposition

    # per-camera comparison table
    c1_rec = r48["runs"]["C1_det_repro"]
    per_cam_table = {}
    for nm in all_nodes:
        cid = int([c for c in (0, 1) if nm in nodes_by_comp[c]][0])
        pm = sum_main["per_camera"][nm]
        pd = sum_det_arch["per_camera"][nm]
        pf = sum_det_fresh["per_camera"][nm]
        po = sum_orig["per_camera"][nm]
        pp = sum_pre["per_camera"][nm]
        pc1 = c1_rec["per_camera"][nm]
        bm = rec_main["ba"][f"comp{cid}"]["sbw_diag"]["per_image"][nm]
        per_cam_table[nm] = {
            "component": cid, "n_obs": int(bm["n_obs"]), "alpha": float(bm["alpha"]),
            "W_base": float(bm["W_base"]), "W_scaled": float(bm["W_scaled"]),
            "main_abs_mm": pm["gt_abs_err_m"] * 1000.0, "main_rel_pct": pm["gt_rel_err"] * 100.0, "main_rot_deg": pm["gt_rot_err_deg"],
            "sbw_det_arch_abs_mm": pd["gt_abs_err_m"] * 1000.0, "sbw_det_arch_rel_pct": pd["gt_rel_err"] * 100.0, "sbw_det_arch_rot_deg": pd["gt_rot_err_deg"],
            "sbw_det_fresh_abs_mm": pf["gt_abs_err_m"] * 1000.0, "sbw_det_fresh_rot_deg": pf["gt_rot_err_deg"],
            "c1_det_abs_mm": pc1["gt_abs_err_m"] * 1000.0, "c1_det_rot_deg": pc1["gt_rot_err_deg"],
            "orig_init_abs_mm": po["gt_abs_err_m"] * 1000.0, "orig_init_rot_deg": po["gt_rot_err_deg"],
            "cons_init_preBA_abs_mm": pp["gt_abs_err_m"] * 1000.0, "cons_init_preBA_rot_deg": pp["gt_rot_err_deg"],
            "delta_main_minus_sbw_det_abs_mm": (pm["gt_abs_err_m"] - pd["gt_abs_err_m"]) * 1000.0,
            "delta_main_minus_sbw_det_rel_pct": (pm["gt_rel_err"] - pd["gt_rel_err"]) * 100.0,
            "delta_main_minus_sbw_det_rot_deg": pm["gt_rot_err_deg"] - pd["gt_rot_err_deg"],
            "delta_main_minus_c1_abs_mm": (pm["gt_abs_err_m"] - pc1["gt_abs_err_m"]) * 1000.0,
            "delta_main_minus_c1_rot_deg": pm["gt_rot_err_deg"] - pc1["gt_rot_err_deg"],
        }
    n_abs_imp = int(sum(1 for v in per_cam_table.values() if v["delta_main_minus_sbw_det_abs_mm"] < 0))
    n_rot_imp = int(sum(1 for v in per_cam_table.values() if v["delta_main_minus_sbw_det_rot_deg"] < 0))
    res["per_camera_comparison"] = {"per_camera": per_cam_table, "n_abs_improved_vs_sbw_det": n_abs_imp,
                                    "n_rot_improved_vs_sbw_det": n_rot_imp, "n_cameras": len(all_nodes)}

    def _grp(vals):
        a = np.asarray(vals, float)
        return {"mean_mm": float(a.mean() * 1000.0), "median_mm": float(np.median(a) * 1000.0),
                "rms_mm": float(np.sqrt(np.mean(a * a)) * 1000.0), "n": int(a.size)}

    def _grp_summ(s, cams):
        return _grp([s["per_camera"][nm]["gt_abs_err_m"] for nm in cams])

    low_support = {
        "group_6_cameras": LOW_SUPPORT_6,
        "SBW_det_arch": _grp_summ(sum_det_arch, LOW_SUPPORT_6),
        "SBW_det_fresh": _grp_summ(sum_det_fresh, LOW_SUPPORT_6),
        "consensus_init_preBA": _grp_summ(sum_pre, LOW_SUPPORT_6),
        "consensus_BA_final": _grp_summ(sum_main, LOW_SUPPORT_6),
        "orig_pinhole_init": _grp_summ(sum_orig, LOW_SUPPORT_6),
        "C1_det_ref": _grp([c1_rec["per_camera"][nm]["gt_abs_err_m"] for nm in LOW_SUPPORT_6]),
        "all19": {"SBW_det_arch": _grp_summ(sum_det_arch, all_nodes), "consensus_BA_final": _grp_summ(sum_main, all_nodes),
                  "consensus_init_preBA": _grp_summ(sum_pre, all_nodes), "C1_det_ref": _grp([c1_rec["per_camera"][nm]["gt_abs_err_m"] for nm in all_nodes])},
    }
    low_support["ratios_main_vs_sbw_det"] = {
        "group6_abs_ratio": float(low_support["consensus_BA_final"]["mean_mm"] / low_support["SBW_det_arch"]["mean_mm"]),
        "group6_rms_ratio": float(low_support["consensus_BA_final"]["rms_mm"] / low_support["SBW_det_arch"]["rms_mm"]),
        "all19_mean_ratio": float(low_support["all19"]["consensus_BA_final"]["mean_mm"] / low_support["all19"]["SBW_det_arch"]["mean_mm"]),
    }
    res["low_support"] = low_support

    # spread: SBW 6 solutions (det + 5 seeds) vs 7 solutions (+ consensus final), reference = SBW_det; scale_ref = SBW_det scene scales
    det_poses_ref = {nm: {"c": solutions[REF_KEY]["centers"][nm], "R": solutions[REF_KEY]["rotations"][nm]} for nm in all_nodes}
    seed_poses = {key: {nm: {"c": solutions[key]["centers"][nm], "R": solutions[key]["rotations"][nm]} for nm in all_nodes}
                  for key in MEMBERS5}
    scale_ref = M44.scene_scales_044(det_poses_ref, nodes_by_comp)
    list6 = [det_poses_ref] + [seed_poses[k] for k in MEMBERS5]
    poses_main = {}
    for cid in (0, 1):
        for i, nm in enumerate(nodes_by_comp[cid]):
            poses_main[nm] = {"c": np.asarray(main_run["states"][cid]["C"][i], float),
                              "R": np.asarray(main_run["states"][cid]["R"][i], float)}
    list7 = list6 + [poses_main]
    sp6, _ = M44.cross_solution_spread(list6, det_poses_ref, nodes_by_comp, scale_ref)
    sp7, _ = M44.cross_solution_spread(list7, det_poses_ref, nodes_by_comp, scale_ref)

    def _spread_group(sp, cams):
        return {"n": len(cams), "mean_spread_rel_pct": float(np.mean([sp[nm]["center_spread_rel_rms"] for nm in cams]) * 100.0),
                "mean_spread_mm": float(np.mean([sp[nm]["center_spread_rms_m"] for nm in cams]) * 1000.0),
                "mean_rot_spread_deg": float(np.mean([sp[nm]["rot_spread_rms_deg"] for nm in cams]))}

    non_target = [nm for nm in all_nodes if nm not in LOW_SUPPORT_6]
    spread = {"reference": "SBW_det archived poses", "scale_ref_m": scale_ref,
              "sets": {"SBW_6sol_det_plus_5seeds": { "target6": _spread_group(sp6, LOW_SUPPORT_6), "non_target13": _spread_group(sp6, non_target), "all19": _spread_group(sp6, all_nodes)},
                       "SBW_7sol_plus_consensus_BA": {"target6": _spread_group(sp7, LOW_SUPPORT_6), "non_target13": _spread_group(sp7, non_target), "all19": _spread_group(sp7, all_nodes)}},
              "ratios_7sol_over_6sol": {g: {"spread_rel_ratio": float(_spread_group(sp7, cams)["mean_spread_rel_pct"] / _spread_group(sp6, cams)["mean_spread_rel_pct"]),
                                            "spread_mm_ratio": float(_spread_group(sp7, cams)["mean_spread_mm"] / _spread_group(sp6, cams)["mean_spread_mm"]),
                                            "rot_ratio": float(_spread_group(sp7, cams)["mean_rot_spread_deg"] / _spread_group(sp6, cams)["mean_rot_spread_deg"])}
                                        for g, cams in (("target6", LOW_SUPPORT_6), ("non_target13", non_target), ("all19", all_nodes))},
              "per_camera": {nm: {"component": sp7[nm]["component"], "6sol_spread_mm": sp6[nm]["center_spread_rms_m"] * 1000.0,
                                  "7sol_spread_mm": sp7[nm]["center_spread_rms_m"] * 1000.0,
                                  "6sol_spread_rel_pct": sp6[nm]["center_spread_rel_rms"] * 100.0,
                                  "7sol_spread_rel_pct": sp7[nm]["center_spread_rel_rms"] * 100.0,
                                  "6sol_rot_deg": sp6[nm]["rot_spread_rms_deg"], "7sol_rot_deg": sp7[nm]["rot_spread_rms_deg"]} for nm in all_nodes}}
    res["spread"] = spread

    # Horn diagnostics vs SBW_det archive and C1 det
    c1_csv = os.path.join(EXP_DIR, "EXP-041_submission_C1_v2_budget4800.csv")
    horn_main_vs_det = horn_diag_056(os.path.join(EXP_DIR, SUB_MAIN), os.path.join(EXP_DIR, "EXP-048_submission_SBW_det.csv"),
                                     rec_main, arch_det, base, metric_mod, scene_map)
    horn_main_vs_c1 = horn_diag_056(os.path.join(EXP_DIR, SUB_MAIN), c1_csv, rec_main, c1_rec, base, metric_mod, scene_map)
    horn_pre_vs_det = horn_diag_056(os.path.join(EXP_DIR, SUB_CONS_PREBA), os.path.join(EXP_DIR, "EXP-048_submission_SBW_det.csv"),
                                    None, arch_det, base, metric_mod, scene_map)
    res["horn_diagnostics"] = {"main_vs_SBW_det": horn_main_vs_det, "main_vs_C1_det": horn_main_vs_c1,
                               "consensus_init_preBA_vs_SBW_det": horn_pre_vs_det}
    log(f"  decomposition states (score/mAA/A/relRMS%/rotMed/absMedmm/low6mm):")
    for key, d in decomp_states.items():
        log(f"    {key}: {d['score_percent']:.4f}/{d['mAA_percent']:.4f}/A{d['A_over_52'][0]}/relRMS {d['rel_rms']*100:.4f}%/rotMed {d['rot_median_deg']:.4f}/absMed {d['abs_median_m']*1000:.3f}/low6 {d['low_support']['low_support_6_mean_abs_mm']:.3f} | worstAbs {d['worst_abs_camera'].replace('.png','')} {d['worst_abs_mm']:.2f}mm worstRot {d['worst_rot_camera'].replace('.png','')} {d['worst_rot_deg']:.4f}deg")
    log(f"  per-camera main vs SBW_det: abs improved {n_abs_imp}/19, rot improved {n_rot_imp}/19; low6 ratio={low_support['ratios_main_vs_sbw_det']['group6_abs_ratio']:.4f} all19 ratio={low_support['ratios_main_vs_sbw_det']['all19_mean_ratio']:.4f}")
    log(f"  spread 7sol/6sol ratios: target6 rel={spread['ratios_7sol_over_6sol']['target6']['spread_rel_ratio']:.4f} rot={spread['ratios_7sol_over_6sol']['target6']['rot_ratio']:.4f}; all19 rel={spread['ratios_7sol_over_6sol']['all19']['spread_rel_ratio']:.4f} rot={spread['ratios_7sol_over_6sol']['all19']['rot_ratio']:.4f}")
    log(f"  Horn (main vs SBW_det): total ΔA={horn_main_vs_det['total_delta_beyond_hits_A_minus_B']:+d} hits; per scene: " + "; ".join(f"{sc}: A={v['hits_by_threshold_A']} B={v['hits_by_threshold_B']}" for sc, v in horn_main_vs_det["scenes"].items()))
    for sc, v in horn_main_vs_det["scenes"].items():
        for key, r in v["thresholds"].items():
            if r["beyond_threshold_used"] and r["n_crossing_cameras"] > 0:
                log(f"    Horn {sc} th={key}m: hits {r['hits_B']}(SBW_det)->{r['hits_A']}(main), triplet B={[x.replace('.png','') for x in r['triplet_B']]} -> A={[x.replace('.png','') for x in r['triplet_A']]}; crossings: " + "; ".join(f"{c['camera'].replace('.png','')} {c['direction']} residB={c['horn_resid_B_m']*1000:.3f}mm->A={c['horn_resid_A_m']*1000:.3f}mm GTabs {c['gt_abs_mm_B']:.2f}->{c['gt_abs_mm_A']:.2f}mm GTrot {c['gt_rot_deg_B']:.4f}->{c['gt_rot_deg_A']:.4f}deg" for c in r["crossings"]))
    timings["analysis_s"] = float(time.perf_counter() - t0)

    # ---------------- 9. LOO robustness (geometry all 5; BA pre-fixed folds drop404/drop505 if elapsed < 300s) ----------------
    log("\n[9] LOO robustness: geometry all 5 folds (GT-free) + pre-fixed BA folds drop404/drop505 if elapsed < 300s")
    t0 = time.perf_counter()
    loo_geom = {}
    for drop_sd in SEEDS5:
        drop_key = f"SBW_seed{drop_sd}"
        members = [k for k in MEMBERS5 if k != drop_key]
        cons_l = build_consensus_056(members, REF_KEY, solutions, nodes_by_comp, center_mode="median", rot_mode="chordal")
        intr_l, _ = consensus_intrinsics_056(members, intr, nodes_by_comp, base)
        g = {"members": members, "dropped": drop_key, "components": {}}
        for cid in (0, 1):
            nodes = list(nodes_by_comp[cid])
            pc = det_shared["pinhole"][cid]
            C_l = np.stack([cons_l["centers"][nm] for nm in nodes], axis=0)
            R_l = np.stack([cons_l["rotations"][nm] for nm in nodes], axis=0)
            C_full = np.stack([cons5["centers"][nm] for nm in nodes], axis=0)
            R_full = np.stack([cons5["rotations"][nm] for nm in nodes], axis=0)
            k_l = np.array([intr_l[cid][nm]["k"] for nm in nodes], float)
            f_l = np.array([intr_l[cid][nm]["f"] for nm in nodes], float)
            k_full = init_pack[cid]["k_cons"]
            f_full = init_pack[cid]["f_cons"]
            Cn, Rn, ginfo = normalize_gauge_056(C_l, R_l, nodes, pc["comp"], pc["gauge_fixed"])
            cd = np.linalg.norm(Cn - init_pack[cid]["state"]["C"], axis=1)
            rd = np.array([geodesic_deg(Rn[i], init_pack[cid]["state"]["R"][i]) for i in range(len(nodes))])
            st = {"C": Cn.copy(), "R": Rn.copy(), "X": np.asarray(states_det[cid]["X"], dtype=np.float64).copy(),
                  "k": k_l.copy(), "f": f_l.copy()}
            r0_l, mr2_l = M38.compute_r0_exp037_code(pc, st, base["Kinfo"])
            dg, _, _, _, _ = init_forward_diag_056(pc, st, r0_l, base)
            trig_l, reasons_l = fallback_trigger_056(dg)
            f0_arr = np.array([float(base["Kinfo"][nm]["f"]) for nm in nodes], dtype=np.float64)
            dfr = np.abs(f_l / f0_arr - f_full / f0_arr)
            g["components"][f"comp{cid}"] = {
                "center_diff_vs_full_mm_median_max": [float(np.median(cd) * 1000.0), float(np.max(cd) * 1000.0)],
                "rot_diff_vs_full_deg_median_max": [float(np.median(rd)), float(np.max(rd))],
                "dk_median_max": [float(np.median(np.abs(k_l - k_full))), float(np.max(np.abs(k_l - k_full)))],
                "df_ratio_median_max": [float(np.median(dfr)), float(np.max(dfr))],
                "r0_sq": float(r0_l), "gauge_norm": ginfo,
                "init_obs_median_px": dg["obs_median_px"], "init_obs_rms_px": dg["obs_rms_px"],
                "init_min_depth": dg["min_depth"], "init_n_depth_nonpositive": dg["n_depth_nonpositive"],
                "init_frac_gt_8px": dg["frac_gt_8px"], "fallback_would_trigger": bool(trig_l), "fallback_reasons": reasons_l,
                "x0_within_bounds": dg["x0_within_bounds"],
            }
            g.setdefault("_states", {})[cid] = {"state": st, "r0_sq": float(r0_l), "true_mean_r2": float(mr2_l),
                                                 "init_diag": dg, "gauge_norm_info": ginfo,
                                                 "fallback_info": {"triggered": bool(trig_l), "reasons": reasons_l,
                                                                   "fallback_used": False, "x_source": "det_SBW_final_X"}}
        loo_geom[f"drop{drop_sd}"] = g
        log(f"  LOO drop{drop_sd} geometry: " + "; ".join(
            f"comp{cid}: dC med/max={g['components'][f'comp{cid}']['center_diff_vs_full_mm_median_max'][0]:.3f}/{g['components'][f'comp{cid}']['center_diff_vs_full_mm_median_max'][1]:.3f}mm dR med/max={g['components'][f'comp{cid}']['rot_diff_vs_full_deg_median_max'][0]:.4f}/{g['components'][f'comp{cid}']['rot_diff_vs_full_deg_median_max'][1]:.4f}deg dk max={g['components'][f'comp{cid}']['dk_median_max'][1]:.4f} init obs med={g['components'][f'comp{cid}']['init_obs_median_px']:.3f}px minDepth={g['components'][f'comp{cid}']['init_min_depth']:.3f} fallback_trig={g['components'][f'comp{cid}']['fallback_would_trigger']}"
            for cid in (0, 1)))
    loo_ba = {}
    elapsed_before_loo = float(time.perf_counter() - t_script0)
    loo_run = elapsed_before_loo < 300.0
    res_loo = {"geometry": {}, "ba": {}, "ba_condition": "run if elapsed after primary variant evaluation < 300s",
               "elapsed_before_loo_s": elapsed_before_loo, "ba_folds_prefixed": ["drop404", "drop505"], "ba_ran": bool(loo_run)}
    for drop_sd in SEEDS5:
        g = loo_geom[f"drop{drop_sd}"]
        res_loo["geometry"][f"drop{drop_sd}"] = {"members": g["members"], "dropped": g["dropped"], "components": g["components"]}
    if loo_run:
        for fold, drop_sd in (("drop404", 404), ("drop505", 505)):
            log(f"\n  LOO BA fold {fold} (drop seed{drop_sd}; robustness only, does not replace primary)")
            g = loo_geom[f"drop{drop_sd}"]
            pack_l = {}
            for cid in (0, 1):
                pk = dict(g["_states"][cid])
                if pk["fallback_info"]["triggered"]:
                    pc = det_shared["pinhole"][cid]
                    nodes = list(nodes_by_comp[cid])
                    st = pk["state"]
                    X_dlt, dlt_info = dlt_fallback_056(pc, st["C"], st["R"], st["k"], st["f"], nodes)
                    st["X"] = X_dlt
                    r0_l, mr2_l = M38.compute_r0_exp037_code(pc, st, base["Kinfo"])
                    dg, _, _, _, _ = init_forward_diag_056(pc, st, r0_l, base)
                    pk.update({"r0_sq": float(r0_l), "true_mean_r2": float(mr2_l), "init_diag": dg})
                    fb = dict(pk["fallback_info"]); fb.update(dlt_info); fb["x_source"] = "dlt_fallback_consensus_cameras_intrinsics"
                    pk["fallback_info"] = fb
                pack_l[cid] = pk
            tag_l = f"LOO_{fold}"
            out_name = SUB_LOO[fold]
            mr = build_and_run_consensus_variant_056(tag_l, "loo_robustness_consensus_init_SBW",
                                                     f"LOO {fold} consensus-init SBW robustness (drop seed{drop_sd}; not primary)",
                                                     pack_l, det_shared, base, pipe, nodes_by_comp, all_nodes, scene_map, out_name, timings, None)
            rec_l = mr["rec"]
            res["runs"][tag_l] = rec_l
            res["run_compact"][tag_l] = M48.compact_row_048(rec_l, mr["gate"]["run_gate_ok"], mr["pair_cov"]["passed"], True)
            res["pair_coverage_checks"][tag_l] = mr["pair_cov"]
            res["gates"][tag_l] = mr["gate"]
            sum_l = summarize_eval_056(rec_l)
            sum_l["low_support"] = low_support_summary_056(sum_l)
            loo_ba[fold] = {"members": g["members"], "dropped": g["dropped"], "run_gate_ok": bool(mr["run_gate_ok"]),
                            "csv_verify_passed": bool(mr["csv_verify"]["passed"]), "summary": {k: v for k, v in sum_l.items() if k != "per_camera"},
                            "per_camera": sum_l["per_camera"],
                            "stages_nfev": {ck: [h["nfev"] for h in rec_l["ba"][ck]["stages"]] for ck in ("comp0", "comp1")},
                            "fallback": rec_l.get("fallback", {}), "timings_s": mr["timings_s"]}
            log(f"    {tag_l}: gate={mr['run_gate_ok']} nfev c0/c1={[h['nfev'] for h in rec_l['ba']['comp0']['stages']]}/{[h['nfev'] for h in rec_l['ba']['comp1']['stages']]} | score={sum_l['score_percent']:.4f} mAA={sum_l['mAA_percent']:.4f} A={sum_l['A_over_52'][0]} relRMS={sum_l['rel_rms']*100:.4f}% rotMed={sum_l['rot_median_deg']:.4f}deg absMed={sum_l['abs_median_m']*1000:.3f}mm low6={sum_l['low_support']['low_support_6_mean_abs_mm']:.3f}mm | t={mr['timings_s']['total_s']:.2f}s")
    else:
        log(f"  LOO BA skipped: elapsed before LOO {elapsed_before_loo:.1f}s >= 300s")
    res_loo["ba"] = loo_ba
    res["loo"] = res_loo
    timings["loo_s"] = float(time.perf_counter() - t0)

    # ---------------- 10. criteria / comparisons / verdict ----------------
    log("\n[10] Pre-registered criteria & comparisons")
    ms_m, cs_m = rec_main["metric_summary"], rec_main["centers_summary"]
    score = float(ms_m["score_percent"]); mAA = float(ms_m["mAA_percent"]); cluster = float(ms_m["clusterness_percent"])
    rel_rms = float(cs_m["rel_rms"]); rel_med = float(cs_m["rel_median"])
    abs_med = float(cs_m["abs_median"]); abs_rms = float(cs_m["abs_rms"]); rot_med = float(rec_main["rotation_global_median_deg"])
    A_hits = [int(ms_m["A_over_52"][0]), int(ms_m["A_over_52"][1])]
    sanity_ok = bool(static_ok and flow_repro_ok and all_sel_ok and arch_ok
                     and all(v["passed"] for v in recovery.values()) and det_repro_ok
                     and all(cons5["meta"]["members_alignment"][k][cid]["proper_rotation"] for k in MEMBERS5 for cid in (0, 1))
                     and cons5["meta"]["rotation_orthogonality_err"] < 1e-9 and cons5["meta"]["rotation_det_abs_err"] < 1e-9
                     and all(init_pack[cid]["gauge_norm_info"]["gauge_ok"] and init_pack[cid]["init_diag"]["gauge_ok"]
                             and init_pack[cid]["init_diag"]["x0_within_bounds"] and init_pack[cid]["init_diag"]["finite_all"]
                             and init_pack[cid]["init_diag"]["finite_all"] for cid in (0, 1))
                     and all(init_pack[cid]["init_diag"]["all_depths_positive"] for cid in (0, 1)))
    # if fallback triggered, the init condition is evaluated on post-fallback state (already in init_diag)
    sanity_ok = bool(sanity_ok and all(init_pack[cid]["init_diag"]["all_depths_positive"] for cid in (0, 1)))
    run_gate_main = bool(main_run["run_gate_ok"])
    strong_a = bool(score > BASE["score"] + 1e-9 and mAA > BASE["mAA"] + 1e-9 and rel_rms <= BASE["rel_rms"] + 1e-12 and rot_med <= BASE["rot_med"] + 1e-12)
    strong_b = bool(score >= BASE["score"] - 1e-9 and mAA >= BASE["mAA"] - 1e-9 and rel_rms < BASE["rel_rms"] - 1e-12 and rot_med < BASE["rot_med"] - 1e-12)
    strong_positive = bool(sanity_ok and run_gate_main and (strong_a or strong_b))
    metric_strict_better = bool(score > BASE["score"] + 1e-9 and mAA > BASE["mAA"] + 1e-9)
    metric_not_worse = bool(score >= BASE["score"] - 1e-9 and mAA >= BASE["mAA"] - 1e-9)
    metric_strict_worse = bool(score < BASE["score"] - 1e-9 or mAA < BASE["mAA"] - 1e-9)
    rel_material_worse = bool(rel_rms > BASE["rel_rms"] + 0.0002)
    rot_material_worse = bool(rot_med > BASE["rot_med"] + 0.05)
    negative = bool((not (sanity_ok and run_gate_main))
                    or (rel_material_worse and not metric_strict_better)
                    or (rot_material_worse and not metric_not_worse)
                    or (metric_strict_worse and (rel_rms >= BASE["rel_rms"] - 1e-12 or rot_med >= BASE["rot_med"] - 1e-12)
                        and not (rel_rms < BASE["rel_rms"] - 1e-12 and rot_med < BASE["rot_med"] - 1e-12)))
    partial_positive = bool(sanity_ok and run_gate_main and (not strong_positive) and (not negative))
    overall = "strong_positive" if strong_positive else ("negative" if negative else ("partial_positive" if partial_positive else "negative"))
    criteria = {
        "sanity_alignment_init_ok": sanity_ok,
        "run_gate_main": run_gate_main,
        "score": score, "mAA": mAA, "clusterness": cluster, "A_over_52": A_hits,
        "rel_rms": rel_rms, "rel_median": rel_med, "abs_median_m": abs_med, "abs_rms_m": abs_rms, "rot_median_deg": rot_med,
        "baseline_score": BASE["score"], "baseline_mAA": BASE["mAA"], "baseline_rel_rms": BASE["rel_rms"], "baseline_rot_med": BASE["rot_med"],
        "delta_score_pp": (score - BASE["score"]), "delta_mAA_pp": (mAA - BASE["mAA"]),
        "delta_A_hits": A_hits[0] - 21, "delta_rel_rms_pp": (rel_rms - BASE["rel_rms"]) * 100.0,
        "delta_abs_median_mm": (abs_med - BASE["abs_med"]) * 1000.0, "delta_abs_rms_mm": (abs_rms - BASE["abs_rms"]) * 1000.0,
        "delta_rot_med_deg": (rot_med - BASE["rot_med"]),
        "metric_strict_better": metric_strict_better, "metric_not_worse": metric_not_worse, "metric_strict_worse": metric_strict_worse,
        "center_strict_better": bool(rel_rms < BASE["rel_rms"] - 1e-12), "center_not_worse": bool(rel_rms <= BASE["rel_rms"] + 1e-12),
        "rot_strict_better": bool(rot_med < BASE["rot_med"] - 1e-12), "rot_not_worse": bool(rot_med <= BASE["rot_med"] + 1e-12),
        "rel_materially_worse": rel_material_worse, "rot_materially_worse": rot_material_worse,
        "strong_a": strong_a, "strong_b": strong_b,
        "strong_positive": strong_positive, "partial_positive": partial_positive, "negative": negative,
        "overall_verdict": overall,
        "fallback_triggered_any": bool(res["consensus_init"]["all_fallback_triggered"]),
        "fallback_used_any": bool(res["consensus_init"]["fallback_used_any"]),
    }
    res["criteria"] = criteria
    # comparisons
    five = r49["five_seed"]["all5_summary"]
    exp043 = r43["candidates"]["evaluations"].get("S4:M2_median_center_chordal_rot", {}).get("summary", {})
    comparisons = {
        "main": {k: criteria[k] for k in ("score", "mAA", "clusterness", "A_over_52", "abs_median_m", "abs_rms_m", "rel_median", "rel_rms", "rot_median_deg")},
        "SBW_det_archive": {"score_percent": BASE["score"], "mAA_percent": BASE["mAA"], "A_over_52": [21, 52],
                            "abs_median_mm": BASE["abs_med"] * 1000.0, "abs_rms_mm": BASE["abs_rms"] * 1000.0,
                            "rel_median_pct": BASE["rel_med"] * 100.0, "rel_rms_pct": BASE["rel_rms"] * 100.0,
                            "rot_median_deg": BASE["rot_med"], "worst_abs": _worst(sum_det_arch)},
        "SBW_5seed_mean_std_archive": {"score_percent": [five["score_percent"]["mean"], five["score_percent"]["std"]],
                                       "mAA_percent": [five["mAA_percent"]["mean"], five["mAA_percent"]["std"]],
                                       "rel_rms_pct": [five["rel_rms"]["mean"] * 100.0, five["rel_rms"]["std"] * 100.0],
                                       "rot_median_deg": [five["rotation_global_median_deg"]["mean"], five["rotation_global_median_deg"]["std"]],
                                       "A_hits": [five["A_hits_over_52"]["mean"], five["A_hits_over_52"]["std"]]},
        "C1_det_archive": {"score_percent": 57.53424657534247, "mAA_percent": 40.38461538461539, "rel_rms_pct": 0.8717218715371483,
                           "abs_median_mm": 25.16621637459111, "abs_rms_mm": 36.09014107330941, "rot_median_deg": 0.29964364023598555},
        "EXP043_M2_S4_archive": {"score_percent": 55.55555555555556, "mAA_percent": 38.46153846153847,
                                 "rel_rms_pct": 0.7843921543738202, "rot_median_deg": 0.34703695710589094,
                                 "note": "direct eval of 4-member C1 consensus; no consensus-init BA"},
        "COLMAP_simple_radial": COLMAP_REF,
        "gaps_main_vs_colmap": {"vs_historical_score_pp": 61.94 - score, "vs_historical_mAA_pp": 44.87 - mAA,
                                "vs_exp051_mean_score_pp": 60.6238 - score, "vs_exp051_mean_mAA_pp": 43.5897 - mAA,
                                "rot_ratio_main_over_exp051": rot_med / 0.1508},
    }
    res["comparisons"] = comparisons

    # summary CSV
    csv_rows = [res["run_compact"]["SBW_det_repro"], res["run_compact"]["ConsensusInit_SBW_det"]]
    for fold in ("drop404", "drop505"):
        if f"LOO_{fold}" in res["run_compact"]:
            csv_rows.append(res["run_compact"][f"LOO_{fold}"])
    M48.write_summary_csv_048(OUT_SUMMARY_CSV, csv_rows)
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)
    log(f"  summary CSV written: {os.path.basename(OUT_SUMMARY_CSV)} ({len(csv_rows)} rows)")
    log(f"  CRITERIA: sanity_alignment_init_ok={sanity_ok} run_gate_main={run_gate_main} strong_a={strong_a} strong_b={strong_b} -> strong_positive={strong_positive} partial_positive={partial_positive} negative={negative} overall_verdict={overall}")
    log(f"  MAIN vs SBW_det: Δscore={criteria['delta_score_pp']:+.4f}pp ΔmAA={criteria['delta_mAA_pp']:+.4f}pp ΔA={criteria['delta_A_hits']:+d} ΔrelRMS={criteria['delta_rel_rms_pp']:+.4f}pp ΔabsMed={criteria['delta_abs_median_mm']:+.3f}mm ΔabsRMS={criteria['delta_abs_rms_mm']:+.3f}mm ΔrotMed={criteria['delta_rot_med_deg']:+.4f}deg")
    log(f"  MAIN vs COLMAP (historical 61.94/44.87; EXP-051 3-attempt mean 60.62/43.59, rotMed 0.1508): gaps score={comparisons['gaps_main_vs_colmap']['vs_historical_score_pp']:+.2f}/{comparisons['gaps_main_vs_colmap']['vs_exp051_mean_score_pp']:+.2f}pp, rot ratio={comparisons['gaps_main_vs_colmap']['rot_ratio_main_over_exp051']:.2f}x")

    # ---------------- 11. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-056_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
                        "note": "Protected source/data/learning files (including EXPERIMENT_LOG.md, untouched by script) plus EXP-033..055 artifacts and EXP-056 prereg/script are read-only checks; EXP-056 outputs excluded; log appended after script by session."}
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
    log("\n[11] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added'][:5]} removed={integrity['removed'][:5]} changed={integrity['changed'][:5]}")
    log(f"  prereg unchanged={res['meta']['preregistration_unchanged']} script unchanged={res['meta']['script_unchanged']} ok={res['ok']}")
    log("\n[12] Done. Results JSON: work/experiments/EXP-056_results.json")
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
