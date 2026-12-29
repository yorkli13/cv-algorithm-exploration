#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-047: (1) Horn hit-boundary diagnostic for EXP-046 B vs C1; (2) main B2 variant:
high-tail camera local IRLS round-2 with the S3-selected high-tail camera set held fixed,
warm-started weighted radial BA (ETs, pure CPU 4 threads).

Read-only reuse: EXP-046 module (which loads EXP-045/044/041/040/039/038/037/035/034/033).
No core code/source/data/protected file modified; no Kaggle submission.
Pre-registration: work/experiments/EXP-047_preregistration.json (frozen before full run).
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-047_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E46_PATH = os.path.join(EXP_DIR, "EXP-046_high_tail_reweight_replication.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E44_JSON_PATH = os.path.join(EXP_DIR, "EXP-044_results.json")
E45_JSON_PATH = os.path.join(EXP_DIR, "EXP-045_results.json")
E46_JSON_PATH = os.path.join(EXP_DIR, "EXP-046_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-047_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-047_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-047_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-047_runs_summary.csv")
SEEDS = [101, 202, 303]
S4_CAP = 4800

PRE_REG = None
M46 = None
M45 = M41 = M40 = M39 = M38 = M37 = M44 = E33 = E34 = E35 = None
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


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_files(path, out):
    if os.path.isfile(path):
        out.append(path)
    elif os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for fn in sorted(filenames):
                out.append(os.path.join(dirpath, fn))


def build_integrity_targets_047():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    pat = re.compile(r"^EXP-0(3[3-9]|4[0-6])_")
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-047"):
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


def init_refs():
    global M46, M45, M41, M40, M39, M38, M37, M44, E33, E34, E35
    M46 = _load_module("exp046_ref_for_exp047", E46_PATH)
    M45 = M46.M45
    M41 = M46.M41
    M40 = M46.M40
    M39 = M46.M39
    M38 = M46.M38
    M37 = M46.M37
    M44 = M46.M44
    E33 = M46.E33
    E34 = M46.E34
    E35 = M46.E35
    for _mod in (M46, M45, M41, M40, M39, M38, M37, getattr(M37, "M", None), M44, E33, E34, E35):
        if _mod is not None and hasattr(_mod, "TMP_DIR"):
            _mod.TMP_DIR = TMP_DIR


# ---------------------------------------------------------------------------
# Hit-boundary diagnostic (uses stored EXP-041/046 submissions + metric.py as-is)
# ---------------------------------------------------------------------------
def _warp_aff(T, u):
    return T[:3, :3] @ u + T[:3, 3:4]


def run_hit_boundary_diagnostic(base, r41, r44, r45, r46):
    mm = base["imc_metric"]
    gt = mm.read_csv(base["tmp_gt"])["ETs"]
    ths_all, _ = mm.tth_from_csv(base["tmp_th"])
    ths = ths_all["ETs"]
    skip_top, to_dec = 2, 3
    runs_meta = [
        ("det", "C1_v2_budget4800", "EXP-041_submission_C1_v2_budget4800.csv", r41["runs"]["C1_v2_budget4800"],
         "B_det", "EXP-046_submission_B_det.csv", r46["runs"]["B_det"]),
        ("seed101", "seed_101_C1", "EXP-041_submission_seed101_C1.csv", r41["runs"]["seed_101_C1"],
         "B_seed101", "EXP-046_submission_B_seed101.csv", r46["runs"]["B_seed101"]),
        ("seed202", "seed_202_C1", "EXP-041_submission_seed202_C1.csv", r41["runs"]["seed_202_C1"],
         "B_seed202", "EXP-046_submission_B_seed202.csv", r46["runs"]["B_seed202"]),
        ("seed303", "seed_303_C1", "EXP-041_submission_seed303_C1.csv", r41["runs"]["seed_303_C1"],
         "B_seed303", "EXP-046_submission_B_seed303.csv", r46["runs"]["B_seed303"]),
    ]
    archive_checks = {}
    per_run = {}
    for rk, c1_key, c1_fn, c1_res, b_key, b_fn, b_res in runs_meta:
        c1_path = os.path.join(EXP_DIR, c1_fn)
        b_path = os.path.join(EXP_DIR, b_fn)
        c1_sha = sha256_file(c1_path)
        b_sha = sha256_file(b_path)
        c1_user_doc = mm.read_csv(c1_path)["ETs"]
        b_user_doc = mm.read_csv(b_path)["ETs"]
        c1_user = {k: v for k, v in c1_user_doc.items() if k != "outliers"}
        b_user = {k: v for k, v in b_user_doc.items() if k != "outliers"}
        c1_out = c1_user_doc.get("outliers", {})
        b_out = b_user_doc.get("outliers", {})
        c1_score = float(mm.score(gt_csv=base["tmp_gt"], user_csv=c1_path, thresholds_csv=base["tmp_th"],
                                  inl_cf=0, strict_cf=-1, verbose=False)[0][0])
        b_score = float(mm.score(gt_csv=base["tmp_gt"], user_csv=b_path, thresholds_csv=base["tmp_th"],
                                 inl_cf=0, strict_cf=-1, verbose=False)[0][0])
        c1_fin = sum(1 for us in c1_user.values() for v in us.values()
                     if np.all(np.isfinite(v["c"])) and np.all(np.isfinite(v["R"])))
        b_fin = sum(1 for us in b_user.values() for v in us.values()
                    if np.all(np.isfinite(v["c"])) and np.all(np.isfinite(v["R"])))
        ac = {
            "c1_csv": c1_fn, "c1_sha256": c1_sha, "c1_stored_sha256": c1_res["submission_sha256"],
            "c1_sha_match": bool(c1_sha == c1_res["submission_sha256"]),
            "c1_metric_score_official": c1_score, "c1_metric_score_stored": c1_res["metric"]["metric_score_percent"],
            "c1_metric_score_diff": float(abs(c1_score - c1_res["metric"]["metric_score_percent"])),
            "b_csv": b_fn, "b_sha256": b_sha, "b_stored_sha256": b_res["submission_sha256"],
            "b_sha_match": bool(b_sha == b_res["submission_sha256"]),
            "b_metric_score_official": b_score, "b_metric_score_stored": b_res["metric"]["metric_score_percent"],
            "b_metric_score_diff": float(abs(b_score - b_res["metric"]["metric_score_percent"])),
            "c1_n_finite_poses": int(c1_fin), "b_n_finite_poses": int(b_fin),
            "c1_n_outlier_rows": int(len(c1_out)), "b_n_outlier_rows": int(len(b_out)),
        }
        ac["ok"] = bool(ac["c1_sha_match"] and ac["b_sha_match"] and ac["c1_metric_score_diff"] < 1e-9
                        and ac["b_metric_score_diff"] < 1e-9 and c1_fin == 19 and b_fin == 19
                        and len(c1_out) == 3 and len(b_out) == 3)
        archive_checks[rk] = ac

        # scene association (same as metric.py candidate chosen by max common)
        scene_assoc = {}
        for gs, gc in gt.items():
            if gs == "outliers":
                continue
            best_us = None
            best_n = -1
            for us, uc in c1_user.items():
                n = sum(1 for k in gc if k in uc)
                if n > best_n:
                    best_n = n
                    best_us = us
            assert best_us is not None and best_us in b_user
            # verify user cluster also same for B
            best_us_b = None
            best_nb = -1
            for us, uc in b_user.items():
                n = sum(1 for k in gc if k in uc)
                if n > best_nb:
                    best_nb = n
                    best_us_b = us
            scene_assoc[gs] = {"user_scene_c1": best_us, "user_scene_b": best_us_b,
                               "n_common": len([k for k in gc if k in c1_user[best_us]])}
        events = []
        hit_change_events = []
        scene_cont = {}
        for gs, gc in gt.items():
            if gs == "outliers":
                continue
            us = scene_assoc[gs]["user_scene_c1"]
            com = [k for k in gc if k in c1_user[us] and k in b_user[us]]
            u1 = np.stack([c1_user[us][k]["c"] for k in com], axis=1)
            u2 = np.stack([b_user[us][k]["c"] for k in com], axis=1)
            g = np.stack([gc[k]["c"] for k in com], axis=1)
            th = np.asarray(ths[gs], dtype=np.float64)
            mod1 = mm.register_by_Horn(u1, g, th, 0, -1)
            mod2 = mm.register_by_Horn(u2, g, th, 0, -1)
            err1 = np.asarray(mod1["err"], dtype=np.float64)
            err2 = np.asarray(mod2["err"], dtype=np.float64)
            hits1 = [int(np.sum(err1[:, i] < t)) for i, t in enumerate(th)]
            hits2 = [int(np.sum(err2[:, i] < t)) for i, t in enumerate(th)]
            beyond1 = int(sum(max(0, hits1[i] - to_dec) for i in range(skip_top, len(th))))
            beyond2 = int(sum(max(0, hits2[i] - to_dec) for i in range(skip_top, len(th))))
            # continuous per-camera changes under Umeyama/GT stored eval
            d_abs, d_rel, d_rot, c_move, p_rot = [], [], [], [], []
            cam_delta = {}
            for j, nm in enumerate(com):
                c1_pi = c1_res["centers_eval"]["per_image"][nm]
                b_pi = b_res["centers_eval"]["per_image"][nm]
                c1_rt = c1_res["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]
                b_rt = b_res["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]
                cm = float(np.linalg.norm(b_user[us][nm]["c"] - c1_user[us][nm]["c"]) * 1000.0)
                R1 = c1_user[us][nm]["R"]
                R2 = b_user[us][nm]["R"]
                pr = float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0))))
                da = float((b_pi["abs"] - c1_pi["abs"]) * 1000.0)
                dr = float((b_pi["rel"] - c1_pi["rel"]) * 100.0)
                dt = float(b_rt - c1_rt)
                d_abs.append(da); d_rel.append(dr); d_rot.append(dt); c_move.append(cm); p_rot.append(pr)
                cam_delta[nm] = {
                    "component": int(b_res["per_camera"][nm]["component"]),
                    "is_high_tail_B": bool(b_res["per_camera"][nm].get("is_high_tail_this_run", False)),
                    "gt_abs_c1_mm": float(c1_pi["abs"] * 1000.0), "gt_abs_b_mm": float(b_pi["abs"] * 1000.0),
                    "delta_gt_abs_mm": da,
                    "gt_rel_c1_pct": float(c1_pi["rel"] * 100.0), "gt_rel_b_pct": float(b_pi["rel"] * 100.0),
                    "delta_gt_rel_pp": dr,
                    "gt_rot_c1_deg": float(c1_rt), "gt_rot_b_deg": float(b_rt), "delta_gt_rot_deg": dt,
                    "pose_center_move_mm": cm, "pose_rotation_change_deg": pr,
                }
            d_abs = np.asarray(d_abs); d_rel = np.asarray(d_rel); d_rot = np.asarray(d_rot)
            c_move = np.asarray(c_move); p_rot = np.asarray(p_rot)
            scene_cont[gs] = {
                "n_cameras": len(com),
                "delta_abs_mm": {"mean": float(d_abs.mean()), "median": float(np.median(d_abs)),
                                 "min": float(d_abs.min()), "max": float(d_abs.max()),
                                 "abs_max": float(np.abs(d_abs).max())},
                "delta_rel_pp": {"mean": float(d_rel.mean()), "median": float(np.median(d_rel)),
                                 "min": float(d_rel.min()), "max": float(d_rel.max())},
                "delta_rot_deg": {"mean": float(d_rot.mean()), "median": float(np.median(d_rot)),
                                  "min": float(d_rot.min()), "max": float(d_rot.max())},
                "pose_center_move_mm": {"mean": float(c_move.mean()), "median": float(np.median(c_move)),
                                        "max": float(c_move.max())},
                "pose_rotation_change_deg": {"mean": float(p_rot.mean()), "max": float(p_rot.max())},
                "per_camera": cam_delta,
            }
            for i, t in enumerate(th):
                h1, h2 = hits1[i], hits2[i]
                tr1 = [int(x) for x in mod1["triplets_used"][:, i]]
                tr2 = [int(x) for x in mod2["triplets_used"][:, i]]
                T1 = np.asarray(mod1["transf_matrix"][i], dtype=np.float64)
                T2 = np.asarray(mod2["transf_matrix"][i], dtype=np.float64)
                r11 = np.linalg.norm(_warp_aff(T1, u1) - g, axis=0)
                r12 = np.linalg.norm(_warp_aff(T1, u2) - g, axis=0)
                r21 = np.linalg.norm(_warp_aff(T2, u1) - g, axis=0)
                r22 = np.linalg.norm(_warp_aff(T2, u2) - g, axis=0)
                if not (np.allclose(r11, err1[:, i], atol=1e-12) and np.allclose(r22, err2[:, i], atol=1e-12)):
                    log(f"  [diag warn] counterfactual residual mismatch {rk} {gs} thr={t}: "
                        f"{np.max(np.abs(r11-err1[:,i])):.2e}/{np.max(np.abs(r22-err2[:,i])):.2e}")
                cross_idx = [j for j in range(len(com)) if (r11[j] < t) != (r22[j] < t)]
                tr_chg = bool(tr1 != tr2)
                if not (h1 != h2 or tr_chg or len(cross_idx) > 0):
                    continue
                ds = T2[:3, :3] @ np.linalg.inv(T1[:3, :3])
                rel_scale = float(np.cbrt(np.linalg.det(ds)))
                dR = float(np.degrees(np.arccos(np.clip((np.trace(ds / rel_scale) - 1.0) / 2.0, -1.0, 1.0))))
                ev = {
                    "run": rk, "scene": gs, "threshold_m": float(t), "threshold_index": int(i),
                    "hits_c1": int(h1), "hits_b": int(h2), "delta_hits": int(h2 - h1),
                    "beyond_to_dec_c1": int(max(0, h1 - to_dec)), "beyond_to_dec_b": int(max(0, h2 - to_dec)),
                    "delta_beyond_to_dec": int(max(0, h2 - to_dec) - max(0, h1 - to_dec)),
                    "hit_changed": bool(h1 != h2),
                    "triplet_c1_idx": tr1, "triplet_b_idx": tr2,
                    "triplet_c1": [com[x] for x in tr1], "triplet_b": [com[x] for x in tr2],
                    "triplet_changed": tr_chg,
                    "transform_diff": {"max_abs": float(np.max(np.abs(T2 - T1))),
                                       "rel_scale": rel_scale, "rotation_diff_deg": dR},
                    "inlier_c1": [com[j] for j in range(len(com)) if r11[j] < t],
                    "inlier_b": [com[j] for j in range(len(com)) if r22[j] < t],
                    "crossing_cameras": [],
                }
                for j in cross_idx:
                    nm = com[j]
                    c1_pi = c1_res["centers_eval"]["per_image"][nm]
                    b_pi = b_res["centers_eval"]["per_image"][nm]
                    c1_rt = c1_res["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]
                    b_rt = b_res["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]
                    cm = float(np.linalg.norm(b_user[us][nm]["c"] - c1_user[us][nm]["c"]) * 1000.0)
                    R1 = c1_user[us][nm]["R"]; R2 = b_user[us][nm]["R"]
                    pr = float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0))))
                    pose_only = float((r12[j] - r11[j]) * 1000.0)
                    trans_only = float((r21[j] - r11[j]) * 1000.0)
                    total = float((r22[j] - r11[j]) * 1000.0)
                    ev["crossing_cameras"].append({
                        "camera": nm,
                        "crossed": True,
                        "direction": ("above_to_below" if r22[j] < t else "below_to_above"),
                        "horn_err_c1_m": float(r11[j]), "horn_err_b_m": float(r22[j]),
                        "T1_on_B_pose_m": float(r12[j]), "T2_on_C1_pose_m": float(r21[j]),
                        "pose_only_change_mm": pose_only, "transform_only_change_mm": trans_only,
                        "total_change_mm": total,
                        "dominant_component": ("horn_transform_model_selection" if abs(trans_only) > 2.0 * max(abs(pose_only), 1e-9)
                                               else "continuous_pose_change"),
                        "in_triplet_c1": bool(j in tr1), "in_triplet_b": bool(j in tr2),
                        "inlier_c1": bool(r11[j] < t), "inlier_b": bool(r22[j] < t),
                        "gt_abs_c1_mm": float(c1_pi["abs"] * 1000.0), "gt_abs_b_mm": float(b_pi["abs"] * 1000.0),
                        "delta_gt_abs_mm": float((b_pi["abs"] - c1_pi["abs"]) * 1000.0),
                        "gt_rel_c1_pct": float(c1_pi["rel"] * 100.0), "gt_rel_b_pct": float(b_pi["rel"] * 100.0),
                        "delta_gt_rel_pp": float((b_pi["rel"] - c1_pi["rel"]) * 100.0),
                        "gt_rot_c1_deg": float(c1_rt), "gt_rot_b_deg": float(b_rt),
                        "delta_gt_rot_deg": float(b_rt - c1_rt),
                        "pose_center_move_mm": cm, "pose_rotation_change_deg": pr,
                    })
                events.append(ev)
                if h1 != h2:
                    hit_change_events.append(ev)
        c1_ov = c1_res["centers_eval"]["overall"]
        b_ov = b_res["centers_eval"]["overall"]
        c1_met = c1_res["metric"]
        b_met = b_res["metric"]
        per_run[rk] = {
            "c1_result_tag": c1_key, "b_result_tag": b_key,
            "scene_association": scene_assoc,
            "events": events,
            "hit_change_events": hit_change_events,
            "n_events": int(len(events)),
            "n_hit_change_events": int(len(hit_change_events)),
            "n_triplet_change_events": int(sum(1 for e in events if e["triplet_changed"])),
            "n_pose_dominant_hit_events": int(sum(1 for e in hit_change_events for c in e["crossing_cameras"]
                                                   if c["dominant_component"] == "continuous_pose_change")),
            "n_transform_dominant_hit_events": int(sum(1 for e in hit_change_events for c in e["crossing_cameras"]
                                                       if c["dominant_component"] == "horn_transform_model_selection")),
            "continuous_by_scene": scene_cont,
            "overall": {
                "c1_metric_score": float(c1_met["metric_score_percent"]),
                "b_metric_score": float(b_met["metric_score_percent"]),
                "delta_score_pp": float(b_met["metric_score_percent"] - c1_met["metric_score_percent"]),
                "c1_mAA": float(c1_met["breakdown"]["mAA_percent"]),
                "b_mAA": float(b_met["breakdown"]["mAA_percent"]),
                "delta_mAA_pp": float(b_met["breakdown"]["mAA_percent"] - c1_met["breakdown"]["mAA_percent"]),
                "c1_A_over_52": [int(c1_met["breakdown"]["numerator_hits_beyond_to_dec"]), int(c1_met["breakdown"]["mAA_denominator"])],
                "b_A_over_52": [int(b_met["breakdown"]["numerator_hits_beyond_to_dec"]), int(b_met["breakdown"]["mAA_denominator"])],
                "c1_abs_median_mm": float(c1_ov["abs_err"]["median"] * 1000.0),
                "b_abs_median_mm": float(b_ov["abs_err"]["median"] * 1000.0),
                "delta_abs_median_mm": float((b_ov["abs_err"]["median"] - c1_ov["abs_err"]["median"]) * 1000.0),
                "c1_abs_rms_mm": float(c1_ov["abs_err_rms"] * 1000.0),
                "b_abs_rms_mm": float(b_ov["abs_err_rms"] * 1000.0),
                "delta_abs_rms_mm": float((b_ov["abs_err_rms"] - c1_ov["abs_err_rms"]) * 1000.0),
                "c1_rel_median_pct": float(c1_ov["rel_err_median"] * 100.0),
                "b_rel_median_pct": float(b_ov["rel_err_median"] * 100.0),
                "delta_rel_median_pp": float((b_ov["rel_err_median"] - c1_ov["rel_err_median"]) * 100.0),
                "c1_rel_rms_pct": float(c1_ov["rel_err_rms"] * 100.0),
                "b_rel_rms_pct": float(b_ov["rel_err_rms"] * 100.0),
                "delta_rel_rms_pp": float((b_ov["rel_err_rms"] - c1_ov["rel_err_rms"]) * 100.0),
                "c1_rotation_global_median_deg": float(c1_res["rotation_global_median_deg"]),
                "b_rotation_global_median_deg": float(b_res["rotation_global_median_deg"]),
                "delta_rotation_global_median_deg": float(b_res["rotation_global_median_deg"] - c1_res["rotation_global_median_deg"]),
            },
            "per_camera_delta": scene_cont,
        }
    # fill actual hits_by_scene_threshold from events? compute clean full table for all runs/scenes
    for rk, c1_key, c1_fn, c1_res, b_key, b_fn, b_res in runs_meta:
        c1_path = os.path.join(EXP_DIR, c1_fn); b_path = os.path.join(EXP_DIR, b_fn)
        c1_user = {k: v for k, v in mm.read_csv(c1_path)["ETs"].items() if k != "outliers"}
        b_user = {k: v for k, v in mm.read_csv(b_path)["ETs"].items() if k != "outliers"}
        table = {}
        for gs, gc in gt.items():
            if gs == "outliers":
                continue
            us = per_run[rk]["scene_association"][gs]["user_scene_c1"]
            com = [k for k in gc if k in c1_user[us] and k in b_user[us]]
            u1 = np.stack([c1_user[us][k]["c"] for k in com], axis=1)
            u2 = np.stack([b_user[us][k]["c"] for k in com], axis=1)
            g = np.stack([gc[k]["c"] for k in com], axis=1)
            th = np.asarray(ths[gs], dtype=np.float64)
            err1 = np.asarray(mm.register_by_Horn(u1, g, th, 0, -1)["err"])
            err2 = np.asarray(mm.register_by_Horn(u2, g, th, 0, -1)["err"])
            h1 = [int(np.sum(err1[:, i] < t)) for i, t in enumerate(th)]
            h2 = [int(np.sum(err2[:, i] < t)) for i, t in enumerate(th)]
            table[gs] = {
                "thresholds": [float(x) for x in th],
                "hits_c1": h1, "hits_b": h2,
                "hits_c1_all6": h1, "hits_b_all6": h2,
                "beyond_c1": int(sum(max(0, h1[i] - to_dec) for i in range(skip_top, len(th)))),
                "beyond_b": int(sum(max(0, h2[i] - to_dec) for i in range(skip_top, len(th)))),
            }
        per_run[rk]["hits_by_scene_threshold"] = table
    # explicit key summaries
    def _find_hit_event(rk, delta):
        for e in per_run[rk]["hit_change_events"]:
            if e["delta_beyond_to_dec"] == delta:
                return {
                    "run": rk, "scene": e["scene"], "threshold_m": e["threshold_m"],
                    "hits_c1": e["hits_c1"], "hits_b": e["hits_b"], "delta_hits": e["delta_hits"],
                    "delta_beyond_to_dec": e["delta_beyond_to_dec"],
                    "triplet_c1": [x.replace(".png", "") for x in e["triplet_c1"]],
                    "triplet_b": [x.replace(".png", "") for x in e["triplet_b"]],
                    "triplet_changed": e["triplet_changed"],
                    "inlier_c1": [x.replace(".png", "") for x in e["inlier_c1"]],
                    "inlier_b": [x.replace(".png", "") for x in e["inlier_b"]],
                    "crossing_cameras": [
                        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}
                        for c in e["crossing_cameras"]
                    ],
                    "transform_diff": e["transform_diff"],
                }
        return None
    key_findings = {
        "seed101_plus1_hit": _find_hit_event("seed101", +1),
        "seed202_minus1_hit": _find_hit_event("seed202", -1),
        "det_hit_change_events": len(per_run["det"]["hit_change_events"]),
        "seed303_hit_change_events": len(per_run["seed303"]["hit_change_events"]),
        "all_hit_change_events": {rk: len(per_run[rk]["hit_change_events"]) for rk in per_run},
        "all_triplet_change_events": {rk: per_run[rk]["n_triplet_change_events"] for rk in per_run},
        "note": ("Diagnostic only: uses stored C1/B submissions and official third_party/metric.py "
                 "register_by_Horn/score as-is; GT used only for evaluation. No algorithm change."),
    }
    return {"archives": archive_checks, "archives_all_ok": bool(all(v["ok"] for v in archive_checks.values())),
            "per_run": per_run, "key_findings": key_findings}


# ---------------------------------------------------------------------------
# B2 helper summaries / solver
# ---------------------------------------------------------------------------
def brief_weight_info(winfo, ht, nodes):
    frac = winfo["per_image_retained_weight_frac"]
    raw = winfo["per_image_raw_retained_frac"]
    ht_set = set(ht)
    ht_list = sorted(ht_set)
    non = [nm for nm in nodes if nm not in ht_set]
    return {
        "after_stage": winfo.get("after_stage"), "used_for_round": winfo.get("used_for_round"),
        "thr_px": float(winfo["thr_px"]), "scale_px": float(winfo["scale_px"]), "w_floor": float(winfo["w_floor"]),
        "local_tail_rule": winfo.get("local_tail_rule"),
        "high_tail_cameras": sorted(list(winfo.get("high_tail_cameras") or ht_list)),
        "high_tail_thr_px": float(winfo.get("high_tail_thr_px", M46.B_TAIL_THR_PX)),
        "high_tail_keep_frac": float(winfo.get("high_tail_keep_frac", M46.B_TAIL_KEEP_FRAC)),
        "per_image_keep_frac_min": float(winfo["per_image_keep_frac_min"]),
        "per_track_min_active": int(winfo["per_track_min_active"]),
        "per_track_min_weight": float(winfo["per_track_min_weight"]),
        "n_obs": int(winfo["n_obs"]), "n_obs_over_thr": int(winfo["n_obs_over_thr"]),
        "frac_obs_over_thr": float(winfo["frac_obs_over_thr"]), "n_obs_removed": int(winfo["n_obs_removed"]),
        "n_tracks_before": int(winfo["n_tracks_before"]), "n_tracks_after": int(winfo["n_tracks_after"]),
        "n_obs_weight_lt_0p5": int(winfo["n_obs_weight_lt_0p5"]),
        "n_obs_weight_lt_0p1": int(winfo["n_obs_weight_lt_0p1"]),
        "n_obs_weight_ge_0p999": int(winfo["n_obs_weight_ge_0p999"]),
        "weight_stats": winfo["weight_stats"],
        "weight_loss_fraction": float(winfo["weight_loss_fraction"]),
        "min_retained_weight_frac_image": float(winfo["min_retained_weight_frac_image"]),
        "min_effective_weight_sum_image": float(winfo["min_effective_weight_sum_image"]),
        "min_retained_weight_frac_high_tail": (float(min(frac[nm] for nm in ht_list)) if ht_list else None),
        "min_retained_weight_frac_non_high_tail": (float(min(frac[nm] for nm in non)) if non else None),
        "high_tail_frac_violation_below_0p98": [nm for nm in ht_list if float(frac[nm]) < 0.98 - 1e-9],
        "non_high_tail_frac_violation_below_0p80": [nm for nm in non if float(frac[nm]) < 0.80 - 1e-9],
        "guard_binding_images": list(winfo.get("guard_binding_images", [])),
        "n_guard_binding_images": int(winfo.get("n_guard_binding_images", 0)),
        "track_floor_applied_tracks": int(winfo.get("track_floor_applied_tracks", 0)),
        "min_obs_active_ge_0p5_per_track": int(winfo.get("min_obs_active_ge_0p5_per_track", 0)),
        "per_image_retained_weight_frac": {nm: float(frac[nm]) for nm in nodes},
        "per_image_raw_retained_frac": {nm: float(raw[nm]) for nm in nodes},
        "high_tail_diag": winfo.get("high_tail_diag"),
        "residual_stats_over_thr": winfo.get("residual_stats_over_thr"),
    }


def compact_wd(wd):
    if wd is None:
        return None
    keys = ["label", "fs", "n_obs", "n_tracks", "n_downweighted_lt1", "n_at_floor", "n_obs_gt_8px",
            "frac_obs_gt_8px", "n_w_lt_0.5", "n_w_lt_0.1", "weight_stats", "weight_loss_fraction",
            "effective_irls_weight_stats_weighted", "downweighted_tracks", "max_downweighted_obs_in_one_track",
            "min_active_ge_0_5_per_track", "max_single_image_weight_loss_frac", "max_single_image_weight_loss_node"]
    out = {k: wd.get(k) for k in keys}
    pi = {}
    for nm, d in (wd.get("per_image") or {}).items():
        pi[nm] = {k: d.get(k) for k in ("n_obs", "n_gt_8px", "n_w_lt_0.5", "n_w_lt_0.1",
                                        "retained_weight_frac", "eff_weight_frac", "residual_max_px")}
    out["per_image"] = pi
    return out


def make_round_summary(round_idx, round_name, rec, brief):
    jc = rec.get("jacobian_check_this_stage") or {}
    return {
        "round_idx": int(round_idx), "round_name": round_name, "stage": rec["stage"],
        "cap": int(rec["max_nfev"]), "nfev": int(rec["nfev"]), "njev": int(rec["njev"]),
        "status": int(rec["status"]), "success": bool(rec["success"]), "message": rec.get("message"),
        "optimality": float(rec["optimality"]),
        "data_cost_before": float(rec["data_cost_before"]), "data_cost_after": float(rec["data_cost_after"]),
        "data_cost_before_fs4": float(rec["data_cost_before_fs4"]),
        "data_cost_after_fs4": float(rec["data_cost_after_fs4"]),
        "unweighted_cost_fs4_before": float(rec["unweighted_cost_fs4_before"]),
        "unweighted_cost_fs4_after": float(rec["unweighted_cost_fs4_after"]),
        "obs_median_before_px": float(rec["obs_median_before_px"]), "obs_median_after_px": float(rec["obs_median_after_px"]),
        "obs_rms_before_px": float(rec["obs_rms_before_px"]), "obs_rms_after_px": float(rec["obs_rms_after_px"]),
        "track_rms_before_px": float(rec["track_rms_before_px"]), "track_rms_after_px": float(rec["track_rms_after_px"]),
        "weighted_obs_median_before_px": float(rec["weighted_obs_median_before_px"]),
        "weighted_obs_median_after_px": float(rec["weighted_obs_median_after_px"]),
        "weighted_obs_rms_before_px": float(rec["weighted_obs_rms_before_px"]),
        "weighted_obs_rms_after_px": float(rec["weighted_obs_rms_after_px"]),
        "weighted_track_rms_before_px": float(rec["weighted_track_rms_before_px"]),
        "weighted_track_rms_after_px": float(rec["weighted_track_rms_after_px"]),
        "min_depth_after": float(rec["min_depth_after"]), "all_depths_positive_after": bool(rec["all_depths_positive_after"]),
        "k_min": float(rec["k_min"]), "k_max": float(rec["k_max"]),
        "f_ratio_min": float(rec["f_ratio_min"]), "f_ratio_max": float(rec["f_ratio_max"]),
        "gauge_coord_abs_err": float(rec["gauge_coord_abs_err"]),
        "root_center_max_abs": float(rec["root_center_max_abs"]),
        "root_rotation_change_deg": float(rec["root_rotation_change_deg"]),
        "weight_loss_fraction": float(brief["weight_loss_fraction"]),
        "weight_stats": brief["weight_stats"],
        "n_obs_over_thr": int(brief["n_obs_over_thr"]), "n_obs_weight_lt_0p5": int(brief["n_obs_weight_lt_0p5"]),
        "n_obs_weight_lt_0p1": int(brief["n_obs_weight_lt_0p1"]),
        "min_retained_weight_frac_image": float(brief["min_retained_weight_frac_image"]),
        "min_retained_weight_frac_high_tail": brief["min_retained_weight_frac_high_tail"],
        "min_retained_weight_frac_non_high_tail": brief["min_retained_weight_frac_non_high_tail"],
        "guard_binding_images": list(brief["guard_binding_images"]),
        "n_guard_binding_images": int(brief["n_guard_binding_images"]),
        "track_floor_applied_tracks": int(brief["track_floor_applied_tracks"]),
        "min_obs_active_ge_0p5_per_track": int(brief["min_obs_active_ge_0p5_per_track"]),
        "jacobian_fd_max_rel_err": float(jc.get("max_rel_err", float("nan"))),
        "jacobian_fd_passed": bool(jc.get("passed", False)),
        "time_s": float(rec["time_s"]),
    }


def solve_b2_branch(shared, base):
    t_branch0 = time.perf_counter()
    per_comp = {}
    states_r1 = {}
    states_b2 = {}
    infos_b2 = {}
    times = {}
    for cid in sorted(shared["s3_by_comp"]):
        t0 = time.perf_counter()
        s3 = shared["s3_by_comp"][cid]
        pc = s3["pc"]; nodes = s3["nodes"]; ht = sorted(list(s3["ht"]))
        local_fn = M45.make_local_tail_weights_fn(ht)
        t_r1w0 = time.perf_counter()
        winfo1_raw, w1 = local_fn(pc, s3["err_s3"], nodes)
        winfo1 = dict(winfo1_raw)
        winfo1["after_stage"] = "S3_joint_all"
        winfo1["used_for_round"] = "B_R1_local_tail"
        wd_r1_s3 = M41.compute_extra_weight_diag(pc, s3["err_s3"], nodes, w1, fs=4.0,
                                                 label="s3_unweighted_residual_local_r1")
        delta_r1_vs_v2 = M46.weight_change_diag_046(s3["w_v2"], w1, pc["obs"][1], nodes, ht)
        brief1 = brief_weight_info(winfo1, ht, nodes)
        round1 = None
        t_r1w = time.perf_counter() - t_r1w0
        t_r1s = time.perf_counter()
        rec1, state1, err1, z1, stats1, statsw1, x1 = M44.solve_weighted_stage_044(
            M46.PRIMARY_CFG, pc, M44.copy_state(s3["state_s3"]), w1, s3["r0_sq"], S4_CAP,
            "S4_joint_all_weighted_reweight", round_index=1)
        round1 = make_round_summary(1, "B_R1_local_tail", rec1, brief1)
        t_r1s = time.perf_counter() - t_r1s
        # round 2 weights from round-1 final residual (same local function, fixed ht)
        t_r2w0 = time.perf_counter()
        winfo2_raw, w2 = local_fn(pc, err1, nodes)
        winfo2 = dict(winfo2_raw)
        winfo2["after_stage"] = "S4_joint_all_weighted_reweight"
        winfo2["used_for_round"] = "B2_R2_local_tail"
        wd_r2_on_err1 = M41.compute_extra_weight_diag(pc, err1, nodes, w2, fs=4.0,
                                                     label="s4_round1_weighted_residual_local_r2")
        trans12 = M44.compute_weight_transition(w1, w2, winfo1_raw, winfo2_raw)
        trans12_out = dict(trans12)
        trans12_out.update({"after_round": 1, "next_round": 2, "used_for_next_solve": True,
                            "note": "round-2 local weights recomputed from round-1 final S4 residual with fixed ht set"})
        d12 = M46.weight_change_diag_046(w1, w2, pc["obs"][1], nodes, ht)
        d2_vs_v2 = M46.weight_change_diag_046(s3["w_v2"], w2, pc["obs"][1], nodes, ht)
        brief2 = brief_weight_info(winfo2, ht, nodes)
        round2 = None
        t_r2w = time.perf_counter() - t_r2w0
        t_r2s = time.perf_counter()
        rec2, state2, err2, z2, stats2, statsw2, x2 = M44.solve_weighted_stage_044(
            M46.PRIMARY_CFG, pc, M44.copy_state(state1), w2, s3["r0_sq"], S4_CAP,
            "S4_round2_local_tail_weighted", round_index=2)
        round2 = make_round_summary(2, "B2_R2_local_tail", rec2, brief2)
        t_r2s = time.perf_counter() - t_r2s
        # post-round-2 diagnostic weight update (not solved)
        winfo3_raw, w3 = local_fn(pc, err2, nodes)
        winfo3 = dict(winfo3_raw)
        winfo3["after_stage"] = "S4_round2_local_tail_weighted"
        winfo3["used_for_round"] = "post_final_diagnostic"
        trans23 = M44.compute_weight_transition(w2, w3, winfo2_raw, winfo3_raw)
        trans23_out = dict(trans23)
        trans23_out.update({"after_round": 2, "next_round": None, "used_for_next_solve": False,
                            "note": "diagnostic weight update after final pre-registered round (not solved)"})
        d23 = M46.weight_change_diag_046(w2, w3, pc["obs"][1], nodes, ht)
        wd_post_r2 = M41.compute_extra_weight_diag(pc, err2, nodes, w3, fs=4.0,
                                                   label="post_round2_diagnostic_weights_on_final_residual")
        brief3 = brief_weight_info(winfo3, ht, nodes)

        stages_all = [dict(h) for h in s3["stages_s3"]] + [rec1, rec2]
        jac_all = [dict(j) for j in s3["jac_s3"]] + [
            {"stage": rec1["stage"], "weighted": True, **rec1["jacobian_check_this_stage"]},
            {"stage": rec2["stage"], "weighted": True, **rec2["jacobian_check_this_stage"]},
        ]
        extra = {
            "robust_mode": "local_tail_b2_fixed_ht_2rounds",
            "b2_rule_full": B2_RULE_STR,
            "weight_diag_s3": wd_r1_s3,
            "s3_v2_weight_diag": s3["wd_s3_v2"],
            "s3_v2_weight_loss_fraction": float(s3["wd_s3_v2"]["weight_loss_fraction"]),
            "v2_weights_loss_fraction": float(1.0 - s3["w_v2"].mean()),
            "local_weights_loss_fraction": float(1.0 - w2.mean()),
            "weight_change_diag_vs_v2": delta_r1_vs_v2,
            "high_tail_selection": s3["ht_info"],
            "high_tail_cameras_used": ht,
            "high_tail_rule_full": M46.B_RULE_STR,
            "b2_high_tail_fixed_from_s3": ht,
            "b2_round1_weight_info_brief": brief1,
            "b2_round2_weight_info_brief": brief2,
            "b2_post_r2_weight_info_brief": brief3,
            "b2_weight_change_r1_vs_v2": delta_r1_vs_v2,
            "b2_weight_change_r2_vs_r1": d12,
            "b2_weight_change_r2_vs_v2": d2_vs_v2,
            "b2_weight_change_post_r2_vs_r2": d23,
            "b2_round2_weight_diag_on_r1_residual": compact_wd(wd_r2_on_err1),
            "b2_post_r2_weight_diag_on_r2_residual": compact_wd(wd_post_r2),
            "b2_weight_loss_round1": float(winfo1["weight_loss_fraction"]),
            "b2_weight_loss_round2": float(winfo2["weight_loss_fraction"]),
            "b2_weight_loss_post_diagnostic": float(winfo3["weight_loss_fraction"]),
            "b2_transition_r1_to_r2": trans12_out,
            "b2_transition_post_r2": trans23_out,
            "b2_round_names": ["B_R1_local_tail", "B2_R2_local_tail"],
            "b2_s4_round1_nfev": int(rec1["nfev"]), "b2_s4_round2_nfev": int(rec2["nfev"]),
        }
        t_fin0 = time.perf_counter()
        info = M44.finalize_info_044(
            M46.PRIMARY_CFG, pc, s3["init_state"], state2, w2, stages_all,
            [winfo1_raw, winfo2_raw], [round1, round2], [trans12_out], trans23_out, winfo3_raw,
            extra, s3["r0_sq"], nodes, base["Kinfo"], t_branch0, jac_all)
        t_fin = time.perf_counter() - t_fin0
        t_comp = time.perf_counter() - t0
        per_comp[cid] = {
            "s3": s3, "winfo1": winfo1_raw, "w1": w1, "brief1": brief1, "round1": round1,
            "rec1": rec1, "state1": state1, "err1": err1,
            "winfo2": winfo2_raw, "w2": w2, "brief2": brief2, "round2": round2,
            "rec2": rec2, "state2": state2, "err2": err2,
            "winfo3": winfo3_raw, "w3": w3, "brief3": brief3,
            "delta_r1_vs_v2": delta_r1_vs_v2, "d12": d12, "d2_vs_v2": d2_vs_v2, "d23": d23,
            "trans12": trans12_out, "trans23": trans23_out,
            "wd_r1_s3": wd_r1_s3, "wd_r2_on_err1": wd_r2_on_err1, "wd_post_r2": wd_post_r2,
            "info": info,
            "timings_s": {"r1_weights_s": float(t_r1w), "r1_solve_s": float(t_r1s),
                          "r2_weights_s": float(t_r2w), "r2_solve_s": float(t_r2s),
                          "finalize_s": float(t_fin), "total_s": float(t_comp)},
        }
        states_r1[cid] = state1
        states_b2[cid] = state2
        infos_b2[f"comp{cid}"] = info
        times[f"comp{cid}_r1_s"] = float(t_r1s)
        times[f"comp{cid}_r2_s"] = float(t_r2s)
        times[f"comp{cid}_total_s"] = float(t_comp)
    times["s4_round1_s"] = float(times.get("comp0_r1_s", 0.0) + times.get("comp1_r1_s", 0.0))
    times["s4_round2_s"] = float(times.get("comp0_r2_s", 0.0) + times.get("comp1_r2_s", 0.0))
    times["branch_total_s"] = float(time.perf_counter() - t_branch0)
    return {"per_comp": per_comp, "states_round1": states_r1, "states_b2": states_b2,
            "infos_b2": infos_b2, "timings_s": times}


def check_b_round1_repro(b2_branch, ev_r1, stored_b):
    checks = {}
    for cid in (0, 1):
        ck = f"comp{cid}"
        per = b2_branch["per_comp"][cid]
        s3 = per["s3"]
        rec1 = per["rec1"]
        brief1 = per["brief1"]
        sb = stored_b["ba"][ck]
        # S1-S4 stages (B stored has 4 stages: S1,S2,S3,S4)
        rs = [dict(h) for h in s3["stages_s3"]] + [rec1]
        ss = sb["stages"]
        checks[f"{ck}_n_stages"] = {"now": len(rs), "stored": len(ss), "ok": bool(len(rs) == len(ss))}
        for i, (a, b) in enumerate(zip(rs, ss)):
            checks[f"{ck}_s{i}_nfev"] = {"now": int(a["nfev"]), "stored": int(b["nfev"]),
                                         "ok": bool(int(a["nfev"]) == int(b["nfev"]))}
            checks[f"{ck}_s{i}_status"] = {"now": int(a["status"]), "stored": int(b["status"]),
                                           "ok": bool(int(a["status"]) == int(b["status"]))}
            checks[f"{ck}_s{i}_cost_absdiff"] = {
                "absdiff": float(abs(a["data_cost_after"] - b["data_cost_after"])),
                "ok": bool(abs(a["data_cost_after"] - b["data_cost_after"]) < 1e-6)}
        checks[f"{ck}_rec1_success"] = {"now": bool(rec1["success"]), "ok": bool(rec1["success"])}
        rw = sb["reweights"][-1]
        for fld, tol in (("weight_loss_fraction", 1e-9), ("min_retained_weight_frac_image", 1e-9),
                         ("min_effective_weight_sum_image", 1e-9)):
            a, b = float(brief1.get(fld, -9.0)), float(rw.get(fld, -8.0))
            checks[f"{ck}_weight_{fld}"] = {"now": a, "stored": b, "absdiff": float(abs(a - b)),
                                            "ok": bool(abs(a - b) < tol)}
        for fld in ("n_obs_over_thr", "n_obs_weight_lt_0p5", "n_obs_weight_lt_0p1",
                    "n_obs_weight_ge_0p999", "track_floor_applied_tracks",
                    "min_obs_active_ge_0p5_per_track", "n_guard_binding_images"):
            a = int(brief1.get(fld, -1)); b = int(rw.get(fld, -2))
            checks[f"{ck}_weight_{fld}"] = {"now": a, "stored": b, "ok": bool(a == b)}
        checks[f"{ck}_guard_binding_images"] = {
            "now": list(brief1["guard_binding_images"]), "stored": list(rw.get("guard_binding_images", [])),
            "ok": bool(list(brief1["guard_binding_images"]) == list(rw.get("guard_binding_images", [])))}
        checks[f"{ck}_high_tail_cameras"] = {
            "now": sorted(brief1["high_tail_cameras"]), "stored": sorted(rw.get("high_tail_cameras") or []),
            "ok": bool(sorted(brief1["high_tail_cameras"]) == sorted(rw.get("high_tail_cameras") or []))}
        pf_now = brief1["per_image_retained_weight_frac"]
        pf_st = rw.get("per_image_retained_weight_frac") or {}
        diffs = {nm: float(abs(float(pf_now[nm]) - float(pf_st[nm]))) for nm in pf_now if nm in pf_st}
        checks[f"{ck}_per_image_retained_max_absdiff"] = {
            "absdiff": float(max(diffs.values())) if diffs else 0.0,
            "ok": bool(len(diffs) == len(pf_now) and (max(diffs.values()) < 1e-9 if diffs else True))}
        hd_now = brief1.get("high_tail_diag") or {}
        hd_st = rw.get("high_tail_diag") or {}
        hd_ok = True
        hd_detail = {}
        for nm in sorted(set(hd_now) | set(hd_st)):
            a = hd_now.get(nm, {}); b = hd_st.get(nm, {})
            item = {}
            for fld, tol in (("n_obs", 0), ("n_over_8px", 0), ("n_over_6px", 0),
                             ("max_px", 1e-9), ("residual_rms_px", 1e-9),
                             ("retained_weight_frac", 1e-9), ("weight_loss_fraction", 1e-9)):
                if tol == 0:
                    ok = bool(int(a.get(fld, -1)) == int(b.get(fld, -2)))
                else:
                    ok = bool(abs(float(a.get(fld, -9)) - float(b.get(fld, -8))) < tol)
                item[fld] = [a.get(fld), b.get(fld), ok]
                hd_ok = hd_ok and ok
            hd_detail[nm] = item
        checks[f"{ck}_high_tail_diag_equal"] = {"ok": bool(hd_ok), "detail": hd_detail}
        cov_now = per["info"]["coverage_integrity"]
        ci_st = sb["coverage_integrity"]
        checks[f"{ck}_coverage_integrity"] = {
            "now": [int(cov_now["n_tracks_after"]), int(cov_now["n_obs_after"]), int(cov_now["min_obs_image"]), len(cov_now["zero_obs_images"])],
            "stored": [int(ci_st["n_tracks_after"]), int(ci_st["n_obs_after"]), int(ci_st["min_obs_image"]), len(ci_st["zero_obs_images"])],
            "ok": bool([int(cov_now["n_tracks_after"]), int(cov_now["n_obs_after"]), int(cov_now["min_obs_image"]), len(cov_now["zero_obs_images"])]
                       == [int(ci_st["n_tracks_after"]), int(ci_st["n_obs_after"]), int(ci_st["min_obs_image"]), len(ci_st["zero_obs_images"])]
                       and bool(cov_now["all_tracks_and_obs_retained"]) == bool(ci_st["all_tracks_and_obs_retained"]))}
    ov = ev_r1["centers_eval"]["overall"]; sov = stored_b["centers_eval"]["overall"]
    cd = {"abs_median": abs(ov["abs_err"]["median"] - sov["abs_err"]["median"]),
          "abs_rms": abs(ov["abs_err_rms"] - sov["abs_err_rms"]),
          "rel_median": abs(ov["rel_err_median"] - sov["rel_err_median"]),
          "rel_rms": abs(ov["rel_err_rms"] - sov["rel_err_rms"])}
    checks["center_diffs"] = {"diffs": cd, "ok": bool(all(v < 1e-9 for v in cd.values()))}
    md = {"score": abs(ev_r1["metric"]["metric_score_percent"] - stored_b["metric"]["metric_score_percent"]),
          "mAA": abs(ev_r1["metric"]["breakdown"]["mAA_percent"] - stored_b["metric"]["breakdown"]["mAA_percent"]),
          "cluster": abs(ev_r1["metric"]["breakdown"]["clusterness_percent"] - stored_b["metric"]["breakdown"]["clusterness_percent"])}
    checks["metric_diffs"] = {"diffs": md, "ok": bool(all(v < 1e-9 for v in md.values()))}
    checks["submission_sha"] = {"now": ev_r1["submission_sha256"], "stored": stored_b["submission_sha256"],
                                "ok": bool(ev_r1["submission_sha256"] == stored_b["submission_sha256"])}
    checks["rotation_global_median_diff"] = {
        "absdiff": float(abs(ev_r1["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]
                              - stored_b["rotation_global_median_deg"])),
        "ok": bool(abs(ev_r1["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]
                       - stored_b["rotation_global_median_deg"]) < 1e-9)}
    ok = all(bool(v.get("ok")) for v in checks.values() if isinstance(v, dict) and "ok" in v)
    return {"passed": bool(ok), "checks": checks}


def check_b2_gate(rec, pipe, base, sel_mode, seed):
    pair = M46.pair_cov_check_046(rec, pipe, base, sel_mode, seed)
    comps = {}
    reasons = []
    all_ok = True
    for ck in ("comp0", "comp1"):
        cid = int(ck[-1])
        info = rec["ba"][ck]
        stages = info["stages"]
        jac = info.get("jacobian_checks") or []
        jac_max = max([float(j.get("max_rel_err", 0.0)) for j in jac], default=float("nan"))
        jac_ok = bool(jac and all(j.get("passed") for j in jac) and jac_max <= 5e-8)
        strict2_ok = bool(info["final_stage_success"] and info["final_stage_status"] == 2
                          and info["final_stage_nfev"] < info["final_stage_max_nfev"])
        round1 = stages[3] if len(stages) > 3 else None
        round2 = stages[4] if len(stages) > 4 else None
        r1_ok = bool(round1 is not None and round1["success"] and round1["status"] == 2
                     and round1["nfev"] < round1["max_nfev"])
        r2_ok = bool(round2 is not None and round2["success"] and round2["status"] == 2
                     and round2["nfev"] < round2["max_nfev"])
        all_stage_strict_noncap = bool(len(stages) == 5 and all(
            bool(h["success"]) and int(h["status"]) in (1, 2, 3, 4) and int(h["nfev"]) < int(h["max_nfev"])
            for h in stages))
        brief1 = info["b2_round1_weight_info_brief"]
        brief2 = info["b2_round2_weight_info_brief"]
        ht_fixed = sorted(list(info["high_tail_cameras_used"]))
        nodes = sorted(brief1["per_image_retained_weight_frac"].keys())
        def _round_weight_ok(brief):
            frac = brief["per_image_retained_weight_frac"]
            ht_viol = [nm for nm in ht_fixed if float(frac[nm]) < 0.98 - 1e-9]
            non_viol = [nm for nm in nodes if nm not in set(ht_fixed) and float(frac[nm]) < 0.80 - 1e-9]
            ws = brief["weight_stats"]
            return {
                "ok": bool(sorted(brief["high_tail_cameras"]) == ht_fixed and not ht_viol and not non_viol
                           and int(brief["min_obs_active_ge_0p5_per_track"]) >= 2
                           and float(ws["min"]) >= 0.02 - 1e-9 and float(ws["max"]) <= 1.0 + 1e-9
                           and int(brief["n_obs_removed"]) == 0
                           and int(brief["n_tracks_before"]) == int(brief["n_tracks_after"])),
                "ht_violations": ht_viol, "non_ht_violations": non_viol,
                "min_retained_weight_frac_image": brief["min_retained_weight_frac_image"],
                "min_retained_weight_frac_high_tail": brief["min_retained_weight_frac_high_tail"],
                "min_retained_weight_frac_non_high_tail": brief["min_retained_weight_frac_non_high_tail"],
                "min_obs_active_ge_0p5_per_track": brief["min_obs_active_ge_0p5_per_track"],
                "guard_binding_images": brief["guard_binding_images"],
                "weight_stats": ws, "n_obs_over_thr": brief["n_obs_over_thr"],
                "n_obs_weight_lt_0p5": brief["n_obs_weight_lt_0p5"],
                "n_obs_weight_lt_0p1": brief["n_obs_weight_lt_0p1"],
            }
        rw1 = _round_weight_ok(brief1)
        rw2 = _round_weight_ok(brief2)
        round1_nonht_zero = bool(float(info["b2_weight_change_r1_vs_v2"]["non_high_tail_max_abs_delta"]) <= 1e-12)
        ci = info["coverage_integrity"]
        cov_ok = bool(len(ci["zero_obs_images"]) == 0 and bool(ci["all_tracks_and_obs_retained"])
                      and int(ci["n_tracks_after"]) == int(ci["n_tracks_original"])
                      and int(ci["n_obs_after"]) == int(ci["n_obs_original"])
                      and int(ci["min_obs_image"]) >= 50
                      and float(ci["min_retained_obs_frac"]) >= 0.80 - 1e-9
                      and float(ci["min_retained_weight_frac"]) >= 0.80 - 1e-9)
        conv_ok = bool(strict2_ok and r1_ok and r2_ok and all_stage_strict_noncap
                       and bool(info["all_stages_success"]) and not bool(info["any_stage_cap_hit"])
                       and bool(info["ok_ba_converged"]) and bool(info["strict_converged_all_stages"])
                       and bool(info["final_stage_cost_decreased"]) and bool(info["cost_decreased_fs4_from_init"])
                       and bool(info["reproj_improved_from_init"])
                       and bool(info["all_depths_positive_after"]) and bool(info["gauge_ok"])
                       and bool(info["constraints_ok"]) and bool(info["finite_ok"]))
        cluster = float(rec["metric"]["breakdown"]["clusterness_percent"])
        comp_ok = bool(conv_ok and jac_ok and cov_ok and rw1["ok"] and rw2["ok"] and round1_nonht_zero
                       and pair["passed"] and cluster >= 100.0 - 1e-9)
        if not comp_ok:
            if not conv_ok:
                reasons.append(f"{ck}: convergence/stage check failed")
            if not jac_ok:
                reasons.append(f"{ck}: jacobian FD check failed")
            if not cov_ok:
                reasons.append(f"{ck}: coverage check failed")
            if not rw1["ok"]:
                reasons.append(f"{ck}: round1 weight guard check failed")
            if not rw2["ok"]:
                reasons.append(f"{ck}: round2 weight guard check failed")
            if not round1_nonht_zero:
                reasons.append(f"{ck}: round1 non-ht weight delta != 0")
            if not pair["passed"]:
                reasons.append(f"{ck}: pair coverage check failed")
            if cluster < 100.0 - 1e-9:
                reasons.append(f"{ck}: clusterness<100")
        all_ok = all_ok and comp_ok
        comps[ck] = {
            "ok": comp_ok, "convergence_ok": conv_ok, "jacobian_fd_ok": jac_ok,
            "jacobian_fd_max_rel_err": jac_max, "coverage_ok": cov_ok, "pair_coverage_ok": bool(pair["passed"]),
            "round1_weight_guard_ok": rw1["ok"], "round2_weight_guard_ok": rw2["ok"],
            "round1_non_ht_zero_vs_v2": round1_nonht_zero,
            "final_stage": info["final_stage"], "final_stage_status": int(info["final_stage_status"]),
            "final_stage_success": bool(info["final_stage_success"]),
            "final_stage_nfev": int(info["final_stage_nfev"]),
            "final_stage_max_nfev": int(info["final_stage_max_nfev"]),
            "round1_stage": round1["stage"] if round1 else None,
            "round1_nfev": int(round1["nfev"]) if round1 else None,
            "round1_status": int(round1["status"]) if round1 else None,
            "round2_stage": round2["stage"] if round2 else None,
            "round2_nfev": int(round2["nfev"]) if round2 else None,
            "round2_status": int(round2["status"]) if round2 else None,
            "stages_nfev": [int(h["nfev"]) for h in stages],
            "stages_status": [int(h["status"]) for h in stages],
            "stages_cap": [int(h["max_nfev"]) for h in stages],
            "strict_status2_noncap": strict2_ok,
            "ok_ba_converged": bool(info["ok_ba_converged"]),
            "strict_converged_all_stages": bool(info["strict_converged_all_stages"]),
            "all_stages_success": bool(info["all_stages_success"]),
            "any_stage_cap_hit": bool(info["any_stage_cap_hit"]),
            "all_depths_positive_after": bool(info["all_depths_positive_after"]),
            "gauge_ok": bool(info["gauge_ok"]), "constraints_ok": bool(info["constraints_ok"]),
            "finite_ok": bool(info["finite_ok"]),
            "cost_final_final_dataset_final_objective": float(info["cost_final_final_dataset_final_objective"]),
            "weighted_obs_rms_after_px": float(info["weighted_reproj_after"]["obs"]["rms_px"]),
            "unweighted_obs_rms_after_px": float(info["reproj_after"]["obs"]["rms_px"]),
            "weighted_track_rms_after_px": float(info["weighted_reproj_after"]["track_rms"]["rms_px"]),
            "unweighted_track_rms_after_px": float(info["reproj_after"]["track_rms"]["rms_px"]),
            "weighted_obs_rms_init_vs_final_px": [float(info["weighted_reproj_before"]["obs"]["rms_px"]),
                                                  float(info["weighted_reproj_after"]["obs"]["rms_px"])],
            "unweighted_obs_rms_before_after_px": [float(info["reproj_before"]["obs"]["rms_px"]),
                                                   float(info["reproj_after"]["obs"]["rms_px"])],
            "k_range": [float(info["k_stats"]["min"]), float(info["k_stats"]["max"])],
            "f_ratio_range": [float(info["f_ratio_stats"]["min"]), float(info["f_ratio_stats"]["max"])],
            "min_depth_after": float(info["min_depth_after"]),
            "gauge_coord_abs_err": float(info["gauge"]["gauge_coord_abs_err"]),
            "n_tracks": int(info["n_points"]), "n_obs": int(info["n_obs"]),
            "high_tail_cameras_fixed": ht_fixed,
            "round1_weights": rw1, "round2_weights": rw2,
            "coverage_integrity": ci,
            "coverage_after_pair": {"pair_covered": int(info["coverage_after"]["pair_covered"]),
                                    "pair_possible": int(info["coverage_after"]["pair_possible"]),
                                    "pairs_lt5": int(info["coverage_after"]["pairs_lt5"]),
                                    "min_obs_image": int(info["coverage_after"]["min_obs_image"]),
                                    "median_obs_image": float(info["coverage_after"]["median_obs_image"]),
                                    "max_obs_image": int(info["coverage_after"]["max_obs_image"])},
            "b2_weight_change_r1_vs_v2": info["b2_weight_change_r1_vs_v2"],
            "b2_weight_change_r2_vs_r1": info["b2_weight_change_r2_vs_r1"],
            "b2_weight_change_r2_vs_v2": info["b2_weight_change_r2_vs_v2"],
            "b2_weight_change_post_r2_vs_r2": info["b2_weight_change_post_r2_vs_r2"],
            "b2_transition_r1_to_r2": info["b2_transition_r1_to_r2"],
            "b2_transition_post_r2": info["b2_transition_post_r2"],
            "b2_weight_loss_round1": float(info["b2_weight_loss_round1"]),
            "b2_weight_loss_round2": float(info["b2_weight_loss_round2"]),
            "b2_weight_loss_post_diagnostic": float(info["b2_weight_loss_post_diagnostic"]),
        }
    return {"run_gate_ok": bool(all_ok and pair["passed"]), "components": comps,
            "coverage_ok": bool(all(v["coverage_ok"] for v in comps.values())),
            "pair_coverage": pair, "reasons": reasons}


# ---------------------------------------------------------------------------
# Aggregation / criteria
# ---------------------------------------------------------------------------
def extract_run_metrics(rec):
    ov = rec["centers_eval"]["overall"]
    met = rec["metric"]
    b = met["breakdown"]
    if "rotation_global_median_deg" in rec and rec["rotation_global_median_deg"] is not None:
        rot = float(rec["rotation_global_median_deg"])
    else:
        rot = float(rec["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"])
    return {
        "score_percent": float(met["metric_score_percent"]),
        "mAA_percent": float(b["mAA_percent"]),
        "clusterness_percent": float(b["clusterness_percent"]),
        "A_over_52": [int(b["numerator_hits_beyond_to_dec"]), int(b["mAA_denominator"])],
        "abs_median": float(ov["abs_err"]["median"]),
        "abs_rms": float(ov["abs_err_rms"]),
        "rel_median": float(ov["rel_err_median"]),
        "rel_rms": float(ov["rel_err_rms"]),
        "rotation_global_median_deg": rot,
    }


def _stats(vals):
    vals = [float(v) for v in vals]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
            "min": float(np.min(vals)), "max": float(np.max(vals)), "values": vals}


def write_summary_csv_047(path, rows, cols):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in cols})


CSV_COLS = [
    "tag", "category", "sel_mode", "seed", "variant_tag", "robust_mode",
    "comp0_high_tail_cameras", "comp1_high_tail_cameras",
    "comp0_tracks", "comp0_obs", "comp1_tracks", "comp1_obs",
    "comp0_stages_nfev", "comp1_stages_nfev",
    "comp0_round1_nfev", "comp0_round2_nfev", "comp1_round1_nfev", "comp1_round2_nfev",
    "comp0_final_nfev", "comp0_cap", "comp0_final_status", "comp0_final_success", "comp0_round1_status", "comp0_round2_status",
    "comp1_final_nfev", "comp1_cap", "comp1_final_status", "comp1_final_success", "comp1_round1_status", "comp1_round2_status",
    "comp0_strict_status2_noncap", "comp0_ok", "comp1_strict_status2_noncap", "comp1_ok",
    "comp0_v2_weight_loss_pct", "comp0_r1_weight_loss_pct", "comp0_r2_weight_loss_pct", "comp0_r2_post_diag_loss_pct",
    "comp1_v2_weight_loss_pct", "comp1_r1_weight_loss_pct", "comp1_r2_weight_loss_pct", "comp1_r2_post_diag_loss_pct",
    "comp0_r1_changed_gt1e-4", "comp0_r2_changed_gt1e-4", "comp1_r1_changed_gt1e-4", "comp1_r2_changed_gt1e-4",
    "comp0_r2_max_abs_dw", "comp1_r2_max_abs_dw",
    "comp0_r2_min_weight_frac_image", "comp0_min_obs_image", "comp0_pair_coverage", "comp0_guard_binding",
    "comp1_r2_min_weight_frac_image", "comp1_min_obs_image", "comp1_pair_coverage", "comp1_guard_binding",
    "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
    "comp0_unweighted_obs_rms_after_px", "comp1_unweighted_obs_rms_after_px",
    "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max",
    "comp0_fr_min", "comp0_fr_max", "comp1_fr_min", "comp1_fr_max",
    "abs_median_mm", "abs_rms_mm", "rel_median_pct", "rel_rms_pct",
    "score_pct", "mAA_pct", "clusterness_pct", "A_over_52", "rotation_median_deg",
    "run_gate_ok", "pair_coverage_ok", "s3_shared_s", "s4_round1_s", "s4_round2_s", "eval_s", "total_s",
    "submission_file", "submission_sha256",
]


def row_from_b2_rec(rec, gate, timings_s):
    ms = extract_run_metrics(rec)
    b0 = rec["ba"]["comp0"]; b1 = rec["ba"]["comp1"]
    c0 = gate["components"]["comp0"]; c1 = gate["components"]["comp1"]
    cov0 = b0["coverage_integrity"]; cov1 = b1["coverage_integrity"]
    ht0 = ";".join(nm.replace(".png", "") for nm in rec["high_tail"]["comp0"]["high_tail_cameras"])
    ht1 = ";".join(nm.replace(".png", "") for nm in rec["high_tail"]["comp1"]["high_tail_cameras"])
    st0 = rec["ba"]["comp0"]["stages"]; st1 = rec["ba"]["comp1"]["stages"]
    r0 = rec["ba"]["comp0"]; r1 = rec["ba"]["comp1"]
    def _frac(d, k, default=0.0):
        return float(d.get(k, default)) if d.get(k) is not None else default
    return {
        "tag": rec["tag"], "category": rec["category"], "sel_mode": rec["sel_mode"], "seed": rec["seed"],
        "variant_tag": rec["variant_tag"], "robust_mode": rec["robust_mode"],
        "comp0_high_tail_cameras": ht0, "comp1_high_tail_cameras": ht1,
        "comp0_tracks": int(cov0["n_tracks_after"]), "comp0_obs": int(cov0["n_obs_after"]),
        "comp1_tracks": int(cov1["n_tracks_after"]), "comp1_obs": int(cov1["n_obs_after"]),
        "comp0_stages_nfev": "/".join(str(int(h["nfev"])) for h in st0),
        "comp1_stages_nfev": "/".join(str(int(h["nfev"])) for h in st1),
        "comp0_round1_nfev": c0["round1_nfev"], "comp0_round2_nfev": c0["round2_nfev"],
        "comp1_round1_nfev": c1["round1_nfev"], "comp1_round2_nfev": c1["round2_nfev"],
        "comp0_final_nfev": c0["final_stage_nfev"], "comp0_cap": c0["final_stage_max_nfev"],
        "comp0_final_status": c0["final_stage_status"], "comp0_final_success": c0["final_stage_success"],
        "comp0_round1_status": c0["round1_status"], "comp0_round2_status": c0["round2_status"],
        "comp1_final_nfev": c1["final_stage_nfev"], "comp1_cap": c1["final_stage_max_nfev"],
        "comp1_final_status": c1["final_stage_status"], "comp1_final_success": c1["final_stage_success"],
        "comp1_round1_status": c1["round1_status"], "comp1_round2_status": c1["round2_status"],
        "comp0_strict_status2_noncap": c0["strict_status2_noncap"], "comp0_ok": c0["ok_ba_converged"],
        "comp1_strict_status2_noncap": c1["strict_status2_noncap"], "comp1_ok": c1["ok_ba_converged"],
        "comp0_v2_weight_loss_pct": _frac(r0, "s3_v2_weight_loss_fraction") * 100.0,
        "comp0_r1_weight_loss_pct": _frac(r0, "b2_weight_loss_round1") * 100.0,
        "comp0_r2_weight_loss_pct": _frac(r0, "b2_weight_loss_round2") * 100.0,
        "comp0_r2_post_diag_loss_pct": _frac(r0, "b2_weight_loss_post_diagnostic") * 100.0,
        "comp1_v2_weight_loss_pct": _frac(r1, "s3_v2_weight_loss_fraction") * 100.0,
        "comp1_r1_weight_loss_pct": _frac(r1, "b2_weight_loss_round1") * 100.0,
        "comp1_r2_weight_loss_pct": _frac(r1, "b2_weight_loss_round2") * 100.0,
        "comp1_r2_post_diag_loss_pct": _frac(r1, "b2_weight_loss_post_diagnostic") * 100.0,
        "comp0_r1_changed_gt1e-4": r0["b2_weight_change_r1_vs_v2"]["n_obs_changed_gt_1e-4"],
        "comp0_r2_changed_gt1e-4": r0["b2_weight_change_r2_vs_r1"]["n_obs_changed_gt_1e-4"],
        "comp1_r1_changed_gt1e-4": r1["b2_weight_change_r1_vs_v2"]["n_obs_changed_gt_1e-4"],
        "comp1_r2_changed_gt1e-4": r1["b2_weight_change_r2_vs_r1"]["n_obs_changed_gt_1e-4"],
        "comp0_r2_max_abs_dw": r0["b2_weight_change_r2_vs_r1"]["max_abs_weight_delta"],
        "comp1_r2_max_abs_dw": r1["b2_weight_change_r2_vs_r1"]["max_abs_weight_delta"],
        "comp0_r2_min_weight_frac_image": c0["round2_weights"]["min_retained_weight_frac_image"],
        "comp0_min_obs_image": int(cov0["min_obs_image"]),
        "comp0_pair_coverage": f"{r0['coverage_after']['pair_covered']}/{r0['coverage_after']['pair_possible']}",
        "comp0_guard_binding": len(c0["round2_weights"]["guard_binding_images"]),
        "comp1_r2_min_weight_frac_image": c1["round2_weights"]["min_retained_weight_frac_image"],
        "comp1_min_obs_image": int(cov1["min_obs_image"]),
        "comp1_pair_coverage": f"{r1['coverage_after']['pair_covered']}/{r1['coverage_after']['pair_possible']}",
        "comp1_guard_binding": len(c1["round2_weights"]["guard_binding_images"]),
        "comp0_weighted_obs_rms_after_px": c0["weighted_obs_rms_after_px"],
        "comp1_weighted_obs_rms_after_px": c1["weighted_obs_rms_after_px"],
        "comp0_unweighted_obs_rms_after_px": c0["unweighted_obs_rms_after_px"],
        "comp1_unweighted_obs_rms_after_px": c1["unweighted_obs_rms_after_px"],
        "comp0_k_min": c0["k_range"][0], "comp0_k_max": c0["k_range"][1],
        "comp1_k_min": c1["k_range"][0], "comp1_k_max": c1["k_range"][1],
        "comp0_fr_min": c0["f_ratio_range"][0], "comp0_fr_max": c0["f_ratio_range"][1],
        "comp1_fr_min": c1["f_ratio_range"][0], "comp1_fr_max": c1["f_ratio_range"][1],
        "abs_median_mm": ms["abs_median"] * 1000.0, "abs_rms_mm": ms["abs_rms"] * 1000.0,
        "rel_median_pct": ms["rel_median"] * 100.0, "rel_rms_pct": ms["rel_rms"] * 100.0,
        "score_pct": ms["score_percent"], "mAA_pct": ms["mAA_percent"],
        "clusterness_pct": ms["clusterness_percent"],
        "A_over_52": f"{ms['A_over_52'][0]}/{ms['A_over_52'][1]}",
        "rotation_median_deg": ms["rotation_global_median_deg"],
        "run_gate_ok": gate["run_gate_ok"], "pair_coverage_ok": gate["pair_coverage"]["passed"],
        "s3_shared_s": timings_s.get("s3_shared_s"), "s4_round1_s": timings_s.get("s4_round1_s"),
        "s4_round2_s": timings_s.get("s4_round2_s"), "eval_s": timings_s.get("eval_s"),
        "total_s": timings_s.get("total_s"),
        "submission_file": rec["submission_file"], "submission_sha256": rec["submission_sha256"],
    }


def row_from_c1_rec(rec, gate, pair_ok, timings_s):
    ms = extract_run_metrics(rec)
    b0 = rec["ba"]["comp0"]; b1 = rec["ba"]["comp1"]
    return {
        "tag": rec["tag"], "category": rec["category"], "sel_mode": rec["sel_mode"], "seed": rec["seed"],
        "variant_tag": rec["variant_tag"], "robust_mode": rec["robust_mode"],
        "comp0_high_tail_cameras": "", "comp1_high_tail_cameras": "",
        "comp0_tracks": int(b0["coverage_integrity"]["n_tracks_after"]),
        "comp0_obs": int(b0["coverage_integrity"]["n_obs_after"]),
        "comp1_tracks": int(b1["coverage_integrity"]["n_tracks_after"]),
        "comp1_obs": int(b1["coverage_integrity"]["n_obs_after"]),
        "comp0_stages_nfev": "/".join(str(int(h["nfev"])) for h in b0["stages"]),
        "comp1_stages_nfev": "/".join(str(int(h["nfev"])) for h in b1["stages"]),
        "comp0_round1_nfev": "", "comp0_round2_nfev": "", "comp1_round1_nfev": "", "comp1_round2_nfev": "",
        "comp0_final_nfev": int(b0["final_stage_nfev"]), "comp0_cap": int(b0["final_stage_max_nfev"]),
        "comp0_final_status": int(b0["final_stage_status"]), "comp0_final_success": bool(b0["final_stage_success"]),
        "comp0_round1_status": "", "comp0_round2_status": "",
        "comp1_final_nfev": int(b1["final_stage_nfev"]), "comp1_cap": int(b1["final_stage_max_nfev"]),
        "comp1_final_status": int(b1["final_stage_status"]), "comp1_final_success": bool(b1["final_stage_success"]),
        "comp1_round1_status": "", "comp1_round2_status": "",
        "comp0_strict_status2_noncap": bool(b0["final_stage_strict_status2_noncap"]),
        "comp0_ok": bool(b0["ok_ba_converged"]),
        "comp1_strict_status2_noncap": bool(b1["final_stage_strict_status2_noncap"]),
        "comp1_ok": bool(b1["ok_ba_converged"]),
        "comp0_v2_weight_loss_pct": float(1.0 - b0["weight_diag_final"]["weight_loss_fraction"]) * 0.0 + float(b0["weight_diag_s3"]["weight_loss_fraction"]) * 100.0 if False else float(b0.get("s3_v2_weight_loss_fraction", b0.get("v2_weights_loss_fraction", 0.0))) * 100.0,
        "comp0_r1_weight_loss_pct": "", "comp0_r2_weight_loss_pct": "", "comp0_r2_post_diag_loss_pct": "",
        "comp1_v2_weight_loss_pct": float(b1.get("s3_v2_weight_loss_fraction", b1.get("v2_weights_loss_fraction", 0.0))) * 100.0,
        "comp1_r1_weight_loss_pct": "", "comp1_r2_weight_loss_pct": "", "comp1_r2_post_diag_loss_pct": "",
        "comp0_r1_changed_gt1e-4": "", "comp0_r2_changed_gt1e-4": "", "comp1_r1_changed_gt1e-4": "", "comp1_r2_changed_gt1e-4": "",
        "comp0_r2_max_abs_dw": "", "comp1_r2_max_abs_dw": "",
        "comp0_r2_min_weight_frac_image": "", "comp0_min_obs_image": int(b0["coverage_integrity"]["min_obs_image"]),
        "comp0_pair_coverage": f"{b0['coverage_after']['pair_covered']}/{b0['coverage_after']['pair_possible']}",
        "comp0_guard_binding": "", "comp1_r2_min_weight_frac_image": "",
        "comp1_min_obs_image": int(b1["coverage_integrity"]["min_obs_image"]),
        "comp1_pair_coverage": f"{b1['coverage_after']['pair_covered']}/{b1['coverage_after']['pair_possible']}",
        "comp1_guard_binding": "",
        "comp0_weighted_obs_rms_after_px": float(b0["weighted_reproj_after"]["obs"]["rms_px"]),
        "comp1_weighted_obs_rms_after_px": float(b1["weighted_reproj_after"]["obs"]["rms_px"]),
        "comp0_unweighted_obs_rms_after_px": float(b0["reproj_after"]["obs"]["rms_px"]),
        "comp1_unweighted_obs_rms_after_px": float(b1["reproj_after"]["obs"]["rms_px"]),
        "comp0_k_min": float(b0["k_stats"]["min"]), "comp0_k_max": float(b0["k_stats"]["max"]),
        "comp1_k_min": float(b1["k_stats"]["min"]), "comp1_k_max": float(b1["k_stats"]["max"]),
        "comp0_fr_min": float(b0["f_ratio_stats"]["min"]), "comp0_fr_max": float(b0["f_ratio_stats"]["max"]),
        "comp1_fr_min": float(b1["f_ratio_stats"]["min"]), "comp1_fr_max": float(b1["f_ratio_stats"]["max"]),
        "abs_median_mm": ms["abs_median"] * 1000.0, "abs_rms_mm": ms["abs_rms"] * 1000.0,
        "rel_median_pct": ms["rel_median"] * 100.0, "rel_rms_pct": ms["rel_rms"] * 100.0,
        "score_pct": ms["score_percent"], "mAA_pct": ms["mAA_percent"],
        "clusterness_pct": ms["clusterness_percent"],
        "A_over_52": f"{ms['A_over_52'][0]}/{ms['A_over_52'][1]}",
        "rotation_median_deg": ms["rotation_global_median_deg"],
        "run_gate_ok": gate["run_gate_ok"], "pair_coverage_ok": pair_ok,
        "s3_shared_s": timings_s.get("s3_shared_s"), "s4_round1_s": "", "s4_round2_s": "",
        "eval_s": timings_s.get("eval_s"), "total_s": timings_s.get("total_s"),
        "submission_file": rec["submission_file"], "submission_sha256": rec["submission_sha256"],
    }


def row_from_b_round1(compact, timings_s, b2_tag, sub_file, sub_sha):
    """Compact dict from b2_branch round1; for summary CSV B repro row."""
    c0 = compact["comp0"]; c1 = compact["comp1"]
    ev = compact["eval"]
    return {
        "tag": b2_tag, "category": "variant_B_high_tail_local_weights_repro",
        "sel_mode": compact["sel_mode"], "seed": compact["seed"],
        "variant_tag": b2_tag, "robust_mode": "local_tail",
        "comp0_high_tail_cameras": ";".join(nm.replace(".png", "") for nm in c0["high_tail_cameras"]),
        "comp1_high_tail_cameras": ";".join(nm.replace(".png", "") for nm in c1["high_tail_cameras"]),
        "comp0_tracks": c0["n_tracks_after"], "comp0_obs": c0["n_obs_after"],
        "comp1_tracks": c1["n_tracks_after"], "comp1_obs": c1["n_obs_after"],
        "comp0_stages_nfev": c0["stages_nfev_str"], "comp1_stages_nfev": c1["stages_nfev_str"],
        "comp0_round1_nfev": c0["round1_nfev"], "comp0_round2_nfev": "",
        "comp1_round1_nfev": c1["round1_nfev"], "comp1_round2_nfev": "",
        "comp0_final_nfev": c0["round1_nfev"], "comp0_cap": S4_CAP,
        "comp0_final_status": c0["round1_status"], "comp0_final_success": c0["round1_success"],
        "comp0_round1_status": c0["round1_status"], "comp0_round2_status": "",
        "comp1_final_nfev": c1["round1_nfev"], "comp1_cap": S4_CAP,
        "comp1_final_status": c1["round1_status"], "comp1_final_success": c1["round1_success"],
        "comp1_round1_status": c1["round1_status"], "comp1_round2_status": "",
        "comp0_strict_status2_noncap": bool(c0["round1_status"] == 2 and c0["round1_nfev"] < S4_CAP),
        "comp0_ok": bool(c0["ok_ba"]),
        "comp1_strict_status2_noncap": bool(c1["round1_status"] == 2 and c1["round1_nfev"] < S4_CAP),
        "comp1_ok": bool(c1["ok_ba"]),
        "comp0_v2_weight_loss_pct": c0["v2_loss"] * 100.0,
        "comp0_r1_weight_loss_pct": c0["r1_loss"] * 100.0,
        "comp0_r2_weight_loss_pct": "", "comp0_r2_post_diag_loss_pct": "",
        "comp1_v2_weight_loss_pct": c1["v2_loss"] * 100.0,
        "comp1_r1_weight_loss_pct": c1["r1_loss"] * 100.0,
        "comp1_r2_weight_loss_pct": "", "comp1_r2_post_diag_loss_pct": "",
        "comp0_r1_changed_gt1e-4": c0["changed_gt1e-4"], "comp0_r2_changed_gt1e-4": "",
        "comp1_r1_changed_gt1e-4": c1["changed_gt1e-4"], "comp1_r2_changed_gt1e-4": "",
        "comp0_r2_max_abs_dw": "", "comp1_r2_max_abs_dw": "",
        "comp0_r2_min_weight_frac_image": "", "comp0_min_obs_image": c0["min_obs_image"],
        "comp0_pair_coverage": c0["pair_coverage"], "comp0_guard_binding": c0["n_guard"],
        "comp1_r2_min_weight_frac_image": "", "comp1_min_obs_image": c1["min_obs_image"],
        "comp1_pair_coverage": c1["pair_coverage"], "comp1_guard_binding": c1["n_guard"],
        "comp0_weighted_obs_rms_after_px": c0["weighted_obs_rms_after_px"],
        "comp1_weighted_obs_rms_after_px": c1["weighted_obs_rms_after_px"],
        "comp0_unweighted_obs_rms_after_px": c0["unweighted_obs_rms_after_px"],
        "comp1_unweighted_obs_rms_after_px": c1["unweighted_obs_rms_after_px"],
        "comp0_k_min": c0["k_min"], "comp0_k_max": c0["k_max"],
        "comp1_k_min": c1["k_min"], "comp1_k_max": c1["k_max"],
        "comp0_fr_min": c0["fr_min"], "comp0_fr_max": c0["fr_max"],
        "comp1_fr_min": c1["fr_min"], "comp1_fr_max": c1["fr_max"],
        "abs_median_mm": ev["abs_median"] * 1000.0, "abs_rms_mm": ev["abs_rms"] * 1000.0,
        "rel_median_pct": ev["rel_median"] * 100.0, "rel_rms_pct": ev["rel_rms"] * 100.0,
        "score_pct": ev["score_percent"], "mAA_pct": ev["mAA_percent"],
        "clusterness_pct": ev["clusterness_percent"],
        "A_over_52": f"{ev['A_over_52'][0]}/{ev['A_over_52'][1]}",
        "rotation_median_deg": ev["rotation_global_median_deg"],
        "run_gate_ok": compact["gate_ok"], "pair_coverage_ok": compact["pair_ok"],
        "s3_shared_s": timings_s.get("s3_shared_s"), "s4_round1_s": timings_s.get("s4_round1_s"),
        "s4_round2_s": "", "eval_s": timings_s.get("eval_s"), "total_s": timings_s.get("total_s"),
        "submission_file": sub_file, "submission_sha256": sub_sha,
    }


def compact_b_round1(b2_branch, ev, sel_mode, seed, gate_ok, pair_ok):
    out = {"sel_mode": sel_mode, "seed": seed, "gate_ok": bool(gate_ok), "pair_ok": bool(pair_ok),
           "eval": extract_run_metrics(ev)}
    for cid in (0, 1):
        per = b2_branch["per_comp"][cid]
        s3 = per["s3"]; rec1 = per["rec1"]; brief1 = per["brief1"]
        info = per["info"]
        cov = info["coverage_integrity"]
        out[f"comp{cid}"] = {
            "high_tail_cameras": sorted(brief1["high_tail_cameras"]),
            "stages_nfev_str": "/".join(str(int(h["nfev"])) for h in ([dict(h) for h in s3["stages_s3"]] + [rec1])),
            "round1_nfev": int(rec1["nfev"]), "round1_status": int(rec1["status"]),
            "round1_success": bool(rec1["success"]),
            "ok_ba": bool(rec1["success"] and int(rec1["status"]) == 2 and int(rec1["nfev"]) < int(rec1["max_nfev"])),
            "n_tracks_after": int(cov["n_tracks_after"]), "n_obs_after": int(cov["n_obs_after"]),
            "min_obs_image": int(cov["min_obs_image"]),
            "pair_coverage": f"{info['coverage_after']['pair_covered']}/{info['coverage_after']['pair_possible']}",
            "v2_loss": float(s3["wd_s3_v2"]["weight_loss_fraction"]),
            "r1_loss": float(brief1["weight_loss_fraction"]),
            "changed_gt1e-4": int(per["delta_r1_vs_v2"]["n_obs_changed_gt_1e-4"]),
            "n_guard": int(brief1["n_guard_binding_images"]),
            "min_retained_weight_frac_image": float(brief1["min_retained_weight_frac_image"]),
            "weighted_obs_rms_after_px": float(rec1["weighted_obs_rms_after_px"]),
            "unweighted_obs_rms_after_px": float(rec1["obs_rms_after_px"]),
            "k_min": float(rec1["k_min"]), "k_max": float(rec1["k_max"]),
            "fr_min": float(rec1["f_ratio_min"]), "fr_max": float(rec1["f_ratio_max"]),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global PRE_REG
    t_script0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    if os.path.isdir(TMP_ROOT):
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    if not os.path.isfile(OUT_PREREG):
        raise RuntimeError(f"Pre-registration file missing: {OUT_PREREG}")
    prereg_sha = sha256_file(OUT_PREREG)
    with open(OUT_PREREG, "r", encoding="utf-8") as f:
        PRE_REG = json.load(f)
    init_refs()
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
    base_targets, extra_rel, integ_paths = build_integrity_targets_047()
    snap_before = snapshot_targets(integ_paths)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}
    log("=" * 112)
    log("EXP-047: Horn hit-boundary diagnostic (EXP-046 B vs C1) + B2 high-tail camera local IRLS round-2 (fixed S3 HT set) on EXP-041 C1 radial BA (ETs)")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha}")
    log("=" * 112)

    r41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    r44 = json.load(open(E44_JSON_PATH, "r", encoding="utf-8"))
    r45 = json.load(open(E45_JSON_PATH, "r", encoding="utf-8"))
    r46 = json.load(open(E46_JSON_PATH, "r", encoding="utf-8"))
    stored_c1_det = r41["runs"]["C1_v2_budget4800"]
    stored_c1_seed = {sd: r41["runs"][f"seed_{sd}_C1"] for sd in SEEDS}
    stored_b_det = r46["runs"]["B_det"]
    stored_b_det_45 = r45["runs"]["B_det_local_tail"]
    stored_b_seed = {sd: r46["runs"][f"B_seed{sd}"] for sd in SEEDS}
    res = {
        "meta": {"experiment_id": "EXP-047", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start, "started_utc": started_utc,
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                 "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": ref_hashes, "pre_registration_file": os.path.basename(OUT_PREREG),
                 "pre_registration_sha256": prereg_sha, "pre_registration": PRE_REG, "seed_list": SEEDS},
        "sanity": {}, "flow_reproduction": {}, "selection_repro": {}, "archives": {},
        "hit_boundary_diagnostic": {}, "baseline_c1_repro": {}, "baseline_b_repro": {},
        "s3_det_repro": {}, "s3_seed_repro": {}, "b_seed_repro": {},
        "runs": {}, "per_camera_runs": {}, "worst_camera_per_run": {}, "high_tail_analysis": {},
        "seed_summary": {}, "spread": {}, "criteria": {}, "comparisons": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {}, "summary_csv": "EXP-047_runs_summary.csv",
    }

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity (reuse EXP-037/040/041/046 helpers)")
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
    log("\n[1] ETs data load + RA/TA/tracks pool reproduction")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    log(f"  images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")

    # archive consistency check: EXP-045 B det vs EXP-046 B det
    arc_ok = bool(stored_b_det["submission_sha256"] == stored_b_det_45["submission_sha256"]
                  and abs(stored_b_det["metric"]["metric_score_percent"] - stored_b_det_45["metric"]["metric_score_percent"]) < 1e-9
                  and abs(stored_b_det["centers_eval"]["overall"]["rel_err_rms"] - stored_b_det_45["centers_eval"]["overall"]["rel_err_rms"]) < 1e-9)
    res["archives"] = {"exp045_b_det_vs_exp046_b_det_consistent": arc_ok,
                       "exp045_b_det_sha": stored_b_det_45["submission_sha256"],
                       "exp046_b_det_sha": stored_b_det["submission_sha256"]}
    log(f"  archive EXP-045 B_det vs EXP-046 B_det: consistent={arc_ok} sha={stored_b_det['submission_sha256'][:16]}..")

    # ---------------- 2. selection reproduction ----------------
    log("\n[2] Baseline selection reproduction: det top-2000 + seeds 101/202/303 vs stored EXP-041 C1")
    t0 = time.perf_counter()
    sel_repro = {}
    all_sel_ok = True
    for cid in (0, 1):
        sel, st = M39.select_tracks_039(pipe["pools"][cid], "baseline_top2000", None, cid)
        stored = stored_c1_det["selection"][f"comp{cid}"]
        ok = bool(st["selected_track_ids_sha256_16"] == stored["selected_track_ids_sha256_16"]
                  and int(st["n_selected_observations"]) == int(stored["n_selected_observations"])
                  and int(st["n_selected_tracks"]) == int(stored["n_selected_tracks"]))
        all_sel_ok = all_sel_ok and ok
        sel_repro[f"det_comp{cid}"] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]),
                                       "n_obs": int(st["n_selected_observations"]),
                                       "sha16_now": st["selected_track_ids_sha256_16"],
                                       "sha16_stored": stored["selected_track_ids_sha256_16"]}
    for sd in SEEDS:
        for cid in (0, 1):
            sel, st = M39.select_tracks_039(pipe["pools"][cid], "random_uniform_multiview_2000", sd, cid)
            stored = stored_c1_seed[sd]["selection"][f"comp{cid}"]
            ok = bool(st["selected_track_ids_sha256_16"] == stored["selected_track_ids_sha256_16"]
                      and int(st["n_selected_observations"]) == int(stored["n_selected_observations"])
                      and int(st["n_selected_tracks"]) == int(stored["n_selected_tracks"]))
            all_sel_ok = all_sel_ok and ok
            sel_repro[f"seed{sd}_comp{cid}"] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]),
                                                "n_obs": int(st["n_selected_observations"]),
                                                "sha16_now": st["selected_track_ids_sha256_16"],
                                                "sha16_stored": stored["selected_track_ids_sha256_16"]}
    res["selection_repro"] = {"all_ok": bool(all_sel_ok), "detail": sel_repro}
    log(f"  selection reproduction all_ok={all_sel_ok} | " + "; ".join(f"{k}:{v['n_obs']}obs ok={v['ok']}" for k, v in sel_repro.items()))
    timings["selection_repro_s"] = float(time.perf_counter() - t0)

    # ---------------- 3. Hit-boundary diagnostic ----------------
    log("\n[3] Horn hit-boundary diagnostic (stored EXP-041 C1 vs EXP-046 B submissions; official metric.py as-is)")
    t0 = time.perf_counter()
    diag = run_hit_boundary_diagnostic(base, r41, r44, r45, r46)
    timings["hit_boundary_diagnostic_s"] = float(time.perf_counter() - t0)
    res["hit_boundary_diagnostic"] = diag
    log(f"  archives all ok={diag['archives_all_ok']}")
    for rk in ("det", "seed101", "seed202", "seed303"):
        pr = diag["per_run"][rk]
        ov = pr["overall"]
        log(f"  {rk}: C1 score={ov['c1_metric_score']:.4f} mAA={ov['c1_mAA']:.4f} absMed={ov['c1_abs_median_mm']:.3f}mm relRMS={ov['c1_rel_rms_pct']:.4f}% -> B score={ov['b_metric_score']:.4f} mAA={ov['b_mAA']:.4f} absMed={ov['b_abs_median_mm']:.3f}mm relRMS={ov['b_rel_rms_pct']:.4f}% | dScore={ov['delta_score_pp']:+.4f}pp dmAA={ov['delta_mAA_pp']:+.4f}pp dAbsMed={ov['delta_abs_median_mm']:+.3f}mm dRelRMS={ov['delta_rel_rms_pp']:+.4f}pp | hit_changes={pr['n_hit_change_events']} triplet_changes={pr['n_triplet_change_events']}")
        for gs, tb in pr["hits_by_scene_threshold"].items():
            log(f"    {rk} {gs}: th={tb['thresholds']} hits C1={tb['hits_c1']} B={tb['hits_b']} beyond C1={tb['beyond_c1']} B={tb['beyond_b']}")
        for e in pr["hit_change_events"]:
            log(f"    HIT CHANGE {rk} {e['scene']} thr={e['threshold_m']} hits {e['hits_c1']}->{e['hits_b']} delta_beyond={e['delta_beyond_to_dec']:+d} triplet C1={[x.replace('.png','') for x in e['triplet_c1']]} -> B={[x.replace('.png','') for x in e['triplet_b']]} triplet_changed={e['triplet_changed']} transform_diff={e['transform_diff']}")
            for cc in e["crossing_cameras"]:
                log(f"      CROSS {cc['camera'].replace('.png','')}: horn_err {cc['horn_err_c1_m']:.6f}->{cc['horn_err_b_m']:.6f} (thr {e['threshold_m']}) | pose_only={cc['pose_only_change_mm']:+.3f}mm transform_only={cc['transform_only_change_mm']:+.3f}mm total={cc['total_change_mm']:+.3f}mm dominant={cc['dominant_component']} | GT abs {cc['gt_abs_c1_mm']:.3f}->{cc['gt_abs_b_mm']:.3f}mm ({cc['delta_gt_abs_mm']:+.3f}) rel {cc['gt_rel_c1_pct']:.4f}->{cc['gt_rel_b_pct']:.4f}% rot {cc['gt_rot_c1_deg']:.4f}->{cc['gt_rot_b_deg']:.4f}deg | pose center move {cc['pose_center_move_mm']:.3f}mm rot {cc['pose_rotation_change_deg']:.4f}deg")
        for gs, sc in pr["continuous_by_scene"].items():
            log(f"    {rk} {gs} continuous: dAbs mean={sc['delta_abs_mm']['mean']:+.3f} med={sc['delta_abs_mm']['median']:+.3f} [{sc['delta_abs_mm']['min']:+.3f},{sc['delta_abs_mm']['max']:+.3f}]mm | dRot mean={sc['delta_rot_deg']['mean']:+.4f} med={sc['delta_rot_deg']['median']:+.4f}deg | pose center move mean={sc['pose_center_move_mm']['mean']:.3f} max={sc['pose_center_move_mm']['max']:.3f}mm | pose rot change max={sc['pose_rotation_change_deg']['max']:.4f}deg")
    kf = diag["key_findings"]
    if kf["seed101_plus1_hit"]:
        e = kf["seed101_plus1_hit"]
        log(f"  KEY seed101 +1 hit: scene={e['scene']} thr={e['threshold_m']} hits {e['hits_c1']}->{e['hits_b']} triplet {e['triplet_c1']}->{e['triplet_b']} crossing={[c['camera'].replace('.png','') for c in e['crossing_cameras']]} dominant={[c['dominant_component'] for c in e['crossing_cameras']]}")
    if kf["seed202_minus1_hit"]:
        e = kf["seed202_minus1_hit"]
        log(f"  KEY seed202 -1 hit: scene={e['scene']} thr={e['threshold_m']} hits {e['hits_c1']}->{e['hits_b']} triplet {e['triplet_c1']}->{e['triplet_b']} crossing={[c['camera'].replace('.png','') for c in e['crossing_cameras']]} dominant={[c['dominant_component'] for c in e['crossing_cameras']]}")

    # ---------------- 4. Deterministic run: C1 + B round1 + B2 round2 from same fresh S3 ----------------
    log("\n[4] Deterministic run: fresh shared S3 -> C1 (V2) + B round1 local + B2 round2 local (fixed HT set)")
    t_det0 = time.perf_counter()
    det_shared = M46.prepare_s3_046("baseline_top2000", None, base, pipe)
    timings["det_prepare_s3_s"] = float(det_shared["timings"]["prepare_total_s"])
    timings["det_s3_shared_s"] = float(det_shared["timings"]["s3_shared_s"])
    for ck in ("comp0", "comp1"):
        cid = int(ck[-1])
        ht = det_shared["s3_by_comp"][cid]["ht"]
        log(f"  [det {ck}] S3 V2 weights loss={det_shared['s3_by_comp'][cid]['wd_s3_v2']['weight_loss_fraction']*100:.4f}% >8px={det_shared['s3_by_comp'][cid]['wd_s3_v2']['n_obs_gt_8px']} | dynamic HT={[nm.replace('.png','') for nm in ht]} | mean_loss={det_shared['s3_by_comp'][cid]['ht_info']['mean_camera_weight_loss_frac']*100:.4f}% thr={det_shared['s3_by_comp'][cid]['ht_info']['threshold_frac']*100:.4f}% fallback={det_shared['s3_by_comp'][cid]['ht_info']['fallback_used']}")
    # C1 det branch
    t_c1_0 = time.perf_counter()
    states_c1, infos_c1, perc_c1, t_s4_c1 = M46.solve_branch_with_kinfo_046(det_shared, "v2", base)
    out_c1 = os.path.join(EXP_DIR, "EXP-047_submission_C1_det_repro.csv")
    te = time.perf_counter()
    ev_c1 = M39.evaluate_states_039(base, pipe["scene_map"], states_c1,
                                   {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])},
                                   "C1_det_repro", out_c1)
    t_eval_c1 = time.perf_counter() - te
    tim_c1 = {"selection_aug_s": det_shared["timings"]["selection_s"], "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"],
              "s3_shared_s": det_shared["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4_c1),
              "s4_branch_s": float(t_s4_c1), "eval_s": float(t_eval_c1),
              "total_s": float(time.perf_counter() - t_c1_0), "s4_per_comp_s": perc_c1}
    rec_c1 = M46.build_run_record_046("C1_det_repro", "baseline_reproduction",
                                      "EXP-041 C1 deterministic reproduction (baseline_top2000, V2 weights, S4 cap4800)",
                                      "baseline_top2000", None, "C1_det_repro", "v2", det_shared, base, pipe,
                                      (states_c1, infos_c1), tim_c1, "EXP-047_submission_C1_det_repro.csv",
                                      ev_c1["submission_sha256"])
    rec_c1 = M46.finalize_run_record_046(rec_c1, base, pipe, states_c1, infos_c1, ev_c1, out_c1)
    gate_c1 = M45.check_run_gate_045(rec_c1)
    rec_c1["coverage"] = gate_c1["coverage"]["per_component"]
    pair_c1 = M46.pair_cov_check_046(rec_c1, pipe, base, "baseline_top2000", None)
    det_s3_check = M46.check_s3_repro_046(det_shared, stored_c1_det,
                                          {0: stored_b_det["high_tail"]["comp0"]["high_tail_cameras"],
                                           1: stored_b_det["high_tail"]["comp1"]["high_tail_cameras"]})
    res["s3_det_repro"] = det_s3_check
    c1_check = M45.check_baseline_repro_045(rec_c1, stored_c1_det)
    res["baseline_c1_repro"] = c1_check
    log(f"  deterministic S3 repro passed={det_s3_check['passed']} | C1 det repro passed={c1_check['passed']} | C1 gate_ok={gate_c1['run_gate_ok']} pair_ok={pair_c1['passed']} sha={rec_c1['submission_sha256'][:16]}..")
    bad_c1 = [k for k, v in c1_check["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
    log(f"    C1 repro mismatches={bad_c1} center_diffs={c1_check['checks']['center_diffs']['diffs']} metric_diffs={c1_check['checks']['metric_diffs']['diffs']}")
    res["runs"]["C1_det_repro"] = rec_c1
    csv_rows = [row_from_c1_rec(rec_c1, gate_c1, pair_c1["passed"],
                                {**tim_c1, "s3_shared_s": det_shared["timings"]["s3_shared_s"]})]

    # B round1 + B2 det branch
    b2_det = solve_b2_branch(det_shared, base)
    res["timings_s"]["det_b2_branch_s"] = float(b2_det["timings_s"]["branch_total_s"])
    # evaluate B round1 det (repro) and B2 det
    out_b = os.path.join(EXP_DIR, "EXP-047_submission_B_det_repro.csv")
    te = time.perf_counter()
    ev_b_det = M39.evaluate_states_039(base, pipe["scene_map"], b2_det["states_round1"],
                                       {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])},
                                       "B_det_repro", out_b)
    t_eval_b_det = time.perf_counter() - te
    b_det_check = check_b_round1_repro(b2_det, ev_b_det, stored_b_det)
    res["baseline_b_repro"] = b_det_check
    badb = [k for k, v in b_det_check["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
    log(f"  deterministic B round1 repro passed={b_det_check['passed']} | center_diffs={b_det_check['checks']['center_diffs']['diffs']} metric_diffs={b_det_check['checks']['metric_diffs']['diffs']} sha_equal={b_det_check['checks']['submission_sha']['ok']} mismatches={badb}")
    out_b2 = os.path.join(EXP_DIR, "EXP-047_submission_B2_det.csv")
    te = time.perf_counter()
    ev_b2_det = M39.evaluate_states_039(base, pipe["scene_map"], b2_det["states_b2"],
                                        {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])},
                                        "B2_det", out_b2)
    t_eval_b2_det = time.perf_counter() - te
    tim_det_b2 = dict(b2_det["timings_s"])
    tim_det_b2.update({"selection_aug_s": det_shared["timings"]["selection_s"],
                       "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"],
                       "s3_shared_s": det_shared["timings"]["s3_shared_s"],
                       "eval_s": float(t_eval_b2_det),
                       "total_s": float(det_shared["timings"]["prepare_total_s"] + b2_det["timings_s"]["branch_total_s"] + t_eval_b2_det)})
    rec_b2 = M46.build_run_record_046("B2_det", "variant_B2_local_irls_round2",
                                      "B2 deterministic: fixed S3 HT set local IRLS round-2 warm-start weighted S4 cap4800 (baseline_top2000)",
                                      "baseline_top2000", None, "B2_det", "local_tail", det_shared, base, pipe,
                                      (b2_det["states_b2"], b2_det["infos_b2"]), tim_det_b2,
                                      "EXP-047_submission_B2_det.csv", ev_b2_det["submission_sha256"])
    rec_b2["robust_mode"] = "local_tail_b2_fixed_ht_2rounds"
    rec_b2["stages_spec"] = [dict(s) for s in M46.STAGES_C1] + [
        {"name": "S4_round2_local_tail_weighted", "active": "all", "cap": S4_CAP, "loss": "soft_l1", "f_scale": 4.0, "weight_alpha": 1.0}]
    rec_b2["b_patch_note"] = {"rule": B2_RULE_STR, "high_tail_cameras_by_comp": {
        f"comp{cid}": b2_det["per_comp"][cid]["info"]["high_tail_cameras_used"] for cid in (0, 1)},
        "fixed_from_s3": True, "rounds": 2, "thr_high_tail_px": M46.B_TAIL_THR_PX, "thr_base_px": M46.OUTLIER_THR_PX,
        "keep_frac_high_tail": M46.B_TAIL_KEEP_FRAC, "keep_frac_base": M46.COV_KEEP_FRAC}
    rec_b2 = M46.finalize_run_record_046(rec_b2, base, pipe, b2_det["states_b2"], b2_det["infos_b2"], ev_b2_det, out_b2)
    gate_b2_det = check_b2_gate(rec_b2, pipe, base, "baseline_top2000", None)
    pair_b2_det = gate_b2_det["pair_coverage"]
    res["runs"]["B2_det"] = rec_b2
    csv_rows.append(row_from_b_round1(compact_b_round1(b2_det, ev_b_det, "baseline_top2000", None,
                                                        bool(b_det_check["passed"]), bool(pair_b2_det["passed"])),
                                      {"s3_shared_s": det_shared["timings"]["s3_shared_s"],
                                       "s4_round1_s": b2_det["timings_s"]["s4_round1_s"],
                                       "eval_s": float(t_eval_b_det),
                                       "total_s": float(det_shared["timings"]["prepare_total_s"] + b2_det["timings_s"]["s4_round1_s"] + t_eval_b_det)},
                                      "B_det_repro", "EXP-047_submission_B_det_repro.csv", ev_b_det["submission_sha256"]))
    csv_rows.append(row_from_b2_rec(rec_b2, gate_b2_det, tim_det_b2))
    res["timings_s"]["det_c1_s4_s"] = float(t_s4_c1)
    res["timings_s"]["det_b2_round1_s"] = float(b2_det["timings_s"]["s4_round1_s"])
    res["timings_s"]["det_b2_round2_s"] = float(b2_det["timings_s"]["s4_round2_s"])
    res["timings_s"]["det_flow_wall_s"] = float(time.perf_counter() - t_det0)
    log(f"  deterministic flow wall={res['timings_s']['det_flow_wall_s']:.2f}s (prepare {det_shared['timings']['prepare_total_s']:.2f}, C1 S4 {t_s4_c1:.2f}, B/B2 R1 {b2_det['timings_s']['s4_round1_s']:.2f}, B2 R2 {b2_det['timings_s']['s4_round2_s']:.2f})")
    for cid in (0, 1):
        per = b2_det["per_comp"][cid]
        r1 = per["round1"]; r2 = per["round2"]
        log(f"  [B2_det comp{cid}] ht={[nm.replace('.png','') for nm in per['info']['high_tail_cameras_used']]}")
        log(f"    R1(B): nfev={r1['nfev']} status={r1['status']} success={r1['success']} cost {r1['data_cost_before']:.4f}->{r1['data_cost_after']:.4f} | wRMS {r1['weighted_obs_rms_before_px']:.4f}->{r1['weighted_obs_rms_after_px']:.4f} obsRMS {r1['obs_rms_before_px']:.4f}->{r1['obs_rms_after_px']:.4f} | loss {r1['weight_loss_fraction']*100:.4f}% >thr={r1['n_obs_over_thr']} minWfrac={r1['min_retained_weight_frac_image']:.5f} guard={r1['n_guard_binding_images']} k=[{r1['k_min']:+.5f},{r1['k_max']:+.5f}] fr=[{r1['f_ratio_min']:.5f},{r1['f_ratio_max']:.5f}] FD={r1['jacobian_fd_max_rel_err']:.2e}")
        log(f"    R2(B2): nfev={r2['nfev']} status={r2['status']} success={r2['success']} cost {r2['data_cost_before']:.4f}->{r2['data_cost_after']:.4f} | wRMS {r2['weighted_obs_rms_before_px']:.4f}->{r2['weighted_obs_rms_after_px']:.4f} obsRMS {r2['obs_rms_before_px']:.4f}->{r2['obs_rms_after_px']:.4f} | loss {r2['weight_loss_fraction']*100:.4f}% >thr={r2['n_obs_over_thr']} minWfrac={r2['min_retained_weight_frac_image']:.5f} guard={r2['n_guard_binding_images']} k=[{r2['k_min']:+.5f},{r2['k_max']:+.5f}] fr=[{r2['f_ratio_min']:.5f},{r2['f_ratio_max']:.5f}] FD={r2['jacobian_fd_max_rel_err']:.2e}")
        tr = per["trans12"]; d12 = per["d12"]; d23 = per["d23"]
        log(f"    weights R1->R2: loss {per['brief1']['weight_loss_fraction']*100:.4f}%->{per['brief2']['weight_loss_fraction']*100:.4f}% (V2 {per['s3']['wd_s3_v2']['weight_loss_fraction']*100:.4f}%) | changed>1e-4={tr['n_changed_gt_1e-4']} ({tr['frac_changed_gt_1e-4']*100:.3f}%) max|dw|={tr['max_abs_delta']:.4f} mean|dw|={tr['mean_abs_delta']:.5f} | HT-changed={d12['n_high_tail_obs_changed']} nonHT-max|dw|={d12['non_high_tail_max_abs_delta']:.3f} | stable<1e-3={tr['stable_below_max_abs_tol']} | guard R1/R2={per['brief1']['n_guard_binding_images']}/{per['brief2']['n_guard_binding_images']} trackfloor={per['brief1']['track_floor_applied_tracks']}/{per['brief2']['track_floor_applied_tracks']}")
        log(f"    post-R2 diagnostic (not solved): loss {per['brief3']['weight_loss_fraction']*100:.4f}% max|dw|={d23['max_abs_weight_delta']:.4f} changed>1e-4={d23['n_obs_changed_gt_1e-4']} stable<1e-3={per['trans23']['stable_below_max_abs_tol']} | B2 det gate c{cid} ok={gate_b2_det['components'][f'comp{cid}']['ok']} reasons={gate_b2_det['reasons']}")
    ms2 = extract_run_metrics(rec_b2)
    log(f"  B2_det eval: score={ms2['score_percent']:.4f}% mAA={ms2['mAA_percent']:.4f}% cluster={ms2['clusterness_percent']:.1f}% A={ms2['A_over_52'][0]}/{ms2['A_over_52'][1]} absMed={ms2['abs_median']*1000:.3f}mm absRMS={ms2['abs_rms']*1000:.3f}mm relMed={ms2['rel_median']*100:.4f}% relRMS={ms2['rel_rms']*100:.4f}% rotMed={ms2['rotation_global_median_deg']:.4f}deg | gate_ok={gate_b2_det['run_gate_ok']} pair_ok={pair_b2_det['passed']} sha={rec_b2['submission_sha256'][:16]}..")
    msb = extract_run_metrics({"centers_eval": ev_b_det["centers_eval"], "metric": ev_b_det["metric"],
                              "rotation_global_median_deg": ev_b_det["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]})
    log(f"  B_det repro eval: score={msb['score_percent']:.4f}% mAA={msb['mAA_percent']:.4f}% A={msb['A_over_52'][0]}/{msb['A_over_52'][1]} relRMS={msb['rel_rms']*100:.4f}% absMed={msb['abs_median']*1000:.3f}mm sha={ev_b_det['submission_sha256'][:16]}..")

    # ---------------- 5. Multi-seed runs ----------------
    log("\n[5] Multi-seed runs (seeds 101/202/303): fresh selection/pinhole/S1-S3 verified vs stored C1 seed -> B round1 repro -> B2 round2")
    b2_seed_recs = {}
    b2_seed_branches = {}
    b2_seed_gates = {}
    b2_seed_timings = {}
    for sd in SEEDS:
        log(f"\n===== SEED {sd} =====")
        t_sd0 = time.perf_counter()
        sh = M46.prepare_s3_046("random_uniform_multiview_2000", sd, base, pipe)
        t_prep = float(sh["timings"]["prepare_total_s"])
        timings[f"seed{sd}_prepare_s3_s"] = t_prep
        s3chk = M46.check_s3_repro_046(sh, stored_c1_seed[sd],
                                       {0: stored_b_seed[sd]["high_tail"]["comp0"]["high_tail_cameras"],
                                        1: stored_b_seed[sd]["high_tail"]["comp1"]["high_tail_cameras"]})
        res["s3_seed_repro"][str(sd)] = s3chk
        for ck in ("comp0", "comp1"):
            cid = int(ck[-1])
            ht = sh["s3_by_comp"][cid]["ht"]
            log(f"  [seed{sd} {ck}] fresh S1-S3 nfev={[h['nfev'] for h in sh['s3_by_comp'][cid]['stages_s3']]} status={[h['status'] for h in sh['s3_by_comp'][cid]['stages_s3']]} | S3 V2 loss={sh['s3_by_comp'][cid]['wd_s3_v2']['weight_loss_fraction']*100:.4f}% | dynamic HT={[nm.replace('.png','') for nm in ht]} fallback={sh['s3_by_comp'][cid]['ht_info']['fallback_used']} | S3 repro ok={s3chk['passed']}")
        b2_sd = solve_b2_branch(sh, base)
        b2_seed_branches[sd] = b2_sd
        res["timings_s"][f"seed{sd}_round1_s"] = float(b2_sd["timings_s"]["s4_round1_s"])
        res["timings_s"][f"seed{sd}_round2_s"] = float(b2_sd["timings_s"]["s4_round2_s"])
        # evaluate B round1 (repro)
        out_b = os.path.join(EXP_DIR, f"EXP-047_submission_B_seed{sd}_repro.csv")
        te = time.perf_counter()
        ev_b = M39.evaluate_states_039(base, pipe["scene_map"], b2_sd["states_round1"],
                                       {cid: sh["pinhole"][cid]["comp"]["nodes"] for cid in sorted(sh["pinhole"])},
                                       f"B_seed{sd}_repro", out_b)
        t_ev_b = float(time.perf_counter() - te)
        bchk = check_b_round1_repro(b2_sd, ev_b, stored_b_seed[sd])
        res["b_seed_repro"][str(sd)] = bchk
        badb = [k for k, v in bchk["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
        log(f"  seed{sd} B round1 repro passed={bchk['passed']} | center_diffs={bchk['checks']['center_diffs']['diffs']} metric_diffs={bchk['checks']['metric_diffs']['diffs']} sha_equal={bchk['checks']['submission_sha']['ok']} mismatches={badb}")
        # evaluate B2 final
        out_b2 = os.path.join(EXP_DIR, f"EXP-047_submission_B2_seed{sd}.csv")
        te = time.perf_counter()
        ev_b2 = M39.evaluate_states_039(base, pipe["scene_map"], b2_sd["states_b2"],
                                        {cid: sh["pinhole"][cid]["comp"]["nodes"] for cid in sorted(sh["pinhole"])},
                                        f"B2_seed{sd}", out_b2)
        t_ev_b2 = float(time.perf_counter() - te)
        flow_sd = float(time.perf_counter() - t_sd0)
        tim_sd = dict(b2_sd["timings_s"])
        tim_sd.update({"selection_aug_s": sh["timings"]["selection_s"], "pinhole_ba_s": sh["timings"]["pinhole_ba_s"],
                       "s3_shared_s": sh["timings"]["s3_shared_s"], "eval_s": t_ev_b2, "total_s": flow_sd})
        rec_sd = M46.build_run_record_046(f"B2_seed{sd}", "variant_B2_local_irls_round2",
                                          f"B2 seed={sd}: fixed S3 HT set local IRLS round-2 warm-start weighted S4 cap4800",
                                          "random_uniform_multiview_2000", sd, f"B2_seed{sd}", "local_tail", sh, base, pipe,
                                          (b2_sd["states_b2"], b2_sd["infos_b2"]), tim_sd,
                                          f"EXP-047_submission_B2_seed{sd}.csv", ev_b2["submission_sha256"])
        rec_sd["robust_mode"] = "local_tail_b2_fixed_ht_2rounds"
        rec_sd["stages_spec"] = [dict(s) for s in M46.STAGES_C1] + [
            {"name": "S4_round2_local_tail_weighted", "active": "all", "cap": S4_CAP, "loss": "soft_l1", "f_scale": 4.0, "weight_alpha": 1.0}]
        rec_sd["b_patch_note"] = {"rule": B2_RULE_STR, "high_tail_cameras_by_comp": {
            f"comp{cid}": b2_sd["per_comp"][cid]["info"]["high_tail_cameras_used"] for cid in (0, 1)},
            "fixed_from_s3": True, "rounds": 2, "thr_high_tail_px": M46.B_TAIL_THR_PX, "thr_base_px": M46.OUTLIER_THR_PX,
            "keep_frac_high_tail": M46.B_TAIL_KEEP_FRAC, "keep_frac_base": M46.COV_KEEP_FRAC}
        rec_sd = M46.finalize_run_record_046(rec_sd, base, pipe, b2_sd["states_b2"], b2_sd["infos_b2"], ev_b2, out_b2)
        gate_sd = check_b2_gate(rec_sd, pipe, base, "random_uniform_multiview_2000", sd)
        pair_sd = gate_sd["pair_coverage"]
        res["runs"][f"B2_seed{sd}"] = rec_sd
        b2_seed_recs[sd] = rec_sd; b2_seed_gates[sd] = gate_sd; b2_seed_timings[sd] = tim_sd
        csv_rows.append(row_from_b_round1(compact_b_round1(b2_sd, ev_b, "random_uniform_multiview_2000", sd,
                                                            bool(bchk["passed"]), bool(pair_sd["passed"])),
                                          {"s3_shared_s": sh["timings"]["s3_shared_s"],
                                           "s4_round1_s": b2_sd["timings_s"]["s4_round1_s"],
                                           "eval_s": t_ev_b,
                                           "total_s": float(t_prep + b2_sd["timings_s"]["s4_round1_s"] + t_ev_b)},
                                          f"B_seed{sd}_repro", f"EXP-047_submission_B_seed{sd}_repro.csv",
                                          ev_b["submission_sha256"]))
        csv_rows.append(row_from_b2_rec(rec_sd, gate_sd, tim_sd))
        timings[f"seed{sd}_flow_wall_s"] = flow_sd
        for cid in (0, 1):
            per = b2_sd["per_comp"][cid]; r1 = per["round1"]; r2 = per["round2"]
            tr = per["trans12"]; d12 = per["d12"]
            log(f"  [B2_seed{sd} comp{cid}] ht={[nm.replace('.png','') for nm in per['info']['high_tail_cameras_used']]}")
            log(f"    R1(B): nfev={r1['nfev']} status={r1['status']} cost {r1['data_cost_before']:.4f}->{r1['data_cost_after']:.4f} wRMS {r1['weighted_obs_rms_before_px']:.4f}->{r1['weighted_obs_rms_after_px']:.4f} loss {r1['weight_loss_fraction']*100:.4f}% minWfrac={r1['min_retained_weight_frac_image']:.5f} guard={r1['n_guard_binding_images']} FD={r1['jacobian_fd_max_rel_err']:.2e}")
            log(f"    R2(B2): nfev={r2['nfev']} status={r2['status']} cost {r2['data_cost_before']:.4f}->{r2['data_cost_after']:.4f} wRMS {r2['weighted_obs_rms_before_px']:.4f}->{r2['weighted_obs_rms_after_px']:.4f} obsRMS {r2['obs_rms_before_px']:.4f}->{r2['obs_rms_after_px']:.4f} loss {r2['weight_loss_fraction']*100:.4f}% minWfrac={r2['min_retained_weight_frac_image']:.5f} guard={r2['n_guard_binding_images']} k=[{r2['k_min']:+.5f},{r2['k_max']:+.5f}] fr=[{r2['f_ratio_min']:.5f},{r2['f_ratio_max']:.5f}] FD={r2['jacobian_fd_max_rel_err']:.2e}")
            log(f"    weights R1->R2: V2 {per['s3']['wd_s3_v2']['weight_loss_fraction']*100:.4f}% -> R1 {per['brief1']['weight_loss_fraction']*100:.4f}% -> R2 {per['brief2']['weight_loss_fraction']*100:.4f}% | changed>1e-4={tr['n_changed_gt_1e-4']} ({tr['frac_changed_gt_1e-4']*100:.3f}%) max|dw|={tr['max_abs_delta']:.4f} HT-changed={d12['n_high_tail_obs_changed']} nonHT-max|dw|={d12['non_high_tail_max_abs_delta']:.3f} stable<1e-3={tr['stable_below_max_abs_tol']} | guard R1/R2={per['brief1']['n_guard_binding_images']}/{per['brief2']['n_guard_binding_images']} | postdiag loss={per['brief3']['weight_loss_fraction']*100:.4f}% max|dw|={per['d23']['max_abs_weight_delta']:.4f}")
            log(f"    gate c{cid} ok={gate_sd['components'][f'comp{cid}']['ok']} reasons={gate_sd['reasons']}")
        ms2 = extract_run_metrics(rec_sd)
        msb = extract_run_metrics({"centers_eval": ev_b["centers_eval"], "metric": ev_b["metric"],
                                  "rotation_global_median_deg": ev_b["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]})
        log(f"  B2_seed{sd} eval: score={ms2['score_percent']:.4f}% mAA={ms2['mAA_percent']:.4f}% cluster={ms2['clusterness_percent']:.1f}% A={ms2['A_over_52'][0]}/{ms2['A_over_52'][1]} absMed={ms2['abs_median']*1000:.3f}mm absRMS={ms2['abs_rms']*1000:.3f}mm relMed={ms2['rel_median']*100:.4f}% relRMS={ms2['rel_rms']*100:.4f}% rotMed={ms2['rotation_global_median_deg']:.4f}deg | B repro: score={msb['score_percent']:.4f}% mAA={msb['mAA_percent']:.4f}% relRMS={msb['rel_rms']*100:.4f}% | gate_ok={gate_sd['run_gate_ok']} pair_ok={pair_sd['passed']} sha={rec_sd['submission_sha256'][:16]}.. | flow={flow_sd:.2f}s (prep {t_prep:.2f}, R1 {b2_sd['timings_s']['s4_round1_s']:.2f}, R2 {b2_sd['timings_s']['s4_round2_s']:.2f})")

    # ---------------- 6. Per-camera / worst / high-tail / spread ----------------
    log("\n[6] Per-camera / worst camera / high-tail camera tables and 4-run summaries (GT eval-only labels)")
    keys = ["det", "101", "202", "303"]
    b2_rec_map = {"det": res["runs"]["B2_det"], **{str(sd): b2_seed_recs[sd] for sd in SEEDS}}
    c1_rec_map = {"det": stored_c1_det, **{str(sd): stored_c1_seed[sd] for sd in SEEDS}}
    b_rec_map = {"det": stored_b_det, **{str(sd): stored_b_seed[sd] for sd in SEEDS}}
    b_tags = {k: ("B_det" if k == "det" else f"B_seed{k}") for k in keys}
    c1_tags = {k: ("C1_v2_budget4800" if k == "det" else f"seed_{k}_C1") for k in keys}
    all_nodes = sorted(b2_rec_map["det"]["per_camera"].keys())
    nodes_by_comp = {comp["component_id"]: comp["nodes"] for comp in pipe["comp_records"]}
    for k in keys:
        res["per_camera_runs"][b2_rec_map[k]["tag"]] = b2_rec_map[k]["per_camera"]
    # combined per-camera table
    cam_table = {}
    for nm in all_nodes:
        row = {"component": int(b2_rec_map["det"]["per_camera"][nm]["component"]), "per_run": {}}
        for k in keys:
            b2pc = b2_rec_map[k]["per_camera"][nm]
            c1pi = c1_rec_map[k]["centers_eval"]["per_image"][nm]
            c1rt = c1_rec_map[k]["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]
            bpi = b_rec_map[k]["centers_eval"]["per_image"][nm]
            brt = b_rec_map[k]["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]
            row["per_run"][k] = {
                "is_high_tail": bool(b2pc["is_high_tail_this_run"]),
                "B2_gt_abs_mm": float(b2pc["gt_abs_err_m"] * 1000.0),
                "C1_gt_abs_mm": float(c1pi["abs"] * 1000.0),
                "B_gt_abs_mm": float(bpi["abs"] * 1000.0),
                "delta_B2_C1_mm": float((b2pc["gt_abs_err_m"] - c1pi["abs"]) * 1000.0),
                "delta_B2_B_mm": float((b2pc["gt_abs_err_m"] - bpi["abs"]) * 1000.0),
                "B2_gt_rel_pct": float(b2pc["gt_rel_err"] * 100.0),
                "C1_gt_rel_pct": float(c1pi["rel"] * 100.0),
                "B_gt_rel_pct": float(bpi["rel"] * 100.0),
                "B2_gt_rot_deg": float(b2pc["gt_rot_err_deg"]),
                "C1_gt_rot_deg": float(c1rt),
                "B_gt_rot_deg": float(brt),
                "delta_rot_B2_C1_deg": float(b2pc["gt_rot_err_deg"] - c1rt),
                "delta_rot_B2_B_deg": float(b2pc["gt_rot_err_deg"] - brt),
                "B2_n_obs": int(b2pc["n_obs"]),
                "B2_s3_v2_weight_loss_frac": b2pc["s3_v2_weight_loss_frac"],
                "B2_r1_local_weight_loss_frac": b2pc["s3_local_weight_loss_frac"],
                "B2_r2_weights_retained_frac": b2pc["fin_retained_weight_frac"],
                "B2_r2_weights_loss_frac": b2pc["fin_weight_loss_frac"],
                "B2_r2_guard": bool(b2pc["fin_retained_weight_frac"] is not None
                                    and float(b2pc["fin_retained_weight_frac"]) >= (0.98 - 1e-9 if bool(b2pc["is_high_tail_this_run"]) else 0.80 - 1e-9)),
            }
        for grp, vals in (("B2", [row["per_run"][k]["B2_gt_abs_mm"] for k in keys]),
                          ("C1", [row["per_run"][k]["C1_gt_abs_mm"] for k in keys]),
                          ("B", [row["per_run"][k]["B_gt_abs_mm"] for k in keys])):
            row[f"{grp}_mean_abs_mm_4runs"] = float(np.mean(vals))
        row["ratio_B2_over_C1"] = float(row["B2_mean_abs_mm_4runs"] / row["C1_mean_abs_mm_4runs"])
        row["ratio_B2_over_B"] = float(row["B2_mean_abs_mm_4runs"] / row["B_mean_abs_mm_4runs"])
        cam_table[nm] = row
    res["per_camera_table"] = cam_table
    # worst per run
    worst = {}
    for k in keys:
        b2_rec = b2_rec_map[k]
        c1_rec = c1_rec_map[k]
        b_rec = b_rec_map[k]
        b2_abs = {nm: float(b2_rec["per_camera"][nm]["gt_abs_err_m"] * 1000.0) for nm in all_nodes}
        c1_abs = {nm: float(c1_rec["centers_eval"]["per_image"][nm]["abs"] * 1000.0) for nm in all_nodes}
        b_abs = {nm: float(b_rec["centers_eval"]["per_image"][nm]["abs"] * 1000.0) for nm in all_nodes}
        b2_rot = {nm: float(b2_rec["per_camera"][nm]["gt_rot_err_deg"]) for nm in all_nodes}
        c1_rot = {nm: float(c1_rec["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]) for nm in all_nodes}
        b_rot = {nm: float(b_rec["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm]) for nm in all_nodes}
        w_b2 = max(b2_abs.items(), key=lambda kv: kv[1])
        w_c1 = max(c1_abs.items(), key=lambda kv: kv[1])
        w_b = max(b_abs.items(), key=lambda kv: kv[1])
        wr_b2 = max(b2_rot.items(), key=lambda kv: kv[1])
        wr_c1 = max(c1_rot.items(), key=lambda kv: kv[1])
        wr_b = max(b_rot.items(), key=lambda kv: kv[1])
        worst[k] = {
            "B2_worst_abs_cam": w_b2[0], "B2_worst_abs_mm": w_b2[1],
            "C1_worst_abs_cam": w_c1[0], "C1_worst_abs_mm": w_c1[1],
            "B_worst_abs_cam": w_b[0], "B_worst_abs_mm": w_b[1],
            "B2_worst_rot_cam": wr_b2[0], "B2_worst_rot_deg": wr_b2[1],
            "C1_worst_rot_cam": wr_c1[0], "C1_worst_rot_deg": wr_c1[1],
            "B_worst_rot_cam": wr_b[0], "B_worst_rot_deg": wr_b[1],
        }
    res["worst_camera_per_run"] = worst
    for k in keys:
        w = worst[k]
        log(f"  worst {k}: B2 abs={w['B2_worst_abs_cam'].replace('.png','')} {w['B2_worst_abs_mm']:.3f}mm vs C1 {w['C1_worst_abs_cam'].replace('.png','')} {w['C1_worst_abs_mm']:.3f}mm vs B {w['B_worst_abs_cam'].replace('.png','')} {w['B_worst_abs_mm']:.3f}mm | B2 rot={w['B2_worst_rot_cam'].replace('.png','')} {w['B2_worst_rot_deg']:.4f}deg vs C1 {w['C1_worst_rot_deg']:.4f} vs B {w['B_worst_rot_deg']:.4f}")
    # high-tail camera analysis
    det_ht_cams = sorted([nm for c in (0, 1) for nm in stored_b_det["high_tail"][f"comp{c}"]["high_tail_cameras"]])
    union_ht_cams = sorted(set(det_ht_cams) | set(
        nm for k in keys for c in (0, 1) for nm in b2_rec_map[k]["high_tail"][f"comp{c}"]["high_tail_cameras"]))
    # verify B2 ht sets equal B stored sets per run
    ht_sets_match = True
    for k in keys:
        for ck in ("comp0", "comp1"):
            a = sorted(b2_rec_map[k]["high_tail"][ck]["high_tail_cameras"])
            b = sorted(b_rec_map[k]["high_tail"][ck]["high_tail_cameras"])
            ht_sets_match = ht_sets_match and (a == b)
    ht_table = {}
    for nm in union_ht_cams:
        row = cam_table[nm]
        per = {}
        for k in keys:
            pr = row["per_run"][k]
            per[k] = {"B2_selected_ht": pr["is_high_tail"], "B2_gt_abs_mm": pr["B2_gt_abs_mm"],
                      "C1_gt_abs_mm": pr["C1_gt_abs_mm"], "B_gt_abs_mm": pr["B_gt_abs_mm"],
                      "delta_B2_C1_mm": pr["delta_B2_C1_mm"], "delta_B2_B_mm": pr["delta_B2_B_mm"],
                      "B2_gt_rel_pct": pr["B2_gt_rel_pct"], "C1_gt_rel_pct": pr["C1_gt_rel_pct"],
                      "B_gt_rel_pct": pr["B_gt_rel_pct"], "B2_gt_rot_deg": pr["B2_gt_rot_deg"],
                      "C1_gt_rot_deg": pr["C1_gt_rot_deg"], "B_gt_rot_deg": pr["B_gt_rot_deg"]}
        ht_table[nm] = {"component": row["component"], "in_det_high_tail": bool(nm in det_ht_cams),
                        "in_union_high_tail": bool(nm in union_ht_cams), "per_run": per,
                        "B2_mean_abs_mm_4runs": row["B2_mean_abs_mm_4runs"],
                        "C1_mean_abs_mm_4runs": row["C1_mean_abs_mm_4runs"],
                        "B_mean_abs_mm_4runs": row["B_mean_abs_mm_4runs"],
                        "ratio_B2_over_C1": row["ratio_B2_over_C1"], "ratio_B2_over_B": row["ratio_B2_over_B"]}
    # 4-run mean group stats + worst 4-run camera
    worst_cam_B_4run = max(all_nodes, key=lambda nm: cam_table[nm]["B_mean_abs_mm_4runs"])
    worst_cam_C1_4run = max(all_nodes, key=lambda nm: cam_table[nm]["C1_mean_abs_mm_4runs"])
    def _group_stats(names):
        return {
            "n_cameras": len(names), "cameras": names,
            "B2_mean_gt_abs_mm_4runs": float(np.mean([cam_table[nm]["B2_mean_abs_mm_4runs"] for nm in names])),
            "C1_mean_gt_abs_mm_4runs": float(np.mean([cam_table[nm]["C1_mean_abs_mm_4runs"] for nm in names])),
            "B_mean_gt_abs_mm_4runs": float(np.mean([cam_table[nm]["B_mean_abs_mm_4runs"] for nm in names])),
        }
    for gname, names in (("all_cameras", all_nodes), ("det_high_tail_4", det_ht_cams),
                         ("non_det_high_tail_15", [nm for nm in all_nodes if nm not in det_ht_cams]),
                         ("union_high_tail_8", union_ht_cams)):
        gs = _group_stats(names)
        gs["ratio_B2_over_C1"] = float(gs["B2_mean_gt_abs_mm_4runs"] / gs["C1_mean_gt_abs_mm_4runs"])
        gs["ratio_B2_over_B"] = float(gs["B2_mean_gt_abs_mm_4runs"] / gs["B_mean_gt_abs_mm_4runs"])
        ht_table.setdefault("_group_stats", {})[gname] = gs
    res["high_tail_analysis"] = {
        "deterministic_high_tail_cameras": det_ht_cams,
        "union_high_tail_cameras": union_ht_cams,
        "per_run_high_tail_sets_B2": {b2_rec_map[k]["tag"]: {f"comp{cid}": b2_rec_map[k]["high_tail"][f"comp{cid}"]["high_tail_cameras"] for cid in (0, 1)} for k in keys},
        "B2_high_tail_sets_match_stored_B": bool(ht_sets_match),
        "high_tail_camera_table": ht_table,
        "worst_4run_camera_by_B_mean": worst_cam_B_4run,
        "worst_4run_camera_by_B_mean_stats": {
            "camera": worst_cam_B_4run,
            "B2_mean_gt_abs_mm": cam_table[worst_cam_B_4run]["B2_mean_abs_mm_4runs"],
            "C1_mean_gt_abs_mm": cam_table[worst_cam_B_4run]["C1_mean_abs_mm_4runs"],
            "B_mean_gt_abs_mm": cam_table[worst_cam_B_4run]["B_mean_abs_mm_4runs"],
            "ratio_B2_over_B": cam_table[worst_cam_B_4run]["ratio_B2_over_B"],
            "ratio_B2_over_C1": cam_table[worst_cam_B_4run]["ratio_B2_over_C1"]},
        "worst_4run_camera_by_C1_mean": worst_cam_C1_4run,
        "group_stats": ht_table.get("_group_stats", {}),
    }
    log(f"  B2 high-tail sets match stored B sets: {ht_sets_match}")
    log("  high-tail camera table (T=selected HT in B2/B run; B2/C1/B GT abs mm per run det/101/202/303):")
    for nm in union_ht_cams:
        row = ht_table[nm]
        parts = []
        for k in keys:
            pr = row["per_run"][k]
            parts.append(f"{k}:{'T' if pr['B2_selected_ht'] else '-'} {pr['B2_gt_abs_mm']:.2f}/{pr['C1_gt_abs_mm']:.2f}/{pr['B_gt_abs_mm']:.2f}")
        log(f"    {nm.replace('.png',''):24s} c{row['component']} | " + " | ".join(parts) + f" | 4run mean B2/C1/B {row['B2_mean_abs_mm_4runs']:.2f}/{row['C1_mean_abs_mm_4runs']:.2f}/{row['B_mean_abs_mm_4runs']:.2f} (B2/B {row['ratio_B2_over_B']:.4f})")
    for gname, gs in ht_table["_group_stats"].items():
        log(f"    GROUP {gname} ({gs['n_cameras']}): 4-run mean GT abs B2 {gs['B2_mean_gt_abs_mm_4runs']:.3f} vs C1 {gs['C1_mean_gt_abs_mm_4runs']:.3f} vs B {gs['B_mean_gt_abs_mm_4runs']:.3f} mm | B2/C1 {gs['ratio_B2_over_C1']:.4f} B2/B {gs['ratio_B2_over_B']:.4f}")
    log(f"    worst 4-run camera by B mean: {worst_cam_B_4run.replace('.png','')} B2 {cam_table[worst_cam_B_4run]['B2_mean_abs_mm_4runs']:.3f} vs B {cam_table[worst_cam_B_4run]['B_mean_abs_mm_4runs']:.3f} vs C1 {cam_table[worst_cam_B_4run]['C1_mean_abs_mm_4runs']:.3f}mm")

    # cross-seed spread
    B2_poses = [b2_rec_map[k]["poses_final"] for k in keys]
    B2_ref = b2_rec_map["det"]["poses_final"]
    B2_scale = M44.scene_scales_044(B2_ref, nodes_by_comp)
    spread_B2, aligned_B2 = M44.cross_solution_spread(B2_poses, B2_ref, nodes_by_comp, B2_scale)
    c1_tab = r44["diagnosis"]["table"]
    b_spread_tab = r46["spread"]["per_camera"]
    spread_per_cam = {}
    for nm in all_nodes:
        cid = int(spread_B2[nm]["component"])
        s2_mm = float(spread_B2[nm]["center_spread_rms_m"] * 1000.0)
        s2_rel = float(spread_B2[nm]["center_spread_rel_rms"] * 100.0)
        s2_rot = float(spread_B2[nm]["rot_spread_rms_deg"])
        c1_mm = float(c1_tab[nm]["spread_c1_center_rms_mm"])
        c1_rel = float(c1_tab[nm]["spread_c1_center_rel_pct"])
        c1_rot = float(c1_tab[nm]["spread_c1_rot_rms_deg"])
        b_mm = float(b_spread_tab[nm]["B_spread_center_rms_mm"])
        b_rel = float(b_spread_tab[nm]["B_spread_center_rel_pct"])
        b_rot = float(b_spread_tab[nm]["B_spread_rot_rms_deg"])
        spread_per_cam[nm] = {
            "component": cid, "in_det_high_tail": bool(nm in det_ht_cams), "in_union_high_tail": bool(nm in union_ht_cams),
            "B2_spread_center_rms_mm": s2_mm, "B2_spread_center_rel_pct": s2_rel, "B2_spread_rot_rms_deg": s2_rot,
            "C1_spread_center_rms_mm": c1_mm, "C1_spread_center_rel_pct": c1_rel, "C1_spread_rot_rms_deg": c1_rot,
            "B_spread_center_rms_mm": b_mm, "B_spread_center_rel_pct": b_rel, "B_spread_rot_rms_deg": b_rot,
            "ratio_B2_over_C1_rel": float(s2_rel / c1_rel), "ratio_B2_over_B_rel": float(s2_rel / b_rel),
        }
    spread_groups = {}
    for gname, names in (("all_cameras", all_nodes), ("det_high_tail_4", det_ht_cams),
                         ("non_det_high_tail_15", [nm for nm in all_nodes if nm not in det_ht_cams]),
                         ("union_high_tail_8", union_ht_cams)):
        spread_groups[gname] = {
            "n_cameras": len(names), "cameras": names,
            "B2_mean_spread_rel_pct": float(np.mean([spread_per_cam[nm]["B2_spread_center_rel_pct"] for nm in names])),
            "C1_mean_spread_rel_pct": float(np.mean([spread_per_cam[nm]["C1_spread_center_rel_pct"] for nm in names])),
            "B_mean_spread_rel_pct": float(np.mean([spread_per_cam[nm]["B_spread_center_rel_pct"] for nm in names])),
            "B2_mean_spread_mm": float(np.mean([spread_per_cam[nm]["B2_spread_center_rms_mm"] for nm in names])),
            "C1_mean_spread_mm": float(np.mean([spread_per_cam[nm]["C1_spread_center_rms_mm"] for nm in names])),
            "B_mean_spread_mm": float(np.mean([spread_per_cam[nm]["B_spread_center_rms_mm"] for nm in names])),
            "B2_mean_spread_rot_deg": float(np.mean([spread_per_cam[nm]["B2_spread_rot_rms_deg"] for nm in names])),
            "C1_mean_spread_rot_deg": float(np.mean([spread_per_cam[nm]["C1_spread_rot_rms_deg"] for nm in names])),
            "B_mean_spread_rot_deg": float(np.mean([spread_per_cam[nm]["B_spread_rot_rms_deg"] for nm in names])),
        }
        sg = spread_groups[gname]
        sg["ratio_B2_over_C1_rel"] = float(sg["B2_mean_spread_rel_pct"] / sg["C1_mean_spread_rel_pct"])
        sg["ratio_B2_over_B_rel"] = float(sg["B2_mean_spread_rel_pct"] / sg["B_mean_spread_rel_pct"])
    res["spread"] = {"per_camera": spread_per_cam, "groups": spread_groups,
                     "B2_scene_scales": {str(k): float(v) for k, v in B2_scale.items()},
                     "C1_reference_source": "EXP-044 diagnosis.table spread_c1_* (exact C1 4 solutions)",
                     "B_reference_source": "EXP-046 spread.per_camera B_spread_* (exact B 4 solutions)"}
    for gname, sg in spread_groups.items():
        log(f"  SPREAD {gname} ({sg['n_cameras']}): rel spread B2 {sg['B2_mean_spread_rel_pct']:.4f}% vs C1 {sg['C1_mean_spread_rel_pct']:.4f}% vs B {sg['B_mean_spread_rel_pct']:.4f}% (B2/C1 {sg['ratio_B2_over_C1_rel']:.3f}, B2/B {sg['ratio_B2_over_B_rel']:.3f}) | mm B2 {sg['B2_mean_spread_mm']:.3f} vs B {sg['B_mean_spread_mm']:.3f} | rot B2 {sg['B2_mean_spread_rot_deg']:.4f} vs B {sg['B_mean_spread_rot_deg']:.4f}")

    # ---------------- 7. 3-seed summary ----------------
    log("\n[7] 3-seed summary (mean±std ddof=0) B2 vs stored C1 and stored B same seeds")
    b2_vals = []
    c1_vals = []
    b_vals = []
    for sd in SEEDS:
        rec = b2_seed_recs[sd]
        m = extract_run_metrics(rec)
        info0 = rec["ba"]["comp0"]; info1 = rec["ba"]["comp1"]
        m.update({"seed": sd, "tag": rec["tag"],
                  "comp0_stages_nfev": [int(h["nfev"]) for h in info0["stages"]],
                  "comp1_stages_nfev": [int(h["nfev"]) for h in info1["stages"]],
                  "comp0_round1_nfev": int(info0["b2_s4_round1_nfev"]), "comp0_round2_nfev": int(info0["b2_s4_round2_nfev"]),
                  "comp1_round1_nfev": int(info1["b2_s4_round1_nfev"]), "comp1_round2_nfev": int(info1["b2_s4_round2_nfev"]),
                  "comp0_round2_status": int(info0["stages"][4]["status"]),
                  "comp1_round2_status": int(info1["stages"][4]["status"]),
                  "run_gate_ok": bool(b2_seed_gates[sd]["run_gate_ok"])})
        b2_vals.append(m)
        cm = extract_run_metrics(c1_rec_map[str(sd)])
        bm = extract_run_metrics(b_rec_map[str(sd)])
        c1_vals.append(cm); b_vals.append(bm)
    stat_keys = ["score_percent", "mAA_percent", "clusterness_percent", "abs_median", "abs_rms",
                 "rel_median", "rel_rms", "rotation_global_median_deg"]
    means = {}
    for k in stat_keys:
        bv = [x[k] for x in b2_vals]; cv = [x[k] for x in c1_vals]; bb = [x[k] for x in b_vals]
        means[k] = {"B2": _stats(bv), "C1": _stats(cv), "B": _stats(bb),
                    "delta_B2_C1": float(np.mean(bv) - np.mean(cv)),
                    "delta_B2_B": float(np.mean(bv) - np.mean(bb))}
    means["A_hits_over_52"] = {"B2": _stats([x["A_over_52"][0] for x in b2_vals]),
                               "C1": _stats([x["A_over_52"][0] for x in c1_vals]),
                               "B": _stats([x["A_over_52"][0] for x in b_vals])}
    means["A_hits_over_52"]["delta_B2_C1"] = float(means["A_hits_over_52"]["B2"]["mean"] - means["A_hits_over_52"]["C1"]["mean"])
    means["A_hits_over_52"]["delta_B2_B"] = float(means["A_hits_over_52"]["B2"]["mean"] - means["A_hits_over_52"]["B"]["mean"])
    per_seed = {}
    for i, sd in enumerate(SEEDS):
        b2m = b2_vals[i]; cm = c1_vals[i]; bm = b_vals[i]
        per_seed[str(sd)] = {
            "B2": b2m, "C1": cm, "B": bm,
            "delta_vs_C1": {
                "score_pp": float(b2m["score_percent"] - cm["score_percent"]),
                "mAA_pp": float(b2m["mAA_percent"] - cm["mAA_percent"]),
                "rel_rms_pp": float((b2m["rel_rms"] - cm["rel_rms"]) * 100.0),
                "abs_median_mm": float((b2m["abs_median"] - cm["abs_median"]) * 1000.0),
                "abs_rms_mm": float((b2m["abs_rms"] - cm["abs_rms"]) * 1000.0),
                "rel_median_pp": float((b2m["rel_median"] - cm["rel_median"]) * 100.0),
                "rotation_median_deg": float(b2m["rotation_global_median_deg"] - cm["rotation_global_median_deg"]),
            },
            "delta_vs_B": {
                "score_pp": float(b2m["score_percent"] - bm["score_percent"]),
                "mAA_pp": float(b2m["mAA_percent"] - bm["mAA_percent"]),
                "rel_rms_pp": float((b2m["rel_rms"] - bm["rel_rms"]) * 100.0),
                "abs_median_mm": float((b2m["abs_median"] - bm["abs_median"]) * 1000.0),
                "abs_rms_mm": float((b2m["abs_rms"] - bm["abs_rms"]) * 1000.0),
                "rel_median_pp": float((b2m["rel_median"] - bm["rel_median"]) * 100.0),
                "rotation_median_deg": float(b2m["rotation_global_median_deg"] - bm["rotation_global_median_deg"]),
            },
        }
    res["seed_summary"] = {"B2_per_seed": {str(x["seed"]): x for x in b2_vals},
                           "C1_stored_per_seed": {str(sd): c1_vals[i] for i, sd in enumerate(SEEDS)},
                           "B_stored_per_seed": {str(sd): b_vals[i] for i, sd in enumerate(SEEDS)},
                           "means": means, "per_seed": per_seed}
    for k in stat_keys:
        m = means[k]
        if k in ("rel_rms", "rel_median"):
            f = lambda v: f"{v*100:.4f}%"
        elif k in ("abs_median", "abs_rms"):
            f = lambda v: f"{v*1000:.4f}mm"
        else:
            f = lambda v: f"{v:.4f}"
        log(f"    {k:<28}: B2 {f(m['B2']['mean'])}±{f(m['B2']['std'])} [{f(m['B2']['min'])}..{f(m['B2']['max'])}] | C1 {f(m['C1']['mean'])}±{f(m['C1']['std'])} | B {f(m['B']['mean'])}±{f(m['B']['std'])} | dB2-C1 {m['delta_B2_C1']:+.6f} dB2-B {m['delta_B2_B']:+.6f}")
    for sd in SEEDS:
        d = per_seed[str(sd)]; b2m = d["B2"]
        log(f"    seed{sd}: B2 score={b2m['score_percent']:.4f}% mAA={b2m['mAA_percent']:.4f}% relRMS={b2m['rel_rms']*100:.4f}% absMed={b2m['abs_median']*1000:.3f}mm absRMS={b2m['abs_rms']*1000:.3f}mm stages={b2m['comp0_stages_nfev']}/{b2m['comp1_stages_nfev']} R1/R2 nfev c0={b2m['comp0_round1_nfev']}/{b2m['comp0_round2_nfev']} c1={b2m['comp1_round1_nfev']}/{b2m['comp1_round2_nfev']} gate={b2m['run_gate_ok']} | vs C1 dScore={d['delta_vs_C1']['score_pp']:+.4f}pp dmAA={d['delta_vs_C1']['mAA_pp']:+.4f}pp dRelRMS={d['delta_vs_C1']['rel_rms_pp']:+.4f}pp dAbsMed={d['delta_vs_C1']['abs_median_mm']:+.3f}mm | vs B dScore={d['delta_vs_B']['score_pp']:+.4f}pp dmAA={d['delta_vs_B']['mAA_pp']:+.4f}pp dRelRMS={d['delta_vs_B']['rel_rms_pp']:+.4f}pp dAbsMed={d['delta_vs_B']['abs_median_mm']:+.3f}mm")

    # ---------------- 8. Criteria ----------------
    log("\n[8] Pre-registered criteria / verdict")
    all_jac_ok = True
    jac_max_all = 0.0
    all_recs_for_jac = [rec_c1, b2_rec_map["det"]] + [b2_seed_recs[sd] for sd in SEEDS]
    for rec in all_recs_for_jac:
        for ck in ("comp0", "comp1"):
            jac = rec["ba"][ck].get("jacobian_checks") or []
            all_jac_ok = all_jac_ok and bool(jac and all(j.get("passed") for j in jac))
            if jac:
                jac_max_all = max(jac_max_all, max(float(j.get("max_rel_err", 0.0)) for j in jac))
    all_jac_ok = bool(all_jac_ok and jac_max_all <= 5e-8)
    all_seed_s3_ok = all(v["passed"] for v in res["s3_seed_repro"].values())
    all_b_seed_repro = all(v["passed"] for v in res["b_seed_repro"].values())
    sanity_repro_ok = bool(static_ok and flow_repro_ok and all_sel_ok
                           and diag["archives_all_ok"]
                           and det_s3_check["passed"] and c1_check["passed"] and gate_c1["run_gate_ok"]
                           and b_det_check["passed"] and all_seed_s3_ok and all_b_seed_repro
                           and all_jac_ok and res["selection_repro"]["all_ok"])
    gates_all = [gate_b2_det] + [b2_seed_gates[sd] for sd in SEEDS]
    gate_all_ok = bool(all(g["run_gate_ok"] for g in gates_all))
    det_b2_m = extract_run_metrics(b2_rec_map["det"])
    det_c1_m = extract_run_metrics(c1_rec_map["det"])
    det_b_m = extract_run_metrics(b_rec_map["det"])
    det_b2_cs = b2_rec_map["det"]["centers_summary"]
    det_b_cs = b_rec_map["det"]["centers_summary"]
    det_c1_cs = c1_rec_map["det"]["centers_summary"]
    det_worst_b2 = worst["det"]["B2_worst_abs_mm"]
    det_worst_c1 = worst["det"]["C1_worst_abs_mm"]
    det_worst_b = worst["det"]["B_worst_abs_mm"]
    det_metric_ge_B = bool(det_b2_m["score_percent"] >= det_b_m["score_percent"] - 1e-12
                           and det_b2_m["mAA_percent"] >= det_b_m["mAA_percent"] - 1e-12
                           and det_b2_m["rel_rms"] <= det_b_m["rel_rms"] + 1e-12)
    det_relRMS_improved_vs_B = bool(det_b2_m["rel_rms"] < det_b_m["rel_rms"] - 1e-12)
    det_metric_held_vs_B = bool(det_b2_m["score_percent"] >= det_b_m["score_percent"] - 1e-9
                                and det_b2_m["mAA_percent"] >= det_b_m["mAA_percent"] - 1e-9)
    det_any_improvement_vs_B = bool(
        det_b2_m["rel_rms"] < det_b_m["rel_rms"] - 1e-12
        or det_b2_m["abs_rms"] < det_b_m["abs_rms"] - 1e-12
        or det_b2_m["abs_median"] < det_b_m["abs_median"] - 1e-12
        or det_b2_m["rel_median"] < det_b_m["rel_median"] - 1e-12
        or det_worst_b2 < det_worst_b - 1e-12)
    mean_score_b2 = means["score_percent"]["B2"]["mean"]
    mean_maa_b2 = means["mAA_percent"]["B2"]["mean"]
    mean_rel_b2 = means["rel_rms"]["B2"]["mean"]
    mean_abs_b2 = means["abs_rms"]["B2"]["mean"]
    c1_mean_score = 54.83945785315649
    c1_mean_maa = 37.820512820512825
    c1_mean_rel = 0.007885326255960641
    c1_mean_abs = 0.032269039255216896
    b_mean_score = 54.763459111285194
    b_mean_maa = 37.820512820512825
    b_mean_rel = 0.007877797458228085
    b_mean_abs = 0.032230793482938495
    mean_score_gt_c1 = bool(mean_score_b2 > c1_mean_score + 1e-9)
    mean_maa_gt_c1 = bool(mean_maa_b2 > c1_mean_maa + 1e-9)
    mean_rel_le_c1 = bool(mean_rel_b2 <= c1_mean_rel + 1e-12)
    # per-seed collapses / notably lower vs C1 and B
    per_seed_collapse = {}
    any_collapse_c1 = False
    any_notably_lower_c1 = False
    for sd in SEEDS:
        d = per_seed[str(sd)]
        dc = d["delta_vs_C1"]; db = d["delta_vs_B"]
        nl_c1 = bool(dc["score_pp"] < -1.9230769231 - 1e-9 or dc["mAA_pp"] < -1.9230769231 - 1e-9)
        coll_c1 = bool(dc["score_pp"] < -3.8461538462 - 1e-9 or dc["mAA_pp"] < -3.8461538462 - 1e-9)
        nl_b = bool(db["score_pp"] < -1.9230769231 - 1e-9 or db["mAA_pp"] < -1.9230769231 - 1e-9)
        coll_b = bool(db["score_pp"] < -3.8461538462 - 1e-9 or db["mAA_pp"] < -3.8461538462 - 1e-9)
        per_seed_collapse[str(sd)] = {"delta_vs_C1": dc, "delta_vs_B": db,
                                      "notably_lower_vs_C1": nl_c1, "collapse_2hits_vs_C1": coll_c1,
                                      "notably_lower_vs_B": nl_b, "collapse_2hits_vs_B": coll_b}
        any_collapse_c1 = any_collapse_c1 or coll_c1
        any_notably_lower_c1 = any_notably_lower_c1 or nl_c1
    worst4 = res["high_tail_analysis"]["worst_4run_camera_by_B_mean_stats"]
    ht_groups = res["high_tail_analysis"]["group_stats"]
    det_ht_group = ht_groups["det_high_tail_4"]
    worst_cam_det_improved = bool(det_worst_b2 < det_worst_b - 1e-12)
    worst_4run_improved = bool(worst4["B2_mean_gt_abs_mm"] <= worst4["B_mean_gt_abs_mm"] + 1e-12)
    ht_group_4run_improved = bool(det_ht_group["B2_mean_gt_abs_mm_4runs"] <= det_ht_group["B_mean_gt_abs_mm_4runs"] + 1e-12)
    worst_stable_improved = bool(worst_cam_det_improved and worst_4run_improved and ht_group_4run_improved
                                 and (worst_cam_det_improved
                                      or worst4["B2_mean_gt_abs_mm"] < worst4["B_mean_gt_abs_mm"] - 1e-12
                                      or det_ht_group["B2_mean_gt_abs_mm_4runs"] < det_ht_group["B_mean_gt_abs_mm_4runs"] - 1e-12))
    strong_positive = bool(sanity_repro_ok and gate_all_ok and det_metric_ge_B
                           and mean_score_gt_c1 and mean_maa_gt_c1 and mean_rel_le_c1
                           and worst_stable_improved and not any_collapse_c1)
    det_badly_worse = bool(det_b2_m["score_percent"] < det_b_m["score_percent"] - 1e-9
                           or det_b2_m["mAA_percent"] < det_b_m["mAA_percent"] - 1e-9
                           or det_b2_m["rel_rms"] > det_b_m["rel_rms"] * 1.02
                           or det_b2_m["abs_rms"] > det_b_m["abs_rms"] * 1.02
                           or det_worst_b2 > det_worst_b * 1.05)
    mean_badly_worse_vs_c1 = bool(((mean_score_b2 < c1_mean_score - 1e-9) or (mean_maa_b2 < c1_mean_maa - 1e-9))
                                  and ((mean_rel_b2 > c1_mean_rel + 1e-12) or (mean_abs_b2 > c1_mean_abs + 1e-12)))
    mean_badly_worse_vs_b = bool(((mean_score_b2 < b_mean_score - 1e-9) or (mean_maa_b2 < b_mean_maa - 1e-9))
                                 and ((mean_rel_b2 > b_mean_rel + 1e-12) or (mean_abs_b2 > b_mean_abs + 1e-12)))
    negative = bool((not sanity_repro_ok) or (not gate_all_ok) or any_collapse_c1
                    or det_badly_worse or mean_badly_worse_vs_c1 or mean_badly_worse_vs_b)
    three_seed_any_improvement = bool(
        mean_rel_b2 < b_mean_rel - 1e-12 or mean_score_b2 > b_mean_score + 1e-9
        or mean_maa_b2 > b_mean_maa + 1e-9 or mean_rel_b2 <= c1_mean_rel + 1e-12
        or mean_abs_b2 < b_mean_abs - 1e-12 or det_ht_group["B2_mean_gt_abs_mm_4runs"] < det_ht_group["B_mean_gt_abs_mm_4runs"] - 1e-12)
    partial_positive = bool(sanity_repro_ok and gate_all_ok and not strong_positive and not negative
                            and det_metric_held_vs_B
                            and (det_any_improvement_vs_B or three_seed_any_improvement))
    if strong_positive:
        verdict = "strong_positive"
    elif negative:
        verdict = "negative"
    elif partial_positive:
        verdict = "partial_positive"
    else:
        verdict = "negative"
    criteria = {
        "static_sanity_passed": bool(static_ok), "flow_reproduction_ok": bool(flow_repro_ok),
        "selection_reproduction_all_ok": bool(all_sel_ok),
        "hit_diagnostic_archives_ok": bool(diag["archives_all_ok"]),
        "det_s3_repro_passed": bool(det_s3_check["passed"]),
        "det_c1_repro_passed": bool(c1_check["passed"]), "det_b_repro_passed": bool(b_det_check["passed"]),
        "seed_s3_repro_passed": bool(all_seed_s3_ok), "seed_b_repro_passed": bool(all_b_seed_repro),
        "all_jacobian_fd_passed": bool(all_jac_ok), "all_jacobian_fd_max_rel_err": float(jac_max_all),
        "sanity_deterministic_repro_passed": bool(sanity_repro_ok),
        "run_gate_B2_each": {
            "B2_det": {"run_gate_ok": bool(gate_b2_det["run_gate_ok"]), "reasons": gate_b2_det["reasons"],
                       "pair_coverage_ok": bool(gate_b2_det["pair_coverage"]["passed"])},
            **{f"B2_seed{sd}": {"run_gate_ok": bool(b2_seed_gates[sd]["run_gate_ok"]),
                                "reasons": b2_seed_gates[sd]["reasons"],
                                "pair_coverage_ok": bool(b2_seed_gates[sd]["pair_coverage"]["passed"])}
               for sd in SEEDS},
        },
        "run_gate_all_ok": bool(gate_all_ok), "convergence_coverage_success": bool(gate_all_ok),
        "det_B2_score": det_b2_m["score_percent"], "det_B2_mAA": det_b2_m["mAA_percent"],
        "det_B2_rel_rms": det_b2_m["rel_rms"], "det_B2_abs_rms": det_b2_m["abs_rms"],
        "det_B2_abs_median": det_b2_m["abs_median"],
        "det_B_reference_score": det_b_m["score_percent"], "det_B_reference_mAA": det_b_m["mAA_percent"],
        "det_B_reference_rel_rms": det_b_m["rel_rms"], "det_B_reference_abs_rms": det_b_m["abs_rms"],
        "det_C1_reference_rel_rms": det_c1_m["rel_rms"],
        "det_metric_ge_B": bool(det_metric_ge_B),
        "det_metric_held_vs_B": bool(det_metric_held_vs_B),
        "det_relRMS_improved_vs_B": bool(det_relRMS_improved_vs_B),
        "det_any_improvement_vs_B": bool(det_any_improvement_vs_B),
        "det_worst_camera_B2_mm": det_worst_b2, "det_worst_camera_C1_mm": det_worst_c1,
        "det_worst_camera_B_mm": det_worst_b,
        "worst_camera_det_B2_improved_vs_B": bool(worst_cam_det_improved),
        "worst_4run_camera": worst4["camera"],
        "worst_4run_camera_B2_mm": worst4["B2_mean_gt_abs_mm"],
        "worst_4run_camera_B_mm": worst4["B_mean_gt_abs_mm"],
        "worst_4run_camera_C1_mm": worst4["C1_mean_gt_abs_mm"],
        "worst_4run_camera_B2_le_B": bool(worst_4run_improved),
        "det_high_tail_group_B2_4run_mean_mm": det_ht_group["B2_mean_gt_abs_mm_4runs"],
        "det_high_tail_group_B_4run_mean_mm": det_ht_group["B_mean_gt_abs_mm_4runs"],
        "det_high_tail_group_B2_le_B": bool(ht_group_4run_improved),
        "worst_camera_stable_improved": bool(worst_stable_improved),
        "mean_score_B2": mean_score_b2, "mean_score_C1": c1_mean_score, "mean_score_B": b_mean_score,
        "mean_mAA_B2": mean_maa_b2, "mean_mAA_C1": c1_mean_maa, "mean_mAA_B": b_mean_maa,
        "mean_relRMS_B2": mean_rel_b2, "mean_relRMS_C1": c1_mean_rel, "mean_relRMS_B": b_mean_rel,
        "mean_absRMS_B2": mean_abs_b2, "mean_absRMS_C1": c1_mean_abs, "mean_absRMS_B": b_mean_abs,
        "mean_score_strictly_gt_C1": bool(mean_score_gt_c1),
        "mean_mAA_strictly_gt_C1": bool(mean_maa_gt_c1),
        "mean_relRMS_le_C1": bool(mean_rel_le_c1),
        "per_seed": per_seed_collapse,
        "any_seed_notably_lower_vs_C1": bool(any_notably_lower_c1),
        "any_seed_collapse_2hits_vs_C1": bool(any_collapse_c1),
        "det_badly_worse_than_B": bool(det_badly_worse),
        "mean_badly_worse_vs_C1": bool(mean_badly_worse_vs_c1),
        "mean_badly_worse_vs_B": bool(mean_badly_worse_vs_b),
        "three_seed_any_improvement": bool(three_seed_any_improvement),
        "strong_positive": bool(strong_positive), "partial_positive": bool(partial_positive),
        "negative": bool(negative), "overall_verdict": verdict, "classification": verdict,
        "no_posthoc_tuning": True,
    }
    res["criteria"] = criteria
    log(f"  sanity/repro: static={static_ok} flow={flow_repro_ok} sel={all_sel_ok} diag_archives={diag['archives_all_ok']} det_s3={det_s3_check['passed']} c1_det={c1_check['passed']} b_det={b_det_check['passed']} seed_s3={all_seed_s3_ok} seed_b={all_b_seed_repro} jac_all={all_jac_ok} (max={jac_max_all:.2e}) -> sanity_deterministic_repro={sanity_repro_ok}")
    log(f"  B2 gates: det={gate_b2_det['run_gate_ok']} " + " ".join(f"seed{sd}={b2_seed_gates[sd]['run_gate_ok']}" for sd in SEEDS) + f" -> run_gate_all_ok={gate_all_ok}")
    log(f"  det B2 vs B: score {det_b2_m['score_percent']:.4f} vs {det_b_m['score_percent']:.4f}; mAA {det_b2_m['mAA_percent']:.4f} vs {det_b_m['mAA_percent']:.4f}; relRMS {det_b2_m['rel_rms']*100:.4f}% vs {det_b_m['rel_rms']*100:.4f}% (C1 {det_c1_m['rel_rms']*100:.4f}%) -> det_metric_ge_B={det_metric_ge_B} held={det_metric_held_vs_B} rel_improved={det_relRMS_improved_vs_B} any_improved={det_any_improvement_vs_B}")
    log(f"  3-seed mean B2: score {mean_score_b2:.4f}% (C1 {c1_mean_score:.4f}, B {b_mean_score:.4f}) >C1:{mean_score_gt_c1} | mAA {mean_maa_b2:.4f}% (C1 {c1_mean_maa:.4f}, B {b_mean_maa:.4f}) >C1:{mean_maa_gt_c1} | relRMS {mean_rel_b2*100:.4f}% (C1 {c1_mean_rel*100:.4f}, B {b_mean_rel*100:.4f}) <=C1:{mean_rel_le_c1} | absRMS {mean_abs_b2*1000:.4f}mm (C1 {c1_mean_abs*1000:.4f}, B {b_mean_abs*1000:.4f})")
    log(f"  worst/high-tail: det worst B2 {det_worst_b2:.3f} vs B {det_worst_b:.3f} vs C1 {det_worst_c1:.3f}mm improved={worst_cam_det_improved} | worst 4-run cam by B ({worst4['camera'].replace('.png','')}) B2 {worst4['B2_mean_gt_abs_mm']:.3f} vs B {worst4['B_mean_gt_abs_mm']:.3f}mm <=B:{worst_4run_improved} | det HT4 group B2 {det_ht_group['B2_mean_gt_abs_mm_4runs']:.3f} vs B {det_ht_group['B_mean_gt_abs_mm_4runs']:.3f}mm <=B:{ht_group_4run_improved} -> worst_stable_improved={worst_stable_improved}")
    log(f"  per-seed vs C1: " + "; ".join(f"seed{sd}:dScore={per_seed[str(sd)]['delta_vs_C1']['score_pp']:+.4f}pp dmAA={per_seed[str(sd)]['delta_vs_C1']['mAA_pp']:+.4f}pp dRelRMS={per_seed[str(sd)]['delta_vs_C1']['rel_rms_pp']:+.4f}pp collapse={per_seed_collapse[str(sd)]['collapse_2hits_vs_C1']}" for sd in SEEDS) + f" -> any_collapse={any_collapse_c1}")
    log(f"  negative checks: det_badly_worse={det_badly_worse} mean_worse_C1={mean_badly_worse_vs_c1} mean_worse_B={mean_badly_worse_vs_b} -> negative={negative}")
    log(f"  VERDICT: strong_positive={strong_positive} partial_positive={partial_positive} negative={negative} -> overall_verdict={verdict}")

    # ---------------- 9. comparisons ----------------
    colmap_radial = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}
    res["comparisons"] = {
        "EXP-041_C1_det": det_c1_m,
        "EXP-045_045B_det_stored_ref": stored_b_det_45["metric"]["metric_score_percent"],
        "EXP-046_B_det_stored": det_b_m,
        "B2_det": det_b2_m,
        "EXP-041_C1_3seed_mean": {"score_percent_mean": c1_mean_score, "mAA_percent_mean": c1_mean_maa,
                                  "rel_rms_mean": c1_mean_rel, "abs_rms_mean": c1_mean_abs},
        "EXP-046_B_3seed_mean": {"score_percent_mean": b_mean_score, "mAA_percent_mean": b_mean_maa,
                                 "rel_rms_mean": b_mean_rel, "abs_rms_mean": b_mean_abs},
        "B2_3seed_mean": {"score_percent_mean": mean_score_b2, "mAA_percent_mean": mean_maa_b2,
                          "rel_rms_mean": mean_rel_b2, "abs_rms_mean": mean_abs_b2},
        "EXP-044_IRLS3_det_ref": {"score_percent": 57.5342, "mAA_percent": 40.3846, "rel_rms": 0.008647},
        "EXP-044_IRLS3_3seed_ref": {"score_percent_mean": 52.0283, "mAA_percent_mean": 35.2564, "rel_rms_mean": 0.007862},
        "EXP-045_A_det_ref": {"score_percent": 51.4286, "mAA_percent": 34.6154, "rel_rms": 0.008290},
        "EXP-045_A_3seed_ref": {"score_percent_mean": 56.1058, "mAA_percent_mean": 39.1026, "rel_rms_mean": 0.008077},
        "COLMAP_pinhole": {"score_percent": 42.42, "mAA_percent": 26.92},
        "COLMAP_simple_radial": colmap_radial,
        "B2_det_gap_to_colmap_radial_pp": [float(colmap_radial["score_percent"] - det_b2_m["score_percent"]),
                                           float(colmap_radial["mAA_percent"] - det_b2_m["mAA_percent"])],
        "B2_3seed_mean_gap_to_colmap_radial_pp": [float(colmap_radial["score_percent"] - mean_score_b2),
                                                  float(colmap_radial["mAA_percent"] - mean_maa_b2)],
    }

    # ---------------- 10. summary CSV ----------------
    write_summary_csv_047(OUT_SUMMARY_CSV, csv_rows, CSV_COLS)
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)
    log(f"\n[9] Summary CSV written: {os.path.basename(OUT_SUMMARY_CSV)} ({len(csv_rows)} rows)")

    # ---------------- 11. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-047_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
        cleanup["tmp_dir_removed"] = not os.path.exists(TMP_ROOT)
    timings["cleanup_s"] = float(time.perf_counter() - t_clean0)
    res["cleanup"] = cleanup

    snap_after = snapshot_targets(integ_paths)
    integrity = compare_snapshots(snap_before, snap_after)
    res["integrity"] = {
        "base_targets": base_targets, "extra_readonly_targets": extra_rel,
        "snapshot_compare": integrity,
        "note": "Protected source/data/learning files (incl. EXPERIMENT_LOG.md untouched by script) and EXP-033..046 artifacts are read-only checks; EXP-047_* files excluded (log appended after script by session).",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None and cpu_t0 is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["meta"]["prereg_sha256_at_end"] = sha256_file(OUT_PREREG)
    res["ok"] = True
    log("\n[10] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added'][:5]} removed={integrity['removed'][:5]} changed={integrity['changed'][:5]}")
    log(f"  script sha start/end equal={res['meta']['script_sha256_at_start'] == res['meta']['script_sha256_at_end']} | prereg sha start/end equal={prereg_sha == res['meta']['prereg_sha256_at_end']}")
    log("\n[11] Done. Results JSON: work/experiments/EXP-047_results.json")
    write_json(OUT_JSON, res)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")


B2_RULE_STR = ("B2 fixed S3 HT set: Round1 exact B local tail (HT 6px/4px/floor.02/guard>=.98, non-HT exact V2 8px/4px/floor.02/guard>=.80, "
               "per-track >=2 obs w>=.5, no deletion); Round2 recompute same make_local_tail_weights_fn(ht_fixed) on Round1 final S4 residual and "
               "warm-start weighted S4 cap4800; fixed 2 rounds always executed; post-Round2 weight update diagnostic only (not solved)")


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
