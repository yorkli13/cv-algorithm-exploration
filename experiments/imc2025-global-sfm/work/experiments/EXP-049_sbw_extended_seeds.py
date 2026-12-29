#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-049: Extended-seed replication of Support-Balanced Weighting (SBW) on EXP-041 C1 radial BA.
Fresh paired holdout seeds 404/505 (C1 vs identical-formula SBW from the same S3 state)
+ 5-seed (101/202/303/404/505) paired summary, using verified EXP-041/048 archives for legacy runs.

Pure CPU 4 threads; no GPU; no external weights; no Kaggle submission.
GT only for official evaluation / eval-only diagnostics; all SBW weights/alpha GT-free.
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-049_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E48_PATH = os.path.join(EXP_DIR, "EXP-048_support_balanced_weighting.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E43_JSON_PATH = os.path.join(EXP_DIR, "EXP-043_results.json")
E44_JSON_PATH = os.path.join(EXP_DIR, "EXP-044_results.json")
E48_JSON_PATH = os.path.join(EXP_DIR, "EXP-048_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-049_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-049_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-049_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-049_runs_summary.csv")

SUBMISSION = {
    "C1_seed404": "EXP-049_submission_C1_seed404.csv",
    "SBW_seed404": "EXP-049_submission_SBW_seed404.csv",
    "C1_seed505": "EXP-049_submission_C1_seed505.csv",
    "SBW_seed505": "EXP-049_submission_SBW_seed505.csv",
}

# ---------------------------------------------------------------------------
# Load EXP-048 module (read-only) and bind submodules; redirect temp dirs
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("exp048_ref_for_exp049", E48_PATH)
M48 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M48)
M46 = M48.M46
M45 = M48.M45
M44 = M48.M44
M41 = M48.M41
M40 = M48.M40
M39 = M48.M39
M38 = M48.M38
M37 = M48.M37
E33 = M48.E33
E34 = M48.E34
E35 = M48.E35
_MODS = [M48, M46, M45, M44, M41, M40, M39, M38, M37, getattr(M37, "M", None), E33, E34, E35]
for _mod in _MODS:
    if _mod is not None:
        if hasattr(_mod, "TMP_ROOT"):
            _mod.TMP_ROOT = TMP_ROOT
        if hasattr(_mod, "TMP_DIR"):
            _mod.TMP_DIR = TMP_DIR

LEGACY_SEEDS = [101, 202, 303]
HOLDOUT_SEEDS = [404, 505]
ALL_SEEDS = [101, 202, 303, 404, 505]
S4_CAP = 4800
STEP_PP = 100.0 / 52.0

C1_DET_REF = dict(M48.C1_DET_REF)
C1_3SEED_REF = dict(M48.C1_3SEED_REF)
SBW_3SEED_REF = {"score_percent_mean": 56.80333854981742,
                 "mAA_percent_mean": 39.743589743589745,
                 "rel_rms_mean": 0.007701256623908523}
COLMAP_RADIAL_REF = dict(M48.COLMAP_RADIAL_REF)
COLMAP_PINHOLE_REF = dict(M48.COLMAP_PINHOLE_REF)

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


def build_integrity_targets_049():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    pat = re.compile(r"^EXP-0(3[3-9]|4[0-8])_")
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn == "__pycache__":
            extra_rel.append("work/experiments/__pycache__")
            continue
        if pat.match(fn):
            extra_rel.append("work/experiments/" + fn)
    for fn in ("EXP-049_preregistration.json", "EXP-049_sbw_extended_seeds.py"):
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
# CSV verification/read helpers (same convention as EXP-043)
# ---------------------------------------------------------------------------
def verify_submission_csv_049(csv_path, metric_mod, expected_names, scene_map):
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


def read_poses_from_csv_049(csv_path, metric_mod, valid_names):
    ud = metric_mod.read_csv(csv_path)
    centers, rotations = {}, {}
    for sc, imgs in ud["ETs"].items():
        for nm, d in imgs.items():
            if nm in valid_names:
                centers[nm] = np.asarray(d["c"], dtype=np.float64).copy()
                rotations[nm] = np.asarray(d["R"], dtype=np.float64).copy()
    return centers, rotations


def eval_poses_from_csv_049(csv_path, metric_mod, base, valid_names):
    centers, rotations = read_poses_from_csv_049(csv_path, metric_mod, set(valid_names))
    ce = E34.evaluate_centers(centers, base["labels"], base["names"], base["ths"], metric_mod, base["scene_order"])
    re = E33.eval_global_rotations(rotations, base["labels"], base["scene_order"])
    rot_per = re["overall_per_scene_aligned"]["per_image"]
    rot_vals = np.asarray([rot_per[nm] for nm in valid_names if nm in rot_per], dtype=np.float64)
    per_cam = {}
    for nm in valid_names:
        gpi = ce["per_image"].get(nm, {})
        per_cam[nm] = {
            "gt_abs_err_m": float(gpi["abs"]) if gpi.get("abs") is not None else None,
            "gt_rel_err": float(gpi["rel"]) if gpi.get("rel") is not None else None,
            "gt_rot_err_deg": float(rot_per[nm]) if nm in rot_per else None,
        }
    return {"centers_eval": ce, "rotation_eval": re, "per_camera": per_cam,
            "rotation_median_deg": float(np.median(rot_vals)),
            "rotation_rms_deg": float(np.sqrt(np.mean(rot_vals ** 2))),
            "rotation_mean_deg": float(np.mean(rot_vals))}


# ---------------------------------------------------------------------------
# Stored archive verification (self-consistency via CSV + official metric)
# ---------------------------------------------------------------------------
def verify_stored_run_049(tag, rec, csv_file, expected_sha, base, all_nodes, valid_names, scene_map):
    csv_path = os.path.join(EXP_DIR, csv_file)
    out = {"tag": tag, "csv_file": csv_file, "csv_path_exists": os.path.isfile(csv_path)}
    if not out["csv_path_exists"]:
        out["passed"] = False
        return out, None
    sha_now = sha256_file(csv_path)
    out["sha256_now"] = sha_now
    out["sha256_expected"] = expected_sha
    out["sha256_stored"] = rec.get("submission_sha256")
    out["sha_match_expected"] = bool(sha_now == expected_sha)
    out["sha_match_stored"] = bool(sha_now == rec.get("submission_sha256"))
    out["format_verify"] = verify_submission_csv_049(csv_path, base["imc_metric"], base["names"], scene_map)
    # official metric recompute from CSV
    ret = base["imc_metric"].score(gt_csv=base["tmp_gt"], user_csv=csv_path, thresholds_csv=base["tmp_th"],
                                   inl_cf=0, strict_cf=-1, verbose=False)
    score_csv = float(ret[0][0])
    bd = E34.metric_breakdown(base["imc_metric"], base["tmp_gt"], csv_path, base["tmp_th"], dataset="ETs")
    stored_m = rec["metric"]
    stored_b = stored_m["breakdown"]
    metric_diffs = {
        "score": abs(score_csv - float(stored_m["metric_score_percent"])),
        "breakdown_score": abs(float(bd["score_percent"]) - float(stored_b["score_percent"])),
        "mAA": abs(float(bd["mAA_percent"]) - float(stored_b["mAA_percent"])),
        "clusterness": abs(float(bd["clusterness_percent"]) - float(stored_b["clusterness_percent"])),
    }
    A_csv = int(bd["numerator_hits_beyond_to_dec"])
    A_stored = int(stored_b["numerator_hits_beyond_to_dec"])
    hits_by_scene_match = True
    stored_scenes = {x["gt_scene"]: x["selected"] for x in stored_b["per_gt_scene"]}
    csv_scenes = {x["gt_scene"]: x["selected"] for x in bd["per_gt_scene"]}
    for sc in sorted(set(stored_scenes) | set(csv_scenes)):
        if sc not in stored_scenes or sc not in csv_scenes:
            hits_by_scene_match = False
            continue
        if int(stored_scenes[sc]["hits_beyond_to_dec"]) != int(csv_scenes[sc]["hits_beyond_to_dec"]):
            hits_by_scene_match = False
        if abs(float(stored_scenes[sc]["mAA"]) - float(csv_scenes[sc]["mAA"])) > 1e-9:
            hits_by_scene_match = False
    out["metric_recompute"] = {"score_csv_percent": score_csv, "breakdown_score_percent": float(bd["score_percent"]),
                               "mAA_percent": float(bd["mAA_percent"]),
                               "clusterness_percent": float(bd["clusterness_percent"]),
                               "A_over_52": [A_csv, int(bd["mAA_denominator"])],
                               "A_stored": A_stored,
                               "metric_diffs": metric_diffs,
                               "A_equal": bool(A_csv == A_stored),
                               "per_scene_hits_mAA_equal": bool(hits_by_scene_match),
                               "crosscheck_ok": bool(abs(score_csv - float(bd["score_percent"])) < 1e-6),
                               "passed": bool(all(v < 1e-6 for v in metric_diffs.values()) and A_csv == A_stored
                                              and hits_by_scene_match and abs(score_csv - float(bd["score_percent"])) < 1e-6)}
    # centers / rotation recompute from CSV
    ev_csv = eval_poses_from_csv_049(csv_path, base["imc_metric"], base, valid_names)
    ce_now = ev_csv["centers_eval"]; ce_st = rec["centers_eval"]
    c_diffs = {
        "abs_median": abs(ce_now["overall"]["abs_err"]["median"] - ce_st["overall"]["abs_err"]["median"]),
        "abs_rms": abs(ce_now["overall"]["abs_err_rms"] - ce_st["overall"]["abs_err_rms"]),
        "rel_median": abs(ce_now["overall"]["rel_err_median"] - ce_st["overall"]["rel_err_median"]),
        "rel_rms": abs(ce_now["overall"]["rel_err_rms"] - ce_st["overall"]["rel_err_rms"]),
    }
    per_img_diff_abs = 0.0; per_img_diff_rel = 0.0
    for nm in valid_names:
        a = ce_now["per_image"][nm]; b = ce_st["per_image"][nm]
        per_img_diff_abs = max(per_img_diff_abs, abs(a["abs"] - b["abs"]))
        per_img_diff_rel = max(per_img_diff_rel, abs(a["rel"] - b["rel"]))
    rot_st_med = float(rec["rotation_global_median_deg"])
    rot_now_med = float(ev_csv["rotation_median_deg"])
    rot_diff_med = abs(rot_now_med - rot_st_med)
    rot_per_diff = 0.0
    st_rot_pi = rec["rotation_eval"]["overall_per_scene_aligned"]["per_image"]
    for nm in valid_names:
        if nm in st_rot_pi:
            rot_per_diff = max(rot_per_diff, abs(ev_csv["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm] - st_rot_pi[nm]))
    out["center_rotation_recompute"] = {
        "overall_diffs": c_diffs, "per_image_abs_max_diff_m": per_img_diff_abs,
        "per_image_rel_max_diff": per_img_diff_rel,
        "rotation_median_deg_csv": rot_now_med, "rotation_median_deg_stored": rot_st_med,
        "rotation_median_absdiff_deg": rot_diff_med, "rotation_per_image_max_absdiff_deg": rot_per_diff,
        "passed": bool(max(c_diffs.values()) < 1e-7 and per_img_diff_abs < 1e-7 and per_img_diff_rel < 1e-8
                        and rot_diff_med < 1e-3 and rot_per_diff < 1e-3)}
    # stored FD checks
    fd = {}
    fd_ok = True
    for ck in ("comp0", "comp1"):
        jac = rec["ba"][ck].get("jacobian_checks") or []
        ok = bool(jac and all(j.get("passed") for j in jac)
                  and max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0) <= 5e-8)
        fd[ck] = {"n_checks": len(jac), "all_passed": bool(jac and all(j.get("passed") for j in jac)),
                  "max_rel_err": float(max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0)),
                  "ok": ok}
        fd_ok = fd_ok and ok
    out["stored_fd"] = {"per_comp": fd, "max_rel_err": max(v["max_rel_err"] for v in fd.values()), "ok": bool(fd_ok)}
    out["passed"] = bool(out["sha_match_expected"] and out["sha_match_stored"] and out["format_verify"]["passed"]
                         and out["metric_recompute"]["passed"] and out["center_rotation_recompute"]["passed"]
                         and out["stored_fd"]["ok"])
    eval_bundle = {"centers_eval": ce_now, "rotation_eval": ev_csv["rotation_eval"], "per_camera": ev_csv["per_camera"],
                   "score_percent": score_csv, "mAA_percent": float(bd["mAA_percent"]),
                   "clusterness_percent": float(bd["clusterness_percent"]), "A_over_52": [A_csv, int(bd["mAA_denominator"])],
                   "per_gt_scene": {sc: {"mAA": float(csv_scenes[sc]["mAA"]),
                                         "hits_beyond_to_dec": int(csv_scenes[sc]["hits_beyond_to_dec"]),
                                         "hits_by_threshold": csv_scenes[sc]["hits_by_threshold"],
                                         "user_scene": csv_scenes[sc]["user_scene"]}
                                    for sc in csv_scenes}}
    return out, eval_bundle


def check_stored_selection_049(tag, fresh_obs, fresh_sel_meta, stored_sel_entry, stored_sel_layout="direct"):
    """fresh_obs: {nm:int}; fresh_sel_meta: record with n_selected_tracks/n_selected_observations/sha16"""
    if stored_sel_layout == "baseline":
        s = stored_sel_entry["baseline"]
    else:
        s = stored_sel_entry
    ok = bool(int(fresh_sel_meta["n_selected_tracks"]) == int(s["n_selected_tracks"])
              and int(fresh_sel_meta["n_selected_observations"]) == int(s["n_selected_observations"])
              and str(fresh_sel_meta["selected_track_ids_sha256_16"]) == str(s["selected_track_ids_sha256_16"]))
    return {"tag": tag, "ok": ok,
            "now": {"n_tracks": int(fresh_sel_meta["n_selected_tracks"]),
                    "n_obs": int(fresh_sel_meta["n_selected_observations"]),
                    "sha16": str(fresh_sel_meta["selected_track_ids_sha256_16"])},
            "stored": {"n_tracks": int(s["n_selected_tracks"]),
                       "n_obs": int(s["n_selected_observations"]),
                       "sha16": str(s["selected_track_ids_sha256_16"])},
            "obs_counts": {nm: int(v) for nm, v in fresh_obs.items()}}


# ---------------------------------------------------------------------------
# Explicit strict all-stage + coverage checks (supplement EXP-045/048 gates)
# ---------------------------------------------------------------------------
def strict_all_stages_049(info):
    stages = info["stages"]
    per_stage = [{"stage": h["stage"], "success": bool(h["success"]), "status": int(h["status"]),
                  "nfev": int(h["nfev"]), "max_nfev": int(h["max_nfev"]),
                  "noncap": bool(int(h["nfev"]) < int(h["max_nfev"])),
                  "ok": bool(bool(h["success"]) and int(h["status"]) == 2 and int(h["nfev"]) < int(h["max_nfev"]))}
                 for h in stages]
    ok = bool(all(x["ok"] for x in per_stage) and not bool(info["any_stage_cap_hit"])
              and bool(info["all_stages_success"]))
    return {"ok": ok, "stages": per_stage, "any_stage_cap_hit": bool(info["any_stage_cap_hit"]),
            "all_stages_success": bool(info["all_stages_success"])}


def explicit_c1_coverage_049(info):
    ci = info["coverage_integrity"]
    ca = info["coverage_after"]
    wd3 = info.get("weight_diag_s3") or {}
    rw = (info.get("reweights") or [{}])[-1]
    reasons = []
    if len(ci["zero_obs_images"]) != 0:
        reasons.append("zero_obs")
    if not bool(ci["all_tracks_and_obs_retained"]):
        reasons.append("not_all_retained")
    if int(ci["n_tracks_after"]) != int(ci["n_tracks_original"]) or int(ci["n_obs_after"]) != int(ci["n_obs_original"]):
        reasons.append("retained_counts_mismatch")
    if int(ci["min_obs_image"]) < 50:
        reasons.append("min_obs_lt50")
    guard = list(rw.get("guard_binding_images") or [])
    if len(guard) != 0:
        reasons.append("guard_binding_nonzero")
    min_base = rw.get("min_retained_weight_frac_image", ci.get("min_retained_weight_frac"))
    if min_base is None or float(min_base) < 0.80 - 1e-9:
        reasons.append("min_base_frac_lt_0.80")
    if int(wd3.get("min_active_ge_0_5_per_track", 0)) < 2:
        reasons.append("base_track_active_lt2")
    return {"ok": len(reasons) == 0, "reasons": reasons,
            "base_guard_binding_images": guard, "min_base_retained_weight_frac_image": (None if min_base is None else float(min_base)),
            "min_base_active_ge_0p5_per_track": int(wd3.get("min_active_ge_0_5_per_track", 0)),
            "n_tracks_after": int(ci["n_tracks_after"]), "n_tracks_original": int(ci["n_tracks_original"]),
            "n_obs_after": int(ci["n_obs_after"]), "n_obs_original": int(ci["n_obs_original"]),
            "min_obs_image": int(ci["min_obs_image"]), "zero_obs_images": list(ci["zero_obs_images"]),
            "pair_covered": int(ca["pair_covered"]), "pair_possible": int(ca["pair_possible"]),
            "pairs_lt5": int(ca["pairs_lt5"])}


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------
def stats_vals(vals):
    a = np.asarray([float(v) for v in vals], dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=0)),
            "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()),
            "values": [float(x) for x in a]}


def summarize_variant_runs_049(seed_items):
    """seed_items: list of dicts with per-seed metrics & deltas."""
    keys = ["score_percent", "mAA_percent", "clusterness_percent", "abs_median", "abs_rms",
            "rel_median", "rel_rms", "rotation_global_median_deg"]
    out = {}
    for k in keys:
        out[k] = stats_vals([it["SBW"][k] for it in seed_items])
    out["A_hits_over_52"] = stats_vals([it["SBW"]["A_over_52"][0] for it in seed_items])
    out["C1"] = {}
    for k in keys:
        out["C1"][k] = stats_vals([it["C1"][k] for it in seed_items])
    out["C1"]["A_hits_over_52"] = stats_vals([it["C1"]["A_over_52"][0] for it in seed_items])
    deltas = {}
    for k in ["score_percent", "mAA_percent", "abs_median", "abs_rms", "rel_median", "rel_rms",
              "rotation_global_median_deg"]:
        deltas[k] = stats_vals([it["delta"][k] for it in seed_items])
    deltas["A_hits"] = stats_vals([it["delta"]["A_hits"] for it in seed_items])
    out["paired_delta"] = deltas
    out["delta_mean_of_means"] = {k: float(out[k]["mean"] - out["C1"][k]["mean"]) for k in keys}
    out["delta_mean_of_means"]["A_hits"] = float(out["A_hits_over_52"]["mean"] - out["C1"]["A_hits_over_52"]["mean"])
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

    if not os.path.isfile(OUT_PREREG):
        raise RuntimeError("EXP-049_preregistration.json missing; must be written before running")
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
    base_targets, extra_rel, integ_paths = build_integrity_targets_049()
    snap_before = snapshot_targets(integ_paths)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 116)
    log("EXP-049: Extended-seed replication of Support-Balanced Weighting (SBW): fresh paired holdout seeds 404/505 + 5-seed summary (ETs)")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha_start}")
    log(f"SBW fixed rule: {M48.SBW_RULE_STR}")
    log("=" * 116)

    res = {
        "meta": {"experiment_id": "EXP-049", "script": os.path.basename(SCRIPT_PATH),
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
                 "legacy_seeds": LEGACY_SEEDS, "holdout_seeds": HOLDOUT_SEEDS, "all_seeds": ALL_SEEDS},
        "sanity": {}, "flow_reproduction": {}, "selection_repro": {}, "archive_verification": {},
        "holdout_c1_vs_exp043": {}, "runs": {}, "run_compact": {}, "holdout_gates": {},
        "holdout_pair": {}, "five_seed": {}, "low_support": {}, "per_camera_5seed_table": {},
        "spread": {}, "criteria": {}, "comparisons": {},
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

    # ---------------- 1. data load + RA/TA/pools reproduction ----------------
    log("\n[1] ETs data load + RA/TA/tracks pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    r43 = json.load(open(E43_JSON_PATH, "r", encoding="utf-8"))
    r44 = json.load(open(E44_JSON_PATH, "r", encoding="utf-8"))
    r48 = json.load(open(E48_JSON_PATH, "r", encoding="utf-8"))
    nodes_by_comp = {comp["component_id"]: comp["nodes"] for comp in pipe["comp_records"]}
    all_nodes = sorted([nm for cid in nodes_by_comp for nm in nodes_by_comp[cid]])
    valid_names = set(all_nodes)
    scene_map = pipe["scene_map"]
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")
    log(f"  components: comp0 nodes={len(nodes_by_comp[0])} comp1 nodes={len(nodes_by_comp[1])} (total {len(all_nodes)})")

    # ---------------- 2. selection reproduction (fresh, no BA) ----------------
    log("\n[2] Selection reproduction (fresh): det + legacy seeds 101/202/303 vs EXP-041 C1; holdout seeds 404/505 vs EXP-043 C1")
    t0 = time.perf_counter()
    sel_checks = {}
    sel_obs_counts = {}   # key "det"/"101"/... -> {cid: {nm: obs}}
    all_sel_ok = True

    def _fresh_sel(sel_mode, seed, cid):
        sel, st = M39.select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
        obs_counts, _ = M45.compute_camera_obs(sel, nodes_by_comp[cid])
        return sel, st, {nm: int(obs_counts[nm]) for nm in nodes_by_comp[cid]}

    # det vs EXP-041 C1 det
    sel_obs_counts["det"] = {}
    for cid in (0, 1):
        _, st, obs = _fresh_sel("baseline_top2000", None, cid)
        sel_obs_counts["det"][cid] = obs
        ck = check_stored_selection_049(f"det_comp{cid}", obs, st, r41["runs"]["C1_v2_budget4800"]["selection"][f"comp{cid}"], "direct")
        sel_checks[f"det_comp{cid}"] = ck
        all_sel_ok = all_sel_ok and ck["ok"]
    # legacy seeds vs EXP-041 C1
    for sd in LEGACY_SEEDS:
        sel_obs_counts[str(sd)] = {}
        for cid in (0, 1):
            _, st, obs = _fresh_sel("random_uniform_multiview_2000", sd, cid)
            sel_obs_counts[str(sd)][cid] = obs
            ck = check_stored_selection_049(f"seed{sd}_comp{cid}", obs, st,
                                            r41["runs"][f"seed_{sd}_C1"]["selection"][f"comp{cid}"], "direct")
            # also check EXP-048 SBW stored selection baseline equals same sha16/obs
            sbw_tag = f"SBW_seed{sd}"
            sbw_stored = r48["runs"][sbw_tag]["selection"][f"comp{cid}"]["baseline"]
            ck["sbw_archive_selection_match"] = bool(
                str(sbw_stored["selected_track_ids_sha256_16"]) == ck["now"]["sha16"]
                and int(sbw_stored["n_selected_observations"]) == ck["now"]["n_obs"])
            ck["ok"] = bool(ck["ok"] and ck["sbw_archive_selection_match"])
            sel_checks[f"seed{sd}_comp{cid}"] = ck
            all_sel_ok = all_sel_ok and ck["ok"]
    # holdout seeds vs EXP-043 C1 extra_seed_runs
    for sd in HOLDOUT_SEEDS:
        sel_obs_counts[str(sd)] = {}
        for cid in (0, 1):
            _, st, obs = _fresh_sel("random_uniform_multiview_2000", sd, cid)
            sel_obs_counts[str(sd)][cid] = obs
            stored_sel = r43["members"]["extra_seed_runs"][f"seed{sd}_C1"]["selection"][f"comp{cid}"]
            ck = check_stored_selection_049(f"seed{sd}_comp{cid}", obs, st, stored_sel, "direct")
            sel_checks[f"seed{sd}_comp{cid}"] = ck
            all_sel_ok = all_sel_ok and ck["ok"]
            log(f"    holdout seed{sd} comp{cid}: tracks={ck['now']['n_tracks']} obs={ck['now']['n_obs']} sha16={ck['now']['sha16']} vs EXP-043 stored obs={ck['stored']['n_obs']} sha16={ck['stored']['sha16']} ok={ck['ok']}")
    res["selection_repro"] = {"all_ok": bool(all_sel_ok), "detail": sel_checks,
                              "obs_counts": {k: {str(cid): v for cid, v in d.items()} for k, d in sel_obs_counts.items()}}
    log(f"  selection reproduction all_ok={all_sel_ok}")
    timings["selection_repro_s"] = float(time.perf_counter() - t0)

    # ---------------- 3. verify stored archives (no BA rerun) ----------------
    log("\n[3] Stored archive verification (EXP-041 C1 det+101/202/303, EXP-048 SBW det+101/202/303): CSV sha + official metric + centers/rot + stored FD")
    t_a0 = time.perf_counter()
    archive = {}
    archive_eval = {}
    stored_specs = [
        ("C1_det", r41["runs"]["C1_v2_budget4800"], "EXP-041_submission_C1_v2_budget4800.csv",
         "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a"),
        ("C1_seed101", r41["runs"]["seed_101_C1"], "EXP-041_submission_seed101_C1.csv",
         "6615eddfe70958376dbcf5477c953f3f45d10bf470342db6bf4c9eb51e5ec55f"),
        ("C1_seed202", r41["runs"]["seed_202_C1"], "EXP-041_submission_seed202_C1.csv",
         "5817429894a3a895ab25735b7783b99b34d1faf1af214865c196011e0a7fba57"),
        ("C1_seed303", r41["runs"]["seed_303_C1"], "EXP-041_submission_seed303_C1.csv",
         "5d3040cec4793b54b057342d05e518252a5f5c5aa36481eabdef6bd79919c793"),
        ("SBW_det", r48["runs"]["SBW_det"], "EXP-048_submission_SBW_det.csv",
         "81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33"),
        ("SBW_seed101", r48["runs"]["SBW_seed101"], "EXP-048_submission_SBW_seed101.csv",
         "63730a19cad44b4a3ea729895cfb71f734508c57faee763cb9e19424eb33d261"),
        ("SBW_seed202", r48["runs"]["SBW_seed202"], "EXP-048_submission_SBW_seed202.csv",
         "e0b894dd808a71f1d0fb22be2b35fa73b14be4d29cbb48ee9c88eb630b0610cd"),
        ("SBW_seed303", r48["runs"]["SBW_seed303"], "EXP-048_submission_SBW_seed303.csv",
         "1474d78513acc286b176d474426189b22729fbdf1b06a35976eb8e7db96e9cc9"),
    ]
    for tag, rec, fn, sha_exp in stored_specs:
        out, ev_b = verify_stored_run_049(tag, rec, fn, sha_exp, base, all_nodes, valid_names, scene_map)
        archive[tag] = out
        archive_eval[tag] = ev_b
        log(f"  [{tag}] passed={out['passed']} sha_match={out.get('sha_match_expected')}/{out.get('sha_match_stored')} fmt={out['format_verify']['passed']} metric={out['metric_recompute']['passed']} (score {out['metric_recompute']['score_csv_percent']:.4f}%, mAA {out['metric_recompute']['mAA_percent']:.4f}%, A {out['metric_recompute']['A_over_52']}) center/rot={out['center_rotation_recompute']['passed']} storedFD={out['stored_fd']['ok']} (max {out['stored_fd']['max_rel_err']:.2e})")
    # EXP-048 C1_det_repro CSV is same bytes as EXP-041 det
    c1_repro_path = os.path.join(EXP_DIR, "EXP-048_submission_C1_det_repro.csv")
    sha_repro = sha256_file(c1_repro_path) if os.path.isfile(c1_repro_path) else None
    archive["C1_det_exp048_repro"] = {
        "csv_file": "EXP-048_submission_C1_det_repro.csv", "sha256_now": sha_repro,
        "sha256_expected": "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a",
        "passed": bool(sha_repro == "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a")}
    log(f"  [C1_det_exp048_repro] passed={archive['C1_det_exp048_repro']['passed']} sha={str(sha_repro)[:16]}..")
    # C1 spread recompute from stored CSVs vs EXP-044 table
    c1_seed_poses_csv = {}
    for sd in LEGACY_SEEDS:
        c, r = read_poses_from_csv_049(os.path.join(EXP_DIR, f"EXP-041_submission_seed{sd}_C1.csv"),
                                       base["imc_metric"], valid_names)
        c1_seed_poses_csv[str(sd)] = {nm: {"c": c[nm], "R": r[nm]} for nm in c}
    c1_det_c, c1_det_r = read_poses_from_csv_049(os.path.join(EXP_DIR, "EXP-041_submission_C1_v2_budget4800.csv"),
                                                 base["imc_metric"], valid_names)
    c1_det_poses = {nm: {"c": c1_det_c[nm], "R": c1_det_r[nm]} for nm in c1_det_c}
    c1_det_scale = M44.scene_scales_044(c1_det_poses, nodes_by_comp)
    c1_4list = [c1_det_poses, c1_seed_poses_csv["101"], c1_seed_poses_csv["202"], c1_seed_poses_csv["303"]]
    c1_spread4, _ = M44.cross_solution_spread(c1_4list, c1_det_poses, nodes_by_comp, c1_det_scale)
    c1_tab = r44["diagnosis"]["table"]
    c1_recompute_diffs = {"mm": 0.0, "rel_pct": 0.0, "rot_deg": 0.0}
    for nm in all_nodes:
        if nm not in c1_tab:
            c1_recompute_diffs["mm"] = max(c1_recompute_diffs["mm"], 999.0)
            continue
        c1_recompute_diffs["mm"] = max(c1_recompute_diffs["mm"], abs(c1_spread4[nm]["center_spread_rms_m"] * 1000.0 - float(c1_tab[nm]["spread_c1_center_rms_mm"])))
        c1_recompute_diffs["rel_pct"] = max(c1_recompute_diffs["rel_pct"], abs(c1_spread4[nm]["center_spread_rel_rms"] * 100.0 - float(c1_tab[nm]["spread_c1_center_rel_pct"])))
        c1_recompute_diffs["rot_deg"] = max(c1_recompute_diffs["rot_deg"], abs(c1_spread4[nm]["rot_spread_rms_deg"] - float(c1_tab[nm]["spread_c1_rot_rms_deg"])))
    c1_spread_verify_ok = bool(max(c1_recompute_diffs.values()) < 1e-6)
    archive["c1_4run_spread_recompute_vs_exp044"] = {"max_abs_diffs": c1_recompute_diffs, "ok": c1_spread_verify_ok}
    log(f"  C1 4-run spread recompute vs EXP-044 table max diffs: mm={c1_recompute_diffs['mm']:.2e} rel%={c1_recompute_diffs['rel_pct']:.2e} rot={c1_recompute_diffs['rot_deg']:.2e} -> ok={c1_spread_verify_ok}")
    archive_all_ok = bool(all(archive[t].get("passed") for t, _, _, _ in stored_specs)
                          and archive["C1_det_exp048_repro"]["passed"] and c1_spread_verify_ok)
    res["archive_verification"] = archive
    timings["archive_verify_s"] = float(time.perf_counter() - t_a0)

    # ---------------- 4. holdout paired runs 404/505 (fresh S3, C1 + SBW from same state) ----------------
    log("\n[4] Fresh paired holdout seeds 404/505: selection -> pinhole -> shared fresh S1-S3 -> C1 S4 (cap4800) + SBW S4 (cap4800) from same S3 state")
    holdout_recs = {"C1": {}, "SBW": {}}
    holdout_gates = {}
    holdout_c1_compare = {}
    holdout_timings = {}
    for sd in HOLDOUT_SEEDS:
        log(f"\n===== HOLDOUT SEED {sd} =====")
        t_sd0 = time.perf_counter()
        sh = M46.prepare_s3_046("random_uniform_multiview_2000", sd, base, pipe)
        t_prep = float(sh["timings"]["prepare_total_s"])
        timings[f"seed{sd}_prepare_s3_s"] = t_prep
        log(f"  [seed{sd}] shared prep: selection {sh['timings']['selection_s']:.2f}s, pinhole {sh['timings']['pinhole_ba_s']:.2f}s, S1-S3 {sh['timings']['s3_shared_s']:.2f}s, total {t_prep:.2f}s")
        # verify fresh shared S1-S3 vs EXP-043 stored C1 same seed
        s3chk = {}
        stored43 = r43["members"]["extra_seed_runs"][f"seed{sd}_C1"]
        for cid in (0, 1):
            ck = f"comp{cid}"
            s3 = sh["s3_by_comp"][cid]
            st_nfev = [int(h["nfev"]) for h in s3["stages_s3"]]
            st_status = [int(h["status"]) for h in s3["stages_s3"]]
            exp_nfev = [int(x) for x in stored43["ba"][ck]["nfev_stages"][:3]]
            exp_status = [int(x) for x in stored43["ba"][ck]["status_stages"][:3]]
            s3chk[ck] = {"fresh_nfev": st_nfev, "stored_nfev_s1_s3": exp_nfev, "nfev_ok": st_nfev == exp_nfev,
                         "fresh_status": st_status, "stored_status_s1_s3": exp_status, "status_ok": st_status == exp_status,
                         "ok": bool(st_nfev == exp_nfev and st_status == exp_status)}
            log(f"    [seed{sd} {ck}] S3 prep nfev={st_nfev} status={st_status} V2 loss={s3['wd_s3_v2']['weight_loss_fraction']*100:.4f}% >8px={s3['wd_s3_v2']['n_obs_gt_8px']} guard={s3['rw_v2'].get('n_guard_binding_images')} | vs EXP-043 S1-S3 ok={s3chk[ck]['ok']}")
        # ---- C1 branch ----
        tag_c1 = f"C1_seed{sd}"
        out_sub_c1 = os.path.join(EXP_DIR, SUBMISSION[tag_c1])
        t_c1 = time.perf_counter()
        states_c1, ba_c1, per_comp_c1, t_s4_c1 = M46.solve_branch_with_kinfo_046(sh, "v2", base)
        te = time.perf_counter()
        ev_c1 = M39.evaluate_states_039(base, scene_map, states_c1, nodes_by_comp, tag_c1, out_sub_c1)
        t_eval_c1 = time.perf_counter() - te
        tim_c1 = {"selection_aug_s": sh["timings"]["selection_s"], "pinhole_ba_s": sh["timings"]["pinhole_ba_s"],
                  "s3_shared_s": sh["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4_c1),
                  "s4_branch_s": float(t_s4_c1), "eval_s": float(t_eval_c1),
                  "total_s": float(t_prep + t_s4_c1 + t_eval_c1), "shared_prep_s": t_prep,
                  "s4_per_comp_s": per_comp_c1}
        rec_c1 = M46.build_run_record_046(tag_c1, "holdout_baseline_C1",
                                          f"C1 holdout seed {sd}: V2 base weights, S4 cap4800",
                                          "random_uniform_multiview_2000", sd, "C1_holdout", "v2",
                                          sh, base, pipe, (states_c1, ba_c1), tim_c1,
                                          SUBMISSION[tag_c1], ev_c1["submission_sha256"])
        rec_c1 = M46.finalize_run_record_046(rec_c1, base, pipe, states_c1, ba_c1, ev_c1, out_sub_c1)
        gate_c1 = M45.check_run_gate_045(rec_c1)
        rec_c1["coverage"] = gate_c1["coverage"]["per_component"]
        pcv_c1 = M46.pair_cov_check_046(rec_c1, pipe, base, "random_uniform_multiview_2000", sd)
        rec_c1["coverage"]["pair_coverage"] = pcv_c1
        # explicit gate details
        exp_c1 = {}
        for ck in ("comp0", "comp1"):
            info = rec_c1["ba"][ck]
            ss = strict_all_stages_049(info)
            cov = explicit_c1_coverage_049(info)
            jac = info.get("jacobian_checks") or []
            fd_ok = bool(jac and all(j.get("passed") for j in jac)
                         and max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0) <= 5e-8)
            comb_ok = bool(ss["ok"] and cov["ok"] and gate_c1["components"][ck]["strict_status2_noncap"]
                           and bool(info["ok_ba_converged"]) and bool(info["all_depths_positive_after"])
                           and bool(info["gauge_ok"]) and bool(info["constraints_ok"]) and bool(info["finite_ok"])
                           and fd_ok)
            exp_c1[ck] = {"strict_all_stages": ss, "explicit_coverage": cov,
                          "gate_component": gate_c1["components"][ck], "jacobian_fd_ok": fd_ok,
                          "jacobian_fd_max_rel_err": float(max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0)),
                          "final_s4_nfev": int(info["final_stage_nfev"]), "final_s4_cap": int(info["final_stage_max_nfev"]),
                          "final_s4_status": int(info["final_stage_status"]),
                          "final_s4_success": bool(info["final_stage_success"]),
                          "combined_ok": comb_ok}
        gate_c1_full = bool(all(exp_c1[ck]["combined_ok"] for ck in exp_c1) and gate_c1["run_gate_ok"]
                            and pcv_c1["passed"] and float(rec_c1["metric_summary"]["clusterness_percent"]) >= 100.0 - 1e-9)
        conv_c1 = bool(all(bool(exp_c1[ck]["strict_all_stages"]["ok"]) and bool(exp_c1[ck]["final_s4_success"])
                           and int(exp_c1[ck]["final_s4_status"]) == 2
                           and bool(exp_c1[ck]["gate_component"]["ok_ba_converged"])
                           and bool(exp_c1[ck]["jacobian_fd_ok"]) for ck in ("comp0", "comp1")))
        cov_c1 = bool(all(bool(exp_c1[ck]["explicit_coverage"]["ok"])
                          and bool(gate_c1["coverage"]["per_component"][ck]["ok"]) for ck in ("comp0", "comp1")))
        holdout_recs["C1"][sd] = rec_c1
        holdout_gates[tag_c1] = {"run_gate_ok": gate_c1_full, "m45_gate_ok": bool(gate_c1["run_gate_ok"]),
                                 "convergence_ok": conv_c1, "coverage_ok": cov_c1,
                                 "pair_coverage_ok": bool(pcv_c1["passed"]),
                                 "pair_coverage_detail": pcv_c1, "explicit_components": exp_c1,
                                 "coverage_reasons": gate_c1["coverage"]["reasons"]}
        log(f"  [{tag_c1}] C1 S4 nfev={[rec_c1['ba'][ck]['final_stage_nfev'] for ck in ('comp0','comp1')]} status={[rec_c1['ba'][ck]['final_stage_status'] for ck in ('comp0','comp1')]} | stages nfev c0={[h['nfev'] for h in rec_c1['ba']['comp0']['stages']]} c1={[h['nfev'] for h in rec_c1['ba']['comp1']['stages']]} | gate={gate_c1_full} | EVAL score={rec_c1['metric_summary']['score_percent']:.4f}% mAA={rec_c1['metric_summary']['mAA_percent']:.4f}% A={rec_c1['metric_summary']['A_over_52'][0]}/52 absMed={rec_c1['centers_summary']['abs_median']*1000:.3f}mm absRMS={rec_c1['centers_summary']['abs_rms']*1000:.3f}mm relRMS={rec_c1['centers_summary']['rel_rms']*100:.4f}% rotMed={rec_c1['rotation_global_median_deg']:.4f}deg t_s4={t_s4_c1:.2f}s")
        # verify fresh C1 vs EXP-043 stored
        stored_c1_43 = stored43
        c1_cmp = {"selection": {f"comp{cid}": sel_checks[f"seed{sd}_comp{cid}"]["ok"] for cid in (0, 1)},
                  "s3_stages": {ck: s3chk[ck]["ok"] for ck in ("comp0", "comp1")},
                  "stages_nfev_status": {}, "cost": {}, "metric": {}, "centers": {}, "rotation": {},
                  "per_image_center_max_absdiff": 0.0, "per_image_rot_max_absdiff": 0.0,
                  "submission_sha_equal": bool(rec_c1["submission_sha256"] == stored_c1_43["csv_sha256"]),
                  "stored_csv_verify_passed": bool(stored_c1_43["csv_verify"]["passed"]),
                  "fresh_csv_verify": verify_submission_csv_049(out_sub_c1, base["imc_metric"], base["names"], scene_map)}
        for cid in (0, 1):
            ck = f"comp{cid}"
            now_nfev = [int(h["nfev"]) for h in rec_c1["ba"][ck]["stages"]]
            now_status = [int(h["status"]) for h in rec_c1["ba"][ck]["stages"]]
            st_nfev = [int(x) for x in stored_c1_43["ba"][ck]["nfev_stages"]]
            st_status = [int(x) for x in stored_c1_43["ba"][ck]["status_stages"]]
            c1_cmp["stages_nfev_status"][ck] = {"ok": bool(now_nfev == st_nfev and now_status == st_status),
                                                "now_nfev": now_nfev, "stored_nfev": st_nfev,
                                                "now_status": now_status, "stored_status": st_status}
            now_cost = float(rec_c1["ba"][ck]["cost_final_final_dataset_final_objective"])
            st_cost = float(stored_c1_43["ba"][ck]["cost_final_objective"])
            c1_cmp["cost"][ck] = {"absdiff": abs(now_cost - st_cost), "ok": bool(abs(now_cost - st_cost) < 1e-6),
                                  "now": now_cost, "stored": st_cost}
        st_ev = stored_c1_43["eval"]
        ms = rec_c1["metric_summary"]; cs = rec_c1["centers_summary"]
        c1_cmp["metric"] = {
            "score_absdiff": abs(ms["score_percent"] - float(st_ev["score_percent"])),
            "mAA_absdiff": abs(ms["mAA_percent"] - float(st_ev["mAA_percent"])),
            "clusterness_absdiff": abs(ms["clusterness_percent"] - float(st_ev["clusterness_percent"])),
            "A_equal": bool(list(ms["A_over_52"]) == list(st_ev["A_over_52"])),
            "ok": bool(abs(ms["score_percent"] - float(st_ev["score_percent"])) < 1e-6
                       and abs(ms["mAA_percent"] - float(st_ev["mAA_percent"])) < 1e-6
                       and abs(ms["clusterness_percent"] - float(st_ev["clusterness_percent"])) < 1e-6
                       and list(ms["A_over_52"]) == list(st_ev["A_over_52"]))}
        c1_cmp["centers"] = {
            "abs_median_absdiff": abs(cs["abs_median"] - float(st_ev["abs_median_m"])),
            "abs_rms_absdiff": abs(cs["abs_rms"] - float(st_ev["abs_rms_m"])),
            "rel_median_absdiff": abs(cs["rel_median"] - float(st_ev["rel_median"])),
            "rel_rms_absdiff": abs(cs["rel_rms"] - float(st_ev["rel_rms"])),
            "ok": bool(abs(cs["abs_median"] - float(st_ev["abs_median_m"])) < 1e-7
                       and abs(cs["abs_rms"] - float(st_ev["abs_rms_m"])) < 1e-7
                       and abs(cs["rel_median"] - float(st_ev["rel_median"])) < 1e-8
                       and abs(cs["rel_rms"] - float(st_ev["rel_rms"])) < 1e-8)}
        rot_rm = float(np.sqrt(np.mean([v ** 2 for v in rec_c1["rotation_eval"]["overall_per_scene_aligned"]["per_image"].values()])))
        c1_cmp["rotation"] = {
            "median_absdiff": abs(rec_c1["rotation_global_median_deg"] - float(st_ev["rotation_median_deg"])),
            "rms_absdiff": abs(rot_rm - float(st_ev["rotation_rms_deg"])),
            "ok": bool(abs(rec_c1["rotation_global_median_deg"] - float(st_ev["rotation_median_deg"])) < 1e-4
                       and abs(rot_rm - float(st_ev["rotation_rms_deg"])) < 1e-4)}
        for nm in all_nodes:
            a = rec_c1["centers_eval"]["per_image"][nm]
            b = st_ev["per_image_center"][nm]
            c1_cmp["per_image_center_max_absdiff"] = max(c1_cmp["per_image_center_max_absdiff"], abs(a["abs"] - b["abs"]))
            ra = rec_c1["rotation_eval"]["overall_per_scene_aligned"]["per_image"].get(nm)
            rb = st_ev["per_image_rotation_deg"].get(nm)
            if ra is not None and rb is not None:
                c1_cmp["per_image_rot_max_absdiff"] = max(c1_cmp["per_image_rot_max_absdiff"], abs(ra - rb))
        c1_cmp["per_image_ok"] = bool(c1_cmp["per_image_center_max_absdiff"] < 1e-7 and c1_cmp["per_image_rot_max_absdiff"] < 1e-3)
        c1_cmp["passed"] = bool(all(c1_cmp["selection"].values()) and all(c1_cmp["s3_stages"].values())
                                and all(v["ok"] for v in c1_cmp["stages_nfev_status"].values())
                                and all(v["ok"] for v in c1_cmp["cost"].values())
                                and c1_cmp["metric"]["ok"] and c1_cmp["centers"]["ok"] and c1_cmp["rotation"]["ok"]
                                and c1_cmp["per_image_ok"] and c1_cmp["submission_sha_equal"]
                                and c1_cmp["stored_csv_verify_passed"] and c1_cmp["fresh_csv_verify"]["passed"])
        holdout_c1_compare[f"seed{sd}"] = c1_cmp
        log(f"  [{tag_c1}] vs EXP-043 C1: passed={c1_cmp['passed']} sha_equal={c1_cmp['submission_sha_equal']} stages={all(v['ok'] for v in c1_cmp['stages_nfev_status'].values())} cost={all(v['ok'] for v in c1_cmp['cost'].values())} metric={c1_cmp['metric']['ok']} centers={c1_cmp['centers']['ok']} rot={c1_cmp['rotation']['ok']} per_image={c1_cmp['per_image_ok']} (max center diff {c1_cmp['per_image_center_max_absdiff']:.2e} m, rot {c1_cmp['per_image_rot_max_absdiff']:.2e} deg)")

        # ---- SBW branch from same S3 state ----
        tag_sbw = f"SBW_seed{sd}"
        out_sub_sbw = os.path.join(EXP_DIR, SUBMISSION[tag_sbw])
        t_sbw0 = time.perf_counter()
        states_s, ba_s, per_comp_s, t_s4_sbw = M48.solve_branch_sbw_048(sh, base)
        te = time.perf_counter()
        ev_s = M39.evaluate_states_039(base, scene_map, states_s, nodes_by_comp, tag_sbw, out_sub_sbw)
        t_eval_sbw = time.perf_counter() - te
        tim_sbw = {"selection_aug_s": sh["timings"]["selection_s"], "pinhole_ba_s": sh["timings"]["pinhole_ba_s"],
                   "s3_shared_s": sh["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4_sbw),
                   "s4_branch_s": float(t_s4_sbw), "eval_s": float(t_eval_sbw),
                   "total_s": float(t_prep + t_s4_sbw + t_eval_sbw), "shared_prep_s": t_prep,
                   "s4_per_comp_s": per_comp_s}
        rec_sbw = M48.build_sbw_record_048(tag_sbw, "holdout_variant_SBW",
                                           f"SBW holdout seed {sd}: alpha_i=clip(sqrt(n_ref/W_i),0.5,2), w'=alpha*w_V2, S4 cap4800",
                                           "random_uniform_multiview_2000", sd, sh, base, pipe,
                                           states_s, ba_s, ev_s, tim_sbw, SUBMISSION[tag_sbw])
        rec_sbw = M48.finalize_sbw_record_048(rec_sbw, sh, states_s, ba_s, ev_s, nodes_by_comp)
        pcv_s = M46.pair_cov_check_046(rec_sbw, pipe, base, "random_uniform_multiview_2000", sd)
        gate_s = M48.gate_sbw_048(rec_sbw, pcv_s)
        # explicit gate details / all-stages status=2
        exp_s = {}
        for ck in ("comp0", "comp1"):
            info = rec_sbw["ba"][ck]
            ss = strict_all_stages_049(info)
            jac = info.get("jacobian_checks") or []
            fd_ok = bool(jac and all(j.get("passed") for j in jac)
                         and max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0) <= 5e-8)
            gcomp = gate_s["components"][ck]
            comb_ok = bool(ss["ok"] and gcomp["convergence_ok"] and gcomp["coverage_ok"] and fd_ok
                           and bool(gcomp["strict_status2_noncap"]) and bool(gcomp["ok_ba_converged"]))
            exp_s[ck] = {"strict_all_stages": ss, "gate_component": gcomp,
                         "jacobian_fd_ok": fd_ok,
                         "jacobian_fd_max_rel_err": float(max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0)),
                         "final_s4_nfev": int(info["final_stage_nfev"]), "final_s4_cap": int(info["final_stage_max_nfev"]),
                         "final_s4_status": int(info["final_stage_status"]),
                         "final_s4_success": bool(info["final_stage_success"]),
                         "combined_ok": comb_ok}
        gate_sbw_full = bool(all(exp_s[ck]["combined_ok"] for ck in exp_s) and gate_s["run_gate_ok"]
                             and gate_s["convergence_ok"] and gate_s["coverage_ok"] and pcv_s["passed"]
                             and float(rec_sbw["metric_summary"]["clusterness_percent"]) >= 100.0 - 1e-9)
        holdout_recs["SBW"][sd] = rec_sbw
        holdout_gates[tag_sbw] = {"run_gate_ok": gate_sbw_full, "m48_gate_ok": bool(gate_s["run_gate_ok"]),
                                  "convergence_ok": bool(gate_s["convergence_ok"]), "coverage_ok": bool(gate_s["coverage_ok"]),
                                  "pair_coverage_ok": bool(pcv_s["passed"]), "pair_coverage_detail": pcv_s,
                                  "explicit_components": exp_s, "coverage_reasons": gate_s["coverage"]["reasons"]}
        log(f"  [{tag_sbw}] SBW S4 nfev={[rec_sbw['ba'][ck]['final_stage_nfev'] for ck in ('comp0','comp1')]} status={[rec_sbw['ba'][ck]['final_stage_status'] for ck in ('comp0','comp1')]} | stages nfev c0={[h['nfev'] for h in rec_sbw['ba']['comp0']['stages']]} c1={[h['nfev'] for h in rec_sbw['ba']['comp1']['stages']]} | gate={gate_sbw_full} | EVAL score={rec_sbw['metric_summary']['score_percent']:.4f}% mAA={rec_sbw['metric_summary']['mAA_percent']:.4f}% A={rec_sbw['metric_summary']['A_over_52'][0]}/52 absMed={rec_sbw['centers_summary']['abs_median']*1000:.3f}mm absRMS={rec_sbw['centers_summary']['abs_rms']*1000:.3f}mm relRMS={rec_sbw['centers_summary']['rel_rms']*100:.4f}% rotMed={rec_sbw['rotation_global_median_deg']:.4f}deg t_s4={t_s4_sbw:.2f}s")
        for ck in ("comp0", "comp1"):
            b = rec_sbw["ba"][ck]; meta = b["sbw_diag"]; ast = meta["alpha_stats"]
            log(f"    [SBW_seed{sd} {ck}] alpha min/max/mean={ast['min']:.4f}/{ast['max']:.4f}/{ast['mean']:.4f} up={ast['n_alpha_gt_1']} down={ast['n_alpha_lt_1']} clip_lo/hi={ast['n_clipped_lo_0p5']}/{ast['n_clipped_hi_2p0']} n_ref={meta['n_ref_median_W_base']:.2f} W_base={meta['W_base_total']:.1f}->W_scaled={meta['W_scaled_total']:.1f}")
            log(f"      alpha per cam: " + ", ".join(f"{nm.replace('.png','')}:{v:.3f}" for nm, v in meta["alpha_per_camera"].items()))
            log(f"      scaled w min/max={meta['weight_stats_scaled']['min']:.4f}/{meta['weight_stats_scaled']['max']:.4f} changed>1e-4={meta['n_obs_changed_gt_1e-4']}/{meta['n_obs']} | base frac min={meta['min_base_retained_weight_frac_image']:.5f} scaled frac min={meta['min_scaled_retained_weight_frac_image']:.5f} down cams={[x.replace('.png','') for x in meta['downweighted_cameras_alpha_lt_1']]} | track active base/scaled min={meta['track_activity']['min_base_active_ge_0p5_per_track']}/{meta['track_activity']['min_scaled_active_ge_0p5_per_track']} scaled_pos_min={meta['track_activity']['min_scaled_positive_per_track']} scaled_active_lt2_tracks={meta['track_activity']['n_tracks_scaled_active_lt_2']}")
            log(f"      S4 cost={b['cost_final_final_dataset_final_objective']:.6f} wObsRMS={b['weighted_reproj_after']['obs']['rms_px']:.4f} unwObsRMS={b['reproj_after']['obs']['rms_px']:.4f} k=[{b['k_stats']['min']:+.5f},{b['k_stats']['max']:+.5f}] fr=[{b['f_ratio_stats']['min']:.5f},{b['f_ratio_stats']['max']:.5f}] minDepth={b['min_depth_after']:.4f} FD={exp_s[ck]['jacobian_fd_max_rel_err']:.2e}")
        # paired holdout comparison
        ms_s = rec_sbw["metric_summary"]; ms_c = rec_c1["metric_summary"]
        cs_s = rec_sbw["centers_summary"]; cs_c = rec_c1["centers_summary"]
        holdout_recs["C1"][sd] = rec_c1
        holdout_recs["SBW"][sd] = rec_sbw
        holdout_timings[str(sd)] = {"shared_prep_s": t_prep, "c1_s4_s": float(t_s4_c1), "c1_eval_s": float(t_eval_c1),
                                    "sbw_s4_s": float(t_s4_sbw), "sbw_eval_s": float(t_eval_sbw),
                                    "seed_flow_wall_s": float(time.perf_counter() - t_sd0)}
        timings[f"seed{sd}_sbw_s4_s"] = float(t_s4_sbw)
        timings[f"seed{sd}_c1_s4_s"] = float(t_s4_c1)
        timings[f"seed{sd}_flow_s"] = float(time.perf_counter() - t_sd0)
        log(f"  [seed{sd} PAIR] dScore={ms_s['score_percent']-ms_c['score_percent']:+.4f}pp dA={ms_s['A_over_52'][0]-ms_c['A_over_52'][0]:+d} dmAA={ms_s['mAA_percent']-ms_c['mAA_percent']:+.4f}pp dRelRMS={(cs_s['rel_rms']-cs_c['rel_rms'])*100:+.4f}pp dAbsMed={(cs_s['abs_median']-cs_c['abs_median'])*1000:+.3f}mm dAbsRMS={(cs_s['abs_rms']-cs_c['abs_rms'])*1000:+.3f}mm | seed flow wall={holdout_timings[str(sd)]['seed_flow_wall_s']:.2f}s")

    res["runs"] = {"C1_seed404": holdout_recs["C1"][404], "SBW_seed404": holdout_recs["SBW"][404],
                   "C1_seed505": holdout_recs["C1"][505], "SBW_seed505": holdout_recs["SBW"][505]}
    res["holdout_gates"] = holdout_gates
    res["holdout_c1_vs_exp043"] = holdout_c1_compare
    res["holdout_timings"] = holdout_timings

    # holdout pair summary
    hp = {}
    for sd in HOLDOUT_SEEDS:
        rc = holdout_recs["C1"][sd]; rs = holdout_recs["SBW"][sd]
        mc = rc["metric_summary"]; ms = rs["metric_summary"]
        cc = rc["centers_summary"]; cs = rs["centers_summary"]
        hp[str(sd)] = {
            "C1": {"score_percent": mc["score_percent"], "mAA_percent": mc["mAA_percent"],
                   "clusterness_percent": mc["clusterness_percent"], "A_over_52": list(mc["A_over_52"]),
                   "abs_median": cc["abs_median"], "abs_rms": cc["abs_rms"],
                   "rel_median": cc["rel_median"], "rel_rms": cc["rel_rms"],
                   "rotation_global_median_deg": rc["rotation_global_median_deg"]},
            "SBW": {"score_percent": ms["score_percent"], "mAA_percent": ms["mAA_percent"],
                    "clusterness_percent": ms["clusterness_percent"], "A_over_52": list(ms["A_over_52"]),
                    "abs_median": cs["abs_median"], "abs_rms": cs["abs_rms"],
                    "rel_median": cs["rel_median"], "rel_rms": cs["rel_rms"],
                    "rotation_global_median_deg": rs["rotation_global_median_deg"]},
            "delta": {"score_pp": float(ms["score_percent"] - mc["score_percent"]),
                      "mAA_pp": float(ms["mAA_percent"] - mc["mAA_percent"]),
                      "A_hits": int(ms["A_over_52"][0] - mc["A_over_52"][0]),
                      "abs_median_mm": float((cs["abs_median"] - cc["abs_median"]) * 1000.0),
                      "abs_rms_mm": float((cs["abs_rms"] - cc["abs_rms"]) * 1000.0),
                      "rel_median_pp": float((cs["rel_median"] - cc["rel_median"]) * 100.0),
                      "rel_rms_pp": float((cs["rel_rms"] - cc["rel_rms"]) * 100.0),
                      "rel_rms_ratio": float(cs["rel_rms"] / cc["rel_rms"]),
                      "rotation_median_deg": float(rs["rotation_global_median_deg"] - rc["rotation_global_median_deg"])}}
    hmean_c = {k: float(np.mean([hp[str(sd)]["C1"][k] for sd in HOLDOUT_SEEDS]))
               for k in hp["404"]["C1"].keys() if k != "A_over_52"}
    hmean_s = {k: float(np.mean([hp[str(sd)]["SBW"][k] for sd in HOLDOUT_SEEDS]))
               for k in hp["404"]["SBW"].keys() if k != "A_over_52"}
    hmean_c["A_hits"] = float(np.mean([hp[str(sd)]["C1"]["A_over_52"][0] for sd in HOLDOUT_SEEDS]))
    hmean_s["A_hits"] = float(np.mean([hp[str(sd)]["SBW"]["A_over_52"][0] for sd in HOLDOUT_SEEDS]))
    hp["holdout_mean"] = {"C1": hmean_c, "SBW": hmean_s,
                          "delta": {k: float(hmean_s[k] - hmean_c[k]) for k in hmean_s}}
    res["holdout_pair"] = hp
    log("\n  HOLDOUT PAIR summary (404/505):")
    for sd in HOLDOUT_SEEDS:
        d = hp[str(sd)]
        log(f"    seed{sd}: C1 {d['C1']['score_percent']:.4f}/{d['C1']['mAA_percent']:.4f}/A{d['C1']['A_over_52'][0]} relRMS={d['C1']['rel_rms']*100:.4f}% absMed={d['C1']['abs_median']*1000:.3f}mm | SBW {d['SBW']['score_percent']:.4f}/{d['SBW']['mAA_percent']:.4f}/A{d['SBW']['A_over_52'][0]} relRMS={d['SBW']['rel_rms']*100:.4f}% absMed={d['SBW']['abs_median']*1000:.3f}mm | delta score={d['delta']['score_pp']:+.4f}pp mAA={d['delta']['mAA_pp']:+.4f}pp dA={d['delta']['A_hits']:+d} relRMS={d['delta']['rel_rms_pp']:+.4f}pp relRMS_ratio={d['delta']['rel_rms_ratio']:.4f}")
    log(f"    holdout mean: C1 {hmean_c['score_percent']:.4f}/{hmean_c['mAA_percent']:.4f}/A{hmean_c['A_hits']:.1f} relRMS={hmean_c['rel_rms']*100:.4f}% | SBW {hmean_s['score_percent']:.4f}/{hmean_s['mAA_percent']:.4f}/A{hmean_s['A_hits']:.1f} relRMS={hmean_s['rel_rms']*100:.4f}% | delta score={hmean_s['score_percent']-hmean_c['score_percent']:+.4f}pp mAA={hmean_s['mAA_percent']-hmean_c['mAA_percent']:+.4f}pp relRMS={(hmean_s['rel_rms']-hmean_c['rel_rms'])*100:+.4f}pp")

    # ---------------- 5. 5-seed summary (legacy stored + fresh holdout) ----------------
    log("\n[5] 5-seed paired summary (101/202/303 archived EXP-041 C1 & EXP-048 SBW + fresh 404/505)")
    # build per-seed items
    seed_items = []
    holdout_seed_items = []
    for sd in ALL_SEEDS:
        if sd in LEGACY_SEEDS:
            c1_rec = r41["runs"][f"seed_{sd}_C1"]
            sbw_rec = r48["runs"][f"SBW_seed{sd}"]
            c1_ev = archive_eval[f"C1_seed{sd}"]
            sbw_ev = archive_eval[f"SBW_seed{sd}"]
            c1_metrics = {"score_percent": float(c1_rec["metric_summary"]["score_percent"]),
                          "mAA_percent": float(c1_rec["metric_summary"]["mAA_percent"]),
                          "clusterness_percent": float(c1_rec["metric_summary"]["clusterness_percent"]),
                          "A_over_52": [int(x) for x in c1_rec["metric_summary"]["A_over_52"]],
                          "abs_median": float(c1_rec["centers_summary"]["abs_median"]),
                          "abs_rms": float(c1_rec["centers_summary"]["abs_rms"]),
                          "rel_median": float(c1_rec["centers_summary"]["rel_median"]),
                          "rel_rms": float(c1_rec["centers_summary"]["rel_rms"]),
                          "rotation_global_median_deg": float(c1_rec["rotation_global_median_deg"])}
            sbw_metrics = {"score_percent": float(sbw_rec["metric_summary"]["score_percent"]),
                           "mAA_percent": float(sbw_rec["metric_summary"]["mAA_percent"]),
                           "clusterness_percent": float(sbw_rec["metric_summary"]["clusterness_percent"]),
                           "A_over_52": [int(x) for x in sbw_rec["metric_summary"]["A_over_52"]],
                           "abs_median": float(sbw_rec["centers_summary"]["abs_median"]),
                           "abs_rms": float(sbw_rec["centers_summary"]["abs_rms"]),
                           "rel_median": float(sbw_rec["centers_summary"]["rel_median"]),
                           "rel_rms": float(sbw_rec["centers_summary"]["rel_rms"]),
                           "rotation_global_median_deg": float(sbw_rec["rotation_global_median_deg"])}
            c1_pc = c1_ev["per_camera"]; sbw_pc = sbw_ev["per_camera"]
            source = "archive_verified"
        else:
            c1_rec = holdout_recs["C1"][sd]
            sbw_rec = holdout_recs["SBW"][sd]
            c1_metrics = {"score_percent": float(c1_rec["metric_summary"]["score_percent"]),
                          "mAA_percent": float(c1_rec["metric_summary"]["mAA_percent"]),
                          "clusterness_percent": float(c1_rec["metric_summary"]["clusterness_percent"]),
                          "A_over_52": [int(x) for x in c1_rec["metric_summary"]["A_over_52"]],
                          "abs_median": float(c1_rec["centers_summary"]["abs_median"]),
                          "abs_rms": float(c1_rec["centers_summary"]["abs_rms"]),
                          "rel_median": float(c1_rec["centers_summary"]["rel_median"]),
                          "rel_rms": float(c1_rec["centers_summary"]["rel_rms"]),
                          "rotation_global_median_deg": float(c1_rec["rotation_global_median_deg"])}
            sbw_metrics = {"score_percent": float(sbw_rec["metric_summary"]["score_percent"]),
                           "mAA_percent": float(sbw_rec["metric_summary"]["mAA_percent"]),
                           "clusterness_percent": float(sbw_rec["metric_summary"]["clusterness_percent"]),
                           "A_over_52": [int(x) for x in sbw_rec["metric_summary"]["A_over_52"]],
                           "abs_median": float(sbw_rec["centers_summary"]["abs_median"]),
                           "abs_rms": float(sbw_rec["centers_summary"]["abs_rms"]),
                           "rel_median": float(sbw_rec["centers_summary"]["rel_median"]),
                           "rel_rms": float(sbw_rec["centers_summary"]["rel_rms"]),
                           "rotation_global_median_deg": float(sbw_rec["rotation_global_median_deg"])}
            c1_pc = {nm: {"gt_abs_err_m": float(c1_rec["centers_eval"]["per_image"][nm]["abs"]),
                          "gt_rel_err": float(c1_rec["centers_eval"]["per_image"][nm]["rel"]),
                          "gt_rot_err_deg": float(c1_rec["rotation_eval"]["overall_per_scene_aligned"]["per_image"][nm])}
                     for nm in all_nodes}
            sbw_pc = {nm: {"gt_abs_err_m": float(sbw_rec["per_camera"][nm]["gt_abs_err_m"]),
                           "gt_rel_err": float(sbw_rec["per_camera"][nm]["gt_rel_err"]),
                           "gt_rot_err_deg": float(sbw_rec["per_camera"][nm]["gt_rot_err_deg"])}
                      for nm in all_nodes}
            source = "fresh_paired_holdout"
        item = {"seed": sd, "source": source, "C1": c1_metrics, "SBW": sbw_metrics,
                "C1_per_camera": c1_pc, "SBW_per_camera": sbw_pc,
                "delta": {"score_percent": float(sbw_metrics["score_percent"] - c1_metrics["score_percent"]),
                          "mAA_percent": float(sbw_metrics["mAA_percent"] - c1_metrics["mAA_percent"]),
                          "A_hits": int(sbw_metrics["A_over_52"][0] - c1_metrics["A_over_52"][0]),
                          "abs_median": float(sbw_metrics["abs_median"] - c1_metrics["abs_median"]),
                          "abs_rms": float(sbw_metrics["abs_rms"] - c1_metrics["abs_rms"]),
                          "rel_median": float(sbw_metrics["rel_median"] - c1_metrics["rel_median"]),
                          "rel_rms": float(sbw_metrics["rel_rms"] - c1_metrics["rel_rms"]),
                          "rotation_global_median_deg": float(sbw_metrics["rotation_global_median_deg"] - c1_metrics["rotation_global_median_deg"])}}
        seed_items.append(item)
        if sd in HOLDOUT_SEEDS:
            holdout_seed_items.append(item)
    five = summarize_variant_runs_049(seed_items)
    legacy3 = summarize_variant_runs_049([it for it in seed_items if it["seed"] in LEGACY_SEEDS])
    hold2 = summarize_variant_runs_049(holdout_seed_items)
    res["five_seed"] = {"per_seed": {str(it["seed"]): it for it in seed_items},
                        "all5_summary": five, "legacy3_summary": legacy3, "holdout2_summary": hold2}
    log("  5-seed per-seed table:")
    for it in seed_items:
        d = it["delta"]; b = it["SBW"]; c = it["C1"]
        log(f"    seed{it['seed']} [{it['source']}]: C1 {c['score_percent']:.4f}/{c['mAA_percent']:.4f}/A{c['A_over_52'][0]}/relRMS {c['rel_rms']*100:.4f}% relMed {c['rel_median']*100:.4f}% absMed {c['abs_median']*1000:.3f}mm | SBW {b['score_percent']:.4f}/{b['mAA_percent']:.4f}/A{b['A_over_52'][0]}/relRMS {b['rel_rms']*100:.4f}% relMed {b['rel_median']*100:.4f}% absMed {b['abs_median']*1000:.3f}mm | dScore={d['score_percent']:+.4f}pp dA={d['A_hits']:+d} dmAA={d['mAA_percent']:+.4f}pp dRelRMS={d['rel_rms']*100:+.4f}pp dAbsMed={d['abs_median']*1000:+.3f}mm")
    log("  5-seed means±std (ddof=0):")
    for k, label, scale, unit in [("score_percent", "score %", 1.0, "%"), ("mAA_percent", "mAA %", 1.0, "%"),
                                  ("rel_rms", "relRMS %", 100.0, "%"), ("abs_median", "absMed mm", 1000.0, "mm"),
                                  ("abs_rms", "absRMS mm", 1000.0, "mm"), ("rel_median", "relMed %", 100.0, "%"),
                                  ("rotation_global_median_deg", "rotMed deg", 1.0, "deg")]:
        b = five[k]; c = five["C1"][k]
        log(f"    {label:<12}: SBW {b['mean']*scale:.4f}±{b['std']*scale:.4f} [{b['min']*scale:.4f}..{b['max']*scale:.4f}] | C1 {c['mean']*scale:.4f}±{c['std']*scale:.4f} [{c['min']*scale:.4f}..{c['max']*scale:.4f}] | delta mean {five['delta_mean_of_means'][k]*scale:+.4f}{unit}")
    log(f"    A hits/52   : SBW {five['A_hits_over_52']['mean']:.3f}±{five['A_hits_over_52']['std']:.3f} | C1 {five['C1']['A_hits_over_52']['mean']:.3f}±{five['C1']['A_hits_over_52']['std']:.3f} | delta {five['delta_mean_of_means']['A_hits']:+.3f}")
    log(f"    legacy3 mean (101/202/303): SBW {legacy3['score_percent']['mean']:.4f}/{legacy3['mAA_percent']['mean']:.4f}/relRMS {legacy3['rel_rms']['mean']*100:.4f}% vs C1 {legacy3['C1']['score_percent']['mean']:.4f}/{legacy3['C1']['mAA_percent']['mean']:.4f}/{legacy3['C1']['rel_rms']['mean']*100:.4f}%")
    log(f"    holdout2 mean (404/505):    SBW {hold2['score_percent']['mean']:.4f}/{hold2['mAA_percent']['mean']:.4f}/relRMS {hold2['rel_rms']['mean']*100:.4f}% vs C1 {hold2['C1']['score_percent']['mean']:.4f}/{hold2['C1']['mAA_percent']['mean']:.4f}/{hold2['C1']['rel_rms']['mean']*100:.4f}%")

    # ---------------- 6. low-support groups + per-camera 5-seed table + 5-seed spread ----------------
    log("\n[6] Low-support dynamic groups (GT-free) + per-camera 5-seed errors + 5-seed cross-solution spread (common ref = EXP-041 C1 det)")
    low_support = {"per_run": {}, "per_component_det": {}, "per_component_holdout": {}}
    for key in ["det"] + [str(sd) for sd in ALL_SEEDS]:
        low_support["per_run"][key] = {}
        for cid in (0, 1):
            targets, info = M48.low_support_from_obs(sel_obs_counts[key][cid], nodes_by_comp[cid])
            low_support["per_run"][key][f"comp{cid}"] = {
                "targets": targets, "targets_short": [x.replace(".png", "") for x in targets],
                "q1": info["q1"], "median": info["median"], "obs": info["obs"]}
    det_targets = sorted([nm for cid in (0, 1) for nm in low_support["per_run"]["det"][f"comp{cid}"]["targets"]])
    union_targets = sorted(set(nm for key in [str(sd) for sd in ALL_SEEDS] for cid in (0, 1)
                               for nm in low_support["per_run"][key][f"comp{cid}"]["targets"]))
    identical_across_5 = bool(all(set(low_support["per_run"][str(sd)][f"comp{cid}"]["targets"]) ==
                                  set(low_support["per_run"]["det"][f"comp{cid}"]["targets"])
                                  for sd in ALL_SEEDS for cid in (0, 1)))
    low_support["det_target_group"] = det_targets
    low_support["primary_target_group"] = union_targets
    low_support["identical_across_5seeds"] = identical_across_5
    low_support["per_component_det"] = low_support["per_run"]["det"]
    for sd in HOLDOUT_SEEDS:
        low_support["per_component_holdout"][f"seed{sd}"] = low_support["per_run"][str(sd)]
    log(f"  dynamic obs<=Q1 targets: det comp0={low_support['per_run']['det']['comp0']['targets_short']} (Q1={low_support['per_run']['det']['comp0']['q1']:.1f}) comp1={low_support['per_run']['det']['comp1']['targets_short']} (Q1={low_support['per_run']['det']['comp1']['q1']:.1f}) | identical_across_5seeds={identical_across_5}")
    for key in [str(sd) for sd in ALL_SEEDS]:
        log(f"    seed{key}: comp0={low_support['per_run'][key]['comp0']['targets_short']} (Q1={low_support['per_run'][key]['comp0']['q1']:.1f}) comp1={low_support['per_run'][key]['comp1']['targets_short']} (Q1={low_support['per_run'][key]['comp1']['q1']:.1f})")
    log(f"  primary 5-seed target union ({len(union_targets)} cams): {[x.replace('.png','') for x in union_targets]} | det target ({len(det_targets)}): {[x.replace('.png','') for x in det_targets]}")

    # poses from CSVs for all 5 seeds per config
    c1_5_poses = {}
    sbw_5_poses = {}
    for sd in ALL_SEEDS:
        if sd in LEGACY_SEEDS:
            c1_csv = os.path.join(EXP_DIR, f"EXP-041_submission_seed{sd}_C1.csv")
            sbw_csv = os.path.join(EXP_DIR, f"EXP-048_submission_SBW_seed{sd}.csv")
        else:
            c1_csv = os.path.join(EXP_DIR, SUBMISSION[f"C1_seed{sd}"])
            sbw_csv = os.path.join(EXP_DIR, SUBMISSION[f"SBW_seed{sd}"])
        cc, cr = read_poses_from_csv_049(c1_csv, base["imc_metric"], valid_names)
        sc, sr = read_poses_from_csv_049(sbw_csv, base["imc_metric"], valid_names)
        c1_5_poses[sd] = {nm: {"c": cc[nm], "R": cr[nm]} for nm in cc}
        sbw_5_poses[sd] = {nm: {"c": sc[nm], "R": sr[nm]} for nm in sc}
    # common reference = C1 det poses from stored CSV (already loaded), scale = C1 det scene scale
    c1_5_list = [c1_5_poses[sd] for sd in ALL_SEEDS]
    sbw_5_list = [sbw_5_poses[sd] for sd in ALL_SEEDS]
    c1_spread5, _ = M44.cross_solution_spread(c1_5_list, c1_det_poses, nodes_by_comp, c1_det_scale)
    sbw_spread5, _ = M44.cross_solution_spread(sbw_5_list, c1_det_poses, nodes_by_comp, c1_det_scale)
    # per-camera 5-seed table
    per_cam5 = {}
    for nm in all_nodes:
        cid = int([c for c in (0, 1) if nm in nodes_by_comp[c]][0])
        entry = {"component": cid,
                 "in_primary_target_group": bool(nm in union_targets),
                 "in_det_target_group": bool(nm in det_targets),
                 "obs_per_seed": {str(sd): int(sel_obs_counts[str(sd)][cid][nm]) for sd in ALL_SEEDS},
                 "low_support_per_run": {str(sd): bool(nm in low_support["per_run"][str(sd)][f"comp{cid}"]["targets"]) for sd in ALL_SEEDS},
                 "C1": {}, "SBW": {}, "ratio_sbw_over_c1": {}}
        c1_abs = []; c1_rel = []; c1_rot = []
        s_abs = []; s_rel = []; s_rot = []
        for it in seed_items:
            sd = it["seed"]
            a = it["C1_per_camera"][nm]; b = it["SBW_per_camera"][nm]
            entry["C1"][str(sd)] = {"abs_mm": float(a["gt_abs_err_m"] * 1000.0),
                                    "rel_pct": float(a["gt_rel_err"] * 100.0),
                                    "rot_deg": (None if a["gt_rot_err_deg"] is None else float(a["gt_rot_err_deg"]))}
            entry["SBW"][str(sd)] = {"abs_mm": float(b["gt_abs_err_m"] * 1000.0),
                                     "rel_pct": float(b["gt_rel_err"] * 100.0),
                                     "rot_deg": (None if b["gt_rot_err_deg"] is None else float(b["gt_rot_err_deg"]))}
            c1_abs.append(a["gt_abs_err_m"] * 1000.0); c1_rel.append(a["gt_rel_err"] * 100.0); c1_rot.append(a["gt_rot_err_deg"])
            s_abs.append(b["gt_abs_err_m"] * 1000.0); s_rel.append(b["gt_rel_err"] * 100.0); s_rot.append(b["gt_rot_err_deg"])
        entry["C1"]["mean_abs_mm_5runs"] = float(np.mean(c1_abs)); entry["C1"]["mean_rel_pct_5runs"] = float(np.mean(c1_rel))
        entry["C1"]["mean_rot_deg_5runs"] = float(np.mean(c1_rot))
        entry["SBW"]["mean_abs_mm_5runs"] = float(np.mean(s_abs)); entry["SBW"]["mean_rel_pct_5runs"] = float(np.mean(s_rel))
        entry["SBW"]["mean_rot_deg_5runs"] = float(np.mean(s_rot))
        entry["C1"]["spread_center_rms_mm"] = float(c1_spread5[nm]["center_spread_rms_m"] * 1000.0)
        entry["C1"]["spread_center_rel_pct"] = float(c1_spread5[nm]["center_spread_rel_rms"] * 100.0)
        entry["C1"]["spread_rot_rms_deg"] = float(c1_spread5[nm]["rot_spread_rms_deg"])
        entry["SBW"]["spread_center_rms_mm"] = float(sbw_spread5[nm]["center_spread_rms_m"] * 1000.0)
        entry["SBW"]["spread_center_rel_pct"] = float(sbw_spread5[nm]["center_spread_rel_rms"] * 100.0)
        entry["SBW"]["spread_rot_rms_deg"] = float(sbw_spread5[nm]["rot_spread_rms_deg"])
        entry["ratio_sbw_over_c1"] = {
            "spread_center_rel": float(entry["SBW"]["spread_center_rel_pct"] / entry["C1"]["spread_center_rel_pct"]),
            "spread_center_mm": float(entry["SBW"]["spread_center_rms_mm"] / entry["C1"]["spread_center_rms_mm"]),
            "spread_rot": float(entry["SBW"]["spread_rot_rms_deg"] / entry["C1"]["spread_rot_rms_deg"]),
            "mean_gt_abs_5runs": float(entry["SBW"]["mean_abs_mm_5runs"] / entry["C1"]["mean_abs_mm_5runs"]),
            "mean_gt_rel_5runs": float(entry["SBW"]["mean_rel_pct_5runs"] / entry["C1"]["mean_rel_pct_5runs"]),
            "mean_gt_rot_5runs": float(entry["SBW"]["mean_rot_deg_5runs"] / entry["C1"]["mean_rot_deg_5runs"])}
        per_cam5[nm] = entry
    res["per_camera_5seed_table"] = per_cam5

    def _agg_group(names, label):
        if not names:
            return {"group_name": label, "n_cameras": 0, "cameras": []}
        def m(path): return float(np.mean([per_cam5[nm][path[0]][path[1]] for nm in names]))
        sbw_rel = m(("SBW", "spread_center_rel_pct")); c1_rel = m(("C1", "spread_center_rel_pct"))
        sbw_mm = m(("SBW", "spread_center_rms_mm")); c1_mm = m(("C1", "spread_center_rms_mm"))
        sbw_rot = m(("SBW", "spread_rot_rms_deg")); c1_rot = m(("C1", "spread_rot_rms_deg"))
        sbw_gt = m(("SBW", "mean_abs_mm_5runs")); c1_gt = m(("C1", "mean_abs_mm_5runs"))
        sbw_gtr = m(("SBW", "mean_rel_pct_5runs")); c1_gtr = m(("C1", "mean_rel_pct_5runs"))
        a = {"group_name": label, "n_cameras": len(names), "cameras": list(names),
             "cameras_short": [x.replace(".png", "") for x in names],
             "sbw_mean_spread_rel_pct": sbw_rel, "c1_mean_spread_rel_pct": c1_rel,
             "spread_rel_ratio": float(sbw_rel / c1_rel),
             "sbw_mean_spread_center_rms_mm": sbw_mm, "c1_mean_spread_center_rms_mm": c1_mm,
             "spread_mm_ratio": float(sbw_mm / c1_mm),
             "sbw_mean_spread_rot_deg": sbw_rot, "c1_mean_spread_rot_deg": c1_rot,
             "spread_rot_ratio": float(sbw_rot / c1_rot),
             "sbw_mean_gt_abs_mm_5runs": sbw_gt, "c1_mean_gt_abs_mm_5runs": c1_gt,
             "gt_abs_ratio": float(sbw_gt / c1_gt),
             "sbw_mean_gt_rel_pct_5runs": sbw_gtr, "c1_mean_gt_rel_pct_5runs": c1_gtr,
             "gt_rel_ratio": float(sbw_gtr / c1_gtr),
             "n_cameras_spread_rel_improved": int(sum(1 for nm in names if per_cam5[nm]["ratio_sbw_over_c1"]["spread_center_rel"] < 1.0)),
             "n_cameras_gt_abs_improved": int(sum(1 for nm in names if per_cam5[nm]["ratio_sbw_over_c1"]["mean_gt_abs_5runs"] < 1.0))}
        a["min_of_three_ratios"] = float(min(a["spread_rel_ratio"], a["spread_mm_ratio"], a["gt_abs_ratio"]))
        a["any_ratio_le_0.90"] = bool(a["min_of_three_ratios"] <= 0.90 + 1e-12)
        return a

    non_target = [nm for nm in all_nodes if nm not in union_targets]
    det_non_target = [nm for nm in all_nodes if nm not in det_targets]
    groups_agg = {
        "primary_target_group": _agg_group(union_targets, "primary_target_group"),
        "det_target_group": _agg_group(det_targets, "det_target_group"),
        "non_target_group": _agg_group(non_target, "non_target_group"),
        "all_19_cameras": _agg_group(all_nodes, "all_19_cameras"),
    }
    low_support["groups_5seed"] = groups_agg
    res["low_support"] = low_support
    res["spread"] = {
        "definition": "5-seed spread: seeds 101/202/303 (verified stored C1 EXP-041 / SBW EXP-048) + 404/505 (fresh EXP-049), aligned per component via Umeyama Sim(3) to common GT-free reference = stored EXP-041 C1 deterministic poses; scale_ref = EXP-041 C1 det scene RMS radius; GT-free; rotation spread RMS geodesic from first solution (seed101) within each aligned 5-solution set",
        "reference": "EXP-041 C1 deterministic CSV poses", "reference_scene_scales_m": {str(k): float(v) for k, v in c1_det_scale.items()},
        "c1_5seed_per_camera": {nm: {"center_spread_rms_mm": float(c1_spread5[nm]["center_spread_rms_m"] * 1000.0),
                                     "center_spread_rel_pct": float(c1_spread5[nm]["center_spread_rel_rms"] * 100.0),
                                     "rot_spread_rms_deg": float(c1_spread5[nm]["rot_spread_rms_deg"]),
                                     "component": int(c1_spread5[nm]["component"])} for nm in all_nodes},
        "sbw_5seed_per_camera": {nm: {"center_spread_rms_mm": float(sbw_spread5[nm]["center_spread_rms_m"] * 1000.0),
                                      "center_spread_rel_pct": float(sbw_spread5[nm]["center_spread_rel_rms"] * 100.0),
                                      "rot_spread_rms_deg": float(sbw_spread5[nm]["rot_spread_rms_deg"]),
                                      "component": int(sbw_spread5[nm]["component"])} for nm in all_nodes},
        "groups_5seed": groups_agg,
    }
    for g in ("primary_target_group", "det_target_group", "non_target_group", "all_19_cameras"):
        a = groups_agg[g]
        log(f"  GROUP {g} ({a['n_cameras']} cams): spread_rel SBW {a['sbw_mean_spread_rel_pct']:.4f}% vs C1 {a['c1_mean_spread_rel_pct']:.4f}% (ratio {a['spread_rel_ratio']:.3f}) | spread_mm {a['sbw_mean_spread_center_rms_mm']:.3f}/{a['c1_mean_spread_center_rms_mm']:.3f}mm (ratio {a['spread_mm_ratio']:.3f}) | rot {a['sbw_mean_spread_rot_deg']:.4f}/{a['c1_mean_spread_rot_deg']:.4f}deg (ratio {a['spread_rot_ratio']:.3f}) | 5-run GTabs {a['sbw_mean_gt_abs_mm_5runs']:.2f}/{a['c1_mean_gt_abs_mm_5runs']:.2f}mm (ratio {a['gt_abs_ratio']:.3f}) | spread_rel improved cams {a['n_cameras_spread_rel_improved']}/{a['n_cameras']} | GTabs improved {a['n_cameras_gt_abs_improved']}/{a['n_cameras']} | min3={a['min_of_three_ratios']:.3f} any<=0.90={a['any_ratio_le_0.90']}")

    # ---------------- 7. Horn hit differences (eval-only, per-seed) ----------------
    horn_detail = {}
    for it in seed_items:
        sd = it["seed"]
        if sd in LEGACY_SEEDS:
            c1_rec = r41["runs"][f"seed_{sd}_C1"]; sbw_rec = r48["runs"][f"SBW_seed{sd}"]
        else:
            c1_rec = holdout_recs["C1"][sd]; sbw_rec = holdout_recs["SBW"][sd]
        ms_c = c1_rec["metric_summary"]; ms_s = sbw_rec["metric_summary"]
        per_scene = {}
        for sc in sorted(set(list(ms_c["per_gt_scene"].keys()) + list(ms_s["per_gt_scene"].keys()))):
            hc = ms_c["per_gt_scene"].get(sc, {}).get("hits_by_threshold", {})
            hs = ms_s["per_gt_scene"].get(sc, {}).get("hits_by_threshold", {})
            ths = sorted(set(list(hc.keys()) + list(hs.keys())), key=float)
            diffs = {}
            for th in ths:
                a = int(hc.get(th, 0)); b = int(hs.get(th, 0))
                if a != b:
                    diffs[th] = {"c1_hits": a, "sbw_hits": b, "delta": b - a}
            per_scene[sc] = {"c1_A": int(ms_c["per_gt_scene"][sc]["hits_beyond_to_dec"]),
                             "sbw_A": int(ms_s["per_gt_scene"][sc]["hits_beyond_to_dec"]),
                             "c1_mAA_percent": float(ms_c["per_gt_scene"][sc]["mAA"] * 100.0),
                             "sbw_mAA_percent": float(ms_s["per_gt_scene"][sc]["mAA"] * 100.0),
                             "changed_thresholds": diffs}
        horn_detail[str(sd)] = {"delta_A_hits": int(ms_s["A_over_52"][0] - ms_c["A_over_52"][0]),
                                "delta_score_pp": float(ms_s["score_percent"] - ms_c["score_percent"]),
                                "delta_mAA_pp": float(ms_s["mAA_percent"] - ms_c["mAA_percent"]),
                                "per_scene": per_scene,
                                "note": "Per EXP-047, +/-1 beyond-hit changes (1.9231pp) often arise from Horn RANSAC triplet/model-selection threshold crossings under sub-millimetre pose perturbations; continuous errors are primary."}
    res["horn_hit_detail"] = horn_detail
    log("\n[7] Horn hit differences (eval-only):")
    for sd in ALL_SEEDS:
        hd = horn_detail[str(sd)]
        changed = {sc: v["changed_thresholds"] for sc, v in hd["per_scene"].items() if v["changed_thresholds"]}
        log(f"    seed{sd}: dA={hd['delta_A_hits']:+d} dScore={hd['delta_score_pp']:+.4f}pp dmAA={hd['delta_mAA_pp']:+.4f}pp changed={changed if changed else 'none'}")

    # ---------------- 8. criteria / verdict (frozen prereg rules) ----------------
    log("\n[8] Pre-registered criteria / verdict")
    all_stored_ok = bool(archive_all_ok)
    holdout_c1_repro_ok = bool(all(v["passed"] for v in holdout_c1_compare.values()))
    all_fresh_fd_ok = True
    fresh_fd_max = 0.0
    for sd in HOLDOUT_SEEDS:
        for cfg in ("C1", "SBW"):
            rec = holdout_recs[cfg][sd]
            for ck in ("comp0", "comp1"):
                jac = rec["ba"][ck].get("jacobian_checks") or []
                ok = bool(jac and all(j.get("passed") for j in jac)
                          and max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0) <= 5e-8)
                all_fresh_fd_ok = all_fresh_fd_ok and ok
                fresh_fd_max = max(fresh_fd_max, float(max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0)))
    sanity_repro_ok = bool(static_ok and flow_repro_ok and all_sel_ok and all_stored_ok
                           and holdout_c1_repro_ok and all_fresh_fd_ok)
    holdout_runs_gate_all_ok = bool(all(holdout_gates[t]["run_gate_ok"] for t in holdout_gates))
    holdout_gate_all_ok = bool(sanity_repro_ok and holdout_runs_gate_all_ok)
    # holdout continuous / collapse
    holdout_relrms_both_better = bool(all(hp[str(sd)]["SBW"]["rel_rms"] < hp[str(sd)]["C1"]["rel_rms"] - 1e-12 for sd in HOLDOUT_SEEDS))
    holdout_relrms_no_worse_both = bool(all(hp[str(sd)]["SBW"]["rel_rms"] <= hp[str(sd)]["C1"]["rel_rms"] + 1e-12 for sd in HOLDOUT_SEEDS))
    holdout_mean_c_rel = float(np.mean([hp[str(sd)]["C1"]["rel_rms"] for sd in HOLDOUT_SEEDS]))
    holdout_mean_s_rel = float(np.mean([hp[str(sd)]["SBW"]["rel_rms"] for sd in HOLDOUT_SEEDS]))
    holdout_relrms_avg_imp_no_worse = bool(holdout_relrms_no_worse_both
                                           and (holdout_mean_c_rel - holdout_mean_s_rel) >= 5e-5
                                           and holdout_mean_s_rel <= 0.99 * holdout_mean_c_rel)
    holdout_center_ok = bool(holdout_relrms_both_better or holdout_relrms_avg_imp_no_worse)
    holdout_no_collapse_2hits = bool(all(hp[str(sd)]["delta"]["A_hits"] >= -1 for sd in HOLDOUT_SEEDS))
    holdout_any_collapse_2hits = bool(any(hp[str(sd)]["delta"]["A_hits"] <= -2 for sd in HOLDOUT_SEEDS))
    holdout_center_materially_worse = bool((holdout_mean_s_rel > 1.02 * holdout_mean_c_rel)
                                           or any(hp[str(sd)]["SBW"]["rel_rms"] > 1.05 * hp[str(sd)]["C1"]["rel_rms"] for sd in HOLDOUT_SEEDS))
    # 5-seed criteria
    m5_s_score = float(five["score_percent"]["mean"]); m5_c_score = float(five["C1"]["score_percent"]["mean"])
    m5_s_maa = float(five["mAA_percent"]["mean"]); m5_c_maa = float(five["C1"]["mAA_percent"]["mean"])
    m5_s_rel = float(five["rel_rms"]["mean"]); m5_c_rel = float(five["C1"]["rel_rms"]["mean"])
    m5_s_abs = float(five["abs_rms"]["mean"]); m5_c_abs = float(five["C1"]["abs_rms"]["mean"])
    five_rel_better = bool(m5_s_rel < m5_c_rel - 1e-12)
    five_score_strict = bool(m5_s_score > m5_c_score + 1e-9)
    five_maa_strict = bool(m5_s_maa > m5_c_maa + 1e-9)
    five_metric_not_worse = bool(m5_s_score >= m5_c_score - 1e-9 and m5_s_maa >= m5_c_maa - 1e-9)
    per_seed_deltaA = {str(it["seed"]): int(it["delta"]["A_hits"]) for it in seed_items}
    no_seed_collapse_5 = bool(all(v >= -1 for v in per_seed_deltaA.values()))
    any_seed_collapse_5 = bool(any(v <= -2 for v in per_seed_deltaA.values()))
    five_materially_worse = bool((m5_s_score < m5_c_score - STEP_PP - 1e-9)
                                 or (m5_s_maa < m5_c_maa - STEP_PP - 1e-9)
                                 or (m5_s_rel > 1.02 * m5_c_rel and (m5_s_score < m5_c_score - 1e-9 or m5_s_maa < m5_c_maa - 1e-9)))
    strong_positive = bool(sanity_repro_ok and holdout_gate_all_ok and holdout_center_ok
                           and holdout_no_collapse_2hits and five_rel_better
                           and five_score_strict and five_maa_strict and no_seed_collapse_5)
    negative = bool((not sanity_repro_ok) or (not holdout_gate_all_ok) or holdout_any_collapse_2hits
                    or holdout_center_materially_worse or five_materially_worse)
    partial_positive = bool(sanity_repro_ok and holdout_gate_all_ok and five_rel_better
                            and five_metric_not_worse and (not strong_positive) and (not negative))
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
        "archive_stored_verification_all_ok": bool(all_stored_ok),
        "holdout_c1_repro_exp043_all_ok": bool(holdout_c1_repro_ok),
        "all_fresh_jacobian_fd_ok": bool(all_fresh_fd_ok),
        "fresh_jacobian_fd_max_rel_err": float(fresh_fd_max),
        "sanity_repro_ok": bool(sanity_repro_ok),
        "holdout_gates": {t: {"run_gate_ok": bool(g["run_gate_ok"]),
                              "convergence_ok": bool(g["convergence_ok"]),
                              "coverage_ok": bool(g["coverage_ok"]),
                              "pair_coverage_ok": bool(g["pair_coverage_ok"]),
                              "coverage_reasons": g["coverage_reasons"]}
                          for t, g in holdout_gates.items()},
        "holdout_runs_gate_all_ok": bool(holdout_runs_gate_all_ok),
        "holdout_gate_all_ok": bool(holdout_gate_all_ok),
        "holdout_relrms_both_better": bool(holdout_relrms_both_better),
        "holdout_relrms_no_worse_both": bool(holdout_relrms_no_worse_both),
        "holdout_mean_c1_rel_rms": holdout_mean_c_rel, "holdout_mean_sbw_rel_rms": holdout_mean_s_rel,
        "holdout_relrms_ratio": float(holdout_mean_s_rel / holdout_mean_c_rel),
        "holdout_relrms_avg_improved_no_worse": bool(holdout_relrms_avg_imp_no_worse),
        "holdout_center_ok": bool(holdout_center_ok),
        "holdout_no_collapse_2hits": bool(holdout_no_collapse_2hits),
        "holdout_any_collapse_2hits": bool(holdout_any_collapse_2hits),
        "holdout_center_materially_worse": bool(holdout_center_materially_worse),
        "five_seed_mean_score_SBW": m5_s_score, "five_seed_mean_score_C1": m5_c_score,
        "five_seed_mean_mAA_SBW": m5_s_maa, "five_seed_mean_mAA_C1": m5_c_maa,
        "five_seed_mean_relRMS_SBW": m5_s_rel, "five_seed_mean_relRMS_C1": m5_c_rel,
        "five_seed_mean_absRMS_SBW": m5_s_abs, "five_seed_mean_absRMS_C1": m5_c_abs,
        "five_seed_mean_relrms_strictly_better": bool(five_rel_better),
        "five_seed_mean_score_strictly_gt_C1": bool(five_score_strict),
        "five_seed_mean_mAA_strictly_gt_C1": bool(five_maa_strict),
        "five_seed_metric_mean_not_worse": bool(five_metric_not_worse),
        "per_seed_delta_A_5seeds": per_seed_deltaA,
        "no_seed_collapse_2hits_5seed": bool(no_seed_collapse_5),
        "any_seed_collapse_2hits_5seed": bool(any_seed_collapse_5),
        "five_seed_mean_materially_worse": bool(five_materially_worse),
        "strong_positive": bool(strong_positive), "partial_positive": bool(partial_positive),
        "negative": bool(negative), "overall_verdict": verdict, "classification": verdict,
        "best_configuration_note": ("SBW becomes deterministic main candidate only if strong_positive=True; otherwise "
                                    "EXP-041 C1_v2_budget4800 remains best deterministic main configuration."),
        "no_posthoc_tuning": True,
    }
    res["criteria"] = criteria
    log(f"  sanity: static={static_ok} flow={flow_repro_ok} sel={all_sel_ok} archive={all_stored_ok} holdoutC1repro={holdout_c1_repro_ok} freshFD={all_fresh_fd_ok} (max {fresh_fd_max:.2e}) -> sanity_repro_ok={sanity_repro_ok}")
    log(f"  holdout gates: " + "; ".join(f"{t}:gate={g['run_gate_ok']},conv={g['convergence_ok']},cov={g['coverage_ok']},pair={g['pair_coverage_ok']}" for t, g in holdout_gates.items()) + f" -> holdout_gate_all_ok={holdout_gate_all_ok}")
    log(f"  holdout center: both_better={holdout_relrms_both_better} no_worse_both={holdout_relrms_no_worse_both} avg_imp_no_worse={holdout_relrms_avg_imp_no_worse} mean_ratio={holdout_mean_s_rel/holdout_mean_c_rel:.4f} -> center_ok={holdout_center_ok} | no_collapse_2hits={holdout_no_collapse_2hits} any_collapse={holdout_any_collapse_2hits}")
    log(f"  5-seed: mean score SBW {m5_s_score:.4f}% vs C1 {m5_c_score:.4f}% (strict> {five_score_strict}) | mAA {m5_s_maa:.4f}% vs {m5_c_maa:.4f}% (strict> {five_maa_strict}) | relRMS {m5_s_rel*100:.4f}% vs {m5_c_rel*100:.4f}% (< {five_rel_better}) | per-seed dA {per_seed_deltaA} no_collapse={no_seed_collapse_5}")
    log(f"  negative flags: sanity_fail={not sanity_repro_ok} gate_fail={not holdout_gate_all_ok} holdout_collapse={holdout_any_collapse_2hits} holdout_center_worse={holdout_center_materially_worse} five_mean_worse={five_materially_worse}")
    log(f"  VERDICT: strong_positive={strong_positive} partial_positive={partial_positive} negative={negative} -> overall_verdict={verdict}")

    res["comparisons"] = {
        "C1_det_ref": C1_DET_REF, "C1_3seed_ref": C1_3SEED_REF, "SBW_3seed_ref": SBW_3SEED_REF,
        "C1_5seed_summary": five["C1"], "SBW_5seed_summary": five,
        "legacy3_summary": legacy3, "holdout2_summary": hold2,
        "EXP043_holdout_C1_ref": prereg["reference_constants"]["EXP-043_holdout_C1_ref"],
        "COLMAP_pinhole": COLMAP_PINHOLE_REF, "COLMAP_simple_radial": COLMAP_RADIAL_REF,
        "SBW_5seed_gap_to_colmap_radial_pp": [float(COLMAP_RADIAL_REF["score_percent"] - m5_s_score),
                                             float(COLMAP_RADIAL_REF["mAA_percent"] - m5_s_maa)],
        "C1_5seed_gap_to_colmap_radial_pp": [float(COLMAP_RADIAL_REF["score_percent"] - m5_c_score),
                                            float(COLMAP_RADIAL_REF["mAA_percent"] - m5_c_maa)],
    }

    # ---------------- 9. summary CSV (fresh holdout runs) ----------------
    csv_rows = []
    for tag in ("C1_seed404", "SBW_seed404", "C1_seed505", "SBW_seed505"):
        rec = res["runs"][tag]
        gate = holdout_gates[tag]
        is_sbw = tag.startswith("SBW")
        pcv_ok = bool(gate["pair_coverage_ok"])
        row = M48.compact_row_048(rec, bool(gate["run_gate_ok"]), pcv_ok, is_sbw)
        csv_rows.append(row)
        res["run_compact"][tag] = row
    M48.write_summary_csv_048(OUT_SUMMARY_CSV, csv_rows)
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)
    log(f"\n[9] Summary CSV written: {os.path.basename(OUT_SUMMARY_CSV)} ({len(csv_rows)} rows)")

    # ---------------- 10. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-049_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
                        "note": "Protected source/data/learning files (including EXPERIMENT_LOG.md, untouched by script), EXP-033..048 artifacts, EXP-049_preregistration.json and script are read-only checked; EXP-049 outputs are excluded (log appended after script by session)."}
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
    log("\n[11] Done. Results JSON: work/experiments/EXP-049_results.json")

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
