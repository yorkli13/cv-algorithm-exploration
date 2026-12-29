#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-058: Radial-K-Reinit SBW-2000 (ETs).
Frozen preregistration: EXP-058_preregistration.json (must exist BEFORE this script runs).

Hypothesis: the deterministic SBW_det radial BA solution provides per-image radial intrinsics (f_final, k).
Using those intrinsics (SIMPLE_RADIAL K, GT-free) to re-estimate two-view relative pose (Stage A),
rotation averaging (Stage B) and translation averaging (Stage C) gives a better global rotation /
center initialization than the primary pinhole K. Then the EXACT SBW-2000 pipeline (same conflict-aware
tracks / DLT triangulation with primary K / top-2000 or random-2000 sampling / pinhole jointR init /
S1 60, S2 150, S3 1500, V2 weights, SBW alpha, weighted S4 cap 4800, sqc per-image f+k, soft_l1 4px,
trf x_scale='jac') is rerun deterministically + seeds 101/202/303/404/505 from the new initialization.

Only change vs SBW-2000: Stage A/B (and resulting TA center init) use the GT-free radial K derived from
archived SBW_det; TA/tracks/BA init still use the original primary pinhole K (unchanged downstream model).
No threshold/budget grid, no metric-based selection, no Kaggle submission.

Read-only reuse: EXP-056 module (which loads EXP-048/046/045/044/041/040/039/038/037/035/034/033),
ETs featureout, archived EXP-033..057 results/CSV. Writes only EXP-058_* and EXP-058_tmp (cleaned).
Pure CPU 4 threads, no GPU.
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-058_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E56_PATH = os.path.join(EXP_DIR, "EXP-056_consensus_init_sbw_ba.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E48_JSON_PATH = os.path.join(EXP_DIR, "EXP-048_results.json")
E49_JSON_PATH = os.path.join(EXP_DIR, "EXP-049_results.json")
E51_JSON_PATH = os.path.join(EXP_DIR, "EXP-051_results.json")
E56_JSON_PATH = os.path.join(EXP_DIR, "EXP-056_results.json")
E57_JSON_PATH = os.path.join(EXP_DIR, "EXP-057_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-058_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-058_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-058_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-058_runs_summary.csv")

SUBS = {"det": "EXP-058_submission_RadialKReinit_det.csv"}
for _sd in (101, 202, 303, 404, 505):
    SUBS[str(_sd)] = f"EXP-058_submission_RadialKReinit_seed{_sd}.csv"

# ---------------------------------------------------------------------------
# Load EXP-056 module read-only and redirect all temp dirs to EXP-058_tmp
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("exp056_ref_for_exp058", E56_PATH)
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

SEEDS5 = [101, 202, 303, 404, 505]
PRIMARY_CFG = dict(M46.PRIMARY_CFG)
S4_CAP = 4800
FD_TOL = 5e-8
STAGE_S4_NAME = M48.STAGE_S4_NAME
LOW_SUPPORT_6 = list(M56.LOW_SUPPORT_6)
GEODESIC_STABLE_FN = M56.geodesic_deg  # replaced by stable below

# Frozen archived SBW-2000 references (exact)
BASE_DET = {
    "score": 57.53424657534247, "mAA": 40.38461538461539, "cluster": 100.0, "A": [21, 52],
    "abs_med": 0.024952741203119688, "abs_rms": 0.03567433107999918,
    "rel_med": 0.00588681224166533, "rel_rms": 0.00861048296622649,
    "rot_med": 0.3281729150568714,
    "worst_abs_cam": "et_et004.png", "worst_abs_mm": 69.7754817539989,
    "worst_rot_cam": "et_et008.png", "worst_rot_deg": 0.6672716272868754,
    "sha": "81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33",
}
BASE_5SEED = {
    "score_mean": 55.048186704769684, "score_std": 3.8903811614806476,
    "mAA_mean": 38.07692307692307, "mAA_std": 3.7289845057048674,
    "A_mean": 19.8, "A_std": 1.9390719429665315,
    "abs_med_mean": 0.023822909169600833, "abs_rms_mean": 0.032674930976661146,
    "rel_med_mean": 0.005555428468836657, "rel_rms_mean": 0.00793762266975703,
    "rel_rms_std": 0.00044126196955412934, "rot_med_mean": 0.35537990128482544,
    "rot_med_std": 0.06080863110977295,
}
SHA_ARCH = {
    "SBW_det": BASE_DET["sha"],
    "SBW_seed101": "63730a19cad44b4a3ea729895cfb71f734508c57faee763cb9e19424eb33d261",
    "SBW_seed202": "e0b894dd808a71f1d0fb22be2b35fa73b14be4d29cbb48ee9c88eb630b0610cd",
    "SBW_seed303": "1474d78513acc286b176d474426189b22729fbdf1b06a35976eb8e7db96e9cc9",
    "SBW_seed404": "080f13fce5d0335129a70d1b8da83223391254f8c3a97dbd5155d97432174941",
    "SBW_seed505": "b2e6fc67bb562dd617ad38bdba2d1c80193d90cefffc1fd9518c9135104a105f",
}
SBW_CSV = {
    "det": "EXP-048_submission_SBW_det.csv",
    "101": "EXP-048_submission_SBW_seed101.csv",
    "202": "EXP-048_submission_SBW_seed202.csv",
    "303": "EXP-048_submission_SBW_seed303.csv",
    "404": "EXP-049_submission_SBW_seed404.csv",
    "505": "EXP-049_submission_SBW_seed505.csv",
}
COLMAP_REF = {"historical_simple_radial": {"score_percent": 61.94, "mAA_percent": 44.87},
              "exp051_3attempt_mean": {"score_percent": 60.6238, "mAA_percent": 43.5897,
                                       "rel_rms_pct": 0.8416, "rot_median_deg": 0.1508},
              "pinhole": {"score_percent": 42.42, "mAA_percent": 26.92}}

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


def build_integrity_targets_058():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-058"):
            continue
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
# Stable geodesic / stats helpers
# ---------------------------------------------------------------------------
def geodesic_deg_stable(R1, R2):
    R1 = np.asarray(R1, dtype=np.float64)
    R2 = np.asarray(R2, dtype=np.float64)
    D = R1.T @ R2
    sin_theta = 0.5 * math.sqrt(
        (D[2, 1] - D[1, 2]) ** 2 + (D[0, 2] - D[2, 0]) ** 2 + (D[1, 0] - D[0, 1]) ** 2)
    cos_theta = 0.5 * (float(np.trace(D)) - 1.0)
    return float(np.degrees(math.atan2(sin_theta, cos_theta)))


def vec_stats_058(vals):
    a = np.asarray([float(v) for v in vals], dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=0)),
            "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()),
            "values": [float(x) for x in a]}


# ---------------------------------------------------------------------------
# GT-free radial K construction from archived SBW_det intrinsics
# ---------------------------------------------------------------------------
def build_radial_k_variant_058(names, db_cams, db_dims, rec_cams, primary_Kinfo, radial_specs):
    """radial_specs: {nm: {f,k,source}} for SBW_det nodes. Other images inherit primary Kininfo.
    Legality gate = E33.check_camera_legal(camera, dims_ref=db dims); fallback chain = recon pinhole -> DB prior."""
    Kinfo = {}
    n_source_radial = 0
    n_source_primary = 0
    n_fallback = 0
    n_illegal = 0
    illegal_details = []
    for nm in names:
        w, h = db_dims[nm]
        pk = primary_Kinfo[nm]
        if nm in radial_specs:
            sp = radial_specs[nm]
            cand = {"model": "SIMPLE_RADIAL", "width": int(w), "height": int(h),
                    "f": float(sp["f"]), "cx": float(pk["cx"]), "cy": float(pk["cy"]), "k": float(sp["k"])}
            cand_source = "SBW_det_archived_radial_BA(f_final,k_per_node)+prior(cx,cy,dims)"
        else:
            cand = {"model": pk["model"], "width": int(pk["width"]), "height": int(pk["height"]),
                    "f": float(pk["f"]), "cx": float(pk["cx"]), "cy": float(pk["cy"]), "k": float(pk.get("k", 0.0))}
            cand_source = "primary_Kinfo_inherited(not_a_SBW_det_node)"
        ok, reasons = E33.check_camera_legal(cand, dims_ref=(w, h))
        if not ok:
            n_illegal += 1
            illegal_details.append({"image": nm, "source": cand_source,
                                    "candidate": {k: cand.get(k) for k in ("model", "width", "height", "f", "cx", "cy", "k")},
                                    "reasons": reasons})
            fb = None
            fb_source = None
            if rec_cams is not None and nm in rec_cams:
                ok2, _ = E33.check_camera_legal(dict(rec_cams[nm]), dims_ref=(w, h))
                if ok2:
                    fb = dict(rec_cams[nm]); fb_source = "fallback_featureout_recon_pinhole"
            if fb is None:
                fb = dict(db_cams[nm]); fb_source = "fallback_featureout_db_prior_pinhole"
                ok3, reasons3 = E33.check_camera_legal(fb, dims_ref=(w, h))
                if not ok3:
                    illegal_details.append({"image": nm, "fallback": "db_prior", "reasons": reasons3})
            cand = fb
            cand_source = fb_source
            n_fallback += 1
        else:
            if nm in radial_specs:
                n_source_radial += 1
            else:
                n_source_primary += 1
        wc, hc = int(cand["width"]), int(cand["height"])
        f, cx, cy, k = float(cand["f"]), float(cand["cx"]), float(cand["cy"]), float(cand.get("k", 0.0))
        Kinfo[nm] = {
            "image": nm, "width": wc, "height": hc, "model": cand["model"],
            "f": f, "cx": cx, "cy": cy, "k": k, "fx": f, "fy": f,
            "f_ratio_vs_1.2max": f / (1.2 * max(wc, hc)),
            "cx_over_w": cx / wc, "cy_over_h": cy / hc,
            "source": cand_source, "fallback_used": bool(cand_source.startswith("fallback")),
        }
    models = sorted(set(v["model"] for v in Kinfo.values()))
    res_groups = sorted(set((v["width"], v["height"]) for v in Kinfo.values()))
    summary = {
        "variant": "radialK_SBW_det_reinit_058",
        "n_images": len(Kinfo),
        "n_primary_source_radial": int(n_source_radial),
        "n_primary_source_inherited_primary": int(n_source_primary),
        "n_fallback": int(n_fallback),
        "n_illegal_source_candidates": int(n_illegal),
        "illegal_candidates": illegal_details,
        "models": models,
        "resolution_groups": [[int(w), int(h), int(sum(1 for v in Kinfo.values() if v["width"] == w and v["height"] == h))]
                              for w, h in res_groups],
        "f_range_px": [float(min(v["f"] for v in Kinfo.values())), float(max(v["f"] for v in Kinfo.values()))],
        "f_ratio_range": [float(min(v["f_ratio_vs_1.2max"] for v in Kinfo.values())),
                          float(max(v["f_ratio_vs_1.2max"] for v in Kinfo.values()))],
        "k_range": [float(min(v["k"] for v in Kinfo.values())), float(max(v["k"] for v in Kinfo.values()))],
        "all_cx_cy_central": bool(all(0.25 * v["width"] <= v["cx"] <= 0.75 * v["width"]
                                      and 0.25 * v["height"] <= v["cy"] <= 0.75 * v["height"] for v in Kinfo.values())),
        "all_legal_after_fallback": bool(all(E33.check_camera_legal(v, dims_ref=db_dims[nm])[0] for nm, v in Kinfo.items())),
        "radial_nodes_all_accepted_without_fallback": bool(n_fallback == 0),
        "per_image": {nm: {k: v[k] for k in ("width", "height", "model", "f", "cx", "cy", "k",
                                             "f_ratio_vs_1.2max", "source", "fallback_used")} for nm, v in Kinfo.items()},
    }
    return Kinfo, summary


def validate_radial_k_mapping_058(base, Kinfo_rad, radial_nodes):
    """Finite / bounds / inverse-forward radial mapping sanity on keypoints, image grid, and corners."""
    names = base["names"]; kps = base["kps"]; dims = {nm: (Kinfo_rad[nm]["width"], Kinfo_rad[nm]["height"]) for nm in names}
    norm = E33.normalise_keypoints(kps, Kinfo_rad, names)
    per_image = {}
    gmax = 0.0
    for nm in names:
        c = Kinfo_rad[nm]
        pts = np.asarray(kps[nm], dtype=np.float64)
        nrm = np.asarray(norm[nm], dtype=np.float64)
        finite = bool(np.all(np.isfinite(nrm)))
        is_rad = bool(c["model"] == "SIMPLE_RADIAL" and abs(c["k"]) >= 1e-15)
        # forward projection raw->normalized->pixel
        if is_rad:
            r2 = nrm[:, 0] ** 2 + nrm[:, 1] ** 2
            fac = 1.0 + c["k"] * r2
            uv = np.column_stack([c["f"] * nrm[:, 0] * fac + c["cx"], c["f"] * nrm[:, 1] * fac + c["cy"]])
        else:
            uv = np.column_stack([c["f"] * nrm[:, 0] + c["cx"], c["f"] * nrm[:, 1] + c["cy"]])
        err = np.linalg.norm(uv - pts, axis=1)
        # pinhole-normalized vs radial-undistorted shift in pixels
        nrm_pin = (pts - np.array([c["cx"], c["cy"]])) / c["f"]
        shift_px = c["f"] * np.linalg.norm(nrm - nrm_pin, axis=1)
        # corners radial scale 1 + k r^2
        corners = np.array([[0.0, 0.0], [c["width"], 0.0], [0.0, c["height"]], [c["width"], c["height"]]], dtype=np.float64)
        dx = (corners[:, 0] - c["cx"]) / c["f"]; dy = (corners[:, 1] - c["cy"]) / c["f"]
        r2c = dx * dx + dy * dy
        sc = (1.0 + c["k"] * r2c) if c["model"] == "SIMPLE_RADIAL" else np.ones(4)
        # pixel grid undistort -> forward project roundtrip (full image)
        gx = np.linspace(0.05 * c["width"], 0.95 * c["width"], 6)
        gy = np.linspace(0.05 * c["height"], 0.95 * c["height"], 6)
        gxx, gyy = np.meshgrid(gx, gy)
        gpts = np.column_stack([gxx.ravel(), gyy.ravel()])
        if is_rad:
            Km = np.array([[c["f"], 0.0, c["cx"]], [0.0, c["f"], c["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist = np.array([c["k"], 0.0, 0.0, 0.0], dtype=np.float64)
            gund = cv2.undistortPointsIter(
                gpts.reshape(-1, 1, 2).astype(np.float64), Km, dist, None, None,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)).reshape(-1, 2)
            r2g = gund[:, 0] ** 2 + gund[:, 1] ** 2
            facg = 1.0 + c["k"] * r2g
            guv = np.column_stack([c["f"] * gund[:, 0] * facg + c["cx"], c["f"] * gund[:, 1] * facg + c["cy"]])
            gfinite = bool(np.all(np.isfinite(gund)))
        else:
            gund = (gpts - np.array([c["cx"], c["cy"]])) / c["f"]
            guv = gpts.copy()
            gfinite = True
        gerr = np.linalg.norm(guv - gpts, axis=1)
        gmax = max(gmax, float(gerr.max()) if len(gerr) else 0.0)
        rad = np.sqrt(nrm[:, 0] ** 2 + nrm[:, 1] ** 2)
        per_image[nm] = {
            "model": c["model"], "is_radial": is_rad, "f": float(c["f"]), "k": float(c["k"]),
            "n_keypoints": int(len(pts)),
            "all_normalized_finite": finite,
            "max_abs_normalized_x": float(np.max(np.abs(nrm[:, 0]))), "max_abs_normalized_y": float(np.max(np.abs(nrm[:, 1]))),
            "max_normalized_radius": float(rad.max()), "min_normalized_radius": float(rad.min()),
            "forward_reprojection_max_abs_err_px": float(err.max()), "forward_reprojection_rms_px": float(np.sqrt(np.mean(err ** 2))),
            "distortion_shift_vs_pinhole_median_px": float(np.median(shift_px)), "distortion_shift_vs_pinhole_max_px": float(shift_px.max()),
            "corner_radial_scale_min": float(sc.min()), "corner_radial_scale_max": float(sc.max()),
            "grid_undistort_forward_max_err_px": float(gerr.max()), "grid_undistort_finite": gfinite,
            "all_within_image_bounds": bool(np.all(pts[:, 0] >= 0) and np.all(pts[:, 0] <= c["width"])
                                            and np.all(pts[:, 1] >= 0) and np.all(pts[:, 1] <= c["height"])),
        }
    all_finite = bool(all(v["all_normalized_finite"] for v in per_image.values()))
    max_norm_rad = max(v["max_normalized_radius"] for v in per_image.values())
    min_corner_scale = min(v["corner_radial_scale_min"] for v in per_image.values())
    max_fwd_err = max(v["forward_reprojection_max_abs_err_px"] for v in per_image.values())
    ok = bool(all_finite and min_corner_scale > 0.0 and max_fwd_err < 1e-4 and gmax < 1e-4
              and all(v["grid_undistort_finite"] for v in per_image.values()) and max_norm_rad < 2.0)
    return {
        "passed": ok, "all_normalized_finite": all_finite,
        "max_normalized_radius_all_images": float(max_norm_rad),
        "min_corner_radial_scale": float(min_corner_scale),
        "max_forward_reprojection_abs_err_px": float(max_fwd_err),
        "max_grid_undistort_forward_err_px": float(gmax),
        "radial_nodes": sorted(radial_nodes),
        "n_radial_nodes": len(radial_nodes),
        "per_image": per_image,
        "note": "SIMPLE_RADIAL x_d=x(1+k r^2) with cv2.undistortPointsIter(K,[k,0,0,0],count+eps 100 iters,1e-12); forward projection test uses raw keypoints and 6x6 full-image pixel grid.",
    }


# ---------------------------------------------------------------------------
# Radial-K Stage A / RA / TA / tracks pipeline (GT-free), tracks+BA use primary K
# ---------------------------------------------------------------------------
def build_radialk_pipe_058(base, Kinfo_rad, kp_norm_rad, variant_name="radialK_SBW_det_reinit_058"):
    t0 = time.perf_counter()
    names = base["names"]; labels = base["labels"]; raw = base["raw"]
    spec = E33.DS_SPECS["ETs"]
    t_a = time.perf_counter()
    pair_rows, edges, a_summ, a_dt = E33.stage_a_run("ETs", variant_name, kp_norm_rad, Kinfo_rad, raw, labels, do_gt_eval=True)
    rel_edges = [e for e in edges if e["reliable"]]
    t_ra = time.perf_counter()
    ra = E33.rotation_averaging(names, rel_edges, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
    t_ra_end = time.perf_counter()
    eval_global = E33.eval_global_rotations(ra["rotations"], labels, spec["scene_order"])
    eval_edges, per_edge = E33.eval_edges_after_ra(rel_edges, ra, labels)
    ra_comp_compact = []
    for ci in ra["components"]:
        opt = ci.get("optimization") or {}
        ra_comp_compact.append({
            "component_id": ci["component_id"], "n_nodes": ci["n_nodes"], "n_edges": ci["n_edges"],
            "nodes": list(ci["nodes"]), "root": ci["root"], "is_isolated": ci["is_isolated"],
            "optimization": {k: opt.get(k) for k in ("success", "status", "nfev", "cost_initial_computed",
                                                       "cost_final_computed", "cost_decreased",
                                                       "edge_residual_deg_before", "edge_residual_deg_after",
                                                       "n_edges_residual_after_gt_5deg", "time_s")} if opt else None,
        })
    ra_summary = {
        "rotation_global_errors": eval_global["overall_per_scene_aligned"],
        "rotation_global_median_deg": float(eval_global["overall_per_scene_aligned"]["errors_deg"]["median"]),
        "per_scene_global": {sc: {"n_estimated": v.get("n_estimated"),
                                  "errors_deg": v.get("errors_deg")} for sc, v in eval_global["per_scene"].items()},
        "rotations_root_gauge": {nm: (None if R is None else R.tolist()) for nm, R in ra["rotations"].items()},
        "components": ra_comp_compact, "n_components": len(ra["components"]),
        "total_nfev": int(ra["total_nfev"]), "time_s": float(ra["time_s"]),
    }
    t_c = time.perf_counter()
    # Stage C edge filter + connected components + 2-core (identical rules to EXP-034/EXP-038)
    keep_edges = [e for e in rel_edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < 5.0]
    node_list = sorted(ra["rotations"].keys())
    comps = E33.connected_components(node_list, keep_edges)
    valid = []
    comp_debug = []
    for ci, comp in enumerate(comps):
        dbg = {"source_component_index": int(ci), "n_nodes_after_cc": len(comp)}
        if len(comp) < 2:
            dbg["skipped"] = "component_size_lt2"; comp_debug.append(dbg); continue
        comp_set = set(comp)
        active_nodes = set(comp)
        active_edges = [e for e in keep_edges if e["a"] in comp_set and e["b"] in comp_set]
        dbg["n_edges_after_cc"] = len(active_edges)
        while len(active_nodes) >= 3:
            deg = {nm: 0 for nm in active_nodes}
            for e in active_edges:
                deg[e["a"]] += 1; deg[e["b"]] += 1
            remove = {nm for nm, dd in deg.items() if dd <= 1}
            if not remove:
                break
            active_nodes -= remove
            active_edges = [e for e in active_edges if e["a"] in active_nodes and e["b"] in active_nodes]
        dbg["n_nodes_after_2core"] = len(active_nodes); dbg["n_edges_after_2core"] = len(active_edges)
        if len(active_nodes) < 3 or not active_edges:
            dbg["skipped"] = "lt3_nodes_or_no_edges_after_2core"; comp_debug.append(dbg); continue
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
        dbg["nodes"] = nodes; dbg["valid"] = True
        comp_debug.append(dbg)
        valid.append({"source_comp_idx": ci, "nodes": nodes, "edges": active_edges, "specs": specs,
                      "lin": lin, "nl": nl})
    # Relabel valid components sequentially, sorted by first node name (matches baseline comp0=another_ET, comp1=ET)
    valid.sort(key=lambda v: v["nodes"][0])
    centers_base = {nm: None for nm in names}
    scene_map = {}
    comp_records = []
    ta_diag = {}
    for cid, v in enumerate(valid):
        nodes = v["nodes"]; lin = v["lin"]; nl = v["nl"]
        for i, nm in enumerate(nodes):
            centers_base[nm] = nl["C"][i].copy(); scene_map[nm] = f"cluster{cid}"
        edges_rec = [{"a": sp["a"], "b": sp["b"], "nvalid": int(sp["nvalid"]),
                      "weight": float(sp["weight"]), "t_ab": sp["edge"]["t_ab"]} for sp in v["specs"]]
        comp_records.append({
            "component_id": int(cid), "nodes": nodes, "root": lin["root"],
            "root_idx": int(lin["n_idx"][lin["root"]]), "edges": edges_rec,
            "source_connected_component_index": int(v["source_comp_idx"]),
        })
        ta_diag[f"comp{cid}"] = {
            "source_connected_component_index": int(v["source_comp_idx"]), "nodes": nodes,
            "n_nodes": len(nodes), "n_edges": len(edges_rec),
            "root": lin["root"], "root_idx": int(lin["n_idx"][lin["root"]]),
            "linear": {"smallest_eigenvalues": lin["smallest_eigenvalues"], "eigen_gap_1_0": lin["eigen_gap_1_0"],
                       "sign_flipped_by_oriented_score": lin["sign_flipped_by_oriented_score"],
                       "oriented_cosine_weighted_before": lin["oriented_cosine_before"] if "oriented_cosine_before" in lin else lin["oriented_cosine_weighted_before"],
                       "oriented_cosine_weighted_after": lin["oriented_cosine_weighted_after"],
                       "edge_dir_residual_stats_deg": lin["edge_dir_residual_stats_deg"],
                       "algebraic_projection_cost": lin["algebraic_projection_cost"]},
            "nonlinear": {k: nl[k] for k in ("success", "status", "message", "nfev", "njev", "optimality",
                                             "cost_initial_computed", "cost_final_computed", "cost_decreased",
                                             "edge_dir_residual_deg_before", "edge_dir_residual_deg_after",
                                             "center_change_norm_rms", "center_change_norm_max", "time_s")},
            "centers_root_gauge": {nm: nl["C"][i].tolist() for i, nm in enumerate(nodes)},
        }
    # Tracks pool + DLT triangulation with NEW RA/TA but ORIGINAL primary K / primary kp_norm (as preregistered)
    t_tr = time.perf_counter()
    pools = {}; pool_stats = {}
    for comp in comp_records:
        cid = comp["component_id"]
        pool = M38.build_tracks_pool(comp, raw, base["kps"], base["kp_norm"], base["Kinfo"],
                                     ra["rotations"], centers_base, cid)
        pools[cid] = pool
        pool_stats[f"comp{cid}"] = pool["stats"]
    t_end = time.perf_counter()
    pipe = {
        "ra": ra, "centers_base": centers_base, "scene_map": scene_map, "comp_records": comp_records,
        "pools": pools, "valid_components_debug": comp_debug,
        "stage_a": {"summary": a_summ, "n_pairs": len(pair_rows), "n_edges_total": len(edges),
                    "n_reliable_edges": len(rel_edges), "keep_edges": len(keep_edges)},
        "ra_summary": ra_summary, "eval_edges": eval_edges, "ta_diag": ta_diag,
        "pool_stats": pool_stats,
        "timings": {"stage_a_s": float(t_ra - t_a), "ra_s": float(t_ra_end - t_ra),
                    "stage_c_ta_s": float(t_tr - t_c), "tracks_triangulation_s": float(t_end - t_tr),
                    "total_s": float(t_end - t0)},
    }
    return pipe


# ---------------------------------------------------------------------------
# Archive verification (EVAL-ONLY, read-only)
# ---------------------------------------------------------------------------
def verify_archive_run_058(tag, rec, csv_file, expected_sha, base, valid_names, scene_map):
    csv_path = os.path.join(EXP_DIR, csv_file)
    out = {"tag": tag, "csv_file": csv_file, "exists": os.path.isfile(csv_path)}
    if not out["exists"]:
        out["passed"] = False; return out
    metric_mod = base["imc_metric"]
    sha_now = sha256_file(csv_path)
    out["sha256_now"] = sha_now; out["sha256_expected"] = expected_sha
    out["sha_match"] = bool(sha_now == expected_sha and sha_now == rec.get("submission_sha256"))
    fmt = M56.verify_submission_csv_056(csv_path, metric_mod, base["names"], scene_map)
    out["format_verify"] = fmt
    ret = metric_mod.score(gt_csv=base["tmp_gt"], user_csv=csv_path, thresholds_csv=base["tmp_th"],
                           inl_cf=0, strict_cf=-1, verbose=False)
    score_direct = float(ret[0][0])
    bd = E34.metric_breakdown(metric_mod, base["tmp_gt"], csv_path, base["tmp_th"], dataset="ETs")
    ms_st = rec["metric_summary"]; cs_st = rec["centers_summary"]
    csv_scenes = {x["gt_scene"]: x["selected"] for x in bd["per_gt_scene"]}
    hits_ok = True
    for sc, v in ms_st["per_gt_scene"].items():
        if sc not in csv_scenes:
            hits_ok = False; continue
        if {str(k): int(x) for k, x in v["hits_by_threshold"].items()} != \
                {str(k): int(x) for k, x in csv_scenes[sc]["hits_by_threshold"].items()}:
            hits_ok = False
        if abs(float(v["mAA"]) - float(csv_scenes[sc]["mAA"])) > 1e-9:
            hits_ok = False
    metric_diffs = {
        "score": abs(score_direct - float(ms_st["score_percent"])),
        "score_breakdown": abs(score_direct - float(bd["score_percent"])),
        "mAA": abs(float(bd["mAA_percent"]) - float(ms_st["mAA_percent"])),
        "cluster": abs(float(bd["clusterness_percent"]) - float(ms_st["clusterness_percent"])),
        "A_equal": bool(int(bd["numerator_hits_beyond_to_dec"]) == int(ms_st["A_over_52"][0])),
        "hits_by_scene_equal": bool(hits_ok),
    }
    c_csv, R_csv = M56.read_poses_from_csv_056(csv_path, metric_mod, set(valid_names))
    ce = E34.evaluate_centers(c_csv, base["labels"], base["names"], base["ths"], metric_mod, base["scene_order"])
    re = E33.eval_global_rotations(R_csv, base["labels"], base["scene_order"])
    c_diffs = {
        "abs_med": abs(ce["overall"]["abs_err"]["median"] - float(cs_st["abs_median"])),
        "abs_rms": abs(ce["overall"]["abs_err_rms"] - float(cs_st["abs_rms"])),
        "rel_med": abs(ce["overall"]["rel_err_median"] - float(cs_st["rel_median"])),
        "rel_rms": abs(ce["overall"]["rel_err_rms"] - float(cs_st["rel_rms"])),
        "rot_med": abs(float(re["overall_per_scene_aligned"]["errors_deg"]["median"]) - float(rec["rotation_global_median_deg"])),
    }
    pc_diffs = {"abs": 0.0, "rel": 0.0, "rot": 0.0}
    rp = re["overall_per_scene_aligned"]["per_image"]
    for nm in valid_names:
        st = rec["per_camera"][nm]
        if st.get("gt_abs_err_m") is not None:
            pc_diffs["abs"] = max(pc_diffs["abs"], abs(float(st["gt_abs_err_m"]) - float(ce["per_image"][nm]["abs"])))
            pc_diffs["rel"] = max(pc_diffs["rel"], abs(float(st["gt_rel_err"]) - float(ce["per_image"][nm]["rel"])))
        if nm in rp and st.get("gt_rot_err_deg") is not None:
            pc_diffs["rot"] = max(pc_diffs["rot"], abs(float(st["gt_rot_err_deg"]) - float(rp[nm])))
    fd = {}
    fd_ok = True
    for ck in ("comp0", "comp1"):
        jac = rec["ba"][ck].get("jacobian_checks") or []
        mx = float(max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0))
        ok = bool(jac and all(j.get("passed") for j in jac) and mx <= FD_TOL)
        fd[ck] = {"n": len(jac), "max_rel_err": mx, "ok": ok}; fd_ok = fd_ok and ok
    out["metric_recompute"] = {"score_csv_percent": score_direct, "breakdown_score_percent": float(bd["score_percent"]),
                               "mAA_percent": float(bd["mAA_percent"]), "clusterness_percent": float(bd["clusterness_percent"]),
                               "A_over_52": [int(bd["numerator_hits_beyond_to_dec"]), int(bd["mAA_denominator"])],
                               "diffs": metric_diffs}
    out["center_rotation_recompute"] = {"diffs": c_diffs, "per_camera_max_absdiff": pc_diffs}
    out["stored_fd"] = {"per_comp": fd, "ok": fd_ok}
    out["stored_all_stage_status2_noncap"] = bool(all(
        all(h.get("success") and int(h.get("status", -1)) == 2 and int(h.get("nfev", 10**9)) < int(h.get("max_nfev", 0))
            for h in rec["ba"][ck]["stages"]) for ck in ("comp0", "comp1")))
    out["passed"] = bool(out["sha_match"] and fmt["passed"]
                         and max(metric_diffs[k] for k in ("score", "score_breakdown", "mAA", "cluster")) < 1e-6
                         and metric_diffs["A_equal"] and metric_diffs["hits_by_scene_equal"]
                         and max(c_diffs[k] for k in ("abs_med", "abs_rms", "rel_med", "rel_rms")) < 1e-7
                         and c_diffs["rot_med"] < 1e-3
                         and max(pc_diffs[k] for k in ("abs", "rel")) < 1e-7 and pc_diffs["rot"] < 1e-3
                         and fd_ok and out["stored_all_stage_status2_noncap"])
    return out


# ---------------------------------------------------------------------------
# Stable-gauge check + gate (SBW-2000 coverage/weights identical; gauge uses stable geodesic)
# ---------------------------------------------------------------------------
def stable_gauge_check_058(state, init_state, comp, gauge_fixed, nodes):
    root = int(comp["root_idx"]); g, a, gval = gauge_fixed
    R_fin = np.asarray(state["R"], dtype=np.float64); R0 = np.asarray(init_state["R"], dtype=np.float64)
    C = np.asarray(state["C"], dtype=np.float64)
    stable_deg = geodesic_deg_stable(R_fin[root], R0[root])
    legacy_deg = float(M56.geodesic_deg(R_fin[root], R0[root]))
    matmax = float(np.max(np.abs(R_fin[root] - R0[root])))
    root_c = float(np.max(np.abs(C[root])))
    gauge_err = float(abs(C[g, a] - gval))
    ortho = float(np.max(np.abs(np.einsum("nij,nkj->nik", R_fin, R_fin) - np.eye(3)[None])))
    dets = np.linalg.det(R_fin)
    ok = bool(root_c < 1e-9 and gauge_err < 1e-7 and stable_deg < 1e-9 and ortho < 1e-6
              and float(np.min(dets)) > 0.999999)
    return {"root_idx": root, "root_node": nodes[root], "gauge_node": nodes[g], "gauge_axis": int(a),
            "gauge_value_target": float(gval), "gauge_coord_abs_err": gauge_err,
            "root_center_max_abs": root_c, "stable_root_rotation_geodesic_vs_init_deg": stable_deg,
            "legacy_trace_root_rotation_geodesic_vs_init_deg": legacy_deg,
            "root_rotation_matrix_max_abs_diff": matmax, "rotation_orthogonality_err": ortho,
            "rotation_det_min": float(np.min(dets)), "stable_ok": ok,
            "legacy_ok": bool(root_c < 1e-9 and gauge_err < 1e-7 and legacy_deg < 1e-9)}


def gate_sbw_058(rec, pair_cov, shared, states, nodes_by_comp):
    reasons = []
    comps = {}
    for cid in sorted(nodes_by_comp):
        ck = f"comp{cid}"
        b = rec["ba"][ck]; meta = b["sbw_diag"]; ci = b["coverage_integrity"]; cv = pair_cov["per_component"][ck]
        s3 = shared["s3_by_comp"][cid]
        gchk = stable_gauge_check_058(states[cid], s3["init_state"], shared["pinhole"][cid]["comp"],
                                      shared["pinhole"][cid]["gauge_fixed"], nodes_by_comp[cid])
        stage_checks = [{"stage": h["stage"], "success": bool(h["success"]), "status": int(h["status"]),
                         "nfev": int(h["nfev"]), "max_nfev": int(h["max_nfev"]),
                         "ok_strict": bool(h["success"] and int(h["status"]) == 2 and int(h["nfev"]) < int(h["max_nfev"]))}
                        for h in b["stages"]]
        stages_all_strict2 = bool(all(x["ok_strict"] for x in stage_checks))
        any_cap = bool(any(not x["ok_strict"] for x in stage_checks) or b["any_stage_cap_hit"])
        jac = b.get("jacobian_checks") or []
        jok = bool(jac and all(j.get("passed") for j in jac)
                   and max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0) <= FD_TOL)
        jac_max = float(max([float(j.get("max_rel_err", 0.0)) for j in jac], default=0.0))
        conv_ok = bool(stages_all_strict2 and (not any_cap) and b["all_stages_success"]
                       and b["all_depths_positive_after"] and gchk["stable_ok"] and b["constraints_ok"]
                       and b["finite_ok"] and jok and int(b["k_bound_hit_count"]) == 0
                       and int(b["f_bound_hit_count"]) == 0 and b["final_stage"] == STAGE_S4_NAME)
        cov_reasons = []
        if len(ci["zero_obs_images"]) > 0:
            cov_reasons.append(f"zero_obs={ci['zero_obs_images']}")
        if not bool(ci["all_tracks_and_obs_retained"]):
            cov_reasons.append("not_all_tracks_obs_retained")
        if int(ci["n_tracks_after"]) != int(ci["n_tracks_original"]) or int(ci["n_obs_after"]) != int(ci["n_obs_original"]):
            cov_reasons.append("retained_counts_mismatch")
        if int(ci["min_obs_image"]) < 50:
            cov_reasons.append(f"min_obs_image={ci['min_obs_image']}<50")
        if not (cv["pair_covered_nondec"] and cv["pair_possible_equal"] and cv["all_camera_obs_equal"]):
            cov_reasons.append("pair_or_camera_obs_coverage_loss")
        if int(meta["continuity_checks"]["base_v2_n_guard_binding_images"]) != 0:
            cov_reasons.append(f"base_guard_binding={meta['continuity_checks']['base_v2_n_guard_binding_images']}")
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
        if not conv_ok:
            reasons.extend([f"{ck}: convergence/gauge/fd/bounds failed (strict2={stages_all_strict2}, any_cap={any_cap}, stable_gauge={gchk['stable_ok']}, fd={jok})"])
        comps[ck] = {
            "final_stage": b["final_stage"], "final_stage_success": bool(b["final_stage_success"]),
            "final_stage_status": int(b["final_stage_status"]), "final_stage_nfev": int(b["final_stage_nfev"]),
            "final_stage_max_nfev": int(b["final_stage_max_nfev"]),
            "final_stage_cap_hit": bool(b["final_stage_iteration_cap_hit"]),
            "stages": stage_checks, "stages_all_strict2_noncap": stages_all_strict2, "any_stage_cap_hit": any_cap,
            "all_stages_success": bool(b["all_stages_success"]),
            "all_depths_positive_after": bool(b["all_depths_positive_after"]),
            "min_depth_after": float(b["min_depth_after"]),
            "stable_gauge": gchk,
            "gauge_ok_legacy": bool(b["gauge_ok"]),
            "constraints_ok": bool(b["constraints_ok"]), "finite_ok": bool(b["finite_ok"]),
            "k_bound_hit_count": int(b["k_bound_hit_count"]), "f_bound_hit_count": int(b["f_bound_hit_count"]),
            "jacobian_fd_ok": jok, "jacobian_fd_max_rel_err": jac_max,
            "ok_ba_converged_stable": conv_ok,
            "convergence_ok": conv_ok, "coverage_ok": cov_ok, "coverage_reasons": cov_reasons,
            "base_v2_guard_binding_images": list(meta["continuity_checks"]["base_v2_guard_binding_images"]),
            "base_v2_track_floor_applied_tracks": int(meta["continuity_checks"]["base_v2_track_floor_applied_tracks"]),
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
            "n_scaled_active_lt2_tracks": int(sum(1 for v in meta["track_activity"].get("scaled_active_ge_0p5_count_per_track", [])
                                                  if v < 2)) if isinstance(meta["track_activity"].get("scaled_active_ge_0p5_count_per_track", None), list) else None,
            "coverage_extra": {
                "pair_covered_nondec": bool(cv["pair_covered_nondec"]), "pair_possible_equal": bool(cv["pair_possible_equal"]),
                "all_camera_obs_equal": bool(cv["all_camera_obs_equal"]),
                "baseline_pair_covered": int(cv["baseline_pair_covered"]), "baseline_pair_possible": int(cv["baseline_pair_possible"]),
                "after_pair_covered": int(cv["after_pair_covered"]), "after_pair_possible": int(cv["after_pair_possible"]),
                "baseline_pairs_lt5": int(cv["baseline_pairs_lt5"]), "after_pairs_lt5": int(cv["after_pairs_lt5"]),
                "baseline_min_cam_obs": int(cv["baseline_min_cam_obs"]), "after_min_cam_obs": int(cv["after_min_cam_obs"]),
                "n_tracks_after": int(ci["n_tracks_after"]), "n_tracks_original": int(ci["n_tracks_original"]),
                "n_obs_after": int(ci["n_obs_after"]), "n_obs_original": int(ci["n_obs_original"]),
                "min_obs_image": int(ci["min_obs_image"]), "zero_obs_images": list(ci["zero_obs_images"]),
                "all_tracks_and_obs_retained": bool(ci["all_tracks_and_obs_retained"]),
            },
            "weighted_obs_rms_after_px": float(b["weighted_reproj_after"]["obs"]["rms_px"]),
            "unweighted_obs_rms_after_px": float(b["reproj_after"]["obs"]["rms_px"]),
            "weighted_track_rms_after_px": float(b["weighted_reproj_after"]["track_rms"]["rms_px"]),
            "unweighted_track_rms_after_px": float(b["reproj_after"]["track_rms"]["rms_px"]),
            "weighted_obs_median_after_px": float(b["weighted_reproj_after"]["obs"]["median_px"]),
            "unweighted_obs_median_after_px": float(b["reproj_after"]["obs"]["median_px"]),
            "unweighted_obs_max_after_px": float(b["reproj_after"]["obs"]["max_px"]),
            "k_range": [float(b["k_stats"]["min"]), float(b["k_stats"]["max"])],
            "f_ratio_range": [float(b["f_ratio_stats"]["min"]), float(b["f_ratio_stats"]["max"])],
            "cost_final_final_dataset_final_objective": float(b["cost_final_final_dataset_final_objective"]),
            "cost_initial_final_dataset_final_objective": float(b["cost_initial_final_dataset_final_objective"]),
            "n_obs": int(b["n_obs"]), "n_tracks": int(b["n_points"]),
        }
    cluster = float(rec["metric"]["breakdown"]["clusterness_percent"])
    gate_ok = bool(all(comps[ck]["convergence_ok"] and comps[ck]["coverage_ok"] for ck in comps)
                   and cluster >= 100.0 - 1e-9)
    return {"run_gate_ok": gate_ok, "components": comps,
            "coverage_ok": bool(all(comps[ck]["coverage_ok"] for ck in comps)),
            "convergence_ok": bool(all(comps[ck]["convergence_ok"] for ck in comps)),
            "clusterness_percent": cluster,
            "all_jacobian_fd_ok": bool(all(comps[ck]["jacobian_fd_ok"] for ck in comps)),
            "reasons": reasons}


# ---------------------------------------------------------------------------
# Compact summary row (generalized to comp0/comp1; matches EXP-048 columns)
# ---------------------------------------------------------------------------
def compact_row_058(rec, gate, pair_ok):
    if set(rec["ba"].keys()) == {"comp0", "comp1"}:
        row = M48.compact_row_048(rec, gate["run_gate_ok"], pair_ok, True)
    else:
        row = {"tag": rec["tag"], "category": rec["category"], "sel_mode": rec["sel_mode"],
               "seed": rec.get("seed"), "variant_tag": rec.get("variant_tag"), "robust_mode": rec.get("robust_mode"),
               "score_pct": rec["metric_summary"]["score_percent"], "mAA_pct": rec["metric_summary"]["mAA_percent"],
               "clusterness_pct": rec["metric_summary"]["clusterness_percent"],
               "A_over_52": f"{rec['metric_summary']['A_over_52'][0]}/{rec['metric_summary']['A_over_52'][1]}",
               "abs_median_mm": rec["centers_summary"]["abs_median"] * 1000.0,
               "abs_rms_mm": rec["centers_summary"]["abs_rms"] * 1000.0,
               "rel_median_pct": rec["centers_summary"]["rel_median"] * 100.0,
               "rel_rms_pct": rec["centers_summary"]["rel_rms"] * 100.0,
               "rotation_median_deg": rec["rotation_global_median_deg"],
               "run_gate_ok": bool(gate["run_gate_ok"]), "pair_coverage_ok": bool(pair_ok),
               "submission_file": rec.get("submission_file"), "submission_sha256": rec.get("submission_sha256")}
    row["init_mode"] = "radialK_reinit_RA_TA_primaryK_tracks_BA"
    row["radial_k_variant"] = "radialK_SBW_det_reinit_058"
    return row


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
    for _mod in _MODS:
        if _mod is not None:
            if hasattr(_mod, "TMP_ROOT"):
                _mod.TMP_ROOT = TMP_ROOT
            if hasattr(_mod, "TMP_DIR"):
                _mod.TMP_DIR = TMP_DIR

    if not os.path.isfile(OUT_PREREG):
        raise RuntimeError("EXP-058_preregistration.json missing; must be frozen before running")
    prereg = json.load(open(OUT_PREREG, "r", encoding="utf-8"))
    prereg_sha_start = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    ref_hashes = {k: sha256_file(os.path.join(EXP_DIR, f)) for k, f in (
        ("EXP-056", "EXP-056_consensus_init_sbw_ba.py"),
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
    base_targets, extra_rel, integ_paths = build_integrity_targets_058()
    snap_before = snapshot_targets(integ_paths)
    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 118)
    log("EXP-058: Radial-K-Reinit SBW-2000 -- Stage A/RA/TA with SBW_det radial K, then unchanged SBW-2000 radial BA (det + 5 seeds), ETs")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha_start}")
    log("=" * 118)

    res = {
        "meta": {"experiment_id": "EXP-058", "script": os.path.basename(SCRIPT_PATH),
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
                 "seed_list": SEEDS5},
        "sanity": {}, "flow_reproduction": {}, "selection_repro": {}, "archive_verification": {},
        "radial_k": {}, "radial_k_mapping_validation": {}, "radialk_pipeline": {},
        "baseline_reference": {}, "runs": {}, "run_compact": {}, "pair_coverage_checks": {}, "gates": {},
        "init_evals": {}, "paired_comparison": {}, "five_seed_summary": {}, "per_camera_comparison": {},
        "low_support": {}, "spread": {}, "horn_diagnostics": {}, "decomposition": {},
        "criteria": {}, "comparisons": {}, "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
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

    # ---------------- 1. baseline data load + primary RA/TA/pools + archive verification ----------------
    log("\n[1] Baseline: ETs load + primary RA/TA/tracks reproduction + radial K construction from archived SBW_det")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)  # raises if primary RA/TA/pools reproduction fails
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    r48 = json.load(open(E48_JSON_PATH, "r", encoding="utf-8"))
    r49 = json.load(open(E49_JSON_PATH, "r", encoding="utf-8"))
    r51 = json.load(open(E51_JSON_PATH, "r", encoding="utf-8"))
    r56 = json.load(open(E56_JSON_PATH, "r", encoding="utf-8"))
    r57 = json.load(open(E57_JSON_PATH, "r", encoding="utf-8"))
    nodes_by_comp_base = {int(comp["component_id"]): list(comp["nodes"]) for comp in pipe["comp_records"]}
    all_nodes = sorted([nm for cid in nodes_by_comp_base for nm in nodes_by_comp_base[cid]])
    valid_names = set(all_nodes)
    scene_map_base = pipe["scene_map"]
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  primary RA/TA/tracks reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")
    log(f"  baseline components: comp0 nodes={len(nodes_by_comp_base[0])} comp1 nodes={len(nodes_by_comp_base[1])} (total {len(all_nodes)})")

    # baseline eval (fresh primary pipeline; GT eval only)
    eval_primary_global = E33.eval_global_rotations(pipe["ra"]["rotations"], base["labels"], base["scene_order"])
    primary_ra_med = float(eval_primary_global["overall_per_scene_aligned"]["errors_deg"]["median"])
    primary_ta_eval = E34.evaluate_centers(pipe["centers_base"], base["labels"], base["names"], base["ths"],
                                           base["imc_metric"], base["scene_order"])

    # archive verification of 6 stored SBW-2000 runs (read-only, eval-only)
    t_arch = time.perf_counter()
    sbw_runs = {"det": r48["runs"]["SBW_det"]}
    for sd in SEEDS5:
        sbw_runs[str(sd)] = r48["runs"][f"SBW_seed{sd}"] if sd in (101, 202, 303) else r49["runs"][f"SBW_seed{sd}"]
    arch_verify = {}
    arch_ok = True
    for key in ["det"] + [str(s) for s in SEEDS5]:
        v = verify_archive_run_058(f"SBW_{key if key == 'det' else 'seed' + key}", sbw_runs[key], SBW_CSV[key],
                                   SHA_ARCH["SBW_det" if key == "det" else f"SBW_seed{key}"],
                                   base, valid_names, scene_map_base)
        arch_verify[key] = v
        arch_ok = arch_ok and v["passed"]
        log(f"  archive SBW_{key}: passed={v['passed']} sha={v.get('sha_match')} fmt={v['format_verify']['passed']} "
            f"score={v['metric_recompute']['score_csv_percent']:.4f} mAA={v['metric_recompute']['mAA_percent']:.4f} "
            f"A={v['metric_recompute']['A_over_52'][0]} fd_ok={v['stored_fd']['ok']}")
    res["archive_verification"] = {"all_passed": bool(arch_ok), "runs": arch_verify}
    timings["archive_verify_s"] = float(time.perf_counter() - t_arch)

    # selection reproduction: det + 5 seeds on primary pools vs stored SBW selection
    t_sel = time.perf_counter()
    sel_checks = {}
    all_sel_ok = True
    for key, mode, seed in [("det", "baseline_top2000", None)] + [(str(sd), "random_uniform_multiview_2000", sd) for sd in SEEDS5]:
        stored_sel = sbw_runs[key]["selection"]
        for cid in (0, 1):
            sel, st = M39.select_tracks_039(pipe["pools"][cid], mode, seed, cid)
            stored = stored_sel[f"comp{cid}"]
            stored_b = stored.get("baseline", stored)
            ok = bool(st["selected_track_ids_sha256_16"] == stored_b["selected_track_ids_sha256_16"]
                      and int(st["n_selected_observations"]) == int(stored_b["n_selected_observations"])
                      and int(st["n_selected_tracks"]) == int(stored_b["n_selected_tracks"]))
            all_sel_ok = all_sel_ok and ok
            sel_checks[f"{key}_comp{cid}"] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]),
                                              "n_obs": int(st["n_selected_observations"]),
                                              "sha16": st["selected_track_ids_sha256_16"],
                                              "stored_sha16": stored_b["selected_track_ids_sha256_16"]}
    res["selection_repro"] = {"all_ok": bool(all_sel_ok), "detail": sel_checks}
    log(f"  baseline selection repro (det+5 seeds, primary pools) all_ok={all_sel_ok} | " +
        "; ".join(f"{k}:{v['n_obs']}obs ok={v['ok']}" for k, v in sel_checks.items()))
    timings["selection_repro_s"] = float(time.perf_counter() - t_sel)

    # radial K specs from archived SBW_det
    t_k = time.perf_counter()
    radial_specs = {}
    f_recovery_checks = {}
    for cid in (0, 1):
        b = sbw_runs["det"]["ba"][f"comp{cid}"]
        nodes = nodes_by_comp_base[cid]
        fvals = []
        for nm in nodes:
            f0 = float(base["Kinfo"][nm]["f"])
            f_fin = float(b["f_ratio_per_node"][nm]) * f0
            k_val = float(b["k_per_node"][nm])
            fvals.append(f_fin)
            radial_specs[nm] = {"f": f_fin, "k": k_val, "f0": f0, "f_ratio": float(b["f_ratio_per_node"][nm]),
                                "k_archived": k_val, "source": f"SBW_det.ba.comp{cid}.f_ratio_per_node*k0,Kinfo.f + k_per_node"}
        fstat = b["f_final_stats"]
        f_recovery_checks[f"comp{cid}"] = {
            "n": len(fvals), "min_diff": abs(min(fvals) - float(fstat["min"])),
            "max_diff": abs(max(fvals) - float(fstat["max"])),
            "mean_diff": abs(float(np.mean(fvals)) - float(fstat["mean"])),
            "median_diff": abs(float(np.median(fvals)) - float(fstat["median"])),
            "passed": bool(abs(min(fvals) - float(fstat["min"])) < 1e-9 and abs(max(fvals) - float(fstat["max"])) < 1e-9
                           and abs(float(np.mean(fvals)) - float(fstat["mean"])) < 1e-9),
        }
    # rec_cams / db cams for fallback chain
    db_cams_et = E33.read_db_cameras("ETs")
    db_dims = {nm: (db_cams_et[nm]["width"], db_cams_et[nm]["height"]) for nm in base["names"]}
    rec_cams_et, _ = E33.load_ets_recon_cameras("ETs", db_cams_et)
    Kinfo_rad, Ksumm_rad = build_radial_k_variant_058(base["names"], db_cams_et, db_dims, rec_cams_et,
                                                      base["Kinfo"], radial_specs)
    kp_norm_rad = E33.normalise_keypoints(base["kps"], Kinfo_rad, base["names"])
    # comparison vs primary K
    per_image_k = {}
    for nm in base["names"]:
        pk = base["Kinfo"][nm]; rk = Kinfo_rad[nm]
        per_image_k[nm] = {
            "in_sbw_det_nodes": bool(nm in radial_specs), "component": (0 if nm in nodes_by_comp_base[0] else (1 if nm in nodes_by_comp_base[1] else None)),
            "width": int(rk["width"]), "height": int(rk["height"]),
            "primary_model": pk["model"], "primary_f": float(pk["f"]), "primary_cx": float(pk["cx"]), "primary_cy": float(pk["cy"]),
            "radial_model": rk["model"], "radial_f": float(rk["f"]), "radial_k": float(rk["k"]),
            "radial_cx": float(rk["cx"]), "radial_cy": float(rk["cy"]),
            "f_delta_px": float(rk["f"] - pk["f"]), "f_ratio_radial_over_primary": float(rk["f"] / pk["f"]),
            "f_ratio_vs_1.2max": float(rk["f_ratio_vs_1.2max"]),
            "source": rk["source"], "fallback_used": bool(rk["fallback_used"]),
        }
    rad_nodes = sorted(radial_specs.keys())
    k_range_by_comp = {}
    for cid in (0, 1):
        ns = nodes_by_comp_base[cid]
        ks = [float(Kinfo_rad[nm]["k"]) for nm in ns]; fs = [float(Kinfo_rad[nm]["f"]) for nm in ns]
        frs = [float(Kinfo_rad[nm]["f"] / base["Kinfo"][nm]["f"]) for nm in ns]
        k_range_by_comp[f"comp{cid}"] = {"k_range": [min(ks), max(ks)], "f_range_px": [min(fs), max(fs)],
                                         "f_over_primary_range": [min(frs), max(frs)],
                                         "primary_f_range_px": [min(base["Kinfo"][nm]["f"] for nm in ns), max(base["Kinfo"][nm]["f"] for nm in ns)]}
    res["radial_k"] = {
        "specs_source": "EXP-048 SBW_det archived ba[comp].k_per_node and f_ratio_per_node * primary_Kinfo.f; cx/cy/dims from primary K/DB prior; GT-free (no GT correction)",
        "f_final_recovery_checks": f_recovery_checks,
        "f_final_recovery_all_ok": bool(all(v["passed"] for v in f_recovery_checks.values())),
        "build_summary": Ksumm_rad,
        "n_radial_nodes": len(rad_nodes), "radial_nodes": rad_nodes,
        "per_component": k_range_by_comp,
        "per_image": per_image_k,
        "primary_K_summary": {k: base["Ksumm"][k] for k in ("variant", "n_primary_source", "n_fallback", "models", "f_range_px", "f_ratio_range", "k_range", "all_legal_after_fallback")},
        "all_final_K_legal": bool(Ksumm_rad["all_legal_after_fallback"]),
        "k_gate_ok": bool(Ksumm_rad["all_legal_after_fallback"] and Ksumm_rad["radial_nodes_all_accepted_without_fallback"]
                          and all(v["passed"] for v in f_recovery_checks.values())),
    }
    log(f"  radial K constructed from SBW_det: radial_nodes={len(rad_nodes)} legal={Ksumm_rad['all_legal_after_fallback']} fallback={Ksumm_rad['n_fallback']} models={Ksumm_rad['models']}")
    for cid in (0, 1):
        r = k_range_by_comp[f"comp{cid}"]
        log(f"    comp{cid}: k[{r['k_range'][0]:+.5f},{r['k_range'][1]:+.5f}] f[{r['f_range_px'][0]:.2f},{r['f_range_px'][1]:.2f}]px f/f0[{r['f_over_primary_range'][0]:.4f},{r['f_over_primary_range'][1]:.4f}] | primary f[{r['primary_f_range_px'][0]:.2f},{r['primary_f_range_px'][1]:.2f}]")
    timings["radial_k_build_s"] = float(time.perf_counter() - t_k)

    # K normalization / distortion mapping validation
    t_v = time.perf_counter()
    kmap = validate_radial_k_mapping_058(base, Kinfo_rad, rad_nodes)
    res["radial_k_mapping_validation"] = kmap
    log(f"  K mapping validation: passed={kmap['passed']} all_finite={kmap['all_normalized_finite']} maxNormRadius={kmap['max_normalized_radius_all_images']:.4f} "
        f"minCornerScale={kmap['min_corner_radial_scale']:.4f} maxFwdErr={kmap['max_forward_reprojection_abs_err_px']:.3e}px maxGridErr={kmap['max_grid_undistort_forward_err_px']:.3e}px")
    for cid in (0, 1):
        ns = nodes_by_comp_base[cid]
        shifts = [kmap["per_image"][nm]["distortion_shift_vs_pinhole_median_px"] for nm in ns]
        scales = [kmap["per_image"][nm]["corner_radial_scale_min"] for nm in ns]
        log(f"    comp{cid}: radial-vs-pinhole keypoint shift median={np.median(shifts):.2f}px max={max(shifts):.2f}px | min corner scale={min(scales):.4f}")
    timings["radial_k_mapping_validation_s"] = float(time.perf_counter() - t_v)

    # ---------------- 2. Radial-K Stage A / RA / TA / tracks pipeline ----------------
    log("\n[2] Radial-K Stage A/RA/TA re-estimation + tracks/triangulation (primary K) -- GT used only for eval")
    pipe_rad = build_radialk_pipe_058(base, Kinfo_rad, kp_norm_rad)
    timings["radialk_pipeline_s"] = pipe_rad["timings"]["total_s"]
    nodes_by_comp_rad = {int(c["component_id"]): list(c["nodes"]) for c in pipe_rad["comp_records"]}
    scene_map_rad = pipe_rad["scene_map"]
    all_nodes_rad = sorted([nm for cid in nodes_by_comp_rad for nm in nodes_by_comp_rad[cid]])
    structure_same = bool(len(pipe_rad["comp_records"]) == len(pipe["comp_records"])
                          and all(set(nodes_by_comp_rad[cid]) == set(nodes_by_comp_base[cid]) for cid in nodes_by_comp_base)
                          and set(nodes_by_comp_rad.keys()) == set(nodes_by_comp_base.keys()))
    # evaluate new RA + TA (eval only)
    rm = pipe_rad["ra_summary"]
    stat_a = pipe_rad["stage_a"]
    eval_edges = pipe_rad["eval_edges"]
    ta_centers_eval = E34.evaluate_centers(pipe_rad["centers_base"], base["labels"], base["names"], base["ths"],
                                           base["imc_metric"], base["scene_order"])
    # baseline RA/TA eval values (fresh primary)
    primary_ra_errors = eval_primary_global["overall_per_scene_aligned"]["errors_deg"]
    primary_ta_ov = primary_ta_eval["overall"]
    new_ta_ov = ta_centers_eval["overall"]
    # store compact eval_edges: keep by_category stats only
    res["radialk_pipeline"] = {
        "variant_name": "radialK_SBW_det_reinit_058",
        "stage_a": {"n_pairs_considered": stat_a["summary"]["n_pairs_considered"], "n_degenerate_E": stat_a["summary"]["n_degenerate_E"],
                    "n_reliable_edges": stat_a["n_reliable_edges"], "n_unreliable_edges": stat_a["summary"]["n_unreliable_edges"],
                    "reliable_edges_same_scene": stat_a["summary"]["categories"]["same_scene"]["n_reliable_edges"],
                    "reliable_edges_cross_scene": stat_a["summary"]["categories"]["cross_scene"]["n_reliable_edges"],
                    "reliable_edges_outlier_involved": stat_a["summary"]["categories"]["outlier_involved"]["n_reliable_edges"],
                    "rel_rot_err_deg_reliable_same_scene": stat_a["summary"]["categories"]["same_scene"]["rel_rot_err_deg_reliable"],
                    "rel_rot_err_deg_all_same_scene": stat_a["summary"]["categories"]["same_scene"]["rel_rot_err_deg_all"],
                    "t_dir_err_deg_reliable_same_scene": stat_a["summary"]["categories"]["same_scene"]["t_dir_err_deg_reliable"],
                    "inlier_ratio_reliable_same_scene": stat_a["summary"]["categories"]["same_scene"]["inlier_ratio_stats_reliable"],
                    "cheirality_ratio_reliable_same_scene": stat_a["summary"]["categories"]["same_scene"]["cheirality_ratio_stats_reliable"]},
        "rotation_averaging": {
            "rotation_global_median_deg": rm["rotation_global_median_deg"],
            "rotation_global_errors": rm["rotation_global_errors"],
            "per_scene_global": rm["per_scene_global"], "n_components": rm["n_components"],
            "components": rm["components"], "total_nfev": rm["total_nfev"], "time_s": rm["time_s"],
            "rotations_root_gauge": rm["rotations_root_gauge"],
            "eval_edges_by_category": eval_edges["by_category"],
            "reliable_same_scene_ra_implied_vs_gt": eval_edges["reliable_same_scene_ra_implied_vs_gt"],
            "all_same_scene_ra_implied_vs_gt": eval_edges["all_same_scene_ra_implied_vs_gt"],
        },
        "stage_c": {"keep_edges_post_ra_lt5deg": stat_a["keep_edges"], "components_debug": pipe_rad["valid_components_debug"],
                    "ta_diag": pipe_rad["ta_diag"]},
        "centers_eval_TA": ta_centers_eval["overall"],
        "centers_eval_TA_per_scene": {sc: {"n_estimated": v.get("n_estimated"),
                                            "abs_median": v.get("umeyama_center_err_abs", {}).get("median"),
                                            "abs_rms": v.get("umeyama_center_err_abs_rms"),
                                            "rel_median": v.get("umeyama_center_err_rel_median"),
                                            "rel_rms": v.get("umeyama_center_err_rel_rms")}
                                       for sc, v in ta_centers_eval["per_scene"].items()},
        "centers_TA_root_gauge_normalized": {nm: (None if pipe_rad["centers_base"][nm] is None else np.asarray(pipe_rad["centers_base"][nm]).tolist()) for nm in base["names"]},
        "pool_stats": pipe_rad["pool_stats"],
        "components_same_node_sets_as_baseline": structure_same,
        "component_nodes": {str(cid): nodes_by_comp_rad[cid] for cid in sorted(nodes_by_comp_rad)},
        "timings_s": pipe_rad["timings"],
    }
    # baseline reference summary (fresh primary + archived)
    res["baseline_reference"] = {
        "primary_fresh_RA_median_deg": primary_ra_med,
        "primary_fresh_TA_overall": primary_ta_ov,
        "primary_fresh_TA_per_scene": {sc: {"abs_median": v.get("umeyama_center_err_abs", {}).get("median"),
                                             "abs_rms": v.get("umeyama_center_err_abs_rms"),
                                             "rel_median": v.get("umeyama_center_err_rel_median"),
                                             "rel_rms": v.get("umeyama_center_err_rel_rms")}
                                        for sc, v in primary_ta_eval["per_scene"].items()},
        "primary_fresh_RArange": primary_ra_errors,
        "stored_SBW_det": {k: v for k, v in BASE_DET.items()},
        "stored_SBW_5seed": BASE_5SEED,
        "stored_SBW_per_seed": {str(sd): {k: sbw_runs[str(sd)]["metric_summary"][k] for k in ("score_percent", "mAA_percent", "clusterness_percent", "A_over_52")}
                                for sd in SEEDS5},
        "stored_C1_det": {"score_percent": 57.53424657534247, "mAA_percent": 40.38461538461539, "rel_rms_pct": 0.8717218715371483,
                          "abs_median_mm": 25.16621637459111, "abs_rms_mm": 36.09014107330941, "rot_median_deg": 0.29964364023598555},
        "stored_EXP056_ConsensusInit": {"score_percent": 55.55555555555556, "mAA_percent": 38.46153846153847, "rel_rms_pct": 0.8896,
                                        "rot_median_deg": 0.33761746201710696},
        "stored_EXP057_ConsensusDirect": {"score_percent": 57.53424657534247, "mAA_percent": 40.38461538461539, "rel_rms_pct": 0.8446241351210699,
                                          "rot_median_deg": 0.34832386266767945},
        "COLMAP_ref": COLMAP_REF,
    }
    # primary pipeline pool stats stored from pipe
    res["radialk_pipeline"]["baseline_primary_pool_stats"] = {
        f"comp{cid}": {k: pipe["pools"][cid]["stats"][k] for k in ("n_nodes", "n_edges", "n_conflicts_discarded",
                                                                   "n_tracks_ge2", "n_unique_keypoint_observations")}
        | {"triangulation": pipe["pools"][cid]["stats"]["triangulation"]}
        for cid in sorted(pipe["pools"])}
    res["radialk_pipeline"]["new_pool_stats_compact"] = {
        f"comp{cid}": {k: pipe_rad["pools"][cid]["stats"][k] for k in ("n_nodes", "n_edges", "n_conflicts_discarded",
                                                                      "n_tracks_ge2", "n_unique_keypoint_observations")}
        | {"triangulation": pipe_rad["pools"][cid]["stats"]["triangulation"]}
        for cid in sorted(pipe_rad["pools"])}

    # pool change vs baseline (record; flag if valid points / len3plus decrease >10%)
    pool_change = {}
    pools_significantly_reduced = False
    for cid in sorted(pipe_rad["pools"]):
        b = pipe["pools"][cid]["stats"]["triangulation"]
        n = pipe_rad["pools"][cid]["stats"]["triangulation"]
        def rel_ch(a, bb):
            return float((n[a] - b[bb]) / b[bb]) if b[bb] else None
        rec_c = {"n_valid_points_base": int(b["n_valid_points"]), "n_valid_points_new": int(n["n_valid_points"]),
                 "rel_change_valid_points": rel_ch("n_valid_points", "n_valid_points"),
                 "n_valid_multiview_len3plus_base": int(b["n_valid_multiview_len3plus"]),
                 "n_valid_multiview_len3plus_new": int(n["n_valid_multiview_len3plus"]),
                 "rel_change_len3plus": rel_ch("n_valid_multiview_len3plus", "n_valid_multiview_len3plus"),
                 "n_tracks_ge2_base": int(pipe["pools"][cid]["stats"]["n_tracks_ge2"]),
                 "n_tracks_ge2_new": int(pipe_rad["pools"][cid]["stats"]["n_tracks_ge2"]),
                 "n_conflicts_base": int(pipe["pools"][cid]["stats"]["n_conflicts_discarded"]),
                 "n_conflicts_new": int(pipe_rad["pools"][cid]["stats"]["n_conflicts_discarded"]),
                 "valid_obs_rms_px_base": b["valid_obs_reproj_px"], "valid_obs_rms_px_new": n["valid_obs_reproj_px"],
                 "valid_parallax_deg_base": b["valid_parallax_deg"], "valid_parallax_deg_new": n["valid_parallax_deg"],
                 "valid_min_depth_base": b["valid_min_depth"], "valid_min_depth_new": n["valid_min_depth"]}
        if (rec_c["rel_change_len3plus"] is not None and rec_c["rel_change_len3plus"] < -0.10) or \
                (rec_c["rel_change_valid_points"] is not None and rec_c["rel_change_valid_points"] < -0.10):
            pools_significantly_reduced = True
        pool_change[f"comp{cid}"] = rec_c
    res["radialk_pipeline"]["pool_change_vs_baseline"] = pool_change
    res["radialk_pipeline"]["pool_significantly_reduced_gt10pct"] = bool(pools_significantly_reduced)
    # log pipeline summary
    rc = res["radialk_pipeline"]["stage_a"]
    log(f"  Stage A radial K: pairs={rc['n_pairs_considered']} degenerate={rc['n_degenerate_E']} reliable={rc['n_reliable_edges']} "
        f"(same={rc['reliable_edges_same_scene']}, cross={rc['reliable_edges_cross_scene']}, outlier={rc['reliable_edges_outlier_involved']}) | "
        f"same-scene reliable rel-rot med/p90={rc['rel_rot_err_deg_reliable_same_scene']['median']:.3f}/{rc['rel_rot_err_deg_reliable_same_scene']['p90']:.3f} deg")
    log(f"  Stage B RA radial K: median global rot err={rm['rotation_global_median_deg']:.4f} deg (primary fresh {primary_ra_med:.4f} deg) | "
        f"components={rm['n_components']} nfev={rm['total_nfev']} | RA-implied same-scene rel err med={eval_edges['reliable_same_scene_ra_implied_vs_gt']['median']:.4f} deg")
    log(f"  Stage C TA radial K: keep_edges(<5deg)={stat_a['keep_edges']} -> valid components={len(pipe_rad['comp_records'])} "
        f"nodes={ {cid: len(nodes_by_comp_rad[cid]) for cid in sorted(nodes_by_comp_rad)} } same_nodes_as_baseline={structure_same}")
    log(f"  TA centers eval: new relMed={new_ta_ov['rel_err_median']*100:.4f}% relRMS={new_ta_ov['rel_err_rms']*100:.4f}% absMed={new_ta_ov['abs_err']['median']:.4f}m | "
        f"primary relMed={primary_ta_ov['rel_err_median']*100:.4f}% relRMS={primary_ta_ov['rel_err_rms']*100:.4f}% absMed={primary_ta_ov['abs_err']['median']:.4f}m")
    for cid in sorted(pipe_rad["pools"]):
        pc = pool_change[f"comp{cid}"]
        log(f"  tracks pool comp{cid}: valid {pc['n_valid_points_base']}->{pc['n_valid_points_new']} ({pc['rel_change_valid_points']*100:+.2f}%) len>=3 {pc['n_valid_multiview_len3plus_base']}->{pc['n_valid_multiview_len3plus_new']} ({pc['rel_change_len3plus']*100:+.2f}%) conflicts {pc['n_conflicts_base']}->{pc['n_conflicts_new']}")
    for ck in sorted(pipe_rad["ta_diag"]):
        td = pipe_rad["ta_diag"][ck]
        log(f"  TA {ck}: nodes={td['n_nodes']} edges={td['n_edges']} root={td['root'].replace('.png','')} lin_eigap={td['linear']['eigen_gap_1_0']:.2e} sign_flip={td['linear']['sign_flipped_by_oriented_score']} "
            f"nl success/status/nfev={td['nonlinear']['success']}/{td['nonlinear']['status']}/{td['nonlinear']['nfev']} cost {td['nonlinear']['cost_initial_computed']:.5f}->{td['nonlinear']['cost_final_computed']:.5f} residual_med {td['nonlinear']['edge_dir_residual_deg_after']['median']:.3f}deg")

    # ---------------- 3. deterministic + 5 seeds: radial-K-reinit -> S3 -> SBW S4 ----------------
    log("\n[3] RadialK-Reinit SBW-2000 runs (det + seeds 101/202/303/404/505): new init -> fresh pinhole jointR -> S1-S3 -> V2 -> SBW -> S4 cap4800")
    run_keys = ["det"] + [str(s) for s in SEEDS5]
    run_recs = {}
    run_gates = {}
    run_pair = {}
    run_init_summary = {}
    # Optional developer-only checkpoint load for post-analysis debugging (never used for final clean run).
    load_ckpt = os.environ.get("EXP058_LOAD_CKPT", "")
    run_keys_to_run = run_keys
    if load_ckpt:
        if not os.path.isfile(load_ckpt):
            raise RuntimeError(f"EXP058_LOAD_CKPT set but file missing: {load_ckpt}")
        ck = json.load(open(load_ckpt, "r", encoding="utf-8"))
        run_recs = ck["recs"]; run_gates = ck["gates"]; run_pair = ck["pair"]; run_init_summary = ck["init"]
        res["run_compact"] = ck["run_compact"]
        for key in run_keys:
            if key not in run_recs:
                continue
            tag = "RadialKReinit_det" if key == "det" else f"RadialKReinit_seed{key}"
            res["runs"][tag] = run_recs[key]; res["gates"][tag] = run_gates[key]
            res["pair_coverage_checks"][tag] = run_pair[key]
            tim_s = run_recs[key].get("timings_s", {})
            timings[f"run_{tag}_s"] = float(tim_s.get("total_s", 0.0))
            timings[f"run_{tag}_prepare_s3_s"] = float(tim_s.get("prepare_s3_s", 0.0))
            timings[f"run_{tag}_s4_s"] = float(tim_s.get("s4_branch_s", 0.0))
        run_keys_to_run = [k for k in run_keys if k not in run_recs]
        log(f"  [developer checkpoint load] loaded {sorted(run_recs.keys())} from {os.path.basename(load_ckpt)}; remaining={run_keys_to_run}")
    for key in run_keys_to_run:
        sd = None if key == "det" else int(key)
        sel_mode = "baseline_top2000" if key == "det" else "random_uniform_multiview_2000"
        tag = "RadialKReinit_det" if key == "det" else f"RadialKReinit_seed{key}"
        log(f"\n===== RUN {tag} (sel_mode={sel_mode}, seed={sd}) =====")
        t_run0 = time.perf_counter()
        t_p = time.perf_counter()
        shared = M46.prepare_s3_046(sel_mode, sd, base, pipe_rad)
        t_prep = float(time.perf_counter() - t_p)
        s3_nfev = {f"comp{cid}": [int(h["nfev"]) for h in shared["s3_by_comp"][cid]["stages_s3"]] for cid in sorted(shared["s3_by_comp"])}
        s3_status = {f"comp{cid}": [int(h["status"]) for h in shared["s3_by_comp"][cid]["stages_s3"]] for cid in sorted(shared["s3_by_comp"])}
        s3_success = {f"comp{cid}": [bool(h["success"]) for h in shared["s3_by_comp"][cid]["stages_s3"]] for cid in sorted(shared["s3_by_comp"])}
        log(f"  shared prep: sel { {ck: int(shared['sel_stats'][ck]['baseline']['n_selected_observations']) for ck in shared['sel_stats']} } obs | "
            f"S1-S3 nfev {s3_nfev} status {s3_status} | prep={t_prep:.2f}s")
        # pre-BA initialization evaluation (pinhole jointR state; eval only)
        t_ie = time.perf_counter()
        init_states = {cid: {"C": shared["pinhole"][cid]["rJ"]["C"], "R": shared["pinhole"][cid]["rJ"]["R"]}
                       for cid in sorted(shared["pinhole"])}
        if set(nodes_by_comp_rad.keys()) == {0, 1}:
            ev_init = M39.evaluate_states_039(base, scene_map_rad, init_states, nodes_by_comp_rad,
                                              f"init_{tag}", os.path.join(TMP_DIR, f"init_{tag}.csv"))
            init_sum = M56.summarize_ev_056(ev_init, nodes_by_comp_rad)
            init_sum_compact = {k: v for k, v in init_sum.items() if k not in ("per_camera",)}
            rp_init = ev_init["rotation_eval"]["overall_per_scene_aligned"]["per_image"]
            init_sum_compact["rot_rms_deg"] = float(np.sqrt(np.mean(np.square(list(rp_init.values())))))
        else:
            init_sum_compact = {"note": "not evaluated: component node sets differ from expected 2 components"}
        t_init_eval = float(time.perf_counter() - t_ie)
        # SBW S4 branch
        t_s4 = time.perf_counter()
        states, ba_infos, per_comp_s, t_s4_branch = M48.solve_branch_sbw_048(shared, base)
        t_eval0 = time.perf_counter()
        out_sub_name = SUBS[key]; out_sub_path = os.path.join(EXP_DIR, out_sub_name)
        ev = M39.evaluate_states_039(base, scene_map_rad, states, nodes_by_comp_rad, tag, out_sub_path)
        t_eval = float(time.perf_counter() - t_eval0)
        flow_s = float(time.perf_counter() - t_run0)
        tim_s = {"selection_aug_s": shared["timings"]["selection_s"], "pinhole_ba_s": shared["timings"]["pinhole_ba_s"],
                 "s3_shared_s": shared["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4_branch),
                 "s4_branch_s": float(t_s4_branch), "eval_s": t_eval, "init_extra_eval_s": t_init_eval,
                 "total_s": flow_s, "s4_per_comp_s": per_comp_s, "prepare_s3_s": t_prep}
        rec = M48.build_sbw_record_048(tag, ("variant_RadialK_Reinit_SBW_deterministic" if key == "det" else "variant_RadialK_Reinit_SBW_multiseed"),
                                       f"RadialK-Reinit SBW-2000 {tag}: SBW_det radial K -> new Stage A/RA/TA init, unchanged tracks/sampling/S1-S4/V2/SBW",
                                       sel_mode, sd, shared, base, pipe_rad, states, ba_infos, ev, tim_s, out_sub_name)
        rec = M48.finalize_sbw_record_048(rec, shared, states, ba_infos, ev, nodes_by_comp_rad)
        rec["variant_tag"] = "RadialK_Reinit_SBW"
        rec["init_mode"] = "radialK_reinit_RA_TA_primaryK_tracks_BA"
        rec["preba_init_summary"] = init_sum_compact
        rec["pool_stats_used"] = {f"comp{cid}": pipe_rad["pools"][cid]["stats"]["triangulation"] for cid in sorted(pipe_rad["pools"])}
        pcv = M46.pair_cov_check_046(rec, pipe_rad, base, sel_mode, sd)
        gate = gate_sbw_058(rec, pcv, shared, states, nodes_by_comp_rad)
        csv_chk = M56.verify_submission_csv_056(out_sub_path, base["imc_metric"], base["names"], scene_map_rad)
        gate["csv_verify"] = csv_chk
        gate["run_gate_plus_csv_ok"] = bool(gate["run_gate_ok"] and csv_chk["passed"])
        rec["gate_ok"] = bool(gate["run_gate_ok"])
        rec["gate_plus_csv_ok"] = bool(gate["run_gate_plus_csv_ok"])
        run_recs[key] = rec; run_gates[key] = gate; run_pair[key] = pcv
        res["runs"][tag] = rec; res["gates"][tag] = gate; res["pair_coverage_checks"][tag] = pcv
        res["run_compact"][tag] = compact_row_058(rec, gate, pcv["passed"])
        run_init_summary[key] = init_sum_compact
        for ck in ("comp0", "comp1"):
            if ck not in gate["components"]:
                continue
            gc = gate["components"][ck]; b = rec["ba"][ck]
            log(f"  [{tag} {ck}] stages nfev={[x['nfev'] for x in gc['stages']]} status={[x['status'] for x in gc['stages']]} strict2={gc['stages_all_strict2_noncap']} "
                f"stable_gauge={gc['stable_gauge']['stable_ok']} (stable {gc['stable_gauge']['stable_root_rotation_geodesic_vs_init_deg']:.2e}deg / legacy {gc['stable_gauge']['legacy_trace_root_rotation_geodesic_vs_init_deg']:.2e}deg) "
                f"FD={gc['jacobian_fd_max_rel_err']:.2e} minDepth={gc['min_depth_after']:.4f} cost {gc['cost_initial_final_dataset_final_objective']:.2f}->{gc['cost_final_final_dataset_final_objective']:.2f}")
            log(f"      k[{gc['k_range'][0]:+.5f},{gc['k_range'][1]:+.5f}] f/f0[{gc['f_ratio_range'][0]:.5f},{gc['f_ratio_range'][1]:.5f}] wObsRMS={gc['weighted_obs_rms_after_px']:.4f}px unwObsRMS={gc['unweighted_obs_rms_after_px']:.4f}px "
                f"alpha[{gc['alpha_min']:.4f},{gc['alpha_max']:.4f}] clip_lo/hi={gc['n_clipped_lo_0p5']}/{gc['n_clipped_hi_2p0']} guard={len(gc['base_v2_guard_binding_images'])} "
                f"w[{gc['scaled_weight_min']:.4f},{gc['scaled_weight_max']:.4f}] minBase/ScaledFrac={gc['min_base_weight_frac_image']:.5f}/{gc['min_scaled_weight_frac_image']:.5f} "
                f"pairs={gc['coverage_extra']['after_pair_covered']}/{gc['coverage_extra']['after_pair_possible']} (lt5={gc['coverage_extra']['after_pairs_lt5']}) tracks={gc['coverage_extra']['n_tracks_after']} obs={gc['coverage_extra']['n_obs_after']} zeroObs={len(gc['coverage_extra']['zero_obs_images'])}")
        ms = rec["metric_summary"]; cs = rec["centers_summary"]
        log(f"  {tag} gate={gate['run_gate_ok']} csv={csv_chk['passed']} pair={pcv['passed']} reasons={gate['reasons']}")
        log(f"  {tag} EVAL: score={ms['score_percent']:.4f}% mAA={ms['mAA_percent']:.4f}% cluster={ms['clusterness_percent']:.1f}% A={ms['A_over_52'][0]}/{ms['A_over_52'][1]} | "
            f"absMed={cs['abs_median']*1000:.3f}mm absRMS={cs['abs_rms']*1000:.3f}mm relMed={cs['rel_median']*100:.4f}% relRMS={cs['rel_rms']*100:.4f}% rotMed={rec['rotation_global_median_deg']:.4f}deg | "
            f"sha={rec['submission_sha256'][:16]}.. | flow={flow_s:.2f}s (prep {t_prep:.2f}s + S4 {t_s4_branch:.2f}s + eval {t_eval:.2f}s)")
        if init_sum_compact.get("score_percent") is not None:
            log(f"  {tag} pre-BA init (pinhole jointR): score={init_sum_compact['score_percent']:.4f}% mAA={init_sum_compact['mAA_percent']:.4f}% A={init_sum_compact['A_over_52'][0]} | "
                f"absMed={init_sum_compact['abs_median_m']*1000:.3f}mm relRMS={init_sum_compact['rel_rms']*100:.4f}% rotMed={init_sum_compact['rot_median_deg']:.4f}deg")
        timings[f"run_{tag}_s"] = flow_s
        timings[f"run_{tag}_prepare_s3_s"] = t_prep
        timings[f"run_{tag}_s4_s"] = float(t_s4_branch)
        # checkpoint for post-analysis recovery (inside EXP-058_tmp, cleaned at end)
        try:
            write_json(os.path.join(TMP_DIR, "checkpoint_runs.json"),
                       {"recs": run_recs, "gates": run_gates, "pair": run_pair, "init": run_init_summary,
                        "run_compact": res["run_compact"], "done_keys": [k for k in run_keys if k in run_recs],
                        "pipe_rad": {k: v for k, v in pipe_rad.items() if k not in ("ra", "pools")},
                        "pool_stats": {str(cid): pipe_rad["pools"][cid]["stats"] for cid in pipe_rad["pools"]},
                        "baseline_pool_stats": {str(cid): pipe["pools"][cid]["stats"] for cid in pipe["pools"]}})
        except Exception as ex:
            log(f"  [warn] checkpoint write failed: {ex}")
    res["init_evals"] = {"per_run": run_init_summary,
                         "orig_pinhole_jointR_init_det_archive": r56["orig_init_eval"]["summary"]}

    # ---------------- 4. paired comparisons, 5-seed summary, criteria ----------------
    log("\n[4] Paired comparison vs archived SBW-2000 (same det / same seeds): metric, centers, rotation, per-camera, spread, Horn")

    def _summ_from_rec(rec):
        s = M56.summarize_eval_056(rec)
        return {k: v for k, v in s.items() if k != "per_camera"}

    new_summ = {key: _summ_from_rec(run_recs[key]) for key in run_keys}
    sbw_summ = {key: _summ_from_rec(sbw_runs[key]) for key in run_keys}
    # validate baseline summaries vs frozen literals
    base_consistency = {
        "det_score_diff": abs(sbw_summ["det"]["score_percent"] - BASE_DET["score"]),
        "det_relRMS_diff": abs(sbw_summ["det"]["rel_rms"] - BASE_DET["rel_rms"]),
        "det_rotMed_diff": abs(sbw_summ["det"]["rot_median_deg"] - BASE_DET["rot_med"]),
    }
    for metric_key, bk in (("score_percent", "score_mean"), ("mAA_percent", "mAA_mean"), ("rel_rms", "rel_rms_mean"),
                           ("rot_median_deg", "rot_med_mean")):
        m = float(np.mean([sbw_summ[str(sd)][metric_key] for sd in SEEDS5]))
        base_consistency[f"5seed_{metric_key}_mean_diff"] = abs(m - float(BASE_5SEED[bk]))
    base_ref_ok = bool(max(base_consistency.values()) < 1e-9)

    metrics_map = [("score", "score_percent", "pp"), ("mAA", "mAA_percent", "pp"),
                   ("abs_median", "abs_median_m", "mm"), ("abs_rms", "abs_rms_m", "mm"),
                   ("rel_median", "rel_median", "pp"), ("rel_rms", "rel_rms", "pp"),
                   ("rot_median", "rot_median_deg", "deg")]
    paired = {"per_run": {}, "five_seed": {}}
    for key in run_keys:
        n = new_summ[key]; b = sbw_summ[key]
        d = {
            "score_pp": float(n["score_percent"] - b["score_percent"]),
            "mAA_pp": float(n["mAA_percent"] - b["mAA_percent"]),
            "A_hits": int(n["A_over_52"][0] - b["A_over_52"][0]),
            "abs_median_mm": float((n["abs_median_m"] - b["abs_median_m"]) * 1000.0),
            "abs_rms_mm": float((n["abs_rms_m"] - b["abs_rms_m"]) * 1000.0),
            "rel_median_pp": float((n["rel_median"] - b["rel_median"]) * 100.0),
            "rel_rms_pp": float((n["rel_rms"] - b["rel_rms"]) * 100.0),
            "rot_median_deg": float(n["rot_median_deg"] - b["rot_median_deg"]),
        }
        paired["per_run"][key] = {"new": n, "sbw": b, "delta": d,
                                  "ratio_rel_rms": float(n["rel_rms"] / b["rel_rms"]),
                                  "ratio_rot_med": float(n["rot_median_deg"] / b["rot_median_deg"]),
                                  "ratio_abs_rms": float(n["abs_rms_m"] / b["abs_rms_m"])}
        log(f"  paired [{key}] NEW vs SBW: Δscore={d['score_pp']:+.4f}pp ΔmAA={d['mAA_pp']:+.4f}pp ΔA={d['A_hits']:+d} ΔabsMed={d['abs_median_mm']:+.3f}mm ΔabsRMS={d['abs_rms_mm']:+.3f}mm ΔrelMed={d['rel_median_pp']:+.4f}pp ΔrelRMS={d['rel_rms_pp']:+.4f}pp ΔrotMed={d['rot_median_deg']:+.4f}deg")
    # 5-seed summaries
    five = {}
    for who, summ in (("new", new_summ), ("sbw", sbw_summ)):
        vals = [summ[str(sd)] for sd in SEEDS5]
        five[who] = {
            "score_percent": vec_stats_058([v["score_percent"] for v in vals]),
            "mAA_percent": vec_stats_058([v["mAA_percent"] for v in vals]),
            "clusterness_percent": vec_stats_058([v["clusterness_percent"] for v in vals]),
            "A_over_52": vec_stats_058([v["A_over_52"][0] for v in vals]),
            "abs_median_mm": vec_stats_058([v["abs_median_m"] * 1000.0 for v in vals]),
            "abs_rms_mm": vec_stats_058([v["abs_rms_m"] * 1000.0 for v in vals]),
            "rel_median_pct": vec_stats_058([v["rel_median"] * 100.0 for v in vals]),
            "rel_rms_pct": vec_stats_058([v["rel_rms"] * 100.0 for v in vals]),
            "rotation_median_deg": vec_stats_058([v["rot_median_deg"] for v in vals]),
        }
    five["delta_mean_new_minus_sbw"] = {
        "score_pp": float(five["new"]["score_percent"]["mean"] - five["sbw"]["score_percent"]["mean"]),
        "mAA_pp": float(five["new"]["mAA_percent"]["mean"] - five["sbw"]["mAA_percent"]["mean"]),
        "A_hits": float(five["new"]["A_over_52"]["mean"] - five["sbw"]["A_over_52"]["mean"]),
        "abs_median_mm": float(five["new"]["abs_median_mm"]["mean"] - five["sbw"]["abs_median_mm"]["mean"]),
        "abs_rms_mm": float(five["new"]["abs_rms_mm"]["mean"] - five["sbw"]["abs_rms_mm"]["mean"]),
        "rel_median_pct": float(five["new"]["rel_median_pct"]["mean"] - five["sbw"]["rel_median_pct"]["mean"]),
        "rel_rms_pct": float(five["new"]["rel_rms_pct"]["mean"] - five["sbw"]["rel_rms_pct"]["mean"]),
        "rotation_median_deg": float(five["new"]["rotation_median_deg"]["mean"] - five["sbw"]["rotation_median_deg"]["mean"]),
    }
    # counts of seeds improved
    imp = {}
    for field in ("score_percent", "mAA_percent", "abs_median_m", "abs_rms_m", "rel_median", "rel_rms", "rot_median_deg"):
        imp[field] = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)][field] < sbw_summ[str(sd)][field] - 1e-12))
    imp["score_strictly_gt"] = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)]["score_percent"] > sbw_summ[str(sd)]["score_percent"] + 1e-9))
    imp["A_gt"] = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)]["A_over_52"][0] > sbw_summ[str(sd)]["A_over_52"][0]))
    imp["A_lt"] = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)]["A_over_52"][0] < sbw_summ[str(sd)]["A_over_52"][0]))
    imp["A_delta_values"] = {str(sd): int(new_summ[str(sd)]["A_over_52"][0] - sbw_summ[str(sd)]["A_over_52"][0]) for sd in SEEDS5}
    five["seed_improved_counts"] = imp
    res["paired_comparison"] = paired
    res["five_seed_summary"] = five
    res["baseline_reference"]["baseline_archived_summary_consistency"] = {"diffs": base_consistency, "ok": base_ref_ok}
    log(f"  5-seed NEW: score {five['new']['score_percent']['mean']:.4f}±{five['new']['score_percent']['std']:.4f}% mAA {five['new']['mAA_percent']['mean']:.4f}±{five['new']['mAA_percent']['std']:.4f}% "
        f"A {five['new']['A_over_52']['mean']:.2f}±{five['new']['A_over_52']['std']:.2f} | relRMS {five['new']['rel_rms_pct']['mean']:.4f}±{five['new']['rel_rms_pct']['std']:.4f}% "
        f"absRMS {five['new']['abs_rms_mm']['mean']:.3f}±{five['new']['abs_rms_mm']['std']:.3f}mm rotMed {five['new']['rotation_median_deg']['mean']:.4f}±{five['new']['rotation_median_deg']['std']:.4f}deg")
    log(f"  5-seed SBW: score {five['sbw']['score_percent']['mean']:.4f}±{five['sbw']['score_percent']['std']:.4f}% mAA {five['sbw']['mAA_percent']['mean']:.4f}±{five['sbw']['mAA_percent']['std']:.4f}% "
        f"A {five['sbw']['A_over_52']['mean']:.2f}±{five['sbw']['A_over_52']['std']:.2f} | relRMS {five['sbw']['rel_rms_pct']['mean']:.4f}±{five['sbw']['rel_rms_pct']['std']:.4f}% "
        f"absRMS {five['sbw']['abs_rms_mm']['mean']:.3f}±{five['sbw']['abs_rms_mm']['std']:.3f}mm rotMed {five['sbw']['rotation_median_deg']['mean']:.4f}±{five['sbw']['rotation_median_deg']['std']:.4f}deg")
    dm = five["delta_mean_new_minus_sbw"]
    log(f"  Δ mean (NEW-SBW): score {dm['score_pp']:+.4f}pp mAA {dm['mAA_pp']:+.4f}pp A {dm['A_hits']:+.2f} relRMS {dm['rel_rms_pct']:+.4f}pp absRMS {dm['abs_rms_mm']:+.3f}mm rotMed {dm['rotation_median_deg']:+.4f}deg | improved counts={imp}")

    # ---------------- 5. per-camera, low-support, spread ----------------
    log("\n[5] Per-camera comparison, fixed low-support 6 group, 5-seed spread (common reference = archived SBW_det poses)")
    per_cam = {}
    for nm in all_nodes:
        cid = int(0 if nm in nodes_by_comp_base[0] else 1)
        ndet = run_recs["det"]["per_camera"][nm]; bdet = sbw_runs["det"]["per_camera"][nm]
        entry = {
            "component": cid, "in_low_support_6": bool(nm in LOW_SUPPORT_6),
            "obs_new_det": int(ndet["n_obs"]), "obs_sbw_det": int(bdet["n_obs"]),
            "alpha_new_det": float(ndet["alpha"]), "alpha_sbw_det": float(bdet["alpha"]),
            "new_det": {"abs_mm": float(ndet["gt_abs_err_m"] * 1000.0), "rel_pct": float(ndet["gt_rel_err"] * 100.0),
                        "rot_deg": float(ndet["gt_rot_err_deg"])},
            "sbw_det": {"abs_mm": float(bdet["gt_abs_err_m"] * 1000.0), "rel_pct": float(bdet["gt_rel_err"] * 100.0),
                        "rot_deg": float(bdet["gt_rot_err_deg"])},
            "new_seeds": {}, "sbw_seeds": {},
        }
        for sd in SEEDS5:
            n = run_recs[str(sd)]["per_camera"][nm]; b = sbw_runs[str(sd)]["per_camera"][nm]
            entry["new_seeds"][str(sd)] = {"abs_mm": float(n["gt_abs_err_m"] * 1000.0), "rel_pct": float(n["gt_rel_err"] * 100.0),
                                           "rot_deg": float(n["gt_rot_err_deg"]), "obs": int(n["n_obs"]), "alpha": float(n["alpha"])}
            entry["sbw_seeds"][str(sd)] = {"abs_mm": float(b["gt_abs_err_m"] * 1000.0), "rel_pct": float(b["gt_rel_err"] * 100.0),
                                           "rot_deg": float(b["gt_rot_err_deg"]), "obs": int(b["n_obs"]), "alpha": float(b["alpha"])}
        for who in ("new", "sbw"):
            entry[who + "_mean5"] = {
                "abs_mm": float(np.mean([entry[who + "_seeds"][str(sd)]["abs_mm"] for sd in SEEDS5])),
                "rel_pct": float(np.mean([entry[who + "_seeds"][str(sd)]["rel_pct"] for sd in SEEDS5])),
                "rot_deg": float(np.mean([entry[who + "_seeds"][str(sd)]["rot_deg"] for sd in SEEDS5])),
            }
            entry[who + "_seeds_improved_abs_count"] = int(sum(
                1 for sd in SEEDS5 if entry[who + "_seeds"][str(sd)]["abs_mm"] <
                entry[("sbw" if who == "new" else "new") + "_seeds"][str(sd)]["abs_mm"] - 1e-9))
            entry[who + "_seeds_improved_rot_count"] = int(sum(
                1 for sd in SEEDS5 if entry[who + "_seeds"][str(sd)]["rot_deg"] <
                entry[("sbw" if who == "new" else "new") + "_seeds"][str(sd)]["rot_deg"] - 1e-9))
        entry["delta_det"] = {k: float(entry["new_det"][k] - entry["sbw_det"][k]) for k in ("abs_mm", "rel_pct", "rot_deg")}
        entry["delta_mean5"] = {k: float(entry["new_mean5"][k] - entry["sbw_mean5"][k]) for k in ("abs_mm", "rel_pct", "rot_deg")}
        entry["ratio_mean5_abs"] = float(entry["new_mean5"]["abs_mm"] / entry["sbw_mean5"]["abs_mm"])
        entry["ratio_mean5_rot"] = float(entry["new_mean5"]["rot_deg"] / entry["sbw_mean5"]["rot_deg"])
        per_cam[nm] = entry
    res["per_camera_comparison"] = per_cam
    # low support group summaries
    def _group_stats(cams, who):
        det_abs = [per_cam[c]["new_det" if who == "new" else "sbw_det"]["abs_mm"] for c in cams]
        det_rot = [per_cam[c]["new_det" if who == "new" else "sbw_det"]["rot_deg"] for c in cams]
        m5_abs = [per_cam[c][who + "_mean5"]["abs_mm"] for c in cams]
        m5_rot = [per_cam[c][who + "_mean5"]["rot_deg"] for c in cams]
        seed_abs = {str(sd): float(np.mean([per_cam[c][who + "_seeds"][str(sd)]["abs_mm"] for c in cams])) for sd in SEEDS5}
        seed_rot = {str(sd): float(np.mean([per_cam[c][who + "_seeds"][str(sd)]["rot_deg"] for c in cams])) for sd in SEEDS5}
        return {"n": len(cams), "cameras": cams, "det_mean_abs_mm": float(np.mean(det_abs)), "det_mean_rot_deg": float(np.mean(det_rot)),
                "mean5_abs_mm": float(np.mean(m5_abs)), "mean5_rot_deg": float(np.mean(m5_rot)),
                "per_seed_mean_abs_mm": seed_abs, "per_seed_mean_rot_deg": seed_rot}
    non_target = [nm for nm in all_nodes if nm not in LOW_SUPPORT_6]
    low = {"fixed_group": LOW_SUPPORT_6, "groups": {}, "new_dynamic_group": {}}
    for gname, cams in (("target6", LOW_SUPPORT_6), ("non_target13", non_target), ("all19", all_nodes)):
        gn = _group_stats(cams, "new"); gb = _group_stats(cams, "sbw")
        low["groups"][gname] = {"new": gn, "sbw": gb,
                                "ratio_mean5_abs": float(gn["mean5_abs_mm"] / gb["mean5_abs_mm"]),
                                "ratio_mean5_rot": float(gn["mean5_rot_deg"] / gb["mean5_rot_deg"]),
                                "ratio_det_abs": float(gn["det_mean_abs_mm"] / gb["det_mean_abs_mm"]),
                                "ratio_det_rot": float(gn["det_mean_rot_deg"] / gb["det_mean_rot_deg"]),
                                "n_cameras_abs_improved": int(sum(1 for c in cams if per_cam[c]["ratio_mean5_abs"] < 1.0 - 1e-12))}
    # new det dynamic low-support group (GT-free obs<=Q1) for reporting
    new_det_targets = {}
    for cid in sorted(nodes_by_comp_rad):
        ck = f"comp{cid}"
        obs_counts = run_recs["det"]["selection"][ck]["obs_base_counts"]
        targets, info = M48.low_support_from_obs(obs_counts, nodes_by_comp_rad[cid])
        new_det_targets[ck] = {"targets": targets, "targets_short": [x.replace(".png", "") for x in targets],
                               "q1": info["q1"], "median": info["median"]}
    low["new_dynamic_group"] = {"per_comp": new_det_targets,
                                "identical_to_fixed_six": bool(sorted([x for v in new_det_targets.values() for x in v["targets"]]) == sorted(LOW_SUPPORT_6))}
    # worst cameras
    for who, key in (("new", "new"), ("sbw", "sbw")):
        ab = {nm: per_cam[nm][who + "_mean5"]["abs_mm"] for nm in all_nodes}
        ro = {nm: per_cam[nm][who + "_mean5"]["rot_deg"] for nm in all_nodes}
        ka = max(ab, key=ab.get); kr = max(ro, key=ro.get)
        low[f"worst_mean5_{who}"] = {"worst_abs_camera": ka, "worst_abs_mm": float(ab[ka]),
                                     "worst_rot_camera": kr, "worst_rot_deg": float(ro[kr])}
        abd = {nm: per_cam[nm][who + "_det"]["abs_mm"] for nm in all_nodes}
        rod = {nm: per_cam[nm][who + "_det"]["rot_deg"] for nm in all_nodes}
        kad = max(abd, key=abd.get); krd = max(rod, key=rod.get)
        low[f"worst_det_{who}"] = {"worst_abs_camera": kad, "worst_abs_mm": float(abd[kad]),
                                   "worst_rot_camera": krd, "worst_rot_deg": float(rod[krd])}
    low["per_camera_improved_counts"] = {
        "det_abs": int(sum(1 for nm in all_nodes if per_cam[nm]["delta_det"]["abs_mm"] < -1e-9)),
        "det_rot": int(sum(1 for nm in all_nodes if per_cam[nm]["delta_det"]["rot_deg"] < -1e-9)),
        "mean5_abs": int(sum(1 for nm in all_nodes if per_cam[nm]["delta_mean5"]["abs_mm"] < -1e-9)),
        "mean5_rot": int(sum(1 for nm in all_nodes if per_cam[nm]["delta_mean5"]["rot_deg"] < -1e-9)),
    }
    res["low_support"] = low
    for gname in ("target6", "non_target13", "all19"):
        g = low["groups"][gname]
        log(f"  group {gname}: NEW/SBW mean5 abs {g['new']['mean5_abs_mm']:.3f}/{g['sbw']['mean5_abs_mm']:.3f}mm (ratio {g['ratio_mean5_abs']:.4f}, {g['n_cameras_abs_improved']}/{g['new']['n']} cameras), "
            f"rot {g['new']['mean5_rot_deg']:.4f}/{g['sbw']['mean5_rot_deg']:.4f}deg (ratio {g['ratio_mean5_rot']:.4f}) | det ratio abs {g['ratio_det_abs']:.4f}")
    log(f"  per-camera improved counts: {low['per_camera_improved_counts']} | worst det NEW {low['worst_det_new']['worst_abs_camera'].replace('.png','')} {low['worst_det_new']['worst_abs_mm']:.2f}mm / "
        f"{low['worst_det_new']['worst_rot_camera'].replace('.png','')} {low['worst_det_new']['worst_rot_deg']:.4f}deg | SBW {low['worst_det_sbw']['worst_abs_camera'].replace('.png','')} {low['worst_det_sbw']['worst_abs_mm']:.2f}mm / {low['worst_det_sbw']['worst_rot_camera'].replace('.png','')} {low['worst_det_sbw']['worst_rot_deg']:.4f}deg")
    log(f"  new det dynamic low-support group identical_to_fixed_six={low['new_dynamic_group']['identical_to_fixed_six']}: {low['new_dynamic_group']['per_comp']}")

    # spread: common reference = archived SBW_det poses; scale_ref = SBW_det scene RMS
    t_sp = time.perf_counter()
    def _poses_np(rec):
        return {nm: {"c": np.asarray(v["c"], dtype=np.float64), "R": np.asarray(v["R"], dtype=np.float64)}
                for nm, v in rec["poses_final"].items()}
    ref_poses = _poses_np(sbw_runs["det"])
    scale_ref = M44.scene_scales_044(ref_poses, nodes_by_comp_base)
    new_pose_list = [_poses_np(run_recs[k]) for k in run_keys]
    sbw_pose_list = [_poses_np(sbw_runs[k]) for k in run_keys]
    sp_new, _ = M44.cross_solution_spread(new_pose_list, ref_poses, nodes_by_comp_base, scale_ref)
    sp_sbw, _ = M44.cross_solution_spread(sbw_pose_list, ref_poses, nodes_by_comp_base, scale_ref)
    def _sp_group(sp, cams):
        return {"n": len(cams), "mean_spread_rel_pct": float(np.mean([sp[c]["center_spread_rel_rms"] for c in cams]) * 100.0),
                "mean_spread_mm": float(np.mean([sp[c]["center_spread_rms_m"] for c in cams]) * 1000.0),
                "mean_rot_spread_deg": float(np.mean([sp[c]["rot_spread_rms_deg"] for c in cams]))}
    sp_out = {"reference": "EXP-048 SBW_det archived poses (common for both sets)", "scale_ref_m": scale_ref,
              "n_solutions_each": len(run_keys), "groups": {}, "per_camera": {}}
    for gname, cams in (("target6", LOW_SUPPORT_6), ("non_target13", non_target), ("all19", all_nodes)):
        a = _sp_group(sp_new, cams); b = _sp_group(sp_sbw, cams)
        sp_out["groups"][gname] = {"new": a, "sbw": b,
                                   "ratio_spread_rel": float(a["mean_spread_rel_pct"] / b["mean_spread_rel_pct"]),
                                   "ratio_spread_mm": float(a["mean_spread_mm"] / b["mean_spread_mm"]),
                                   "ratio_rot": float(a["mean_rot_spread_deg"] / b["mean_rot_spread_deg"])}
    for nm in all_nodes:
        sp_out["per_camera"][nm] = {"component": per_cam[nm]["component"],
                                    "new_spread_mm": float(sp_new[nm]["center_spread_rms_m"] * 1000.0),
                                    "sbw_spread_mm": float(sp_sbw[nm]["center_spread_rms_m"] * 1000.0),
                                    "new_spread_rel_pct": float(sp_new[nm]["center_spread_rel_rms"] * 100.0),
                                    "sbw_spread_rel_pct": float(sp_sbw[nm]["center_spread_rel_rms"] * 100.0),
                                    "new_rot_deg": float(sp_new[nm]["rot_spread_rms_deg"]),
                                    "sbw_rot_deg": float(sp_sbw[nm]["rot_spread_rms_deg"]),
                                    "ratio_rel": float(sp_new[nm]["center_spread_rel_rms"] / sp_sbw[nm]["center_spread_rel_rms"]),
                                    "ratio_rot": float(sp_new[nm]["rot_spread_rms_deg"] / sp_sbw[nm]["rot_spread_rms_deg"])}
    res["spread"] = sp_out
    for gname in ("target6", "non_target13", "all19"):
        g = sp_out["groups"][gname]
        log(f"  spread {gname}: NEW rel={g['new']['mean_spread_rel_pct']:.4f}% mm={g['new']['mean_spread_mm']:.3f} rot={g['new']['mean_rot_spread_deg']:.4f}deg | SBW rel={g['sbw']['mean_spread_rel_pct']:.4f}% mm={g['sbw']['mean_spread_mm']:.3f} rot={g['sbw']['mean_rot_spread_deg']:.4f}deg | ratios rel={g['ratio_spread_rel']:.4f} rot={g['ratio_rot']:.4f}")
    timings["spread_s"] = float(time.perf_counter() - t_sp)

    # Horn diagnostics
    t_hd = time.perf_counter()
    horn = {}
    for key in run_keys:
        new_csv = os.path.join(EXP_DIR, SUBS[key]); ref_csv = os.path.join(EXP_DIR, SBW_CSV[key])
        hd = M56.horn_diag_056(new_csv, ref_csv, run_recs[key], sbw_runs[key], base, base["imc_metric"], scene_map_rad)
        horn[key] = hd
        sc_txt = "; ".join(f"{sc}: A={v['hits_by_threshold_A']} B={v['hits_by_threshold_B']}" for sc, v in hd["scenes"].items())
        log(f"  Horn [{key}] NEW vs SBW: total ΔA={hd['total_delta_beyond_hits_A_minus_B']:+d} | {sc_txt}")
        for sc, v in hd["scenes"].items():
            for th, r in v["thresholds"].items():
                if r["beyond_threshold_used"] and r["n_crossing_cameras"] > 0:
                    log(f"      {sc} th={th}m hits {r['hits_B']}->{r['hits_A']} triplet_changed={r['triplet_changed']} crossings: " +
                        "; ".join(f"{c['camera'].replace('.png','')} {c['direction']} resid {c['horn_resid_B_m']*1000:.2f}->{c['horn_resid_A_m']*1000:.2f}mm GTabs {c['gt_abs_mm_B']}->{c['gt_abs_mm_A']}" for c in r["crossings"]))
    res["horn_diagnostics"] = horn
    timings["horn_diag_s"] = float(time.perf_counter() - t_hd)

    # ---------------- 6. decomposition: init (RA/TA/preBA) vs final ----------------
    orig_preba = r56["orig_init_eval"]["summary"]
    new_init_det = run_init_summary["det"]
    decomp = {
        "ra": {"new_radialK_median_deg": rm["rotation_global_median_deg"],
               "primary_primaryK_median_deg": primary_ra_med,
               "ratio_new_over_primary": float(rm["rotation_global_median_deg"] / primary_ra_med),
               "delta_deg": float(rm["rotation_global_median_deg"] - primary_ra_med),
               "exp033_primary_ref_deg": 1.4810008090777305, "exp033_exp025radial_ref_deg": 0.925,
               "new_RA_improved_ge10pct": bool(rm["rotation_global_median_deg"] <= 0.90 * primary_ra_med)},
        "ta": {"new_rel_median": new_ta_ov["rel_err_median"], "new_rel_rms": new_ta_ov["rel_err_rms"],
               "new_abs_median_m": new_ta_ov["abs_err"]["median"], "new_abs_rms_m": new_ta_ov["abs_err_rms"],
               "primary_rel_median": primary_ta_ov["rel_err_median"], "primary_rel_rms": primary_ta_ov["rel_err_rms"],
               "primary_abs_median_m": primary_ta_ov["abs_err"]["median"], "primary_abs_rms_m": primary_ta_ov["abs_err_rms"],
               "ratio_rel_median_new_over_primary": float(new_ta_ov["rel_err_median"] / primary_ta_ov["rel_err_median"]),
               "ratio_rel_rms_new_over_primary": float(new_ta_ov["rel_err_rms"] / primary_ta_ov["rel_err_rms"]),
               "exp034_ref_rel_median": 0.0375, "exp034_ref_rel_rms": 0.0624,
               "new_TA_not_worse_rel_median": bool(new_ta_ov["rel_err_median"] <= primary_ta_ov["rel_err_median"] + 1e-12)},
        "preba_init": {
            "orig_pinhole_jointR_det_archive": {k: orig_preba[k] for k in ("score_percent", "mAA_percent", "clusterness_percent",
                                                                             "abs_median_m", "abs_rms_m", "rel_median", "rel_rms",
                                                                             "rot_median_deg", "rot_rms_deg")},
            "radialK_reinit_preBA_det": new_init_det,
            "radialK_reinit_preBA_perseed": {str(sd): run_init_summary[str(sd)] for sd in SEEDS5},
            "preBA_det_delta_new_minus_orig_pinhole": {
                k: float(new_init_det[k] - orig_preba[k]) for k in ("score_percent", "mAA_percent", "abs_median_m", "abs_rms_m",
                                                                   "rel_median", "rel_rms", "rot_median_deg", "rot_rms_deg")
                if new_init_det.get(k) is not None},
        },
        "final_det": {"new": new_summ["det"], "sbw": sbw_summ["det"],
                      "new_minus_sbw": paired["per_run"]["det"]["delta"]},
        "final_det_BA_effect_new_minus_preba": {
            k: float(new_summ["det"][k] - new_init_det[k]) for k in ("score_percent", "mAA_percent", "abs_median_m", "abs_rms_m",
                                                                     "rel_median", "rel_rms", "rot_median_deg")
            if new_init_det.get(k) is not None},
    }
    res["decomposition"] = decomp
    log(f"  decomposition: RA new {rm['rotation_global_median_deg']:.4f} vs primary {primary_ra_med:.4f} deg (ratio {decomp['ra']['ratio_new_over_primary']:.3f}) | "
        f"TA relMed new {new_ta_ov['rel_err_median']*100:.3f}% vs primary {primary_ta_ov['rel_err_median']*100:.3f}% | "
        f"preBA det NEW score {new_init_det.get('score_percent', float('nan')):.4f} relRMS {new_init_det.get('rel_rms', float('nan'))*100:.4f}% rotMed {new_init_det.get('rot_median_deg', float('nan')):.4f} vs orig pinhole {orig_preba['score_percent']:.4f}/{orig_preba['rel_rms']*100:.4f}%/{orig_preba['rot_median_deg']:.4f}")

    # ---------------- 7. pre-registered criteria & verdict ----------------
    log("\n[6] Pre-registered criteria & verdict")
    # G1
    g1_ok = bool(static_ok and flow_repro_ok and arch_ok and all_sel_ok and res["radial_k"]["k_gate_ok"]
                 and kmap["passed"] and base_ref_ok)
    # G2
    ra_sanity_ok = bool(rm["n_components"] >= 1 and
                        all((c["optimization"] is None) or (c["optimization"]["success"] and c["optimization"]["cost_decreased"])
                            for c in rm["components"]))
    ta_sanity_ok = bool(all(v["nonlinear"]["success"] and v["nonlinear"]["cost_decreased"] for v in pipe_rad["ta_diag"].values())
                        and len(pipe_rad["comp_records"]) >= 1)
    g2_ok = bool(structure_same and ra_sanity_ok and ta_sanity_ok and len(pipe_rad["comp_records"]) == 2
                 and all(len(nodes_by_comp_rad[c]) > 0 for c in nodes_by_comp_rad))
    # G3
    run_gate_all_ok = bool(all(run_gates[key]["run_gate_plus_csv_ok"] for key in run_keys))
    run_all_fd_ok = bool(all(run_gates[key]["all_jacobian_fd_ok"] for key in run_keys))
    run_all_depth_ok = bool(all(gc["all_depths_positive_after"] and gc["min_depth_after"] > 1e-9
                                for key in run_keys for gc in run_gates[key]["components"].values()))
    run_all_cluster_100 = bool(all(run_recs[key]["metric_summary"]["clusterness_percent"] >= 100.0 - 1e-9 for key in run_keys))
    # G4 collapse
    delta_A = {str(sd): int(paired["per_run"][str(sd)]["delta"]["A_hits"]) for sd in SEEDS5}
    collapse_seeds = [sd for sd in SEEDS5 if delta_A[str(sd)] <= -2]
    no_collapse_2hits = len(collapse_seeds) == 0
    # det / 5-seed quantities
    d_new = new_summ["det"]; d_base = sbw_summ["det"]
    det_metric_not_worse = bool(d_new["score_percent"] >= BASE_DET["score"] - 1e-9 and d_new["mAA_percent"] >= BASE_DET["mAA"] - 1e-9)
    det_score_strict = bool(d_new["score_percent"] > BASE_DET["score"] + 1e-9)
    det_mAA_strict = bool(d_new["mAA_percent"] > BASE_DET["mAA"] + 1e-9)
    det_relrms_ok = bool(d_new["rel_rms"] <= BASE_DET["rel_rms"] + 1e-12)
    det_rotmed_ok = bool(d_new["rot_median_deg"] <= BASE_DET["rot_med"] + 1e-9)
    det_any_strict = bool(det_score_strict or det_mAA_strict or d_new["rel_rms"] < BASE_DET["rel_rms"] - 1e-12
                          or d_new["rot_median_deg"] < BASE_DET["rot_med"] - 1e-12
                          or d_new["abs_rms_m"] < BASE_DET["abs_rms"] - 1e-12)
    det_guard = bool(det_metric_not_worse and det_relrms_ok and det_rotmed_ok and det_any_strict)
    mean5_score = five["new"]["score_percent"]["mean"]; mean5_mAA = five["new"]["mAA_percent"]["mean"]
    mean5_relrms = five["new"]["rel_rms_pct"]["mean"] / 100.0
    mean5_rotmed = five["new"]["rotation_median_deg"]["mean"]
    mean5_absrms = five["new"]["abs_rms_mm"]["mean"] / 1000.0
    mean5_score_strict_gt = bool(mean5_score > BASE_5SEED["score_mean"] + 1e-9)
    mean5_mAA_strict_gt = bool(mean5_mAA > BASE_5SEED["mAA_mean"] + 1e-9)
    mean5_relrms_le = bool(mean5_relrms <= BASE_5SEED["rel_rms_mean"] + 1e-12)
    n_seed_relrms_better = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)]["rel_rms"] < sbw_summ[str(sd)]["rel_rms"] - 1e-12))
    n_seed_absrms_better = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)]["abs_rms_m"] < sbw_summ[str(sd)]["abs_rms_m"] - 1e-12))
    n_seed_rotmed_better = int(sum(1 for sd in SEEDS5 if new_summ[str(sd)]["rot_median_deg"] < sbw_summ[str(sd)]["rot_median_deg"] - 1e-12))
    center_stable = bool(mean5_relrms < BASE_5SEED["rel_rms_mean"] - 1e-12 and n_seed_relrms_better >= 4)
    rotation_stable = bool(mean5_rotmed < BASE_5SEED["rot_med_mean"] - 1e-9 and n_seed_rotmed_better >= 4)
    multi_guard = bool(mean5_score_strict_gt and mean5_mAA_strict_gt and mean5_relrms_le and (center_stable or rotation_stable))
    strong_positive = bool(g1_ok and g2_ok and run_gate_all_ok and no_collapse_2hits and det_guard and multi_guard)
    # material improvement / worsening flags (operational definitions frozen in prereg)
    det_cont_improved = bool(d_new["rel_rms"] <= 0.95 * BASE_DET["rel_rms"] or d_new["rot_median_deg"] <= 0.95 * BASE_DET["rot_med"])
    mean_cont_improved = bool(mean5_relrms <= 0.97 * BASE_5SEED["rel_rms_mean"] or mean5_rotmed <= 0.95 * BASE_5SEED["rot_med_mean"])
    init_ra_improved = bool(decomp["ra"]["new_RA_improved_ge10pct"])
    mean_metric_not_worse = bool(mean5_score >= BASE_5SEED["score_mean"] - 1e-9 and mean5_mAA >= BASE_5SEED["mAA_mean"] - 1e-9)
    det_materially_worse = bool((d_new["score_percent"] < BASE_DET["score"] - 1e-9)
                                or (d_new["rel_rms"] > BASE_DET["rel_rms"] * 1.03 and d_new["rot_median_deg"] > BASE_DET["rot_med"] * 1.10))
    mean_materially_worse = bool((mean5_score < BASE_5SEED["score_mean"] - 1e-9 and mean5_relrms > BASE_5SEED["rel_rms_mean"] * 1.03)
                                 or (mean5_relrms > BASE_5SEED["rel_rms_mean"] * 1.03 and mean5_rotmed > BASE_5SEED["rot_med_mean"] * 1.10))
    partial_positive = bool((not strong_positive) and g1_ok and g2_ok and run_gate_all_ok and no_collapse_2hits
                            and ((det_metric_not_worse or mean_metric_not_worse)
                                 and (det_cont_improved or mean_cont_improved or
                                      (init_ra_improved and decomp["ta"]["new_TA_not_worse_rel_median"]))))
    negative = bool((not strong_positive) and (not partial_positive))
    overall = "strong_positive" if strong_positive else ("partial_positive" if partial_positive else "negative")
    criteria = {
        "static_sanity_passed": bool(static_ok),
        "flow_reproduction_ok": bool(flow_repro_ok),
        "archive_stored_SBW_6runs_all_ok": bool(arch_ok),
        "selection_reproduction_primary_all_ok": bool(all_sel_ok),
        "K_legality_and_f_final_recovery_ok": bool(res["radial_k"]["k_gate_ok"]),
        "K_mapping_validation_ok": bool(kmap["passed"]),
        "baseline_archived_summary_consistent": bool(base_ref_ok),
        "G1_baseline_K_sanity_ok": g1_ok,
        "G2_radialK_pipeline_RA_TA_sanity_and_component_structure_ok": g2_ok,
        "components_same_node_sets_as_baseline": bool(structure_same),
        "radialK_pipeline_pool_significantly_reduced_gt10pct": bool(pools_significantly_reduced),
        "G3_all_runs_gate_plus_csv_ok": run_gate_all_ok,
        "G3_all_runs_fd_ok": run_all_fd_ok,
        "G3_all_runs_depth_ok": run_all_depth_ok,
        "G3_all_runs_clusterness_100": run_all_cluster_100,
        "G3_per_run_gate_ok": {key: bool(run_gates[key]["run_gate_plus_csv_ok"]) for key in run_keys},
        "G3_per_run_reasons": {key: list(run_gates[key]["reasons"]) for key in run_keys},
        "G4_no_seed_collapse_2hits": bool(no_collapse_2hits),
        "per_seed_delta_A_new_minus_sbw": delta_A,
        "collapse_seeds": collapse_seeds,
        "det_metric_not_worse": det_metric_not_worse,
        "det_relRMS_le_baseline": det_relrms_ok, "det_rotMed_le_baseline": det_rotmed_ok,
        "det_any_strict_improvement": det_any_strict, "det_guard": det_guard,
        "mean5_score_strictly_gt_SBW": mean5_score_strict_gt,
        "mean5_mAA_strictly_gt_SBW": mean5_mAA_strict_gt,
        "mean5_relRMS_le_SBW": mean5_relrms_le,
        "mean5_center_stable_improvement": center_stable,
        "mean5_rotation_stable_improvement": rotation_stable,
        "n_seed_relRMS_better": n_seed_relrms_better, "n_seed_absRMS_better": n_seed_absrms_better,
        "n_seed_rotMed_better": n_seed_rotmed_better,
        "multi_seed_guard": multi_guard,
        "det_cont_improved": det_cont_improved, "mean_cont_improved": mean_cont_improved,
        "init_RA_improved_ge10pct": init_ra_improved, "init_TA_not_worse_rel_median": decomp["ta"]["new_TA_not_worse_rel_median"],
        "mean_metric_not_worse": mean_metric_not_worse,
        "det_materially_worse": det_materially_worse, "mean_materially_worse": mean_materially_worse,
        "strong_positive": strong_positive, "partial_positive": partial_positive, "negative": negative,
        "overall_verdict": overall,
    }
    res["criteria"] = criteria
    log(f"  G1={g1_ok} G2={g2_ok} G3={run_gate_all_ok} G4_no_collapse={no_collapse_2hits} (ΔA={delta_A})")
    log(f"  det_guard={det_guard} (metric_not_worse={det_metric_not_worse}, relRMS_ok={det_relrms_ok}, rotMed_ok={det_rotmed_ok}, strict={det_any_strict}) | multi_guard={multi_guard} (score>={mean5_score_strict_gt}, mAA>={mean5_mAA_strict_gt}, relRMS<={mean5_relrms_le}, center_stable={center_stable}, rot_stable={rotation_stable})")
    log(f"  VERDICT: strong_positive={strong_positive} partial_positive={partial_positive} negative={negative} -> overall_verdict={overall}")

    # comparisons table
    r56_rec = r56["runs"]["ConsensusInit_SBW_det"]; r57_rec = r57["runs"]["Consensus_Direct_SBW"]
    def row_from(rec, src):
        ms, cs = rec["metric_summary"], rec["centers_summary"]
        return {"source": src, "score_percent": float(ms["score_percent"]), "mAA_percent": float(ms["mAA_percent"]),
                "clusterness_percent": float(ms["clusterness_percent"]), "A_over_52": [int(ms["A_over_52"][0]), int(ms["A_over_52"][1])],
                "abs_median_mm": float(cs["abs_median"] * 1000.0), "abs_rms_mm": float(cs["abs_rms"] * 1000.0),
                "rel_median_pct": float(cs["rel_median"] * 100.0), "rel_rms_pct": float(cs["rel_rms"] * 100.0),
                "rot_median_deg": float(rec["rotation_global_median_deg"])}
    comp_rows = [
        {"source": "SBW_det (EXP-048 archived)", **{k: v for k, v in sbw_summ["det"].items() if k != "A_over_52"}, "A_over_52": sbw_summ["det"]["A_over_52"]},
        row_from(r56_rec, "EXP-056 ConsensusInit SBW det"),
        row_from(r57_rec, "EXP-057 Consensus-Direct-SBW det"),
        row_from(run_recs["det"], "EXP-058 RadialK-Reinit SBW det"),
        {"source": "SBW 5-seed mean", "score_percent": five["sbw"]["score_percent"]["mean"], "mAA_percent": five["sbw"]["mAA_percent"]["mean"],
         "A_hits_mean": five["sbw"]["A_over_52"]["mean"], "abs_median_mm": five["sbw"]["abs_median_mm"]["mean"],
         "abs_rms_mm": five["sbw"]["abs_rms_mm"]["mean"], "rel_median_pct": five["sbw"]["rel_median_pct"]["mean"],
         "rel_rms_pct": five["sbw"]["rel_rms_pct"]["mean"], "rot_median_deg": five["sbw"]["rotation_median_deg"]["mean"]},
        {"source": "EXP-058 RadialK-Reinit SBW 5-seed mean", "score_percent": five["new"]["score_percent"]["mean"],
         "mAA_percent": five["new"]["mAA_percent"]["mean"], "A_hits_mean": five["new"]["A_over_52"]["mean"],
         "abs_median_mm": five["new"]["abs_median_mm"]["mean"], "abs_rms_mm": five["new"]["abs_rms_mm"]["mean"],
         "rel_median_pct": five["new"]["rel_median_pct"]["mean"], "rel_rms_pct": five["new"]["rel_rms_pct"]["mean"],
         "rot_median_deg": five["new"]["rotation_median_deg"]["mean"]},
        {"source": "COLMAP simple-radial historical", "score_percent": 61.94, "mAA_percent": 44.87},
        {"source": "COLMAP simple-radial EXP-051 3-attempt mean", "score_percent": 60.6238, "mAA_percent": 43.5897,
         "rel_rms_pct": 0.8416, "rot_median_deg": 0.1508},
        {"source": "COLMAP pinhole historical", "score_percent": 42.42, "mAA_percent": 26.92},
    ]
    res["comparisons"] = {"rows": comp_rows, "EXP058_det_vs_COLMAP_exp051": {
        "score_gap_pp": 60.6238 - float(d_new["score_percent"]), "mAA_gap_pp": 43.5897 - float(d_new["mAA_percent"]),
        "rot_ratio": float(d_new["rot_median_deg"] / 0.1508)},
        "EXP058_5seed_vs_COLMAP_exp051": {"score_gap_pp": 60.6238 - float(mean5_score), "mAA_gap_pp": 43.5897 - float(mean5_mAA),
                                          "rot_ratio": float(mean5_rotmed / 0.1508)}}

    # summary CSV
    csv_rows = [res["run_compact"][r["tag"]] for r in run_recs.values()]
    M48.write_summary_csv_048(OUT_SUMMARY_CSV, csv_rows)
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)

    # ---------------- 8. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-058_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
                        "note": "Protected source/data/learning files (including EXPERIMENT_LOG.md, untouched by script) plus all other work/experiments files (EXP-033..057 artifacts, reference scripts) are read-only checks; EXP-058 outputs excluded; log appended after script by session."}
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
    log("\n[7] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added'][:5]} removed={integrity['removed'][:5]} changed={integrity['changed'][:5]}")
    log(f"  prereg unchanged={res['meta']['preregistration_unchanged']} script unchanged={res['meta']['script_unchanged']} ok={res['ok']}")
    log("\n[8] Done. Results JSON: work/experiments/EXP-058_results.json")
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
