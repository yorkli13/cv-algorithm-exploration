#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-051: Diagnostic experiment comparing self-implemented Global SfM SBW (EXP-048/049)
against fresh COLMAP simple-radial mapping attempts on ETs.

All COLMAP work uses brand-new DB/reconstruction directories under EXP-051_tmp;
source featureout/ETs and data are read-only. GT is evaluation-only.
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
import sqlite3
import subprocess
import threading
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import cv2
import pycolmap

cv2.setNumThreads(4)

try:
    import psutil
except Exception:
    psutil = None
try:
    import networkx as nx
except Exception:
    nx = None

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")
THIRD_PARTY = os.path.join(ROOT, "third_party")
sys.path.insert(0, THIRD_PARTY)
import metric as metric_mod
from database import pair_id_to_image_ids

TMP_ROOT = os.path.join(EXP_DIR, "EXP-051_tmp")
TMP_EVAL = os.path.join(TMP_ROOT, "eval")
FEATURE_DIR = os.path.join(ROOT, "work", "featureout", "ETs")
IMAGES_DIR = os.path.join(ROOT, "data", "raw", "train", "ETs")
DATA_DIR = os.path.join(ROOT, "data")
PREREG_PATH = os.path.join(EXP_DIR, "EXP-051_preregistration.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-051_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-051_analysis.log")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-051_runs_summary.csv")

SEEDS = [101, 202, 303, 404, 505]
LEGACY_SEEDS = [101, 202, 303]
HOLDOUT_SEEDS = [404, 505]
N_COLMAP_PREREG = 3
N_COLMAP_MAX_TRIES = 2
SCORE_TOL = 1e-6
CENTER_TOL = 1e-6
ROT_TOL = 1e-4
SPREAD_TOL_MM = 1e-5
SPREAD_TOL_PCT = 1e-6
SPREAD_TOL_ROT = 1e-5
ONE_HIT_PP = 100.0 / 52.0

TARGET_GROUP = [
    "another_et_another_et008.png", "another_et_another_et009.png",
    "another_et_another_et010.png", "et_et000.png", "et_et003.png", "et_et004.png",
]
WORST_CAMERAS = [
    "et_et004.png", "another_et_another_et006.png", "another_et_another_et001.png",
    "et_et008.png", "another_et_another_et003.png",
]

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
        json.dump(sanitize(obj), f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")


def stats_ext(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "min": None, "median": None, "mean": None, "p90": None, "max": None, "rms": None}
    return {
        "n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
        "mean": float(a.mean()), "p90": float(np.percentile(a, 90)), "max": float(a.max()),
        "rms": float(np.sqrt(np.mean(a * a))),
    }


# ---------------------------------------------------------------------------
# Integrity snapshot
# ---------------------------------------------------------------------------
PROTECTED_REL = [
    "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
    "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]
SNAPSHOT_EXTRA_ARCHIVE_PREFIX = "EXP-0"


def snapshot_tree(targets_rel, include_archive=False):
    snap = {}
    targets = list(targets_rel)
    if include_archive:
        for fn in sorted(os.listdir(EXP_DIR)):
            if fn.startswith("EXP-051_"):
                continue
            if fn.startswith(SNAPSHOT_EXTRA_ARCHIVE_PREFIX) and os.path.isfile(os.path.join(EXP_DIR, fn)):
                rel = "work/experiments/" + fn
                if rel not in targets:
                    targets.append(rel)
    for rel in targets:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            files = [p]
        elif os.path.isdir(p):
            files = []
            for dp, dns, fns in os.walk(p):
                dns.sort()
                for fn in sorted(fns):
                    files.append(os.path.join(dp, fn))
        else:
            snap[rel] = {"__missing__": True}
            continue
        for fp in files:
            st = os.stat(fp)
            snap[os.path.relpath(fp, ROOT).replace("\\", "/")] = {
                "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "sha256": sha256_file(fp),
            }
    return snap


def compare_snapshots(before, after):
    keys_b, keys_a = set(before), set(after)
    added = sorted(keys_a - keys_b)
    removed = sorted(keys_b - keys_a)
    changed = []
    for k in sorted(keys_b & keys_a):
        if before[k] != after[k]:
            changed.append({"path": k, "before": before[k], "after": after[k]})
    return {
        "n_before": len(before), "n_after": len(after),
        "added": added, "removed": removed, "changed": changed,
        "all_unchanged": (not added and not removed and not changed),
    }


# ---------------------------------------------------------------------------
# COLMAP worker (isolated subprocess; fresh DB + RANSAC + mapping + extract)
# ---------------------------------------------------------------------------
def graph_clusters_auto(database_path, min_threshold=30, max_threshold=500, min_modularity=0.35):
    if nx is None:
        return None, {"enabled": False, "reason": "networkx_missing"}
    conn = sqlite3.connect(database_path)
    images = dict(conn.execute("SELECT image_id, name FROM images"))
    rows = conn.execute("SELECT pair_id, rows FROM two_view_geometries").fetchall()
    conn.close()

    full_graph = nx.Graph()
    full_graph.add_nodes_from(images.values())
    edge_weights = []
    for pair_id, n_inliers in rows:
        if n_inliers <= 0:
            continue
        id1, id2 = pair_id_to_image_ids(pair_id)
        full_graph.add_edge(images[int(id1)], images[int(id2)], weight=n_inliers)
        edge_weights.append(int(n_inliers))

    candidates = sorted({w for w in edge_weights if min_threshold <= w <= max_threshold})
    results = []
    for threshold in candidates:
        graph = nx.Graph()
        graph.add_nodes_from(images.values())
        for pair_id, n_inliers in rows:
            if n_inliers < threshold:
                continue
            id1, id2 = pair_id_to_image_ids(pair_id)
            graph.add_edge(images[int(id1)], images[int(id2)], weight=n_inliers)
        components = list(nx.connected_components(graph))
        large = [set(c) for c in components if len(c) >= 3]
        if len(large) < 2:
            continue
        largest_frac = max(len(c) for c in large) / max(len(images), 1)
        if largest_frac > 0.8:
            continue
        in_large = set().union(*large)
        parts = large + [{name} for name in images.values() if name not in in_large]
        modularity = nx.community.modularity(full_graph, parts, weight="weight")
        results.append((float(modularity), int(threshold), large))

    if not results:
        return None, {"enabled": False, "reason": "no_balanced_multi_scene_split",
                      "n_images": len(images), "n_candidates": len(candidates),
                      "edge_weight_range": [min(edge_weights), max(edge_weights)] if edge_weights else None}
    best_mod = max(r[0] for r in results)
    if best_mod < min_modularity:
        return None, {"enabled": False, "reason": "modularity_below_threshold",
                      "best_modularity": float(best_mod), "min_modularity": float(min_modularity),
                      "n_images": len(images)}
    eligible = [r for r in results if r[0] >= best_mod - 0.05]
    modularity, threshold, large = min(eligible, key=lambda r: (len(r[2]), r[1]))
    labels = {}
    for cluster_idx, comp in enumerate(large):
        for name in comp:
            labels[name] = cluster_idx
    details = {
        "enabled": True, "threshold": int(threshold), "scenes": len(large),
        "outliers": len(images) - len(labels), "modularity": float(modularity),
        "best_modularity": float(best_mod), "labels": labels,
        "scene_sizes": [len(c) for c in large],
        "n_images": len(images),
    }
    return labels, details


def _db_query(db_path, sql):
    con = sqlite3.connect(db_path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _db_camera_rows(db_path):
    out = []
    for row in _db_query(db_path, "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras ORDER BY camera_id"):
        cid, model, w, h, blob, prior = row
        if isinstance(blob, (bytes, bytearray, memoryview)):
            params = np.frombuffer(bytes(blob), dtype=np.float64).tolist()
        else:
            params = [float(x) for x in (blob or [])]
        out.append({"camera_id": int(cid), "model_id": int(model), "width": int(w), "height": int(h),
                    "params": params, "prior_focal_length": prior})
    return out


def _db_tvg_summary(db_path):
    rows = _db_query(db_path, "SELECT pair_id, rows FROM two_view_geometries")
    nz = [(int(p), int(r)) for p, r in rows if int(r) > 0]
    return {"tvg_rows_total": len(rows), "nonzero_pairs": len(nz),
            "inliers_total": int(sum(r for _, r in nz)),
            "inliers_min": int(min([r for _, r in nz])) if nz else 0,
            "inliers_median": float(np.median([r for _, r in nz])) if nz else 0.0,
            "inliers_max": int(max([r for _, r in nz])) if nz else 0}


def _rimg_pose(im):
    pose = im.cam_from_world
    if callable(pose):
        pose = pose()
    R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t = np.asarray(pose.translation, dtype=np.float64).reshape(3)
    return R, t


def _camera_meta(cam):
    params = [float(x) for x in cam.params]
    meta = {"model_id": int(cam.model), "model_name": str(cam.model), "width": int(cam.width),
            "height": int(cam.height), "params": params}
    if len(params) >= 4:
        meta.update({"f": params[0], "cx": params[1], "cy": params[2], "k": params[3]})
    elif len(params) >= 3:
        meta.update({"f": params[0], "cx": params[1], "cy": params[2], "k": 0.0})
    if "width" in meta and "height" in meta:
        meta["f0_prior"] = 1.2 * max(meta["width"], meta["height"])
        if meta["f0_prior"] > 0:
            meta["f_over_f0_prior"] = meta["f"] / meta["f0_prior"]
        meta["cx_over_w"] = meta["cx"] / meta["width"]
        meta["cy_over_h"] = meta["cy"] / meta["height"]
    return meta


def _project_simple_radial(Xc, cam):
    """Project camera-frame 3D point using COLMAP SIMPLE_RADIAL formula."""
    p = cam["params"]
    f, cx, cy, k = p[0], p[1], p[2], p[3] if len(p) >= 4 else 0.0
    z = Xc[2]
    x, y = Xc[0] / z, Xc[1] / z
    r2 = x * x + y * y
    fac = 1.0 + k * r2
    return f * x * fac + cx, f * y * fac + cy


def run_colmap_worker(attempt_dir, out_json):
    t0 = time.perf_counter()
    os.makedirs(attempt_dir, exist_ok=True)
    db_path = os.path.join(attempt_dir, "colmap.db")
    rec_dir = os.path.join(attempt_dir, "rec")
    os.makedirs(rec_dir, exist_ok=True)
    result = {"ok": False, "attempt_dir": attempt_dir, "python": sys.version,
              "pycolmap_version": getattr(pycolmap, "__version__", "unknown")}
    try:
        from database import COLMAPDatabase
        from h5_to_db import add_keypoints, add_matches

        t = time.perf_counter()
        if os.path.exists(db_path):
            os.remove(db_path)
        db = COLMAPDatabase.connect(db_path)
        db.create_tables()
        fname_to_id = add_keypoints(db, FEATURE_DIR, IMAGES_DIR, "", "simple-radial", False)
        add_matches(db, FEATURE_DIR, fname_to_id)
        db.commit()
        db.close()
        result["t_db_build_s"] = time.perf_counter() - t
        result["n_images"] = len(fname_to_id)
        result["image_names_import_order"] = list(fname_to_id.keys())
        result["cameras_initial"] = _db_camera_rows(db_path)

        t = time.perf_counter()
        so = pycolmap.SiftMatchingOptions()
        so.num_threads = 4
        pycolmap.match_exhaustive(db_path, sift_options=so)
        result["t_ransac_s"] = time.perf_counter() - t
        result["tvg_after_ransac"] = _db_tvg_summary(db_path)

        t = time.perf_counter()
        opts = pycolmap.IncrementalPipelineOptions()
        opts.min_model_size = 3
        opts.max_num_models = 25
        opts.num_threads = 4
        result["mapper_options_used"] = {
            "min_model_size": int(opts.min_model_size), "max_num_models": int(opts.max_num_models),
            "num_threads": int(opts.num_threads),
            "ba_refine_focal_length": bool(opts.ba_refine_focal_length),
            "ba_refine_principal_point": bool(opts.ba_refine_principal_point),
            "ba_refine_extra_params": bool(opts.ba_refine_extra_params),
            "ba_local_max_num_iterations": int(opts.ba_local_max_num_iterations),
            "ba_global_max_num_iterations": int(opts.ba_global_max_num_iterations),
        }
        maps = pycolmap.incremental_mapping(database_path=db_path, image_path=IMAGES_DIR,
                                            output_path=rec_dir, options=opts)
        result["t_mapping_s"] = time.perf_counter() - t
        result["n_maps_raw"] = int(len(maps)) if maps is not None else 0

        # graph clustering auto on final DB (same logic as run_local.py)
        try:
            labels, cdet = graph_clusters_auto(db_path)
        except Exception as exc:
            labels, cdet = None, {"enabled": False, "reason": f"clustering_error:{exc}"}
        result["clustering"] = {"labels": labels if labels is not None else None, **{k: v for k, v in cdet.items() if k != "labels"}}
        result["tvg_after_mapping"] = _db_tvg_summary(db_path)

        maps_out = []
        if maps:
            for map_idx, rec in maps.items():
                m = {"map_index": int(map_idx), "cameras": {}, "poses": {}, "image_names": []}
                cam_meta = {}
                for cid, cam in rec.cameras.items():
                    meta = _camera_meta(cam)
                    meta["camera_id"] = int(cid)
                    cam_meta[int(cid)] = meta
                    m["cameras"][str(int(cid))] = meta
                reg_ids = list(rec.reg_image_ids())
                reg_entries = []
                for iid in reg_ids:
                    im = rec.images[iid]
                    nm = os.path.basename(str(im.name))
                    R, tt = _rimg_pose(im)
                    c = -R.T @ tt
                    reg_entries.append((iid, nm, im, R, tt, c))
                reg_entries.sort(key=lambda x: x[1])
                img_info = {}
                for iid, nm, im, R, tt, c in reg_entries:
                    cid = int(im.camera_id)
                    m["poses"][nm] = {"R": R.tolist(), "t": tt.tolist(), "c": c.tolist(),
                                      "camera_id": cid, "map_index": int(map_idx)}
                    img_info[int(iid)] = {"im": im, "nm": nm, "R": R, "t": tt, "c": c, "cam": cam_meta.get(cid)}
                m["image_names"] = sorted([e[1] for e in reg_entries])
                m["n_images"] = len(reg_entries)
                m["points3D_ids"] = [int(pid) for pid in rec.points3D.keys()]

                # point / track / reprojection extraction
                obs_res = []
                track_lens = []
                track_rmses = []
                point_errors_cpp = []
                per_image_obs = {nm: 0 for _, nm, *_ in reg_entries}
                n_nonpositive_depth = 0
                n_missing_obs_xy = 0
                for pid, pt in rec.points3D.items():
                    xyz = np.asarray(pt.xyz, dtype=np.float64)
                    elems = list(pt.track.elements)
                    track_lens.append(len(elems))
                    try:
                        point_errors_cpp.append(float(pt.error))
                    except Exception:
                        pass
                    sq_point = []
                    for e in elems:
                        if hasattr(e, "image_id"):
                            iid_e = int(e.image_id); idx_e = int(e.point2D_idx)
                        else:
                            iid_e = int(e[0]); idx_e = int(e[1])
                        info = img_info.get(iid_e)
                        if info is None or info["cam"] is None:
                            n_missing_obs_xy += 1
                            continue
                        per_image_obs[info["nm"]] = per_image_obs.get(info["nm"], 0) + 1
                        Xc = info["R"] @ xyz + info["t"]
                        if Xc[2] <= 1e-9:
                            n_nonpositive_depth += 1
                            continue
                        try:
                            oxy = np.asarray(info["im"].points2D[idx_e].xy, dtype=np.float64).reshape(2)
                        except Exception:
                            n_missing_obs_xy += 1
                            continue
                        u, v = _project_simple_radial(Xc, info["cam"])
                        r = math.hypot(u - oxy[0], v - oxy[1])
                        obs_res.append(r)
                        sq_point.append(r * r)
                    if sq_point:
                        track_rmses.append(math.sqrt(float(np.mean(sq_point))))

                obs_arr = np.asarray(obs_res, dtype=np.float64)
                tr_arr = np.asarray(track_rmses, dtype=np.float64)
                lens_arr = np.asarray(track_lens, dtype=np.float64)
                hist = {}
                for L in track_lens:
                    hist[str(int(L))] = hist.get(str(int(L)), 0) + 1
                m["n_points3D"] = int(len(rec.points3D))
                m["n_observations"] = int(len(obs_res))
                m["n_observations_expected_sum_track_len"] = int(sum(track_lens))
                m["n_nonpositive_depth"] = int(n_nonpositive_depth)
                m["n_missing_obs_xy"] = int(n_missing_obs_xy)
                m["track_length_stats"] = stats_ext(lens_arr.tolist())
                m["track_length_hist"] = dict(sorted(hist.items(), key=lambda kv: int(kv[0])))
                m["per_image_obs"] = per_image_obs
                m["observation_residual_px"] = {
                    "n": int(obs_arr.size), "min": float(obs_arr.min()) if obs_arr.size else None,
                    "median": float(np.median(obs_arr)) if obs_arr.size else None,
                    "mean": float(obs_arr.mean()) if obs_arr.size else None,
                    "p90": float(np.percentile(obs_arr, 90)) if obs_arr.size else None,
                    "max": float(obs_arr.max()) if obs_arr.size else None,
                    "rms": float(np.sqrt(np.mean(obs_arr ** 2))) if obs_arr.size else None,
                    "n_lt_2px": int(np.sum(obs_arr < 2.0)) if obs_arr.size else 0,
                    "n_gt_8px": int(np.sum(obs_arr > 8.0)) if obs_arr.size else 0,
                }
                m["track_rms_px"] = {
                    "n": int(tr_arr.size), "median": float(np.median(tr_arr)) if tr_arr.size else None,
                    "mean": float(tr_arr.mean()) if tr_arr.size else None,
                    "p90": float(np.percentile(tr_arr, 90)) if tr_arr.size else None,
                    "max": float(tr_arr.max()) if tr_arr.size else None,
                    "rms": float(np.sqrt(np.mean(tr_arr ** 2))) if tr_arr.size else None,
                }
                m["pycolmap_point_error_field"] = {
                    "n": len(point_errors_cpp),
                    "median": float(np.median(point_errors_cpp)) if point_errors_cpp else None,
                    "mean": float(np.mean(point_errors_cpp)) if point_errors_cpp else None,
                }
                try:
                    m["pycolmap_compute_mean_reprojection_error"] = float(rec.compute_mean_reprojection_error())
                except Exception:
                    m["pycolmap_compute_mean_reprojection_error"] = None
                maps_out.append(m)
        result["maps"] = maps_out
        result["ok"] = True
    except Exception:
        result["ok"] = False
        result["error_traceback"] = traceback.format_exc()
    result["t_total_worker_s"] = time.perf_counter() - t0
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(sanitize(result), f, ensure_ascii=False, indent=1, allow_nan=False)
    return 0 if result.get("ok") else 2


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def umeyama_similarity(src, dst, with_scale=True):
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


def project_so3(R):
    R = np.asarray(R, dtype=np.float64)
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    return U @ D @ Vt


def geodesic_deg(R1, R2=None):
    if R2 is None:
        M = np.asarray(R1, float)
        c = (np.trace(M) - 1.0) / 2.0
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    c = (np.trace(np.asarray(R1, float).T @ np.asarray(R2, float)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def kabsch_rotation(R_est_list, R_ref_list):
    M = np.zeros((3, 3), dtype=np.float64)
    for Re, Rr in zip(R_est_list, R_ref_list):
        M += np.asarray(Re, float).T @ np.asarray(Rr, float)
    U, S, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    return project_so3(U @ D @ Vt)


def load_gt_context():
    os.makedirs(TMP_EVAL, exist_ok=True)
    gt_all = pd.read_csv(os.path.join(DATA_DIR, "train_labels.csv"))
    th_all = pd.read_csv(os.path.join(DATA_DIR, "train_thresholds.csv"))
    gt_ets = gt_all[gt_all.dataset == "ETs"].copy()
    th_ets = th_all[th_all.dataset == "ETs"].copy()
    gt_csv = os.path.join(TMP_EVAL, "gt_ETs.csv")
    th_csv = os.path.join(TMP_EVAL, "th_ETs.csv")
    gt_ets.to_csv(gt_csv, index=False)
    th_ets.to_csv(th_csv, index=False)
    # byte-compare with existing filtered data/ files (read-only)
    cmp_existing = {}
    for tmp_path, data_name in ((gt_csv, "train_labels_ETs.csv"), (th_csv, "train_thresholds_ETs.csv")):
        ep = os.path.join(DATA_DIR, data_name)
        cmp_existing[data_name] = {
            "exists": os.path.isfile(ep),
            "bytes_equal": os.path.isfile(ep) and sha256_file(ep) == sha256_file(tmp_path),
            "sha256": sha256_file(tmp_path),
        }
    gt_data = metric_mod.read_csv(gt_csv)["ETs"]
    ths_all, th_n = metric_mod.tth_from_csv(th_csv)
    ths = ths_all["ETs"]
    labels = {}
    names_scene = []
    for scene, imgs in gt_data.items():
        if scene == "outliers":
            continue
        names_scene.append(scene)
        for nm, d in imgs.items():
            labels[nm] = {"scene": scene, "R": np.asarray(d["R"], float), "t": np.asarray(d["t"], float),
                          "c": np.asarray(d["c"], float), "is_outlier": False}
    name_order = list(pd.read_csv(gt_csv)["image"])
    comp0 = sorted([nm for nm, d in labels.items() if d["scene"] == "another_ET"])
    comp1 = sorted([nm for nm, d in labels.items() if d["scene"] == "ET"])
    names_by_comp = {0: comp0, 1: comp1}
    return {
        "gt_csv": gt_csv, "th_csv": th_csv, "gt_data": gt_data, "ths": ths, "th_n": int(th_n),
        "labels": labels, "scene_order": names_scene, "name_order": name_order,
        "valid_names": sorted(labels.keys()), "names_by_comp": names_by_comp,
        "gt_filtered_cmp": cmp_existing,
    }


def read_submission_csv(path):
    data = metric_mod.read_csv(path)["ETs"]
    poses = {}
    scene_counts = {}
    for scene, imgs in data.items():
        if scene == "outliers":
            continue
        for nm, d in imgs.items():
            if np.all(np.isfinite(d["R"])) and np.all(np.isfinite(d["c"])):
                poses[nm] = {"R": np.asarray(d["R"], float), "t": np.asarray(d["t"], float),
                             "c": np.asarray(d["c"], float), "scene": scene}
                scene_counts[scene] = scene_counts.get(scene, 0) + 1
    return poses, {"scene_counts": scene_counts, "n_valid": len(poses)}


def metric_breakdown(gt_csv, user_csv, th_csv, dataset="ETs"):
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
                for i, tt in enumerate(th):
                    rec["hits_by_threshold"][str(float(tt))] = int(np.sum(err[:, i] < tt))
                    rec["err_min"][str(float(tt))] = float(np.min(err[:, i]))
                    rec["err_median"][str(float(tt))] = float(np.median(err[:, i]))
                rec["hits_beyond_to_dec"] = int(sum(max(0, rec["hits_by_threshold"][str(float(tt))] - to_dec)
                                                    for tt in th[skip_top:]))
            cands.append(rec)
        best_idx = 0
        for j in range(1, len(cands)):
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
        "score_percent": 100.0 * score, "mAA_percent": 100.0 * mAA_score,
        "clusterness_percent": 100.0 * cluster_score,
        "numerator_hits_beyond_to_dec": int(A), "mAA_denominator": int(denom),
        "cluster_numerator": int(cluster_num), "cluster_denominator": int(cluster_den),
        "per_gt_scene": per_gt_scene,
    }


def eval_centers(poses, ctx):
    centers = {nm: (poses[nm]["c"] if nm in poses else None) for nm in ctx["valid_names"]}
    labels = ctx["labels"]
    out = {"per_scene": {}, "overall": {}, "per_image": {}}
    all_abs, all_rel = [], []
    for scene in ctx["scene_order"]:
        imgs_all = sorted([nm for nm in ctx["valid_names"] if labels[nm]["scene"] == scene])
        imgs = [nm for nm in imgs_all if centers.get(nm) is not None and np.all(np.isfinite(centers[nm]))]
        n_gt = len(imgs_all)
        if len(imgs) < 3:
            out["per_scene"][scene] = {"n_estimated": len(imgs), "n_gt_in_scene": n_gt,
                                       "note": "fewer than 3 estimated centers"}
            continue
        u = np.stack([centers[nm] for nm in imgs], axis=1)
        g = np.stack([labels[nm]["c"] for nm in imgs], axis=1)
        s_al, Q_al, t_al = umeyama_similarity(u, g)
        ga = s_al * (Q_al @ u) + t_al[:, None]
        errs_abs = np.linalg.norm(ga - g, axis=0)
        gt_rms = float(np.sqrt(np.mean(np.sum((g - g.mean(axis=1, keepdims=True)) ** 2, axis=0))))
        rel = errs_abs / max(gt_rms, 1e-12)
        rms_abs = float(np.sqrt(np.mean(errs_abs ** 2)))
        rms_rel = float(np.sqrt(np.mean(rel ** 2)))
        all_abs.extend(errs_abs.tolist())
        all_rel.extend(rel.tolist())
        th = np.asarray(ctx["ths"].get(scene, []), dtype=np.float64)
        sc = {
            "n_estimated": len(imgs), "n_gt_in_scene": n_gt, "estimated_images": imgs,
            "scene_gt_rms": gt_rms,
            "umeyama_scale": float(s_al),
            "umeyama_center_err_abs": stats_ext(errs_abs.tolist()),
            "umeyama_center_err_abs_rms": rms_abs,
            "umeyama_center_err_rel_to_scene_rms": stats_ext(rel.tolist()),
            "umeyama_center_err_rel_median": float(np.median(rel)),
            "umeyama_center_err_rel_rms": rms_rel,
            "per_image_abs_err": {nm: float(e) for nm, e in zip(imgs, errs_abs)},
            "per_image_rel_err": {nm: float(e) for nm, e in zip(imgs, rel)},
            "thresholds": th.tolist(),
            "threshold_hits_umeyama": {str(float(tt)): int(np.sum(errs_abs < tt)) for tt in th},
        }
        if len(th) > 0:
            model = metric_mod.register_by_Horn(u, g, th, 0, -1)
            err_mat = np.asarray(model["err"], dtype=np.float64)
            maa = float(metric_mod.mAA_on_cameras(err_mat, th, n_gt, 2, 3))
            hits = {str(float(tt)): int(np.sum(err_mat[:, i] < tt)) for i, tt in enumerate(th)}
            beyond = int(sum(max(0, hits[str(float(tt))] - 3) for tt in th[2:]))
            sc["metric_style_horn"] = {
                "mAA": maa, "threshold_hits_beyond_to_dec": beyond, "hits_by_threshold": hits,
                "err_min_per_threshold": {str(float(tt)): float(np.min(err_mat[:, i])) for i, tt in enumerate(th)},
                "err_median_per_threshold": {str(float(tt)): float(np.median(err_mat[:, i])) for i, tt in enumerate(th)},
            }
        out["per_scene"][scene] = sc
        out["per_image"].update({nm: {"abs": float(e), "rel": float(r)} for nm, e, r in zip(imgs, errs_abs, rel)})
    if all_abs:
        aa = np.asarray(all_abs); rr = np.asarray(all_rel)
        out["overall"] = {
            "n_estimated": int(aa.size),
            "abs_err": stats_ext(aa.tolist()),
            "abs_err_rms": float(np.sqrt(np.mean(aa ** 2))),
            "rel_err": stats_ext(rr.tolist()),
            "rel_err_median": float(np.median(rr)),
            "rel_err_rms": float(np.sqrt(np.mean(rr ** 2))),
        }
    return out


def eval_rotations(poses, ctx):
    labels = ctx["labels"]
    out = {"per_scene": {}, "overall_per_scene_aligned": {}}
    all_errs = []
    per_image = {}
    for scene in ctx["scene_order"]:
        imgs = sorted([nm for nm in ctx["valid_names"] if labels[nm]["scene"] == scene])
        est = [nm for nm in imgs if nm in poses and np.all(np.isfinite(poses[nm]["R"]))]
        if not est:
            out["per_scene"][scene] = {"n_gt_in_scene": len(imgs), "n_estimated": 0,
                                       "errors_deg": stats_ext([]), "per_image": {}}
            continue
        Q = kabsch_rotation([poses[nm]["R"] for nm in est], [labels[nm]["R"] for nm in est])
        errs = []
        per_img = {}
        for nm in est:
            R_aligned = poses[nm]["R"] @ Q
            e = geodesic_deg(R_aligned.T @ labels[nm]["R"])
            errs.append(e); per_img[nm] = float(e); per_image[nm] = float(e)
        all_errs.extend(errs)
        out["per_scene"][scene] = {
            "n_gt_in_scene": len(imgs), "n_estimated": len(est),
            "missing_images": [nm for nm in imgs if nm not in est],
            "errors_deg": stats_ext(errs), "per_image": per_img,
        }
    out["overall_per_scene_aligned"] = {"errors_deg": stats_ext(all_errs), "per_image": per_image}
    return out


def eval_submission(csv_path, ctx):
    ret = metric_mod.score(gt_csv=ctx["gt_csv"], user_csv=csv_path, thresholds_csv=ctx["th_csv"],
                           inl_cf=0, strict_cf=-1, verbose=False)
    official_score = float(ret[0][0])
    breakdown = metric_breakdown(ctx["gt_csv"], csv_path, ctx["th_csv"], dataset="ETs")
    poses, parse_meta = read_submission_csv(csv_path)
    centers_eval = eval_centers(poses, ctx)
    rotations_eval = eval_rotations(poses, ctx)
    per_camera = {}
    for nm in ctx["valid_names"]:
        ce = centers_eval.get("per_image", {}).get(nm)
        re = rotations_eval["overall_per_scene_aligned"]["per_image"].get(nm)
        if ce is None and re is None:
            continue
        per_camera[nm] = {
            "gt_abs_err_m": (float(ce["abs"]) if ce else None),
            "gt_rel_err": (float(ce["rel"]) if ce else None),
            "gt_rot_err_deg": (float(re) if re is not None else None),
            "component": (0 if ctx["labels"][nm]["scene"] == "another_ET" else 1),
        }
    ov = centers_eval.get("overall", {})
    rot_stats = rotations_eval["overall_per_scene_aligned"]["errors_deg"]
    summary = {
        "score_percent": official_score,
        "mAA_percent": float(breakdown["mAA_percent"]),
        "clusterness_percent": float(breakdown["clusterness_percent"]),
        "A_over_52": [int(breakdown["numerator_hits_beyond_to_dec"]), int(breakdown["mAA_denominator"])],
        "abs_median_m": ov.get("abs_err", {}).get("median"),
        "abs_rms_m": ov.get("abs_err_rms"),
        "rel_median": ov.get("rel_err_median"),
        "rel_rms": ov.get("rel_err_rms"),
        "abs_min_m": ov.get("abs_err", {}).get("min"),
        "abs_max_m": ov.get("abs_err", {}).get("max"),
        "rel_min": ov.get("rel_err", {}).get("min"),
        "rel_max": ov.get("rel_err", {}).get("max"),
        "rotation_median_deg": rot_stats.get("median"),
        "rotation_mean_deg": rot_stats.get("mean"),
        "rotation_rms_deg": rot_stats.get("rms"),
        "n_estimated": int(ov.get("n_estimated", 0)),
        "n_gt_valid": len(ctx["valid_names"]),
    }
    crosscheck = abs(official_score - breakdown["score_percent"]) < 1e-6
    return {
        "submission_file": os.path.basename(csv_path),
        "submission_sha256": sha256_file(csv_path),
        "metric_score_percent": official_score,
        "metric_score_scene_dict": ret[1][0],
        "breakdown": breakdown,
        "crosscheck_breakdown_vs_metric_score": bool(crosscheck),
        "summary": summary,
        "centers_eval": centers_eval,
        "rotations_eval": rotations_eval,
        "per_camera": per_camera,
        "parse_meta": parse_meta,
        "summary_flat": {
            "score_pct": official_score, "mAA_pct": float(breakdown["mAA_percent"]),
            "clusterness_pct": float(breakdown["clusterness_percent"]),
            "A": int(breakdown["numerator_hits_beyond_to_dec"]),
            "abs_med_mm": (ov.get("abs_err", {}).get("median") * 1000.0 if ov.get("abs_err", {}).get("median") is not None else None),
            "abs_rms_mm": (ov.get("abs_err_rms") * 1000.0 if ov.get("abs_err_rms") is not None else None),
            "rel_med_pct": (ov.get("rel_err_median") * 100.0 if ov.get("rel_err_median") is not None else None),
            "rel_rms_pct": (ov.get("rel_err_rms") * 100.0 if ov.get("rel_err_rms") is not None else None),
            "rot_med_deg": rot_stats.get("median"), "rot_rms_deg": rot_stats.get("rms"),
            "n_estimated": int(ov.get("n_estimated", 0)),
        },
    }


# ---------------------------------------------------------------------------
# GT-free spread helpers
# ---------------------------------------------------------------------------
def align_poses_to_ref(poses, ref_poses, nodes_by_comp):
    out = {}
    for cid, nodes in nodes_by_comp.items():
        src = np.stack([poses[nm]["c"] for nm in nodes], axis=1)
        dst = np.stack([ref_poses[nm]["c"] for nm in nodes], axis=1)
        s, Q, t = umeyama_similarity(src, dst, with_scale=True)
        for nm in nodes:
            c = np.asarray(poses[nm]["c"], float)
            R = np.asarray(poses[nm]["R"], float)
            out[nm] = {"c": s * (Q @ c) + t, "R": project_so3(R @ Q.T)}
    return out


def cross_solution_spread(poses_list, ref_poses, nodes_by_comp, scale_ref):
    aligned = [align_poses_to_ref(ps, ref_poses, nodes_by_comp) for ps in poses_list]
    per_cam = {}
    for cid, nodes in nodes_by_comp.items():
        for nm in nodes:
            cs = np.stack([aligned[k][nm]["c"] for k in range(len(aligned))], axis=0)
            mc = cs.mean(axis=0)
            c_rms = float(np.sqrt(np.mean(np.sum((cs - mc) ** 2, axis=1))))
            Rs = [aligned[k][nm]["R"] for k in range(len(aligned))]
            r_rms = float(np.sqrt(np.mean([geodesic_deg(Rs[0], R) ** 2 for R in Rs])))
            per_cam[nm] = {
                "component": int(cid),
                "center_spread_rms_m": c_rms,
                "center_spread_rms_mm": c_rms * 1000.0,
                "center_spread_rel_rms": c_rms / max(scale_ref[cid], 1e-12),
                "center_spread_rel_pct": 100.0 * c_rms / max(scale_ref[cid], 1e-12),
                "rot_spread_rms_deg": r_rms,
            }
    return per_cam, aligned


def scene_scales(poses, nodes_by_comp):
    out = {}
    for cid, nodes in nodes_by_comp.items():
        pts = np.stack([poses[nm]["c"] for nm in nodes], axis=0)
        out[cid] = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
    return out


def group_gt_summary(per_camera, names):
    vals_abs = [per_camera[nm]["gt_abs_err_m"] for nm in names if nm in per_camera and per_camera[nm].get("gt_abs_err_m") is not None]
    vals_rel = [per_camera[nm]["gt_rel_err"] for nm in names if nm in per_camera and per_camera[nm].get("gt_rel_err") is not None]
    vals_rot = [per_camera[nm]["gt_rot_err_deg"] for nm in names if nm in per_camera and per_camera[nm].get("gt_rot_err_deg") is not None]
    return {"n": len(vals_abs), "mean_abs_mm": (1000.0 * float(np.mean(vals_abs)) if vals_abs else None),
            "median_abs_mm": (1000.0 * float(np.median(vals_abs)) if vals_abs else None),
            "mean_rel_pct": (100.0 * float(np.mean(vals_rel)) if vals_rel else None),
            "mean_rot_deg": (float(np.mean(vals_rot)) if vals_rot else None),
            "median_rot_deg": (float(np.median(vals_rot)) if vals_rot else None)}


def group_spread_summary(per_cam, names):
    r = [per_cam[nm]["center_spread_rel_pct"] for nm in names if nm in per_cam]
    m = [per_cam[nm]["center_spread_rms_mm"] for nm in names if nm in per_cam]
    g = [per_cam[nm]["rot_spread_rms_deg"] for nm in names if nm in per_cam]
    return {"n": len(r),
            "mean_spread_rel_pct": float(np.mean(r)) if r else None,
            "mean_spread_mm": float(np.mean(m)) if m else None,
            "mean_rot_spread_deg": float(np.mean(g)) if g else None}


# ---------------------------------------------------------------------------
# Horn hit diagnostics (EXP-047 style, with GT-free inter-method gauge alignment)
# ---------------------------------------------------------------------------
def horn_pair_diag(ctx, posesA, posesB, per_camA, per_camB, nameA, nameB):
    """Compare method A (reference) vs method B (candidate) scene by scene.

    B is first aligned into A's world frame per scene using Umeyama Sim(3) on all
    common scene cameras (GT-free) so counterfactuals share one coordinate frame.
    """
    out = {"A": nameA, "B": nameB, "per_scene": {}, "summary": {}}
    total_beyond_A = 0
    total_beyond_B = 0
    crossings_all = []
    triplet_switches_total = 0
    for scene in ctx["scene_order"]:
        labels = ctx["labels"]
        scene_names = sorted([nm for nm in ctx["valid_names"] if labels[nm]["scene"] == scene])
        common = [nm for nm in scene_names if nm in posesA and nm in posesB]
        missing_A = [nm for nm in scene_names if nm not in posesA]
        missing_B = [nm for nm in scene_names if nm not in posesB]
        th = np.asarray(ctx["ths"][scene], dtype=np.float64)
        sc = {"scene": scene, "gt_scene_names": scene_names, "common_names": common,
              "missing_in_A": missing_A, "missing_in_B": missing_B, "thresholds": th.tolist(),
              "n_common": len(common)}
        if len(common) < 3:
            sc["note"] = "fewer than 3 common cameras"
            out["per_scene"][scene] = sc
            continue
        uA = np.stack([posesA[nm]["c"] for nm in common], axis=1)
        uB = np.stack([posesB[nm]["c"] for nm in common], axis=1)
        g = np.stack([labels[nm]["c"] for nm in common], axis=1)
        # align B world frame -> A world frame (GT-free)
        s_ba, Q_ba, t_ba = umeyama_similarity(uB, uA, with_scale=True)
        uB_al = s_ba * (Q_ba @ uB) + t_ba[:, None]
        Ral_B = {nm: project_so3(posesB[nm]["R"] @ Q_ba.T) for nm in common}
        modelA = metric_mod.register_by_Horn(uA, g, th, 0, -1)
        modelB = metric_mod.register_by_Horn(uB_al, g, th, 0, -1)
        errA = np.asarray(modelA["err"], float)
        errB = np.asarray(modelB["err"], float)
        hitsA, hitsB = {}, {}
        for i, tt in enumerate(th):
            hitsA[str(float(tt))] = int(np.sum(errA[:, i] < tt))
            hitsB[str(float(tt))] = int(np.sum(errB[:, i] < tt))
        beyondA = int(sum(max(0, hitsA[str(float(tt))] - 3) for tt in th[2:]))
        beyondB = int(sum(max(0, hitsB[str(float(tt))] - 3) for tt in th[2:]))
        total_beyond_A += beyondA; total_beyond_B += beyondB
        sc.update({
            "hitsA_by_threshold": hitsA, "hitsB_by_threshold": hitsB,
            "beyond_A": beyondA, "beyond_B": beyondB, "delta_A_hits": beyondB - beyondA,
            "gt_free_alignment_B_to_A": {"scale": float(s_ba), "n_common": len(common)},
            "max_reproj_gap_modelB_own_vs_aligned": None,
        })
        # verify aligned B Horn residual matches independent B model (if B has all common cams)
        if not missing_B:
            modelB_raw = metric_mod.register_by_Horn(uB, g, th, 0, -1)
            errB_raw = np.asarray(modelB_raw["err"], float)
            sc["max_reproj_gap_modelB_own_vs_aligned"] = float(np.nanmax(np.abs(errB - errB_raw)))
        # triplet switches all thresholds
        switches = []
        for i, tt in enumerate(th):
            triA = tuple(common[int(j)] for j in modelA["triplets_used"][:, i])
            triB = tuple(common[int(j)] for j in modelB["triplets_used"][:, i])
            if triA != triB:
                switches.append({"threshold": float(tt), "triplet_A": list(triA), "triplet_B": list(triB)})
        sc["triplet_switches"] = switches
        triplet_switches_total += len(switches)
        # crossings at beyond thresholds (indices 2..5) and all thresholds recorded separately
        crossings = []
        for i, tt in enumerate(th):
            if i < 2:
                continue
            TA = np.asarray(modelA["transf_matrix"][i], float)
            TB = np.asarray(modelB["transf_matrix"][i], float)
            RA_t, RB_t = TA[:3, :3], TB[:3, :3]
            scaleA = float(np.cbrt(abs(np.linalg.det(RA_t)))) if abs(np.linalg.det(RA_t)) > 0 else float("nan")
            scaleB = float(np.cbrt(abs(np.linalg.det(RB_t)))) if abs(np.linalg.det(RB_t)) > 0 else float("nan")
            rot_t = geodesic_deg(RA_t / scaleA, RB_t / scaleB) if scaleA and scaleB else None
            rel_scale = float(scaleB / scaleA) if scaleA else None
            trans_diff = float(np.linalg.norm(TB[:3, 3] - TA[:3, 3]))
            max_abs = float(np.max(np.abs(TB - TA)))
            triA = [common[int(j)] for j in modelA["triplets_used"][:, i]]
            triB = [common[int(j)] for j in modelB["triplets_used"][:, i]]
            for j, nm in enumerate(common):
                inA = bool(errA[j, i] < tt)
                inB = bool(errB[j, i] < tt)
                if inA == inB:
                    continue
                uA_j = np.array([uA[0, j], uA[1, j], uA[2, j], 1.0])
                uB_j = np.array([uB_al[0, j], uB_al[1, j], uB_al[2, j], 1.0])
                g_j = np.array([g[0, j], g[1, j], g[2, j]])
                e_A_actual = float(np.linalg.norm((TA @ uA_j)[:3] - g_j))
                e_A_poseB = float(np.linalg.norm((TA @ uB_j)[:3] - g_j))
                e_B_hornB_poseA = float(np.linalg.norm((TB @ uA_j)[:3] - g_j))
                e_B_actual = float(np.linalg.norm((TB @ uB_j)[:3] - g_j))
                pose_only = e_A_poseB - e_A_actual
                horn_only = e_B_hornB_poseA - e_A_actual
                total_change = e_B_actual - e_A_actual
                interaction = total_change - pose_only - horn_only
                # aligned pose displacement (B in A frame vs A)
                disp_c = float(np.linalg.norm(uB_al[:, j] - uA[:, j]))
                disp_rot = geodesic_deg(posesA[nm]["R"], Ral_B[nm])
                gtA = per_camA.get(nm, {})
                gtB = per_camB.get(nm, {})
                c_rec = {
                    "scene": scene, "threshold_m": float(tt),
                    "camera": nm, "inlier_A": inA, "inlier_B": inB,
                    "direction": ("out_to_in" if inB else "in_to_out"),
                    "hit_count_A": hitsA[str(float(tt))], "hit_count_B": hitsB[str(float(tt))],
                    "horn_residual_A_m": float(errA[j, i]), "horn_residual_B_m": float(errB[j, i]),
                    "triplet_A": triA, "triplet_B": triB,
                    "triplet_switched": bool(list(triA) != list(triB)),
                    "transform_rel_scale_B_over_A": rel_scale,
                    "transform_rotation_diff_deg": rot_t,
                    "transform_translation_diff_m": trans_diff,
                    "transform_max_abs_param_diff": max_abs,
                    "counterfactual_m": {
                        "A_actual": e_A_actual,
                        "A_transform_on_B_pose": e_A_poseB,
                        "B_transform_on_A_pose": e_B_hornB_poseA,
                        "B_actual": e_B_actual,
                        "pose_only_delta_m": pose_only,
                        "horn_only_delta_m": horn_only,
                        "interaction_m": interaction,
                        "total_delta_m": total_change,
                    },
                    "pose_displacement_B_vs_A_aligned": {"center_mm": disp_c * 1000.0, "rotation_deg": disp_rot},
                    "camera_gt_errors": {
                        "A_abs_mm": (1000.0 * gtA["gt_abs_err_m"] if gtA.get("gt_abs_err_m") is not None else None),
                        "B_abs_mm": (1000.0 * gtB["gt_abs_err_m"] if gtB.get("gt_abs_err_m") is not None else None),
                        "delta_abs_mm": (1000.0 * (gtB["gt_abs_err_m"] - gtA["gt_abs_err_m"])
                                         if gtA.get("gt_abs_err_m") is not None and gtB.get("gt_abs_err_m") is not None else None),
                        "A_rel_pct": (100.0 * gtA["gt_rel_err"] if gtA.get("gt_rel_err") is not None else None),
                        "B_rel_pct": (100.0 * gtB["gt_rel_err"] if gtB.get("gt_rel_err") is not None else None),
                        "A_rot_deg": gtA.get("gt_rot_err_deg"), "B_rot_deg": gtB.get("gt_rot_err_deg"),
                        "delta_rot_deg": (gtB["gt_rot_err_deg"] - gtA["gt_rot_err_deg"]
                                          if gtA.get("gt_rot_err_deg") is not None and gtB.get("gt_rot_err_deg") is not None else None),
                    },
                }
                crossings.append(c_rec)
                crossings_all.append(c_rec)
        sc["crossings"] = crossings
        out["per_scene"][scene] = sc
        log(f"    Horn {nameA}->{nameB} [{scene}] hitsA={hitsA} hitsB={hitsB} beyond {beyondA}->{beyondB} switches={len(switches)} crossings={len(crossings)}")
        for c in crossings:
            ge = c["camera_gt_errors"]
            a_abs = f"{ge['A_abs_mm']:.3f}" if ge.get("A_abs_mm") is not None else "NA"
            b_abs = f"{ge['B_abs_mm']:.3f}" if ge.get("B_abs_mm") is not None else "NA"
            log(f"      CROSS {scene} th={c['threshold_m']} {c['camera']} {c['direction']} res {c['horn_residual_A_m']*1000:.3f}->{c['horn_residual_B_m']*1000:.3f}mm "
                f"pose_only={c['counterfactual_m']['pose_only_delta_m']*1000:+.3f}mm horn_only={c['counterfactual_m']['horn_only_delta_m']*1000:+.3f}mm "
                f"camera GT abs {a_abs}->{b_abs}mm")
    out["summary"] = {
        "total_beyond_A": int(total_beyond_A), "total_beyond_B": int(total_beyond_B),
        "delta_total_A_hits": int(total_beyond_B - total_beyond_A),
        "delta_mAA_pp_equivalent": float(ONE_HIT_PP * (total_beyond_B - total_beyond_A)),
        "n_crossings": len(crossings_all),
        "n_triplet_switches_all_thresholds": int(triplet_switches_total),
        "crossings": crossings_all,
    }
    return out


# ---------------------------------------------------------------------------
# Baseline verification
# ---------------------------------------------------------------------------
def verify_baselines(ctx, out_dir_for_recompute):
    log("\n[1] Baseline archive verification (EXP-041/048/049/044 CSVs + official metric)...")
    csv_specs = {
        ("C1", "det"): ("EXP-041_submission_C1_v2_budget4800.csv",
                        "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a"),
        ("C1", "101"): ("EXP-041_submission_seed101_C1.csv",
                        "6615eddfe70958376dbcf5477c953f3f45d10bf470342db6bf4c9eb51e5ec55f"),
        ("C1", "202"): ("EXP-041_submission_seed202_C1.csv",
                        "5817429894a3a895ab25735b7783b99b34d1faf1af214865c196011e0a7fba57"),
        ("C1", "303"): ("EXP-041_submission_seed303_C1.csv",
                        "5d3040cec4793b54b057342d05e518252a5f5c5aa36481eabdef6bd79919c793"),
        ("C1", "404"): ("EXP-049_submission_C1_seed404.csv",
                        "169d6fbffcc0ce6796287fb88b7df27b7eb247cdccb2ea26132b1e9c550326f8"),
        ("C1", "505"): ("EXP-049_submission_C1_seed505.csv",
                        "574f52bb15907edd6e77943b7274ceb8f6e4c6838845970af570c96882d788ee"),
        ("SBW", "det"): ("EXP-048_submission_SBW_det.csv",
                         "81271fd4a5b0bb8fa3ce8eb3bda5b97fa109f95d92f44d0bd01bb07fb6efbd33"),
        ("SBW", "101"): ("EXP-048_submission_SBW_seed101.csv",
                         "63730a19cad44b4a3ea729895cfb71f734508c57faee763cb9e19424eb33d261"),
        ("SBW", "202"): ("EXP-048_submission_SBW_seed202.csv",
                         "e0b894dd808a71f1d0fb22be2b35fa73b14be4d29cbb48ee9c88eb630b0610cd"),
        ("SBW", "303"): ("EXP-048_submission_SBW_seed303.csv",
                         "1474d78513acc286b176d474426189b22729fbdf1b06a35976eb8e7db96e9cc9"),
        ("SBW", "404"): ("EXP-049_submission_SBW_seed404.csv",
                         "080f13fce5d0335129a70d1b8da83223391254f8c3a97dbd5155d97432174941"),
        ("SBW", "505"): ("EXP-049_submission_SBW_seed505.csv",
                         "b2e6fc67bb562dd617ad38bdba2d1c80193d90cefffc1fd9518c9135104a105f"),
    }
    r41 = json.load(open(os.path.join(EXP_DIR, "EXP-041_results.json"), encoding="utf-8"))
    r48 = json.load(open(os.path.join(EXP_DIR, "EXP-048_results.json"), encoding="utf-8"))
    r49 = json.load(open(os.path.join(EXP_DIR, "EXP-049_results.json"), encoding="utf-8"))
    r44 = json.load(open(os.path.join(EXP_DIR, "EXP-044_results.json"), encoding="utf-8"))

    def arch_for(cfg, sd):
        if cfg == "C1":
            if sd == "det":
                return r41["runs"]["C1_v2_budget4800"]
            if sd in ("404", "505"):
                return r49["runs"][f"C1_seed{sd}"]
            return r41["runs"][f"seed_{sd}_C1"]
        if sd == "det":
            return r48["runs"]["SBW_det"]
        if sd in ("404", "505"):
            return r49["runs"][f"SBW_seed{sd}"]
        return r48["runs"][f"SBW_seed{sd}"]

    def arch_scalar(rec):
        ms = rec["metric_summary"]; cs = rec["centers_summary"]
        return {
            "score_pct": float(ms["score_percent"]),
            "mAA_pct": float(ms["mAA_percent"]),
            "clusterness_pct": float(ms["clusterness_percent"]),
            "A": int(ms["A_over_52"][0]),
            "abs_median_m": float(cs["abs_median"]),
            "abs_rms_m": float(cs["abs_rms"]),
            "rel_median": float(cs["rel_median"]),
            "rel_rms": float(cs["rel_rms"]),
            "rot_median_deg": float(rec["rotation_global_median_deg"]),
        }

    verify = {"members": {}, "all_passed": True, "mismatches": []}
    recomputed_poses = {}
    recomputed_evals = {}
    for key, (fn, expected_sha) in csv_specs.items():
        cfg, sd = key
        path = os.path.join(EXP_DIR, fn)
        actual_sha = sha256_file(path)
        ev = eval_submission(path, ctx)
        poses, _ = read_submission_csv(path)
        recomputed_poses[key] = poses
        recomputed_evals[key] = ev
        arch_rec = arch_for(cfg, sd)
        arch = arch_scalar(arch_rec)
        flat = ev["summary_flat"]
        got = {
            "score_pct": ev["metric_score_percent"], "mAA_pct": ev["summary"]["mAA_percent"],
            "clusterness_pct": ev["summary"]["clusterness_percent"], "A": ev["summary"]["A_over_52"][0],
            "abs_median_m": ev["summary"]["abs_median_m"], "abs_rms_m": ev["summary"]["abs_rms_m"],
            "rel_median": ev["summary"]["rel_median"], "rel_rms": ev["summary"]["rel_rms"],
            "rot_median_deg": ev["summary"]["rotation_median_deg"],
        }
        diffs = {k: abs(float(got[k]) - float(arch[k])) for k in arch}
        # tolerances per scalar
        def tol(k):
            if k in ("score_pct", "mAA_pct", "clusterness_pct"):
                return SCORE_TOL
            if k in ("abs_median_m", "abs_rms_m", "rel_median", "rel_rms"):
                return 1e-7
            return ROT_TOL
        scalar_ok = all(diffs[k] <= tol(k) for k in diffs)
        # per-camera archive comparison
        per_max = {"abs": 0.0, "rel": 0.0, "rot": 0.0}
        per_ok = True
        if "per_camera" in arch_rec and arch_rec["per_camera"]:
            arch_pc = arch_rec["per_camera"]
            for nm, av in arch_pc.items():
                gv = ev["per_camera"].get(nm)
                if gv is None:
                    per_ok = False; continue
                if av.get("gt_abs_err_m") is not None:
                    d = abs(gv["gt_abs_err_m"] - av["gt_abs_err_m"]); per_max["abs"] = max(per_max["abs"], d)
                    if d > CENTER_TOL: per_ok = False
                if av.get("gt_rel_err") is not None:
                    d = abs(gv["gt_rel_err"] - av["gt_rel_err"]); per_max["rel"] = max(per_max["rel"], d)
                    if d > 1e-7: per_ok = False
                if av.get("gt_rot_err_deg") is not None:
                    d = abs(gv["gt_rot_err_deg"] - av["gt_rot_err_deg"]); per_max["rot"] = max(per_max["rot"], d)
                    if d > ROT_TOL: per_ok = False
        else:
            arch_pc = None
        ok = bool(actual_sha == expected_sha and ev["crosscheck_breakdown_vs_metric_score"] and scalar_ok and per_ok)
        verify["members"][f"{cfg}_{sd}"] = {
            "file": fn, "sha256": actual_sha, "sha256_expected": expected_sha, "sha_ok": actual_sha == expected_sha,
            "recomputed": got, "archived": arch, "abs_diffs": diffs, "scalar_ok": scalar_ok,
            "per_camera_archive_checked": int(len(arch_pc)) if arch_pc else 0,
            "per_camera_max_abs_diffs": per_max, "per_camera_ok": per_ok,
            "crosscheck_breakdown": ev["crosscheck_breakdown_vs_metric_score"], "passed": ok,
        }
        if not ok:
            verify["all_passed"] = False
            verify["mismatches"].append(f"{cfg}_{sd}")
        log(f"  {cfg}_{sd}: sha_ok={actual_sha == expected_sha} scalar_ok={scalar_ok} per_cam_ok={per_ok} "
            f"score={got['score_pct']:.4f} mAA={got['mAA_pct']:.4f} A={got['A']} relRMS={got['rel_rms']*100:.4f}% "
            f"absMed={got['abs_median_m']*1000:.3f}mm rotMed={got['rot_median_deg']:.4f}deg")

    # cross-check EXP-048 C1_det_repro sha == C1 det
    p_repro = os.path.join(EXP_DIR, "EXP-048_submission_C1_det_repro.csv")
    verify["C1_det_exp048_repro_sha_equal"] = (os.path.isfile(p_repro) and sha256_file(p_repro) == csv_specs[("C1", "det")][1])
    if not verify["C1_det_exp048_repro_sha_equal"]:
        verify["all_passed"] = False; verify["mismatches"].append("C1_det_exp048_repro_sha")

    # 5-seed and legacy summaries
    def mean_std(vals):
        a = np.asarray(vals, float)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "min": float(a.min()), "max": float(a.max()),
                "median": float(np.median(a))}
    summary = {"five_seed": {}, "legacy3": {}}
    for cfg in ("C1", "SBW"):
        for label, seeds in (("five_seed", SEEDS), ("legacy3", LEGACY_SEEDS)):
            keys = [(cfg, str(sd)) for sd in seeds]
            vals = {m: [recomputed_evals[k]["summary_flat"][m] if m in ("score_pct", "mAA_pct", "clusterness_pct", "abs_med_mm", "abs_rms_mm", "rel_med_pct", "rel_rms_pct", "rot_med_deg")
                        else recomputed_evals[k]["summary_flat"]["A"] for k in keys]
                    for m in ("score_pct", "mAA_pct", "clusterness_pct", "A", "abs_med_mm", "abs_rms_mm", "rel_med_pct", "rel_rms_pct", "rot_med_deg")}
            summary[label][cfg] = {m: mean_std(v) for m, v in vals.items()}
    # compare to archives
    five = r49["five_seed"]["all5_summary"]
    checks = []
    def chk(name, got, expected, tol):
        d = abs(float(got) - float(expected))
        checks.append({"check": name, "got": float(got), "expected": float(expected), "abs_diff": d, "ok": d <= tol})
    for cfg, ref in (("SBW", five), ("C1", five["C1"])):
        chk(f"5seed_{cfg}_score_mean", summary["five_seed"][cfg]["score_pct"]["mean"], ref["score_percent"]["mean"], 1e-6)
        chk(f"5seed_{cfg}_mAA_mean", summary["five_seed"][cfg]["mAA_pct"]["mean"], ref["mAA_percent"]["mean"], 1e-6)
        chk(f"5seed_{cfg}_relRMS_mean_pct", summary["five_seed"][cfg]["rel_rms_pct"]["mean"], 100.0 * ref["rel_rms"]["mean"], 1e-6)
        chk(f"5seed_{cfg}_absMed_mean_mm", summary["five_seed"][cfg]["abs_med_mm"]["mean"], 1000.0 * ref["abs_median"]["mean"], 1e-5)
        chk(f"5seed_{cfg}_score_std", summary["five_seed"][cfg]["score_pct"]["std"], ref["score_percent"]["std"], 1e-6)
        chk(f"5seed_{cfg}_A_mean", summary["five_seed"][cfg]["A"]["mean"], ref["A_hits_over_52"]["mean"] if "A_hits_over_52" in ref else 19.8, 1e-9)
    legacy = r48["seed_summary"]["means"]
    for cfg in ("SBW", "C1"):
        chk(f"legacy3_{cfg}_score_mean", summary["legacy3"][cfg]["score_pct"]["mean"], legacy["score_percent"][cfg]["mean"], 1e-6)
        chk(f"legacy3_{cfg}_mAA_mean", summary["legacy3"][cfg]["mAA_pct"]["mean"], legacy["mAA_percent"][cfg]["mean"], 1e-6)
        chk(f"legacy3_{cfg}_relRMS_mean_pct", summary["legacy3"][cfg]["rel_rms_pct"]["mean"], 100.0 * legacy["rel_rms"][cfg]["mean"], 1e-6)
    summary_checks_ok = all(c["ok"] for c in checks)
    verify["summary_checks"] = checks
    verify["summary_checks_ok"] = bool(summary_checks_ok)
    verify["five_seed_summary"] = summary["five_seed"]
    verify["legacy3_summary"] = summary["legacy3"]

    # GT-free spread replay: 4-run and 5-run
    ref_c1_det = recomputed_poses[("C1", "det")]
    c1_scales = scene_scales(ref_c1_det, ctx["names_by_comp"])
    ref_sbw_det = recomputed_poses[("SBW", "det")]
    sbw_scales = scene_scales(ref_sbw_det, ctx["names_by_comp"])
    nodes = ctx["names_by_comp"]
    four_c1_poses = [recomputed_poses[("C1", str(sd))] for sd in ["det", "101", "202", "303"]]
    four_sbw_poses = [recomputed_poses[("SBW", str(sd))] for sd in ["det", "101", "202", "303"]]
    five_c1_poses = [recomputed_poses[("C1", str(sd))] for sd in SEEDS]
    five_sbw_poses = [recomputed_poses[("SBW", str(sd))] for sd in SEEDS]
    spread4_c1, _ = cross_solution_spread(four_c1_poses, ref_c1_det, nodes, c1_scales)
    spread4_sbw, _ = cross_solution_spread(four_sbw_poses, ref_sbw_det, nodes, sbw_scales)
    spread5_c1, _ = cross_solution_spread(five_c1_poses, ref_c1_det, nodes, c1_scales)
    spread5_sbw, _ = cross_solution_spread(five_sbw_poses, ref_c1_det, nodes, c1_scales)

    spread_checks = []
    def compare_spread(label, got, arch, tol_mm, tol_pct, tol_rot):
        max_mm = max_pct = max_rot = 0.0
        for nm in ctx["valid_names"]:
            max_mm = max(max_mm, abs(got[nm]["center_spread_rms_mm"] - arch[nm]["center_spread_rms_mm"]))
            max_pct = max(max_pct, abs(got[nm]["center_spread_rel_pct"] - arch[nm]["center_spread_rel_pct"]))
            max_rot = max(max_rot, abs(got[nm]["rot_spread_rms_deg"] - arch[nm]["rot_spread_rms_deg"]))
        ok = max_mm <= tol_mm and max_pct <= tol_pct and max_rot <= tol_rot
        spread_checks.append({"check": label, "max_abs_diff_mm": max_mm, "max_abs_diff_pct": max_pct,
                              "max_abs_diff_rot_deg": max_rot, "ok": bool(ok)})
        log(f"  spread replay {label}: max diff mm={max_mm:.3e} pct={max_pct:.3e} rot={max_rot:.3e} ok={ok}")
    compare_spread("EXP-048_C1_4run", spread4_c1, r48["spread"]["c1_recomputed_per_camera"], SPREAD_TOL_MM, SPREAD_TOL_PCT, SPREAD_TOL_ROT)
    compare_spread("EXP-048_SBW_4run", spread4_sbw, r48["spread"]["sbw_per_camera"], SPREAD_TOL_MM, SPREAD_TOL_PCT, SPREAD_TOL_ROT)
    compare_spread("EXP-049_C1_5run", spread5_c1, r49["spread"]["c1_5seed_per_camera"], SPREAD_TOL_MM, SPREAD_TOL_PCT, SPREAD_TOL_ROT)
    compare_spread("EXP-049_SBW_5run", spread5_sbw, r49["spread"]["sbw_5seed_per_camera"], SPREAD_TOL_MM, SPREAD_TOL_PCT, SPREAD_TOL_ROT)
    spread_ok = all(c["ok"] for c in spread_checks)
    verify["spread_replay"] = {"checks": spread_checks, "all_ok": bool(spread_ok),
                               "c1_det_scene_scales_m": {str(k): v for k, v in c1_scales.items()},
                               "sbw_det_scene_scales_m": {str(k): v for k, v in sbw_scales.items()}}
    if not spread_ok:
        verify["all_passed"] = False; verify["mismatches"].append("spread_replay")
    verify["all_passed"] = bool(verify["all_passed"] and summary_checks_ok and spread_ok)
    log(f"  baseline verification all_passed={verify['all_passed']} mismatches={verify['mismatches']}")

    # SBW archived intrinsics/tracks/reproj for model-data comparison
    def sbw_archive_run(cfg, sd):
        return arch_for(cfg, sd)
    sbw_runs = {}
    for sd in ["det"] + [str(s) for s in SEEDS]:
        rec = arch_for("SBW", sd)
        comps = {}
        for ck in ("comp0", "comp1"):
            b = rec["ba"][ck]
            comps[ck] = {
                "n_points": int(b.get("n_points")),
                "n_obs": int(b.get("n_obs")),
                "k_per_node": {str(k): float(v) for k, v in b.get("k_per_node", {}).items()},
                "f_ratio_per_node": {str(k): float(v) for k, v in b.get("f_ratio_per_node", {}).items()},
                "k_stats": b.get("k_stats"), "f_ratio_stats": b.get("f_ratio_stats"),
                "weighted_reproj_after": b.get("weighted_reproj_after"),
                "reproj_after": b.get("reproj_after"),
                "weighted_reproj_before": b.get("weighted_reproj_before"),
                "reproj_before": b.get("reproj_before"),
                "final_stage_nfev": b.get("final_stage_nfev"),
                "final_stage_status": b.get("final_stage_status"),
                "final_stage_cap": b.get("final_stage_max_nfev"),
                "weighted_nfev_total": b.get("weighted_stage_nfev_total"),
                "sbw_rule": b.get("sbw_rule_full") or b.get("sbw_rule"),
            }
        sbw_runs[sd] = {"tag": rec.get("tag"), "components": comps}
    return verify, {
        "recomputed_evals": recomputed_evals,
        "recomputed_poses": recomputed_poses,
        "spread4_c1": spread4_c1, "spread4_sbw": spread4_sbw,
        "spread5_c1": spread5_c1, "spread5_sbw": spread5_sbw,
        "c1_scales": c1_scales, "sbw_scales": sbw_scales,
        "sbw_runs": sbw_runs,
    }


# ---------------------------------------------------------------------------
# COLMAP attempt orchestration and submission building
# ---------------------------------------------------------------------------
def write_submission_csv(path, name_order, valid_poses, scene_map):
    n_pose = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("dataset,scene,image,rotation_matrix,translation_vector\n")
        for nm in name_order:
            pose = valid_poses.get(nm)
            scene = scene_map.get(nm)
            if pose is None or scene is None:
                f.write(f"ETs,outliers,{nm},{';'.join(['nan']*9)},{';'.join(['nan']*3)}\n")
                continue
            R = np.asarray(pose["R"], float); t = np.asarray(pose["t"], float)
            if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
                f.write(f"ETs,outliers,{nm},{';'.join(['nan']*9)},{';'.join(['nan']*3)}\n")
                continue
            n_pose += 1
            f.write("ETs,%s,%s,%s,%s\n" % (
                scene, nm,
                ";".join("%.9f" % x for x in R.reshape(-1)),
                ";".join("%.9f" % x for x in t.reshape(-1)),
            ))
    return {"path": path, "n_pose_rows": n_pose}


def build_primary_submission_from_worker(w, name_order, csv_path):
    maps = w.get("maps", [])
    chosen = {}
    for m in maps:
        for nm, pose in m["poses"].items():
            chosen[nm] = {**pose, "source_map_index": m["map_index"]}
    clustering = w.get("clustering", {}) or {}
    labels = clustering.get("labels")
    valid_poses, scene_map = {}, {}
    if labels is not None:
        for nm, pose in chosen.items():
            if nm in labels:
                valid_poses[nm] = pose
                scene_map[nm] = f"cluster{labels[nm]}"
    else:
        for nm, pose in chosen.items():
            valid_poses[nm] = pose
            scene_map[nm] = f"cluster{pose['source_map_index']}"
    info = write_submission_csv(csv_path, name_order, valid_poses, scene_map)
    info.update({"n_registered_poses_in_maps": len(chosen), "n_valid_submitted": len(valid_poses),
                 "n_rows_outliers": len(name_order) - len(valid_poses),
                 "scene_map": scene_map, "chosen_pose_origins": {nm: p["source_map_index"] for nm, p in chosen.items()},
                 "clustering_enabled": labels is not None})
    return info, chosen


def build_largest_map_submission(w, name_order, csv_path):
    maps = w.get("maps", [])
    if not maps:
        return None, None
    best = sorted(maps, key=lambda m: (-int(m.get("n_images", 0)), -int(m.get("n_points3D", 0)), int(m.get("map_index", 0))))[0]
    labels = (w.get("clustering", {}) or {}).get("labels")
    valid_poses, scene_map = {}, {}
    for nm, pose in best["poses"].items():
        if labels is not None and nm not in labels:
            continue
        valid_poses[nm] = pose
        scene_map[nm] = f"cluster{labels[nm]}" if labels is not None else f"cluster{best['map_index']}"
    info = write_submission_csv(csv_path, name_order, valid_poses, scene_map)
    info.update({"selected_map_index": best["map_index"], "n_valid_submitted": len(valid_poses)})
    return info, best


def summarize_colmap_intrinsics(w, chosen, valid_names=None):
    """Summarize intrinsics for primary valid submitted images using original map cameras."""
    maps_by_idx = {m["map_index"]: m for m in w.get("maps", [])}
    per_img_all = {}
    for nm, pose in chosen.items():
        mi = pose.get("source_map_index")
        cid = str(pose.get("camera_id"))
        m = maps_by_idx.get(mi)
        if m is None or cid not in m.get("cameras", {}):
            continue
        cam = m["cameras"][cid]
        per_img_all[nm] = {
            "camera_id": pose.get("camera_id"), "map_index": mi,
            "f_px": cam.get("f"), "f_over_f0_prior": cam.get("f_over_f0_prior"),
            "cx": cam.get("cx"), "cy": cam.get("cy"), "k": cam.get("k"),
            "width": cam.get("width"), "height": cam.get("height"),
            "cx_over_w": cam.get("cx_over_w"), "cy_over_h": cam.get("cy_over_h"),
            "model_id": cam.get("model_id"), "model_name": cam.get("model_name"),
        }
    if valid_names is None:
        per_img = per_img_all
        per_other = {}
    else:
        per_img = {nm: v for nm, v in per_img_all.items() if nm in valid_names}
        per_other = {nm: v for nm, v in per_img_all.items() if nm not in valid_names}
    def colstats(key, d=None):
        dd = per_img if d is None else d
        vals = [v[key] for v in dd.values() if v.get(key) is not None]
        return stats_ext(vals)
    other_extreme = []
    for nm, v in per_other.items():
        fr = v.get("f_over_f0_prior"); kk = v.get("k")
        if (fr is not None and (fr < 0.3 or fr > 1.5)) or (kk is not None and abs(kk) > 1.0):
            other_extreme.append({"image": nm, "f_px": v.get("f_px"), "f_over_f0_prior": fr, "k": kk})
    return {
        "per_image": per_img,
        "per_image_other_registered": per_other,
        "other_registered_extreme_cameras": other_extreme,
        "f_px": colstats("f_px"), "f_over_f0_prior": colstats("f_over_f0_prior"),
        "k": colstats("k"), "cx": colstats("cx"), "cy": colstats("cy"),
        "cx_minus_halfwidth": stats_ext([v["cx"] - 0.5 * v["width"] for v in per_img.values()]),
        "cy_minus_halfheight": stats_ext([v["cy"] - 0.5 * v["height"] for v in per_img.values()]),
        "cx_over_w": colstats("cx_over_w"), "cy_over_h": colstats("cy_over_h"),
        "n_images": len(per_img),
        "n_other_registered": len(per_other),
        "f_px_other": colstats("f_px", per_other),
        "f_over_f0_prior_other": colstats("f_over_f0_prior", per_other),
        "k_other": colstats("k", per_other),
    }


def count_log_patterns(path, patterns):
    counts = {p: 0 for p in patterns}
    if not os.path.isfile(path):
        return counts
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            for p in patterns:
                if p in line:
                    counts[p] += 1
    return counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log("=" * 100)
    log(f"EXP-051 SBW vs COLMAP simple-radial systematic diagnostic (ETs) started {started_utc}")
    log("=" * 100)
    if os.path.isdir(TMP_ROOT):
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    os.makedirs(TMP_ROOT, exist_ok=True)
    prereg_sha_start = sha256_file(PREREG_PATH)
    script_sha_start = sha256_file(SCRIPT_PATH)
    prereg = json.load(open(PREREG_PATH, encoding="utf-8"))
    log(f"prereg sha256={prereg_sha_start} script sha256={script_sha_start}")

    # resource sampler
    res_samples = []
    stop_evt = threading.Event()
    def _sampler():
        if psutil is None:
            return
        proc = psutil.Process()
        try:
            proc.cpu_percent(interval=None); psutil.cpu_percent(interval=None)
        except Exception:
            pass
        while not stop_evt.is_set():
            try:
                mi = proc.memory_info()
                res_samples.append({"t": time.perf_counter(),
                                    "proc_cpu": float(proc.cpu_percent(interval=None)),
                                    "sys_cpu": float(psutil.cpu_percent(interval=None)),
                                    "rss": int(mi.rss), "peak_wset": int(getattr(mi, "peak_wset", mi.rss))})
            except Exception:
                pass
            stop_evt.wait(0.1)
    th_sampler = threading.Thread(target=_sampler, daemon=True)
    th_sampler.start()

    # integrity snapshot BEFORE any writes/COLMAP
    snap_before = snapshot_tree(PROTECTED_REL, include_archive=True)
    log(f"integrity snapshot before: {len(snap_before)} files (protected + read-only archives)")

    ctx = load_gt_context()
    log(f"GT context loaded: {len(ctx['valid_names'])} valid cameras, scenes={ctx['scene_order']}, thresholds={ctx['th_n']}")

    baseline_verify, base_art = verify_baselines(ctx, TMP_ROOT)
    ev_re = base_art["recomputed_evals"]
    poses_re = base_art["recomputed_poses"]

    # ------------------------------------------------------------------
    # COLMAP fresh attempts
    # ------------------------------------------------------------------
    colmap_attempts = []
    colmap_failures = []
    for r in range(1, N_COLMAP_PREREG + 1):
        log(f"\n[2.{r}] COLMAP simple-radial fresh attempt {r}/{N_COLMAP_PREREG}")
        attempt_valid = None
        for tr in range(1, N_COLMAP_MAX_TRIES + 1):
            adir = os.path.join(TMP_ROOT, f"colmap_attempt{r}_try{tr}")
            os.makedirs(adir, exist_ok=True)
            out_json = os.path.join(adir, "worker_output.json")
            console_log = os.path.join(adir, "worker_console.log")
            env = os.environ.copy()
            env.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                        "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4",
                        "PYTHONDONTWRITEBYTECODE": "1"})
            cmd = [sys.executable, "-u", "-W", "ignore::FutureWarning", SCRIPT_PATH,
                   "--colmap-worker", adir, out_json]
            t0 = time.perf_counter()
            rc = None; err = None
            with open(console_log, "w", encoding="utf-8", errors="replace") as lf:
                try:
                    cp = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                        timeout=300)
                    rc = cp.returncode
                except subprocess.TimeoutExpired:
                    err = "timeout_300s"
                except Exception as exc:
                    err = f"subprocess_error:{exc}"
            wall = time.perf_counter() - t0
            ok = (rc == 0 and err is None and os.path.isfile(out_json))
            wres = None
            if os.path.isfile(out_json):
                try:
                    wres = json.load(open(out_json, encoding="utf-8"))
                except Exception as exc:
                    err = f"worker_json_parse_error:{exc}"; ok = False
            if wres is not None and not wres.get("ok"):
                ok = False
                err = wres.get("error_traceback", "worker_reported_not_ok")
            pattern_counts = count_log_patterns(console_log, ["Linear solver failure", "dense Cholesky", "Creating SIFT CPU feature matcher", "Aborted", "Check failed"])
            rec_fail = {"attempt": r, "try": tr, "dir": os.path.relpath(adir, ROOT), "rc": rc,
                        "wall_s": wall, "error": err, "log": os.path.relpath(console_log, ROOT),
                        "log_pattern_counts": pattern_counts}
            if not ok:
                log(f"  attempt {r} try {tr} FAILED rc={rc} wall={wall:.2f}s err={err} log_counts={pattern_counts}")
                colmap_failures.append(rec_fail)
                continue
            log(f"  attempt {r} try {tr} worker ok wall={wall:.3f}s: db_build={wres.get('t_db_build_s'):.3f}s "
                f"ransac={wres.get('t_ransac_s'):.3f}s mapping={wres.get('t_mapping_s'):.3f}s "
                f"maps={wres.get('n_maps_raw')} tvg_after_ransac={wres.get('tvg_after_ransac')}")
            # build primary submission CSV
            csv_primary = os.path.join(EXP_DIR, f"EXP-051_colmap_submission_attempt{r}.csv")
            pinfo, chosen = build_primary_submission_from_worker(wres, ctx["name_order"], csv_primary)
            ev_primary = eval_submission(csv_primary, ctx)
            # secondary largest map (temp CSV)
            csv_largest = os.path.join(TMP_ROOT, f"attempt{r}_largest_map_submission.csv")
            linfo, lmap = build_largest_map_submission(wres, ctx["name_order"], csv_largest)
            ev_largest = eval_submission(csv_largest, ctx) if linfo and linfo["n_valid_submitted"] > 0 else None
            # clustering details log
            cl = wres.get("clustering", {})
            log(f"  attempt {r}: clustering enabled={cl.get('enabled')} threshold={cl.get('threshold')} scenes={cl.get('scenes')} "
                f"outliers={cl.get('outliers')} mod={cl.get('modularity')}")
            log(f"  attempt {r}: primary submission poses={pinfo['n_valid_submitted']} ({pinfo['n_registered_poses_in_maps']} registered in maps), "
                f"score={ev_primary['metric_score_percent']:.4f}% mAA={ev_primary['summary']['mAA_percent']:.4f}% "
                f"A={ev_primary['summary']['A_over_52'][0]}/52 absMed={ev_primary['summary']['abs_median_m']*1000:.3f}mm "
                f"relRMS={ev_primary['summary']['rel_rms']*100:.4f}% rotMed={ev_primary['summary']['rotation_median_deg']:.4f}deg")
            if ev_largest is not None:
                log(f"  attempt {r}: secondary largest-map only (map {linfo['selected_map_index']}, n={linfo['n_valid_submitted']}): "
                    f"score={ev_largest['metric_score_percent']:.4f}% mAA={ev_largest['summary']['mAA_percent']:.4f}% "
                    f"A={ev_largest['summary']['A_over_52'][0]}/52")
            intr = summarize_colmap_intrinsics(wres, chosen, set(pinfo["scene_map"].keys()))
            maps_summary = []
            for m in wres.get("maps", []):
                maps_summary.append({
                    "map_index": m["map_index"], "n_images": m["n_images"], "image_names": m["image_names"],
                    "n_points3D": m["n_points3D"], "n_observations": m["n_observations"],
                    "track_length_stats": m["track_length_stats"], "track_length_hist": m["track_length_hist"],
                    "observation_residual_px": m["observation_residual_px"], "track_rms_px": m["track_rms_px"],
                    "pycolmap_point_error_field": m["pycolmap_point_error_field"],
                    "pycolmap_compute_mean_reprojection_error": m.get("pycolmap_compute_mean_reprojection_error"),
                    "per_image_obs": m["per_image_obs"], "n_nonpositive_depth": m["n_nonpositive_depth"],
                    "n_missing_obs_xy": m["n_missing_obs_xy"],
                })
            largest_map = max(wres.get("maps", []), key=lambda m: (m["n_images"], m["n_points3D"], -m["map_index"])) if wres.get("maps") else None
            attempt_valid = {
                "attempt": r, "try": tr, "status": "valid",
                "worker_dir_rel": os.path.relpath(adir, ROOT), "worker_wall_s": wall,
                "worker_timings_s": {"db_build": wres.get("t_db_build_s"), "ransac": wres.get("t_ransac_s"),
                                     "mapping": wres.get("t_mapping_s"), "worker_total": wres.get("t_total_worker_s")},
                "log_pattern_counts": pattern_counts,
                "n_images_imported": wres.get("n_images"),
                "cameras_initial": wres.get("cameras_initial"),
                "tvg_after_ransac": wres.get("tvg_after_ransac"),
                "tvg_after_mapping": wres.get("tvg_after_mapping"),
                "mapper_options_used": wres.get("mapper_options_used"),
                "clustering": {k: v for k, v in (wres.get("clustering", {}) or {}).items() if k != "labels"},
                "n_maps": wres.get("n_maps_raw"),
                "maps_summary": maps_summary,
                "map_image_sets": {str(m["map_index"]): m["image_names"] for m in wres.get("maps", [])},
                "map_overlaps": None,
                "primary_submission": {
                    "file": os.path.basename(csv_primary), "sha256": ev_primary["submission_sha256"],
                    "build_info": pinfo, "eval": ev_primary,
                },
                "secondary_largest_map": {
                    "selected_map_index": (linfo or {}).get("selected_map_index"),
                    "n_valid_submitted": (linfo or {}).get("n_valid_submitted"),
                    "summary": ev_largest["summary_flat"] if ev_largest else None,
                    "summary_full": ev_largest["summary"] if ev_largest else None,
                    "submission_sha256": ev_largest["submission_sha256"] if ev_largest else None,
                },
                "largest_map_stats": maps_summary_by_idx(maps_summary, largest_map["map_index"]) if largest_map else None,
                "intrinsics": intr,
                "intrinsics_other_registered": intr.get("per_image_other_registered", {}),
                "worker_result_full": wres,
            }
            # map overlaps
            sets = [set(m["image_names"]) for m in wres.get("maps", [])]
            overlaps = {}
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    ov = sorted(sets[i] & sets[j])
                    if ov:
                        overlaps[f"{i}_{j}"] = ov
            attempt_valid["map_overlaps"] = overlaps
            break
        if attempt_valid is not None:
            colmap_attempts.append(attempt_valid)
        else:
            colmap_attempts.append({"attempt": r, "status": "failed_all_tries"})

    n_valid = sum(1 for a in colmap_attempts if a.get("status") == "valid")
    log(f"\nCOLMAP valid attempts: {n_valid}/{N_COLMAP_PREREG}; failures/retries={len(colmap_failures)}")

    # ------------------------------------------------------------------
    # Three-way comparison & model/data diagnostics
    # ------------------------------------------------------------------
    log("\n[3] Three-way comparison + model/data diagnostics")
    sbw_det_ev = ev_re[("SBW", "det")]
    c1_det_ev = ev_re[("C1", "det")]
    sbw_det_poses = poses_re[("SBW", "det")]
    c1_det_poses = poses_re[("C1", "det")]
    sbw5_ev = [ev_re[("SBW", str(sd))] for sd in SEEDS]
    c1_5_ev = [ev_re[("C1", str(sd))] for sd in SEEDS]
    valid_attempts = [a for a in colmap_attempts if a.get("status") == "valid"]

    # per-camera comprehensive table
    per_camera_table = {}
    colmap_evs = {a["attempt"]: a["primary_submission"]["eval"] for a in valid_attempts}
    colmap_poses = {a["attempt"]: read_submission_csv(os.path.join(EXP_DIR, a["primary_submission"]["file"]))[0] for a in valid_attempts}
    for nm in ctx["valid_names"]:
        comp = 0 if ctx["labels"][nm]["scene"] == "another_ET" else 1
        row = {"component": comp, "scene": ctx["labels"][nm]["scene"],
               "in_target_group": bool(nm in TARGET_GROUP),
               "C1_det": c1_det_ev["per_camera"].get(nm), "SBW_det": sbw_det_ev["per_camera"].get(nm),
               "C1_5seed_mean_abs_mm": float(np.mean([e["per_camera"][nm]["gt_abs_err_m"] * 1000.0 for e in c1_5_ev if nm in e["per_camera"]])),
               "SBW_5seed_mean_abs_mm": float(np.mean([e["per_camera"][nm]["gt_abs_err_m"] * 1000.0 for e in sbw5_ev if nm in e["per_camera"]])),
               "C1_5seed_mean_rel_pct": float(np.mean([e["per_camera"][nm]["gt_rel_err"] * 100.0 for e in c1_5_ev if nm in e["per_camera"]])),
               "SBW_5seed_mean_rel_pct": float(np.mean([e["per_camera"][nm]["gt_rel_err"] * 100.0 for e in sbw5_ev if nm in e["per_camera"]])),
               "C1_5seed_mean_rot_deg": float(np.mean([e["per_camera"][nm]["gt_rot_err_deg"] for e in c1_5_ev if nm in e["per_camera"]])),
               "SBW_5seed_mean_rot_deg": float(np.mean([e["per_camera"][nm]["gt_rot_err_deg"] for e in sbw5_ev if nm in e["per_camera"]])),
               "spread_C1_5seed": base_art["spread5_c1"][nm], "spread_SBW_5seed": base_art["spread5_sbw"][nm],
               "colmap": {}}
        for a in valid_attempts:
            rno = a["attempt"]; pc = colmap_evs[rno]["per_camera"].get(nm)
            row["colmap"][f"attempt{rno}"] = pc
        # means over valid attempts
        cab = [row["colmap"][f"attempt{a['attempt']}"]["gt_abs_err_m"] * 1000.0 for a in valid_attempts
               if row["colmap"][f"attempt{a['attempt']}"] is not None and row["colmap"][f"attempt{a['attempt']}"].get("gt_abs_err_m") is not None]
        crel = [row["colmap"][f"attempt{a['attempt']}"]["gt_rel_err"] * 100.0 for a in valid_attempts
                if row["colmap"][f"attempt{a['attempt']}"] is not None and row["colmap"][f"attempt{a['attempt']}"].get("gt_rel_err") is not None]
        crot = [row["colmap"][f"attempt{a['attempt']}"]["gt_rot_err_deg"] for a in valid_attempts
                if row["colmap"][f"attempt{a['attempt']}"] is not None and row["colmap"][f"attempt{a['attempt']}"].get("gt_rot_err_deg") is not None]
        row["COLMAP_mean_abs_mm"] = float(np.mean(cab)) if cab else None
        row["COLMAP_mean_rel_pct"] = float(np.mean(crel)) if crel else None
        row["COLMAP_mean_rot_deg"] = float(np.mean(crot)) if crot else None
        if row["COLMAP_mean_abs_mm"] is not None and row["SBW_det"]:
            row["ratio_COLMAP_over_SBW_det_abs"] = row["COLMAP_mean_abs_mm"] / (row["SBW_det"]["gt_abs_err_m"] * 1000.0)
            row["delta_COLMAP_minus_SBW_det_abs_mm"] = row["COLMAP_mean_abs_mm"] - row["SBW_det"]["gt_abs_err_m"] * 1000.0
            row["ratio_COLMAP_over_SBW_5seed_abs"] = row["COLMAP_mean_abs_mm"] / row["SBW_5seed_mean_abs_mm"]
        per_camera_table[nm] = row

    # group means
    groups = {"target_group": TARGET_GROUP,
              "non_target": [nm for nm in ctx["valid_names"] if nm not in TARGET_GROUP],
              "all_19": ctx["valid_names"]}
    group_stats = {}
    for gname, names in groups.items():
        g = {"n": len(names)}
        for label, ev in [("C1_det", c1_det_ev), ("SBW_det", sbw_det_ev)]:
            g[label] = group_gt_summary(ev["per_camera"], names)
        g["C1_5seed_mean"] = {k: float(np.mean([group_gt_summary(e["per_camera"], names)[k] for e in c1_5_ev]))
                              for k in ("mean_abs_mm", "mean_rel_pct", "mean_rot_deg")}
        g["SBW_5seed_mean"] = {k: float(np.mean([group_gt_summary(e["per_camera"], names)[k] for e in sbw5_ev]))
                               for k in ("mean_abs_mm", "mean_rel_pct", "mean_rot_deg")}
        if valid_attempts:
            g["COLMAP_mean_over_attempts"] = {
                k: float(np.mean([group_gt_summary(e["per_camera"], names)[k] for e in colmap_evs.values()]))
                for k in ("mean_abs_mm", "mean_rel_pct", "mean_rot_deg")}
            g["COLMAP_mean_per_attempt"] = {f"attempt{a['attempt']}": group_gt_summary(colmap_evs[a["attempt"]]["per_camera"], names) for a in valid_attempts}
        group_stats[gname] = g

    # squared error contribution to gap (COLMAP mean vs SBW det) on rel^2
    def sum_sq(per_cam, names, key="gt_rel_err"):
        return float(sum(per_cam[nm][key] ** 2 for nm in names
                         if nm in per_cam and per_cam[nm].get(key) is not None))
    contrib = []
    colmap_mean_pc = {}
    for nm in ctx["valid_names"]:
        vals = {k: [] for k in ("gt_abs_err_m", "gt_rel_err", "gt_rot_err_deg")}
        for a in valid_attempts:
            pc = colmap_evs[a["attempt"]]["per_camera"].get(nm)
            if pc:
                for k in vals:
                    if pc.get(k) is not None:
                        vals[k].append(pc[k])
        colmap_mean_pc[nm] = {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}
        if colmap_mean_pc[nm]["gt_rel_err"] is not None and sbw_det_ev["per_camera"].get(nm):
            d_sq = colmap_mean_pc[nm]["gt_rel_err"] ** 2 - sbw_det_ev["per_camera"][nm]["gt_rel_err"] ** 2
            contrib.append({"camera": nm, "group": ("target" if nm in TARGET_GROUP else "non_target"),
                            "delta_rel_sq": d_sq,
                            "delta_abs_mm": 1000.0 * (colmap_mean_pc[nm]["gt_abs_err_m"] - sbw_det_ev["per_camera"][nm]["gt_abs_err_m"]),
                            "SBW_rel_pct": 100.0 * sbw_det_ev["per_camera"][nm]["gt_rel_err"],
                            "COLMAP_rel_pct": 100.0 * colmap_mean_pc[nm]["gt_rel_err"],
                            "delta_rot_deg": (colmap_mean_pc[nm]["gt_rot_err_deg"] - sbw_det_ev["per_camera"][nm]["gt_rot_err_deg"])})
    contrib.sort(key=lambda r: r["delta_rel_sq"])
    total_rel_sq_SBW = sum_sq(sbw_det_ev["per_camera"], ctx["valid_names"])
    total_rel_sq_COL = sum_sq(colmap_mean_pc, ctx["valid_names"])
    gap_sq = total_rel_sq_COL - total_rel_sq_SBW

    # COLMAP cross-attempt spread aligned to C1 det reference (GT-free)
    colmap_spread = None
    colmap_spread_groups = None
    if valid_attempts:
        common_by_comp = {}
        for cid, nodes in ctx["names_by_comp"].items():
            common_by_comp[cid] = [nm for nm in nodes if all(nm in colmap_poses[a["attempt"]] for a in valid_attempts)]
        c1_scales = base_art["c1_scales"]
        colmap_spread, _ = cross_solution_spread([colmap_poses[a["attempt"]] for a in valid_attempts],
                                                  c1_det_poses, common_by_comp, c1_scales)
        colmap_spread_groups = {}
        for gname, names in groups.items():
            nm_g = [nm for nm in names if nm in colmap_spread]
            colmap_spread_groups[gname] = group_spread_summary(colmap_spread, nm_g)

    # baseline spread group summaries
    spread_groups = {}
    for gname, names in groups.items():
        spread_groups[gname] = {
            "C1_5seed_REPLAY_check": group_spread_summary(base_art["spread5_c1"], names),
            "SBW_5seed": group_spread_summary(base_art["spread5_sbw"], names),
            "C1_4seed": group_spread_summary(base_art["spread4_c1"], names),
            "SBW_4seed": group_spread_summary(base_art["spread4_sbw"], names),
            "COLMAP_attempts": colmap_spread_groups.get(gname) if colmap_spread_groups else None,
        }

    # Horn diagnostics: each COLMAP attempt vs SBW_det and vs C1_det
    horn_diag = {"vs_SBW_det": {}, "vs_C1_det": {}, "summary": {}}
    for a in valid_attempts:
        rno = a["attempt"]
        csvp = os.path.join(EXP_DIR, a["primary_submission"]["file"])
        poses_c, _ = read_submission_csv(csvp)
        ev_c = colmap_evs[rno]
        log(f"\n[Horn] COLMAP attempt{rno} vs SBW_det:")
        h1 = horn_pair_diag(ctx, sbw_det_poses, poses_c, sbw_det_ev["per_camera"], ev_c["per_camera"], "SBW_det", f"COLMAP_attempt{rno}")
        log(f"[Horn] COLMAP attempt{rno} vs C1_det:")
        h2 = horn_pair_diag(ctx, c1_det_poses, poses_c, c1_det_ev["per_camera"], ev_c["per_camera"], "C1_det", f"COLMAP_attempt{rno}")
        horn_diag["vs_SBW_det"][f"attempt{rno}"] = h1
        horn_diag["vs_C1_det"][f"attempt{rno}"] = h2

    # Model / data layer comparison
    # SBW initial Kinfo from read-only featureout pinhole reconstruction
    init_kinfo = {}
    try:
        rec_dir_pin = os.path.join(FEATURE_DIR, "colmap_rec_aliked")
        if not os.path.isfile(os.path.join(rec_dir_pin, "cameras.bin")):
            for sub in sorted(os.listdir(rec_dir_pin)):
                cand = os.path.join(rec_dir_pin, sub)
                if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "cameras.bin")):
                    rec_dir_pin = cand
                    break
        rec_pin = pycolmap.Reconstruction(rec_dir_pin)
        for iid in rec_pin.reg_image_ids():
            im = rec_pin.images[iid]
            nm = os.path.basename(str(im.name))
            cam = rec_pin.cameras[im.camera_id]
            params = [float(x) for x in cam.params]
            init_kinfo[nm] = {"model": str(cam.model), "width": int(cam.width), "height": int(cam.height),
                              "f": params[0], "cx": params[1], "cy": params[2],
                              "f0_prior": 1.2 * max(int(cam.width), int(cam.height)),
                              "f_over_f0_prior": params[0] / (1.2 * max(int(cam.width), int(cam.height)))}
    except Exception as exc:
        log(f"WARNING could not read featureout pinhole recon cameras: {exc}")

    sbw_intrinsics_by_run = {}
    for sd in ["det"] + [str(s) for s in SEEDS]:
        comps = base_art["sbw_runs"][sd]["components"]
        per_img = {}
        for ck in ("comp0", "comp1"):
            comp = comps[ck]
            for nm, fr in comp["f_ratio_per_node"].items():
                kk = comp["k_per_node"].get(nm)
                ini = init_kinfo.get(nm, {})
                f_init = ini.get("f"); f0p = ini.get("f0_prior")
                f_final = (f_init * fr) if (f_init is not None and fr is not None) else None
                per_img[nm] = {
                    "component": (0 if ctx["labels"].get(nm, {}).get("scene") == "another_ET" else 1),
                    "f_init_pinhole_px": f_init, "f_ratio_final_over_init": fr,
                    "f_final_px": f_final, "f_init_over_f0_prior": ini.get("f_over_f0_prior"),
                    "f_final_over_f0_prior": (f_final / f0p if f_final is not None and f0p else None),
                    "cx_init": ini.get("cx"), "cy_init": ini.get("cy"),
                    "k": kk,
                }
        vals_f = [v["f_final_px"] for v in per_img.values() if v["f_final_px"] is not None]
        vals_fr = [v["f_final_over_f0_prior"] for v in per_img.values() if v["f_final_over_f0_prior"] is not None]
        vals_k = [v["k"] for v in per_img.values() if v["k"] is not None]
        sbw_intrinsics_by_run[sd] = {
            "per_image": per_img, "n_cameras": len(per_img),
            "f_final_px": stats_ext(vals_f), "f_final_over_f0_prior": stats_ext(vals_fr),
            "k": stats_ext(vals_k),
            "cx_minus_halfwidth": stats_ext([v["cx_init"] - 0.5 * init_kinfo[nm]["width"]
                                             for nm, v in per_img.items() if nm in init_kinfo]),
            "cy_minus_halfheight": stats_ext([v["cy_init"] - 0.5 * init_kinfo[nm]["height"]
                                              for nm, v in per_img.items() if nm in init_kinfo]),
            "tracks_total": sum(comps[c]["n_points"] for c in comps),
            "obs_total": sum(comps[c]["n_obs"] for c in comps),
            "components": {c: {k: comps[c][k] for k in ("n_points", "n_obs", "k_stats", "f_ratio_stats",
                                                         "weighted_reproj_after", "reproj_after", "final_stage_nfev",
                                                         "final_stage_status", "weighted_nfev_total")} for c in comps},
        }
    init_vals = [v["f_over_f0_prior"] for nm, v in init_kinfo.items() if nm in ctx["valid_names"]]
    model_data = {
        "featureout_pinhole_init_cameras": {
            "n": len(init_kinfo), "per_image_gt_scene": {nm: init_kinfo[nm] for nm in ctx["valid_names"] if nm in init_kinfo},
            "model_counts": {str(k): int(sum(1 for v in init_kinfo.values() if v["model"] == k)) for k in sorted(set(v["model"] for v in init_kinfo.values()))},
            "f_over_f0_prior_stats": stats_ext(init_vals),
        },
        "SBW_intrinsics_by_run": sbw_intrinsics_by_run,
        "SBW_intrinsics_summary_det": sbw_intrinsics_by_run["det"],
        "SBW_tracks_obs_reproj_det": {
            "tracks_total": sbw_intrinsics_by_run["det"]["tracks_total"],
            "obs_total": sbw_intrinsics_by_run["det"]["obs_total"],
            "components": sbw_intrinsics_by_run["det"]["components"],
        },
        "SBW_5seed_obs_total": {sd: sbw_intrinsics_by_run[sd]["obs_total"] for sd in [str(s) for s in SEEDS]},
        "COLMAP_intrinsics_by_attempt": {f"attempt{a['attempt']}": {
            "f_px": a["intrinsics"]["f_px"], "f_over_f0_prior": a["intrinsics"]["f_over_f0_prior"],
            "k": a["intrinsics"]["k"], "cx": a["intrinsics"]["cx"], "cy": a["intrinsics"]["cy"],
            "cx_minus_halfwidth": a["intrinsics"]["cx_minus_halfwidth"],
            "cy_minus_halfheight": a["intrinsics"]["cy_minus_halfheight"],
            "cx_over_w": a["intrinsics"]["cx_over_w"], "cy_over_h": a["intrinsics"]["cy_over_h"],
            "n_images": a["intrinsics"]["n_images"],
            "per_image": a["intrinsics"]["per_image"],
            "n_other_registered": a["intrinsics"].get("n_other_registered"),
            "f_px_other": a["intrinsics"].get("f_px_other"),
            "f_over_f0_prior_other": a["intrinsics"].get("f_over_f0_prior_other"),
            "k_other": a["intrinsics"].get("k_other"),
            "other_registered_extreme_cameras": a["intrinsics"].get("other_registered_extreme_cameras"),
        } for a in valid_attempts},
        "COLMAP_points_tracks_obs_reproj_by_attempt": {f"attempt{a['attempt']}": {
            "n_maps": a["n_maps"], "primary_largest_map_index": a["secondary_largest_map"]["selected_map_index"],
            "largest_map_stats": a["largest_map_stats"], "maps_summary": a["maps_summary"],
            "tvg_after_ransac": a["tvg_after_ransac"],
        } for a in valid_attempts},
    }

    # methods summary table rows
    def ev_flat_row(label, kind, key, ev, csv_file, n_maps=None):
        sf = ev["summary_flat"]
        return {
            "method": label, "kind": kind, "key": str(key),
            "score_pct": sf["score_pct"], "mAA_pct": sf["mAA_pct"],
            "clusterness_pct": sf["clusterness_pct"], "A_over_52": f"{sf['A']}/52",
            "abs_median_mm": sf["abs_med_mm"], "abs_rms_mm": sf["abs_rms_mm"],
            "rel_median_pct": sf["rel_med_pct"], "rel_rms_pct": sf["rel_rms_pct"],
            "rotation_median_deg": sf["rot_med_deg"], "rotation_rms_deg": sf["rot_rms_deg"],
            "n_estimated": sf["n_estimated"], "n_maps": n_maps,
            "submission_file": os.path.basename(csv_file), "submission_sha256": ev["submission_sha256"],
        }
    summary_rows = []
    summary_rows.append(ev_flat_row("C1", "det", "det", c1_det_ev, os.path.join(EXP_DIR, "EXP-041_submission_C1_v2_budget4800.csv")))
    summary_rows.append(ev_flat_row("SBW", "det", "det", sbw_det_ev, os.path.join(EXP_DIR, "EXP-048_submission_SBW_det.csv")))
    for sd in SEEDS:
        csv_arch = os.path.join(EXP_DIR, ("EXP-041_submission_seed%d_C1.csv" % sd if sd in LEGACY_SEEDS
                                           else "EXP-049_submission_C1_seed%d.csv" % sd))
        summary_rows.append(ev_flat_row("C1", "seed", sd, ev_re[("C1", str(sd))], csv_arch))
    for sd in SEEDS:
        csv_arch = os.path.join(EXP_DIR, ("EXP-048_submission_SBW_seed%d.csv" % sd if sd in LEGACY_SEEDS
                                           else "EXP-049_submission_SBW_seed%d.csv" % sd))
        summary_rows.append(ev_flat_row("SBW", "seed", sd, ev_re[("SBW", str(sd))], csv_arch))
    for a in valid_attempts:
        rno = a["attempt"]
        summary_rows.append(ev_flat_row(f"COLMAP_simple_radial", "colmap_attempt", rno,
                                        a["primary_submission"]["eval"],
                                        os.path.join(EXP_DIR, a["primary_submission"]["file"]), n_maps=a["n_maps"]))
    # write summary csv
    fieldnames = ["method", "kind", "key", "score_pct", "mAA_pct", "clusterness_pct", "A_over_52",
                  "abs_median_mm", "abs_rms_mm", "rel_median_pct", "rel_rms_pct",
                  "rotation_median_deg", "rotation_rms_deg", "n_estimated", "n_maps",
                  "submission_file", "submission_sha256"]
    with open(OUT_SUMMARY_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in summary_rows:
            w.writerow({k: row.get(k) for k in fieldnames})

    # aggregate summaries
    def agg(evs):
        keys = ["score_pct", "mAA_pct", "clusterness_pct", "abs_med_mm", "abs_rms_mm", "rel_med_pct", "rel_rms_pct", "rot_med_deg"]
        out = {}
        for k in keys:
            vals = [e["summary_flat"][k] for e in evs if e["summary_flat"].get(k) is not None]
            out[k] = stats_ext(vals[:1] + vals[1:]) if len(vals) == 1 else {"n": len(vals), "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
                                                                            "min": float(np.min(vals)), "max": float(np.max(vals)),
                                                                            "median": float(np.median(vals))}
        out["A_hits"] = stats_ext([e["summary_flat"]["A"] for e in evs])
        return out
    colmap_ev_list = [a["primary_submission"]["eval"] for a in valid_attempts]
    three_way = {
        "method_rows": summary_rows,
        "aggregates": {
            "C1_det": {"score_pct": c1_det_ev["summary_flat"]["score_pct"], "mAA_pct": c1_det_ev["summary_flat"]["mAA_pct"],
                       "A": c1_det_ev["summary_flat"]["A"], "abs_med_mm": c1_det_ev["summary_flat"]["abs_med_mm"],
                       "abs_rms_mm": c1_det_ev["summary_flat"]["abs_rms_mm"], "rel_med_pct": c1_det_ev["summary_flat"]["rel_med_pct"],
                       "rel_rms_pct": c1_det_ev["summary_flat"]["rel_rms_pct"], "rot_med_deg": c1_det_ev["summary_flat"]["rot_med_deg"]},
            "SBW_det": {"score_pct": sbw_det_ev["summary_flat"]["score_pct"], "mAA_pct": sbw_det_ev["summary_flat"]["mAA_pct"],
                        "A": sbw_det_ev["summary_flat"]["A"], "abs_med_mm": sbw_det_ev["summary_flat"]["abs_med_mm"],
                        "abs_rms_mm": sbw_det_ev["summary_flat"]["abs_rms_mm"], "rel_med_pct": sbw_det_ev["summary_flat"]["rel_med_pct"],
                        "rel_rms_pct": sbw_det_ev["summary_flat"]["rel_rms_pct"], "rot_med_deg": sbw_det_ev["summary_flat"]["rot_med_deg"]},
            "C1_5seed": base_art["c1_5seed_summary"] if "c1_5seed_summary" in base_art else {
                "score_pct": float(np.mean([e["summary_flat"]["score_pct"] for e in c1_5_ev])),
                "mAA_pct": float(np.mean([e["summary_flat"]["mAA_pct"] for e in c1_5_ev])),
                "A": float(np.mean([e["summary_flat"]["A"] for e in c1_5_ev])),
                "abs_med_mm": float(np.mean([e["summary_flat"]["abs_med_mm"] for e in c1_5_ev])),
                "abs_rms_mm": float(np.mean([e["summary_flat"]["abs_rms_mm"] for e in c1_5_ev])),
                "rel_med_pct": float(np.mean([e["summary_flat"]["rel_med_pct"] for e in c1_5_ev])),
                "rel_rms_pct": float(np.mean([e["summary_flat"]["rel_rms_pct"] for e in c1_5_ev])),
                "rot_med_deg": float(np.mean([e["summary_flat"]["rot_med_deg"] for e in c1_5_ev]))},
            "SBW_5seed": {
                "score_pct": float(np.mean([e["summary_flat"]["score_pct"] for e in sbw5_ev])),
                "mAA_pct": float(np.mean([e["summary_flat"]["mAA_pct"] for e in sbw5_ev])),
                "A": float(np.mean([e["summary_flat"]["A"] for e in sbw5_ev])),
                "abs_med_mm": float(np.mean([e["summary_flat"]["abs_med_mm"] for e in sbw5_ev])),
                "abs_rms_mm": float(np.mean([e["summary_flat"]["abs_rms_mm"] for e in sbw5_ev])),
                "rel_med_pct": float(np.mean([e["summary_flat"]["rel_med_pct"] for e in sbw5_ev])),
                "rel_rms_pct": float(np.mean([e["summary_flat"]["rel_rms_pct"] for e in sbw5_ev])),
                "rot_med_deg": float(np.mean([e["summary_flat"]["rot_med_deg"] for e in sbw5_ev]))},
            "COLMAP_attempts": agg(colmap_ev_list) if colmap_ev_list else None,
        },
        "per_camera_table": per_camera_table,
        "group_stats": group_stats,
        "gap_contribution_rel_sq": {
            "total_rel_sq_SBW_det": total_rel_sq_SBW, "total_rel_sq_COLMAP_mean": total_rel_sq_COL,
            "gap_rel_sq": gap_sq,
            "per_camera_sorted_by_delta_sq": contrib,
            "top_positive_COLMAP_worse": contrib[-6:][::-1] if contrib else [],
            "top_negative_COLMAP_better": contrib[:8] if contrib else [],
        },
        "spread": {
            "SBW_5seed_per_camera": base_art["spread5_sbw"],
            "C1_5seed_per_camera": base_art["spread5_c1"],
            "SBW_4seed_per_camera": base_art["spread4_sbw"],
            "C1_4seed_per_camera": base_art["spread4_c1"],
            "COLMAP_attempts_per_camera": colmap_spread,
            "COLMAP_common_cameras_by_component": ({str(k): v for k, v in common_by_comp.items()} if colmap_spread else None),
            "groups": spread_groups,
        },
        "horn_diagnostics": horn_diag,
    }

    # baseline check output summary
    baseline_out = {k: v for k, v in baseline_verify.items()}

    # finalize evaluation of criteria
    colmap_intrinsics_ok = all(a["intrinsics"]["n_images"] > 0 for a in valid_attempts)
    colmap_sane = bool(valid_attempts) and colmap_intrinsics_ok
    # cleanup tmp
    tmp_bytes, tmp_files = 0, 0
    if os.path.isdir(TMP_ROOT):
        for dp, dns, fns in os.walk(TMP_ROOT):
            for fn in fns:
                try:
                    tmp_bytes += os.path.getsize(os.path.join(dp, fn)); tmp_files += 1
                except Exception:
                    pass
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    tmp_removed = not os.path.exists(TMP_ROOT)

    # finish timings/resources
    stop_evt.set(); th_sampler.join(timeout=2)
    finished_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    wall_total = time.perf_counter() - t_start
    prereg_sha_end = sha256_file(PREREG_PATH)
    script_sha_end = sha256_file(SCRIPT_PATH)
    res_summary = None
    if res_samples:
        res_summary = {
            "n_samples": len(res_samples),
            "proc_cpu_mean_pct": float(np.mean([x["proc_cpu"] for x in res_samples])),
            "proc_cpu_max_pct": float(np.max([x["proc_cpu"] for x in res_samples])),
            "sys_cpu_mean_pct": float(np.mean([x["sys_cpu"] for x in res_samples])),
            "sys_cpu_max_pct": float(np.max([x["sys_cpu"] for x in res_samples])),
            "rss_mean_mb": float(np.mean([x["rss"] for x in res_samples]) / 1e6),
            "rss_max_mb": float(np.max([x["rss"] for x in res_samples]) / 1e6),
            "peak_wset_mb": float(np.max([x["peak_wset"] for x in res_samples]) / 1e6),
        }

    snap_after = snapshot_tree(PROTECTED_REL, include_archive=True)
    integrity_cmp = compare_snapshots(snap_before, snap_after)
    ets_before = {k: v for k, v in snap_before.items() if k.startswith("work/featureout/ETs/")}
    ets_after = {k: v for k, v in snap_after.items() if k.startswith("work/featureout/ETs/")}
    ets_cmp = compare_snapshots(ets_before, ets_after)
    integrity = {
        "protected_plus_archives": integrity_cmp,
        "featureout_ETs": {"n_files_before": len(ets_before), "n_files_after": len(ets_after),
                           "all_unchanged": ets_cmp["all_unchanged"], "added": ets_cmp["added"],
                           "removed": ets_cmp["removed"], "changed": ets_cmp["changed"],
                           "files": ets_before},
        "prereg_sha256_at_start": prereg_sha_start, "prereg_sha256_at_end": prereg_sha_end,
        "prereg_unchanged": bool(prereg_sha_start == prereg_sha_end),
        "script_sha256_at_start": script_sha_start, "script_sha256_at_end": script_sha_end,
        "script_unchanged": bool(script_sha_start == script_sha_end),
    }

    criteria = {
        "baseline_verification_passed": bool(baseline_out["all_passed"]),
        "colmap_valid_attempts": int(n_valid),
        "colmap_at_least_2_valid_attempts": bool(n_valid >= 2),
        "colmap_all_3_preregistered_valid": bool(n_valid == N_COLMAP_PREREG),
        "three_way_comparison_complete": bool(baseline_out["all_passed"] and n_valid >= 2 and all(a.get("primary_submission", {}).get("eval", {}).get("crosscheck_breakdown_vs_metric_score") for a in valid_attempts)),
        "model_data_comparison_complete": bool(colmap_sane and init_kinfo),
        "tmp_cleaned": bool(tmp_removed),
        "integrity_unchanged": bool(integrity_cmp["all_unchanged"] and ets_cmp["all_unchanged"] and integrity["prereg_unchanged"]),
        "all_colmap_attempts_and_branches_recorded": bool(len(colmap_attempts) == N_COLMAP_PREREG),
    }
    diagnostic_complete = bool(all(criteria[k] for k in [
        "baseline_verification_passed", "colmap_at_least_2_valid_attempts",
        "three_way_comparison_complete", "model_data_comparison_complete",
        "tmp_cleaned", "integrity_unchanged", "all_colmap_attempts_and_branches_recorded"]))
    verdict = "diagnostic_complete" if diagnostic_complete else "incomplete_partial"

    # write everything
    result = {
        "meta": {
            "experiment_id": "EXP-051", "script": os.path.basename(SCRIPT_PATH),
            "script_sha256_at_start": script_sha_start, "script_sha256_at_end": script_sha_end,
            "started_utc": started_utc, "finished_utc": finished_utc,
            "preregistration_file": os.path.basename(PREREG_PATH),
            "preregistration_sha256": prereg_sha_start,
            "preregistration_sha256_at_end": prereg_sha_end,
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "numpy": np.__version__, "pandas": pd.__version__,
                            "pycolmap": getattr(pycolmap, "__version__", "unknown"),
                            "cv2": cv2.__version__, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"), "cpu_only": True},
            "preregistration_content": prereg,
        },
        "baseline_verification": baseline_out,
        "colmap_attempts": colmap_attempts,
        "colmap_failures": colmap_failures,
        "model_data": model_data,
        "three_way": three_way,
        "criteria": criteria,
        "verdict": verdict,
        "integrity": integrity,
        "cleanup": {"tmp_removed": bool(tmp_removed), "tmp_files": int(tmp_files), "tmp_bytes": int(tmp_bytes)},
        "timings_s": {"total_wall_s": float(wall_total)},
        "resources": res_summary,
    }
    write_json(OUT_JSON, result)

    log("\n" + "=" * 100)
    log(f"VERDICT: {verdict}  criteria={criteria}")
    log(f"total wall={wall_total:.2f}s  tmp_removed={tmp_removed} ({tmp_files} files, {tmp_bytes} bytes)")
    log(f"integrity all_unchanged={integrity_cmp['all_unchanged']} ets_unchanged={ets_cmp['all_unchanged']} "
        f"prereg_unchanged={integrity['prereg_unchanged']} script_unchanged={integrity['script_unchanged']}")
    log("=" * 100)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    return 0 if diagnostic_complete else 1


def maps_summary_by_idx(maps_summary, idx):
    for m in maps_summary:
        if m["map_index"] == idx:
            return m
    return None


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--colmap-worker":
        sys.exit(run_colmap_worker(sys.argv[2], sys.argv[3]))
    else:
        rc = 1
        try:
            rc = main()
        except Exception:
            traceback.print_exc()
            try:
                with open(os.path.join(EXP_DIR, "EXP-051_analysis.log"), "w", encoding="utf-8") as f:
                    f.write("\n".join(LOG_LINES) + "\n" + traceback.format_exc())
            except Exception:
                pass
            rc = 2
        sys.exit(rc)
