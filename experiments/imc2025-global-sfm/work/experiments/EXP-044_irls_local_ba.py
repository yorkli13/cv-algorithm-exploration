#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-044: Unstable-camera local diagnostics + multi-round IRLS / adaptive robust soft reweighting
on the EXP-040 V2 / EXP-041 C1 coverage-aware radial BA (ETs).

Read-only reuse (in-memory): EXP-033..041 modules, ETs featureout keypoints/matches,
EXP-040 V2 weight rule/WeightedRadialModel, EXP-041 C1 solver/settings.
Pure CPU 4 threads, no GPU, no external weights, no Kaggle, GT only for evaluation.
Primary: IRLS-1 exact C1 reproduction -> up to 2 extra V2-weight recomputations from
weighted S4 residuals (warm start, cap 4800 each), fixed max 3 weighted solves, early stop
only if max|dw| < 1e-3 before a solve. Optional secondary (deterministic only): adaptive
MAD-scale V2-style weights. Preregistration written before real-data BA computation.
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
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import cv2
import h5py
import scipy
from scipy.spatial.transform import Rotation as SciRotation
import pycolmap

cv2.setNumThreads(4)
try:
    import psutil
except Exception:
    psutil = None
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
EXP_DIR = os.path.join(ROOT, "work", "experiments")
TMP_DIR = os.path.join(EXP_DIR, "EXP-044_tmp")
E41_PATH = os.path.join(EXP_DIR, "EXP-041_v2_convergence.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
OUT_JSON = os.path.join(EXP_DIR, "EXP-044_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-044_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-044_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-044_runs_summary.csv")

SEED = 20261222
TRACK_CAP = 2000
OUTLIER_THR_PX = 8.0
REWEIGHT_SCALE_PX = 4.0
REWEIGHT_W_FLOOR = 0.02
COV_KEEP_FRAC = 0.80
COV_MIN_OBS_IMAGE = 50
S1_CAP, S2_CAP, S3_CAP, S4_CAP = 60, 150, 1500, 4800
MAX_EXTRA_REWEIGHTS = 2
STABLE_MAX_ABS_DW = 1e-3
SEEDS = [101, 202, 303]
BA_TOLS = {"xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7, "x_scale": "jac"}
SECONDARY_TIME_LIMIT_S = 420.0

C1_DET = {"score": 57.53424657534247, "mAA": 40.38461538461539, "clusterness": 100.0,
          "abs_med": 0.02516621637459111, "abs_rms": 0.03609014107330941,
          "rel_med": 0.005709586716057155, "rel_rms": 0.008717218715371483,
          "sha": "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a"}
C1_3MEAN = {"score": 54.83945785315648, "mAA": 37.820512820512825, "rel_rms": 0.007885326255960641}
COLMAP_PINHOLE_REF = {"score": 42.42, "mAA": 26.92, "clusterness": 100.0}
COLMAP_RADIAL_REF = {"score": 61.94, "mAA": 44.87, "clusterness": 100.0}

PRE_REG = {
    "experiment_id": "EXP-044",
    "title": "Unstable-camera local diagnostics + multi-round IRLS / adaptive robust soft reweighting on V2 radial BA (ETs)",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4, "NUMEXPR_NUM_THREADS": 4,
                "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels/thresholds used ONLY for evaluation, metric scoring and clearly labeled eval diagnostics. "
                 "GT never participates in track selection, residual weights/guards, BA, stopping, diagnosis features, "
                 "variant selection or submission generation."),
    "hypotheses": {
        "H_base": ("Static sanity and RA/TA/tracks-pool reproduction pass; deterministic IRLS-1 (S1 60/S2 150/S3 1500 + "
                   "V2 weights from S3 + weighted S4 cap 4800) reproduces EXP-041 C1 exactly (comp0/comp1 S4 nfev 82/2437, "
                   "status 2/2, cost 6265.5361/6259.7159, metric 57.5342/40.3846/100, relRMS 0.8717%, submission sha 4087ba46...); "
                   "IRLS-1 seeds 101/202/303 reproduce stored EXP-041 C1 seed results."),
        "H_local_diag": ("Cross-seed unstable cameras (et_et004/003/000, another_et_008 etc.) are expected to show GT-free local "
                         "signatures: lower observation/track support or lower parallax/baseline/robust pair coverage, higher "
                         "initial/S3 residual tails and/or higher V2 downweight fraction, and the weakest seed (202 by metric) "
                         "should lose constraint support on these cameras. Features are computed without GT; GT only labels errors."),
        "H_irls": ("After weighted S4 convergence, recomputing V2 weights from final residuals changes only a small fraction of "
                   "observations (mostly near the 8px boundary), guards stay satisfied, and warm-started extra weighted solves "
                   "converge strictly (status=2, nfev<4800) with modest pose changes. Direction of metric/center change is not "
                   "assumed; primary is fixed by iteration count, never by metric."),
        "H_secondary": ("Exploratory deterministic secondary: replacing fixed 8px/4px thresholds by S3 robust MAD-scale "
                        "(sigma=1.4826*MAD, scale=2*sigma, threshold=4*sigma) with the same guard/floor is a principled adaptive "
                        "alternative; may over-downweight and bind coverage guard; not part of primary criteria."),
    },
    "fixed_design": {
        "reuse": "EXP-033..041 read-only in-memory modules; ETs featureout; PRIMARY_CFG identical to EXP-037/040/041.",
        "ba_optimizer": {"method": "trf", "loss": "soft_l1", "f_scale": 4.0, "x_scale": "jac",
                         "xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7},
        "stages_common": {"S1": ["intr", 60], "S2": ["pose", 150], "S3": ["all", 1500, "after_action=reweight_cov"]},
        "v2_weight_rule_identical": {"thr_px": 8.0, "scale_px": 4.0, "w_floor": 0.02,
                                     "per_image_retained_weight_frac_min": 0.8, "per_track_min_active_ge_0.5": 2,
                                     "formula": "w=1 if r<=8 else 1/(1+((r-8)/4)^2), floor .02; per-image raise toward 1 to >=80%; per-track raise lowest-residual to >=0.5 until >=2; all tracks/obs retained; weights frozen per solve."},
        "irls_primary": {"name": "IRLS_max2extra", "max_extra_reweights": 2,
                         "weighted_solves": "IRLS-1 uses V2 weights from S3 residual; IRLS-2 uses V2 weights recomputed from IRLS-1 final residual; IRLS-3 uses V2 weights recomputed from IRLS-2 final residual; each solve warm-started, cap 4800, active all, soft_l1 f_scale=4, same bounds/tolerances",
                         "fixed_primary_decision": "final state of IRLS-3 if reached; if before running a next solve max|w_next-w_current| < 1e-3 (numerically identical weights) stop and take last solved round. No metric-based early stopping.",
                         "post_final": "after final solve compute one more V2 weight update from final residual for stability diagnostics only (not solved)."},
        "secondary_optional": {"name": "A1_adaptive_mad", "deterministic_only": True,
                               "time_gate": "run only if elapsed wall after deterministic + 3 seeds < 420 s; otherwise skipped and recorded",
                               "rule": "at S3 residual r: med=median(r), sigma=1.4826*median(|r-med|), s=2*sigma, T=2*s=4*sigma; w=1 if r<=T else 1/(1+((r-T)/s)^2), floor 0.02; same per-image >=80% and per-track >=2 active guards, all obs retained; single weighted S4 solve cap 4800"},
        "seeds": SEEDS,
        "seed_rule": "EXP-038 random_uniform_multiview_2000: rng([seed,cid]).choice(valid len>=3 pool, 2000, replace=False)",
        "diagnostics": ("Per-camera per-checkpoint (pinhole jointR init, S3, IRLS-1..final) GT-free features: obs/tracks, track "
                        "lengths, pairwise parallax angle, camera baseline & baseline/depth, shared-track pair coverage >=5, "
                        "residual median/RMS/p90/p95/max/frac>4/>8/>16px, V2 weight sums/loss/downweight counts, guard; plus "
                        "cross-seed aligned per-camera center/rotation spread (GT-free) and GT error labels (eval only)."),
        "evaluation": "EXP-039 evaluate_states_039 (official third_party/metric.py + Umeyama centers + global rotations); temp filtered GT in EXP-044_tmp cleaned.",
    },
    "criteria": {
        "sanity_baseline_repro": "static sanity (orientation, radial formula, synthetic radial BA, pinhole equivalence) AND flow reproduction (RA/TA/pools) AND all stages Jacobian FD passed AND deterministic IRLS-1 reproduces EXP-041 C1 exactly (stages 0..3 nfev/status/cost within 1e-6, metric/center diffs <1e-9, IRLS-1 CSV sha == archived C1 sha) AND seeds IRLS-1 reproduce stored C1 metrics within 1e-6.",
        "deterministic_main_gate": "det final IRLS round both components final stage success, status==2, nfev<4800, ok_ba_converged=True; all stages success and no cap; clusterness==100%; coverage_ok (zero zero-obs images, all tracks/obs retained, per-image retained weight frac >=0.80, min obs >=50, per-track >=2 obs weight>=0.5, weights finite within [floor,1]); depths>0, gauge ok, k/f bounds ok.",
        "strong_positive": "sanity_baseline_repro AND deterministic_main_gate AND 3/3 seeds both components final strict status2 noncap and ok_ba_converged AND clusterness 100% all runs AND coverage_ok all runs AND [ (det score > 57.53424657534247 AND det mAA > 40.38461538461539 AND det relRMS <= 0.008717218715371483) OR (3-seed mean score > 54.83945785315648 AND mean mAA > 37.820512820512825 AND mean relRMS <= 0.007885326255960641) ].",
        "partial_positive": "sanity_baseline_repro AND deterministic_main_gate AND NOT strong_positive AND [ (det score >= 57.53424657534247 AND det mAA >= 40.38461538461539 AND det relRMS < 0.008717218715371483) OR (3/3 seeds strict status2 noncap & ok & clusterness 100% & coverage_ok AND at least one of mean score > 54.8395, mean mAA > 37.8205, mean relRMS < 0.7885%, mean absMed < C1 3-seed mean absMed, mean absRMS < C1 3-seed mean absRMS) ].",
        "otherwise": "negative_or_partial; report all component booleans, no threshold changes, no seed deletion, secondary and intermediate rounds are exploratory only.",
    },
    "resource_budget": {"cpu_threads": 4, "target_total_wall_s": [360, 540], "gpu": "none", "kaggle_submission": False},
}

LOG_LINES = []


def log(msg=""):
    s = str(msg)
    print(s, flush=True)
    LOG_LINES.append(s)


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
# Integrity snapshots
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
    changed = []
    for k in sorted(kb & ka):
        if before[k] != after[k]:
            fields = [f for f in ("size", "mtime_ns", "sha256") if before[k].get(f) != after[k].get(f)]
            changed.append({"path": k, "fields": fields})
    return {"n_files_before": len(kb), "n_files_after": len(ka), "added": sorted(ka - kb),
            "removed": sorted(kb - ka), "changed": changed,
            "all_unchanged": bool(not (ka - kb) and not (kb - ka) and not changed)}


def build_integrity_targets():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    base_paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_paths = []
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-044"):
            continue
        if fn == "__pycache__":
            extra_paths.append(os.path.join(EXP_DIR, fn))
            continue
        if any(fn.startswith(f"EXP-{n:03d}") for n in range(33, 44)):
            extra_paths.append(os.path.join(EXP_DIR, fn))
    return base_targets, base_paths, extra_paths

# ---------------------------------------------------------------------------
# Math / alignment helpers (GT-free)
# ---------------------------------------------------------------------------
def project_so3(M):
    U, s, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    D = np.eye(3)
    D[2, 2] = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    return U @ D @ Vt


def geodesic_deg(R1, R2):
    c = (np.trace(np.asarray(R1, float).T @ np.asarray(R2, float)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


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


def align_poses_to_ref(poses, ref_poses, nodes_by_comp):
    out = {}
    for cid, nodes in nodes_by_comp.items():
        src = np.stack([np.asarray(poses[nm]["c"], dtype=np.float64) for nm in nodes], axis=1)
        dst = np.stack([np.asarray(ref_poses[nm]["c"], dtype=np.float64) for nm in nodes], axis=1)
        s, Q, t = umeyama_similarity(src, dst, with_scale=True)
        for nm in nodes:
            c = np.asarray(poses[nm]["c"], dtype=np.float64)
            R = np.asarray(poses[nm]["R"], dtype=np.float64)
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
            per_cam[nm] = {"component": int(cid), "center_spread_rms_m": c_rms,
                           "center_spread_rel_rms": c_rms / max(scale_ref[cid], 1e-12),
                           "rot_spread_rms_deg": r_rms}
    return per_cam, aligned


def scene_scales_044(poses, nodes_by_comp):
    out = {}
    for cid, nodes in nodes_by_comp.items():
        pts = np.stack([poses[nm]["c"] for nm in nodes], axis=0)
        out[cid] = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
    return out


# ---------------------------------------------------------------------------
# Residual-adaptive MAD weights (secondary, deterministic exploratory only)
# ---------------------------------------------------------------------------
def compute_adaptive_mad_weights(pc, err, nodes, keep_frac=COV_KEEP_FRAC, w_floor=REWEIGHT_W_FLOOR,
                                 track_min_active=2, track_min_weight=0.5):
    obs = pc["obs"]
    obs_point, obs_node = obs[0], obs[1]
    sel = pc["sel"]
    P = len(sel)
    m = int(len(err))
    err = np.asarray(err, dtype=np.float64)
    med = float(np.median(err))
    mad = float(np.median(np.abs(err - med)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 1e-9:
        sigma = float(np.std(err)) if np.std(err) > 1e-9 else 1.0
    scale_px = 2.0 * sigma
    thr_px = 2.0 * scale_px
    over = err > thr_px
    w_raw = np.ones(m, dtype=np.float64)
    w_raw[over] = 1.0 / (1.0 + ((err[over] - thr_px) / scale_px) ** 2)
    w_raw = np.maximum(w_raw, w_floor)
    w = w_raw.copy()
    n_nodes = len(nodes)
    counts = np.bincount(obs_node, minlength=n_nodes)
    per_image_raw = {nodes[i]: float(w[obs_node == i].sum()) for i in range(n_nodes)}
    per_image_raw_frac = {nodes[i]: (float(per_image_raw[nodes[i]] / counts[i]) if counts[i] > 0 else 1.0)
                          for i in range(n_nodes)}
    guard_bind = []
    for ci in range(n_nodes):
        idx = np.where(obs_node == ci)[0]
        n_img = len(idx)
        if n_img == 0:
            continue
        if float(w[idx].sum()) / n_img < keep_frac:
            loss = 1.0 - w[idx]
            target_loss = (1.0 - keep_frac) * n_img
            cur_loss = float(loss.sum())
            if cur_loss > 0:
                alpha = target_loss / cur_loss
                w[idx] = 1.0 - alpha * (1.0 - w[idx])
            w[idx] = np.maximum(w[idx], w_floor)
            guard_bind.append(nodes[ci])
    track_floor_applied = 0
    lens = np.array([len(tr["members"]) for tr in sel], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    for p in range(P):
        a, b = int(offs[p]), int(offs[p + 1])
        loc = w[a:b]
        active = int(np.sum(loc >= track_min_weight))
        need = min(track_min_active, b - a) - active
        if need > 0:
            order = np.argsort(err[a:b], kind="stable")
            for q in order:
                if loc[q] >= track_min_weight:
                    continue
                w[a + q] = max(w[a + q], track_min_weight)
                need -= 1
                if need == 0:
                    break
            track_floor_applied += 1
    w = np.clip(w, w_floor, 1.0)
    per_image_final = {nodes[i]: float(w[obs_node == i].sum()) for i in range(n_nodes)}
    per_image_frac = {nodes[i]: (float(per_image_final[nodes[i]] / counts[i]) if counts[i] > 0 else 1.0)
                      for i in range(n_nodes)}
    per_track_active = np.zeros(P, dtype=np.int64)
    for p in range(P):
        a, b = int(offs[p]), int(offs[p + 1])
        per_track_active[p] = int(np.sum(w[a:b] >= track_min_weight))
    from_import_ref = None
    info = {
        "after_stage": "S3_joint_all", "adaptive_rule": "sigma=1.4826*MAD(r_S3); scale=2*sigma; thr=2*scale=4*sigma",
        "residual_median": med, "residual_mad": mad, "sigma": sigma, "scale_px": float(scale_px), "thr_px": float(thr_px),
        "w_floor": float(w_floor), "per_image_keep_frac_min": float(keep_frac),
        "per_track_min_active": int(track_min_active), "per_track_min_weight": float(track_min_weight),
        "n_obs": m, "n_obs_over_thr": int(over.sum()), "frac_obs_over_thr": float(over.mean()) if m else 0.0,
        "n_obs_removed": 0, "n_tracks_before": int(P), "n_tracks_after": int(P),
        "n_obs_weight_lt_0p5": int(np.sum(w < 0.5)), "n_obs_weight_lt_0p1": int(np.sum(w < 0.1)),
        "n_obs_weight_ge_0p999": int(np.sum(w >= 0.999)),
        "weight_stats": E33.stats(w.tolist()), "weight_loss_fraction": float(1.0 - w.mean()),
        "per_image_raw_retained_frac": per_image_raw_frac,
        "per_image_retained_weight_frac": per_image_frac,
        "per_image_effective_weight_sum": per_image_final,
        "min_retained_weight_frac_image": float(min(per_image_frac.values())),
        "min_effective_weight_sum_image": float(min(per_image_final.values())),
        "guard_binding_images": guard_bind, "n_guard_binding_images": len(guard_bind),
        "track_floor_applied_tracks": int(track_floor_applied),
        "min_obs_active_ge_0p5_per_track": int(per_track_active.min()),
        "per_image": {nodes[i]: {"n_obs": int(counts[i]), "retained_weight_sum": float(per_image_final[nodes[i]]),
                                 "retained_weight_frac": float(per_image_frac[nodes[i]]),
                                 "raw_retained_weight_frac": float(per_image_raw_frac[nodes[i]])} for i in range(n_nodes)},
        "residual_stats_over_thr": E33.stats(err[over].tolist()) if over.any() else None,
        "coverage_after": M40.coverage_stats_040(nodes, obs[1], obs[0], P, sqrt_w=np.sqrt(w)),
    }
    return info, w


# ---------------------------------------------------------------------------
# Per-camera local diagnostics (GT-free)
# ---------------------------------------------------------------------------
def _rstat(a):
    if len(a) == 0:
        return {"n": 0, "median": None, "mean": None, "p90": None, "max": None}
    return {"n": int(len(a)), "median": float(np.median(a)), "mean": float(np.mean(a)),
            "p90": float(np.percentile(a, 90)), "max": float(np.max(a))}


def camera_local_diag(pc, state, err, weights, nodes, init_state):
    obs_point = np.asarray(pc["obs"][0], dtype=np.int64)
    obs_node = np.asarray(pc["obs"][1], dtype=np.int64)
    err = np.asarray(err, dtype=np.float64)
    C = np.asarray(state["C"], dtype=np.float64)
    X = np.asarray(state["X"], dtype=np.float64)
    f_nodes = np.asarray(pc["f_nodes"], dtype=np.float64)
    n = len(nodes)
    P = len(pc["sel"])
    lens = np.array([len(tr["members"]) for tr in pc["sel"]], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    rad = float(np.sqrt(np.mean(np.sum((C - C.mean(axis=0)) ** 2, axis=1))))
    Dcam = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    par_angles = [[] for _ in range(n)]
    cam_track_lens = [[] for _ in range(n)]
    pair_shared = defaultdict(int)
    for p in range(P):
        a, b = int(offs[p]), int(offs[p + 1])
        u = np.unique(obs_node[a:b])
        L = len(u)
        for uu in u:
            cam_track_lens[int(uu)].append(L)
        if L >= 2:
            v = X[p] - C[u]
            vn = np.linalg.norm(v, axis=1)
            vhat = v / np.maximum(vn[:, None], 1e-12)
            dots = np.clip(vhat @ vhat.T, -1.0, 1.0)
            ang = np.degrees(np.arccos(dots))
            for ii in range(L):
                ci = int(u[ii])
                for jj in range(ii + 1, L):
                    cj = int(u[jj])
                    av = float(ang[ii, jj])
                    par_angles[ci].append(av)
                    par_angles[cj].append(av)
                    pair_shared[(ci, cj)] += 1
    pair_ge5 = [0] * n
    pair_ge1 = [0] * n
    for (ci, cj), cnt in pair_shared.items():
        if cnt >= 5:
            pair_ge5[ci] += 1
            pair_ge5[cj] += 1
        if cnt >= 1:
            pair_ge1[ci] += 1
            pair_ge1[cj] += 1
    depth_obs = np.linalg.norm(X[obs_point] - C[obs_node], axis=1)
    out = {}
    for i, nm in enumerate(nodes):
        mask = obs_node == i
        r = err[mask]
        tl = np.asarray(cam_track_lens[i], dtype=np.float64)
        pa = np.asarray(par_angles[i], dtype=np.float64) if par_angles[i] else np.asarray([0.0])
        di = Dcam[i].copy()
        di[i] = np.nan
        base_other = di[np.isfinite(di)]
        dep = depth_obs[mask]
        res = {"n": int(r.size), "median": float(np.median(r)), "mean": float(np.mean(r)),
               "rms": float(np.sqrt(np.mean(r ** 2))), "p75": float(np.percentile(r, 75)),
               "p90": float(np.percentile(r, 90)), "p95": float(np.percentile(r, 95)),
               "max": float(np.max(r)), "frac_gt4": float((r > 4.0).mean()),
               "frac_gt8": float((r > 8.0).mean()), "frac_gt16": float((r > 16.0).mean()),
               "n_gt4": int((r > 4.0).sum()), "n_gt8": int((r > 8.0).sum()), "n_gt16": int((r > 16.0).sum())}
        geo = {"n_obs": int(r.size), "n_tracks": int(len(np.unique(obs_point[mask]))),
               "track_len_mean": float(tl.mean()) if tl.size else 0.0,
               "track_len_median": float(np.median(tl)) if tl.size else 0.0,
               "track_len_p90": float(np.percentile(tl, 90)) if tl.size else 0.0,
               "track_len_max": float(tl.max()) if tl.size else 0.0,
               "frac_tracks_len_ge4": float((tl >= 4).mean()) if tl.size else 0.0,
               "frac_tracks_len_ge6": float((tl >= 6).mean()) if tl.size else 0.0,
               "parallax_median_deg": float(np.median(pa)), "parallax_mean_deg": float(np.mean(pa)),
               "parallax_p25_deg": float(np.percentile(pa, 25)), "parallax_p75_deg": float(np.percentile(pa, 75)),
               "frac_parallax_ge2": float((pa >= 2.0).mean()), "frac_parallax_ge5": float((pa >= 5.0).mean()),
               "baseline_median_m": float(np.median(base_other)), "baseline_min_m": float(np.min(base_other)),
               "baseline_median_rel_scene_radius": float(np.median(base_other) / max(rad, 1e-12)),
               "depth_median_m": float(np.median(dep)),
               "depth_median_rel_scene_radius": float(np.median(dep) / max(rad, 1e-12)),
               "baseline_over_depth_median": float(np.median(base_other) / max(float(np.median(dep)), 1e-12)),
               "pair_ge5": int(pair_ge5[i]), "pair_ge1": int(pair_ge1[i]), "pair_possible": int(n - 1)}
        wd = None
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)[mask]
            w_all = np.asarray(weights, dtype=np.float64)
            # tracks touching camera with any downweighted obs
            track_dw = 0
            for p in range(P):
                a, b = int(offs[p]), int(offs[p + 1])
                if np.any(obs_node[a:b] == i) and np.any(w_all[a:b] < 1.0 - 1e-12):
                    track_dw += 1
            eff = w / np.sqrt(1.0 + w * (r ** 2) / 16.0)
            wd = {"n": int(w.size), "n_downweighted_lt1": int((w < 1.0 - 1e-12).sum()),
                  "n_w_lt0.5": int((w < 0.5).sum()), "n_w_lt0.1": int((w < 0.1).sum()),
                  "weight_sum": float(w.sum()), "retained_weight_frac": float(w.mean()),
                  "weight_loss_frac": float(1.0 - w.mean()), "weight_min": float(w.min()),
                  "weight_mean": float(w.mean()), "n_gt8": int((r > 8.0).sum()),
                  "eff_weight_mean": float(eff.mean()), "eff_weight_min": float(eff.min()),
                  "tracks_touching_with_any_downweight": int(track_dw)}
        out[nm] = {"component": int(pc["comp"]["component_id"]), "geometry": geo, "residual": res,
                   "weights": wd, "k": float(state["k"][i]), "f_ratio": float(state["f"][i] / f_nodes[i]),
                   "center_disp_vs_init_m": float(np.linalg.norm(C[i] - init_state["C"][i])),
                   "rot_change_vs_init_deg": float(geodesic_deg(state["R"][i], init_state["R"][i]))}
    return out


def summarize_eval_044(ev):
    met = ev["metric"]
    b = met["breakdown"]
    ce = ev["centers_eval"]
    re = ev["rotation_eval"]
    ov = ce["overall"]
    rot_per = re["overall_per_scene_aligned"]["per_image"]
    rot_vals = np.asarray(list(rot_per.values()), dtype=np.float64)
    per_scene = {}
    for sc, scd in ce["per_scene"].items():
        if "umeyama_center_err_abs" not in scd:
            per_scene[sc] = {"n_estimated": scd.get("n_estimated"), "note": scd.get("note")}
            continue
        horn = scd.get("metric_style_horn", {})
        rsc = re["per_scene"].get(sc, {}).get("errors_deg", {})
        per_scene[sc] = {
            "n_estimated": scd["n_estimated"], "n_gt_in_scene": scd.get("n_gt_in_scene"),
            "abs_median_m": scd["umeyama_center_err_abs"]["median"],
            "abs_rms_m": scd["umeyama_center_err_abs_rms"],
            "rel_median": scd["umeyama_center_err_rel_median"],
            "rel_rms": scd["umeyama_center_err_rel_rms"],
            "horn_mAA": horn.get("mAA"), "horn_hits": horn.get("hits_by_threshold"),
            "rotation_median_deg": rsc.get("median"), "rotation_max_deg": rsc.get("max")}
    metric_per_gt_scene = {}
    for item in b["per_gt_scene"]:
        sel = item["selected"]
        metric_per_gt_scene[item["gt_scene"]] = {
            "user_scene": sel["user_scene"], "mAA": sel["mAA"],
            "hits_beyond_to_dec": sel["hits_beyond_to_dec"],
            "hits_by_threshold": sel["hits_by_threshold"], "err_min": sel["err_min"], "err_median": sel["err_median"]}
    per_img = ce["per_image"]
    worst_center = max(per_img.items(), key=lambda kv: kv[1]["abs"])
    worst_rot = max(rot_per.items(), key=lambda kv: kv[1])
    top5_center = [{"image": nm, "abs_m": v["abs"], "rel": v["rel"]} for nm, v in
                   sorted(per_img.items(), key=lambda kv: -kv[1]["abs"])[:5]]
    top5_rot = [{"image": nm, "rot_deg": v} for nm, v in sorted(rot_per.items(), key=lambda kv: -kv[1])[:5]]
    return {
        "score_percent": float(met["metric_score_percent"]), "mAA_percent": float(b["mAA_percent"]),
        "clusterness_percent": float(b["clusterness_percent"]),
        "A_over_52": [int(b["numerator_hits_beyond_to_dec"]), int(b["mAA_denominator"])],
        "score_breakdown_crosscheck_abs_diff_percent": float(met["crosscheck_abs_diff_percent"]),
        "abs_median_m": float(ov["abs_err"]["median"]), "abs_rms_m": float(ov["abs_err_rms"]),
        "abs_min_m": float(ov["abs_err"]["min"]), "abs_max_m": float(ov["abs_err"]["max"]),
        "rel_median": float(ov["rel_err_median"]), "rel_rms": float(ov["rel_err_rms"]),
        "rotation_median_deg": float(np.median(rot_vals)), "rotation_mean_deg": float(np.mean(rot_vals)),
        "rotation_rms_deg": float(np.sqrt(np.mean(rot_vals ** 2))), "rotation_max_deg": float(np.max(rot_vals)),
        "per_scene": per_scene, "metric_per_gt_scene": metric_per_gt_scene,
        "per_image_center": per_img, "per_image_rotation_deg": rot_per,
        "worst_center": {"image": worst_center[0], "abs_m": worst_center[1]["abs"], "rel": worst_center[1]["rel"]},
        "worst_rotation": {"image": worst_rot[0], "rot_deg": worst_rot[1]},
        "top5_center": top5_center, "top5_rotation": top5_rot,
    }


def check_coverage_044(info, label=""):
    ci = info["coverage_integrity"]
    ca = info["coverage_after"]
    reasons = []
    ok = True
    if len(ci["zero_obs_images"]) > 0:
        ok = False; reasons.append(f"zero_obs_images={len(ci['zero_obs_images'])}")
    if not ci["all_tracks_and_obs_retained"]:
        ok = False; reasons.append("tracks/obs not all retained")
    if ci["min_retained_obs_frac"] < COV_KEEP_FRAC - 1e-9:
        ok = False; reasons.append(f"min_retained_obs_frac={ci['min_retained_obs_frac']:.4f}<0.8")
    if ci["min_obs_image"] < COV_MIN_OBS_IMAGE:
        ok = False; reasons.append(f"min_obs_image={ci['min_obs_image']}<50")
    if info.get("objective_is_weighted"):
        if ci["min_retained_weight_frac"] is None or ci["min_retained_weight_frac"] < COV_KEEP_FRAC - 1e-9:
            ok = False; reasons.append(f"min_retained_weight_frac={ci['min_retained_weight_frac']}<0.8")
        wd = info.get("weight_diag_final") or {}
        if wd.get("min_active_ge_0_5_per_track", 0) < 2:
            ok = False; reasons.append(f"min_active_per_track={wd.get('min_active_ge_0_5_per_track')}<2")
        ws = (wd.get("weight_stats") or {})
        if ws.get("min", 0.0) < REWEIGHT_W_FLOOR - 1e-9 or ws.get("max", 0.0) > 1.0 + 1e-9:
            ok = False; reasons.append(f"weight range out of [floor,1]: {ws.get('min')},{ws.get('max')}")
        for rw in info.get("reweights", []):
            if rw.get("min_retained_weight_frac_image", 0.0) < COV_KEEP_FRAC - 1e-9:
                ok = False; reasons.append("reweight min_retained_weight_frac_image<0.8")
    return {"coverage_ok": bool(ok), "reasons": reasons, "label": label,
            "zero_obs_images": ci["zero_obs_images"], "n_obs": ci["n_obs_after"], "n_obs_original": ci["n_obs_original"],
            "n_tracks": ci["n_tracks_after"], "n_tracks_original": ci["n_tracks_original"],
            "min_obs_image": ci["min_obs_image"], "min_retained_obs_frac": ci["min_retained_obs_frac"],
            "min_retained_weight_frac": ci["min_retained_weight_frac"],
            "min_active_ge_0_5_per_track": (info.get("weight_diag_final") or {}).get("min_active_ge_0_5_per_track"),
            "pair_covered": ca["pair_covered"], "pair_possible": ca["pair_possible"], "pairs_lt5": ca["pairs_lt5"],
            "obs_min_median_max": [ca["min_obs_image"], ca["median_obs_image"], ca["max_obs_image"]],
            "guard_binding_by_round": [len(rw.get("guard_binding_images", [])) for rw in info.get("reweights", [])],
            "weight_loss_fraction_by_round": [rw.get("weight_loss_fraction") for rw in info.get("reweights", [])],
            "n_obs_over_thr_by_round": [rw.get("n_obs_over_thr") for rw in info.get("reweights", [])],
            "min_retained_weight_frac_by_round": [rw.get("min_retained_weight_frac_image") for rw in info.get("reweights", [])]}

# ---------------------------------------------------------------------------
# Weighted stage solver (identical model/loss/bounds/tolerances to EXP-041 S4)
# ---------------------------------------------------------------------------
def copy_state(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


def rw_brief(rw, include_per_image=True):
    if rw is None:
        return None
    keys = ["after_stage", "used_for_round", "thr_px", "scale_px", "w_floor", "per_image_keep_frac_min",
            "per_track_min_active", "per_track_min_weight", "n_obs", "n_obs_over_thr", "frac_obs_over_thr",
            "n_obs_removed", "n_tracks_before", "n_tracks_after", "n_obs_weight_lt_0p5", "n_obs_weight_lt_0p1",
            "n_obs_weight_ge_0p999", "weight_stats", "weight_loss_fraction",
            "per_image_raw_retained_frac", "per_image_retained_weight_frac", "per_image_effective_weight_sum",
            "min_retained_weight_frac_image", "min_effective_weight_sum_image", "guard_binding_images",
            "n_guard_binding_images", "track_floor_applied_tracks", "min_obs_active_ge_0p5_per_track",
            "residual_stats_over_thr"]
    if "adaptive_rule" in rw:
        keys += ["adaptive_rule", "residual_median", "residual_mad", "sigma"]
    out = {k: rw.get(k) for k in keys}
    if include_per_image:
        out["per_image"] = {nm: {kk: v.get(kk) for kk in ("n_obs", "retained_weight_sum", "retained_weight_frac",
                                                          "raw_retained_weight_frac")}
                            for nm, v in rw.get("per_image", {}).items()}
    return out


def solve_weighted_stage_044(cfg, pc, state, weights, r0_sq, cap, stage_name, round_index=1):
    comp = pc["comp"]
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    root = int(root_idx)
    obs = pc["obs"]
    obs_point = obs[0]
    sqrt_w = np.sqrt(weights)
    model = M40.build_model_040(cfg, state, pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w)
    x_base = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    active = np.arange(model.n_params, dtype=np.int64)
    jac_this = M37.directional_jacobian_check(model, x_base, seed=SEED + 303, n_random=4)
    fs = 4.0
    loss = "soft_l1"
    r_eff0 = model.residual(x_base)
    cost_obj0 = float(E33.robust_cost_soft_l1(r_eff0, fs))
    cost_obj0_fs4 = float(E33.robust_cost_soft_l1(r_eff0, 4.0))
    ru0 = M37.StagedRadialBAModel.data_residual(model, x_base)
    cost_unw0_fs4 = float(E33.robust_cost_soft_l1(ru0, 4.0))
    err0, z0 = model.obs_errors_px(x_base)
    stats0 = E35.reproj_stats(err0, obs_point, state["X"].shape[0])
    statsw0 = E35.reproj_stats(err0 * sqrt_w, obs_point, state["X"].shape[0])
    x_new, rinfo, _ = M41.solve_subset_041(model, x_base, active, int(cap), loss, fs,
                                           x_scale=BA_TOLS["x_scale"], xtol=BA_TOLS["xtol"],
                                           ftol=BA_TOLS["ftol"], gtol=BA_TOLS["gtol"], trace=None)
    r_eff1 = model.residual(x_new)
    cost_obj1 = float(E33.robust_cost_soft_l1(r_eff1, fs))
    cost_obj1_fs4 = float(E33.robust_cost_soft_l1(r_eff1, 4.0))
    ru1 = M37.StagedRadialBAModel.data_residual(model, x_new)
    cost_unw1_fs4 = float(E33.robust_cost_soft_l1(ru1, 4.0))
    err1, z1 = model.obs_errors_px(x_new)
    stats1 = E35.reproj_stats(err1, obs_point, state["X"].shape[0])
    statsw1 = E35.reproj_stats(err1 * sqrt_w, obs_point, state["X"].shape[0])
    C, X, R_cur, delta, k_vec, f_vec, s_vec = model.unpack(x_new)
    R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
    state_new = {"C": C, "R": R_fin, "X": X, "k": k_vec, "f": f_vec}
    g, a, gval = gauge_fixed
    rec = {
        "stage": stage_name, "active": "all", "n_active": int(active.size), "max_nfev": int(cap),
        "loss": loss, "f_scale_px": fs, "weighted": True, "weight_alpha": 1.0, "weight_round": int(round_index),
        "n_tracks": int(len(pc["sel"])), "n_obs": int(len(obs_point)),
        "n_params": int(model.n_params), "n_center_free_params": int(model.n_center_free),
        "n_point_params": int(3 * model.P), "n_rot_free_params": int(3 * model.n_rot_free),
        "n_intr_free_params": int(model.n_intr_free), "n_k_free_params": int(model.n_k_free),
        "n_f_free_params": int(model.n_f_free),
        "success": bool(rinfo["success"]), "status": int(rinfo["status"]), "message": rinfo["message"],
        "nfev": int(rinfo["nfev"]), "njev": int(rinfo["njev"]), "optimality": float(rinfo["optimality"]),
        "time_s": float(rinfo["time_s"]), "scipy_cost": float(rinfo["cost"]),
        "data_cost_before": cost_obj0, "data_cost_after": cost_obj1,
        "data_cost_before_fs4": cost_obj0_fs4, "data_cost_after_fs4": cost_obj1_fs4,
        "unweighted_cost_fs4_before": cost_unw0_fs4, "unweighted_cost_fs4_after": cost_unw1_fs4,
        "obs_median_before_px": float(stats0["obs"]["median_px"]), "obs_median_after_px": float(stats1["obs"]["median_px"]),
        "obs_rms_before_px": float(stats0["obs"]["rms_px"]), "obs_rms_after_px": float(stats1["obs"]["rms_px"]),
        "track_rms_before_px": float(stats0["track_rms"]["rms_px"]), "track_rms_after_px": float(stats1["track_rms"]["rms_px"]),
        "weighted_obs_median_before_px": float(statsw0["obs"]["median_px"]), "weighted_obs_median_after_px": float(statsw1["obs"]["median_px"]),
        "weighted_obs_rms_before_px": float(statsw0["obs"]["rms_px"]), "weighted_obs_rms_after_px": float(statsw1["obs"]["rms_px"]),
        "weighted_track_rms_before_px": float(statsw0["track_rms"]["rms_px"]), "weighted_track_rms_after_px": float(statsw1["track_rms"]["rms_px"]),
        "min_depth_after": float(np.min(z1)), "all_depths_positive_after": bool(np.all(z1 > 1e-9)),
        "k_min": float(np.min(k_vec)), "k_max": float(np.max(k_vec)), "k_max_abs": float(np.max(np.abs(k_vec))),
        "f_ratio_min": float(np.min(f_vec / f_nodes)), "f_ratio_max": float(np.max(f_vec / f_nodes)),
        "gauge_coord_abs_err": float(abs(C[g, a] - gval)),
        "root_center_max_abs": float(np.max(np.abs(C[root]))),
        "root_rotation_change_deg": float(E33.geodesic_deg(R_fin[root].T @ model.R0[root])),
        "jacobian_check": None, "jacobian_check_this_stage": jac_this,
        "stage_weight_loss_fraction": float(1.0 - weights.mean()),
        "stage_weight_stats": E33.stats(weights.tolist()),
    }
    return rec, state_new, err1, z1, stats1, statsw1, x_new


def compute_weight_transition(old_w, new_w, old_info, new_info):
    old_w = np.asarray(old_w, dtype=np.float64)
    new_w = np.asarray(new_w, dtype=np.float64)
    d = new_w - old_w
    ad = np.abs(d)
    n = int(len(d))
    return {
        "n_obs": n,
        "max_abs_delta": float(ad.max()) if n else 0.0,
        "mean_abs_delta": float(ad.mean()) if n else 0.0,
        "rms_delta": float(np.sqrt(np.mean(d ** 2))) if n else 0.0,
        "l1_delta_sum": float(ad.sum()),
        "frac_l1_change": float(ad.sum() / max(old_w.sum(), 1e-12)),
        "n_changed_gt_1e-4": int((ad > 1e-4).sum()), "frac_changed_gt_1e-4": float((ad > 1e-4).mean()) if n else 0.0,
        "n_changed_gt_1e-2": int((ad > 1e-2).sum()), "frac_changed_gt_1e-2": float((ad > 1e-2).mean()) if n else 0.0,
        "n_changed_gt_0p1": int((ad > 0.1).sum()), "frac_changed_gt_0p1": float((ad > 0.1).mean()) if n else 0.0,
        "n_newly_downweighted": int((d < -1e-6).sum()), "n_newly_upweighted": int((d > 1e-6).sum()),
        "weight_loss_old": float(old_info.get("weight_loss_fraction", 0.0)),
        "weight_loss_new": float(new_info.get("weight_loss_fraction", 0.0)),
        "n_over_thr_old": int(old_info.get("n_obs_over_thr", 0)),
        "n_over_thr_new": int(new_info.get("n_obs_over_thr", 0)),
        "n_w_lt_0p5_old": int(old_info.get("n_obs_weight_lt_0p5", 0)),
        "n_w_lt_0p5_new": int(new_info.get("n_obs_weight_lt_0p5", 0)),
        "n_w_lt_0p1_old": int(old_info.get("n_obs_weight_lt_0p1", 0)),
        "n_w_lt_0p1_new": int(new_info.get("n_obs_weight_lt_0p1", 0)),
        "guard_binding_images_new": list(new_info.get("guard_binding_images", [])),
        "n_guard_binding_images_new": int(new_info.get("n_guard_binding_images", 0)),
        "min_retained_weight_frac_new": float(new_info.get("min_retained_weight_frac_image", 1.0)),
        "track_floor_applied_tracks_new": int(new_info.get("track_floor_applied_tracks", 0)),
        "stable_below_max_abs_tol": bool(float(ad.max()) < STABLE_MAX_ABS_DW if n else True),
        "tolerance_max_abs_delta": float(STABLE_MAX_ABS_DW),
    }


def finalize_info_044(cfg, pc, init_state, state, final_weights, stages_all, reweights_used,
                      rounds, transitions, post_transition, post_rw, extra, r0_sq, nodes, Kinfo,
                      time_var0, jac_checks):
    comp = pc["comp"]
    component_id = int(comp["component_id"])
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    root = int(root_idx)
    obs = pc["obs"]
    obs_point = obs[0]
    final_stage = stages_all[-1]
    final_fs = 4.0
    sqrt_w = np.sqrt(final_weights)
    model_fin = M40.build_model_040(cfg, state, pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w)
    x_fin = model_fin.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err_fin, z_fin = model_fin.obs_errors_px(x_fin)
    stats_fin = E35.reproj_stats(err_fin, obs_point, state["X"].shape[0])
    stats_w_fin = E35.reproj_stats(err_fin * sqrt_w, obs_point, state["X"].shape[0])
    r_obj_fin = model_fin.residual(x_fin)
    model_init_fin = M40.build_model_040(cfg, init_state, pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w)
    x_init_fin = model_init_fin.initial_x(init_state["X"], k_init=init_state["k"], f_init=init_state["f"])
    err_init_fin, z_init_fin = model_init_fin.obs_errors_px(x_init_fin)
    stats_init_fin = E35.reproj_stats(err_init_fin, obs_point, init_state["X"].shape[0])
    stats_w_init_fin = E35.reproj_stats(err_init_fin * sqrt_w, obs_point, init_state["X"].shape[0])
    r_obj_init = model_init_fin.residual(x_init_fin)
    weight_diag_final = M41.compute_extra_weight_diag(pc, err_fin, nodes, final_weights, fs=final_fs,
                                                      label="final_weighted_residual")
    C_f, X_f, R_f, k_vec, f_vec = state["C"], state["X"], state["R"], state["k"], state["f"]
    g, a, gval = gauge_fixed
    fr = f_vec / f_nodes
    k_stats = E33.stats(k_vec.tolist())
    k_per_node = {nodes[i]: float(k_vec[i]) for i in range(len(nodes))}
    f_ratio_per_node = {nodes[i]: float(fr[i]) for i in range(len(nodes))}
    k_bound_hit = [nodes[i] for i in range(len(nodes)) if abs(abs(k_vec[i]) - M37.K_BOUND) <= 1e-6]
    f_bound_hit = [nodes[i] for i in range(len(nodes))
                   if (fr[i] <= 1.0 - M37.DF_BOUND + 1e-6 or fr[i] >= 1.0 + M37.DF_BOUND - 1e-6)]
    corner = M37.f_ratio_corner_scale(f_vec, k_vec, nodes, Kinfo)
    disp = np.linalg.norm(C_f - init_state["C"], axis=1)
    rot_change = np.array([E33.geodesic_deg(R_f[i].T @ init_state["R"][i]) for i in range(len(nodes))])
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", R_f, R_f) - np.eye(3)[None])))
    finite_ok = bool(np.all(np.isfinite(C_f)) and np.all(np.isfinite(X_f)) and np.all(np.isfinite(R_f))
                     and np.all(np.isfinite(k_vec)) and np.all(np.isfinite(f_vec)))
    conv_final = bool(final_stage["success"] and final_stage["nfev"] < final_stage["max_nfev"]
                      and final_stage["status"] in (1, 2, 3, 4))
    strict_status2_final = bool(final_stage["success"] and final_stage["nfev"] < final_stage["max_nfev"]
                                and final_stage["status"] == 2)
    all_stages_success = bool(all(h["success"] and h["status"] in (1, 2, 3, 4) for h in stages_all))
    any_stage_cap_hit = bool(any(h["nfev"] >= h["max_nfev"] for h in stages_all))
    constraints_ok = bool(np.all(np.abs(k_vec) <= M37.K_BOUND + 1e-9) and np.all(fr >= 1.0 - M37.DF_BOUND - 1e-9)
                          and np.all(fr <= 1.0 + M37.DF_BOUND + 1e-9))
    depth_ok = bool(np.all(z_fin > 1e-9))
    gauge_ok = bool(abs(C_f[g, a] - gval) < 1e-7 and np.max(np.abs(C_f[root])) < 1e-9
                    and float(E33.geodesic_deg(R_f[root].T @ init_state["R"][root])) < 1e-9)
    cost_init_final_fs4 = float(E33.robust_cost_soft_l1(r_obj_init, 4.0))
    cost_final_final_fs4 = float(E33.robust_cost_soft_l1(r_obj_fin, 4.0))
    cost_init_final_obj = float(E33.robust_cost_soft_l1(r_obj_init, final_fs))
    cost_final_final_obj = float(E33.robust_cost_soft_l1(r_obj_fin, final_fs))
    overall_cost_decreased = bool(cost_final_final_fs4 < cost_init_final_fs4)
    final_stage_cost_decreased = bool(final_stage["data_cost_after"] < final_stage["data_cost_before"])
    reproj_improved = bool(stats_w_fin["obs"]["rms_px"] < stats_w_init_fin["obs"]["rms_px"]
                           and stats_w_fin["track_rms"]["rms_px"] < stats_w_init_fin["track_rms"]["rms_px"])
    reproj_improved_unweighted = bool(stats_fin["obs"]["rms_px"] < stats_init_fin["obs"]["rms_px"]
                                      and stats_fin["track_rms"]["rms_px"] < stats_init_fin["track_rms"]["rms_px"])
    ok_ba_converged = bool(conv_final and finite_ok and final_stage_cost_decreased and overall_cost_decreased
                           and reproj_improved and depth_ok and gauge_ok and constraints_ok)
    strict_converged_all_stages = bool(ok_ba_converged and all_stages_success and not any_stage_cap_hit)
    cov_no_w = M40.coverage_stats_040(nodes, obs[1], obs[0], len(pc["sel"]))
    cov_after = M40.coverage_stats_040(nodes, obs[1], obs[0], len(pc["sel"]), sqrt_w=sqrt_w)
    counts = np.bincount(obs[1], minlength=len(nodes))
    wsum = np.bincount(obs[1], weights=final_weights, minlength=len(nodes))
    time_opt_s = float(sum(h["time_s"] for h in stages_all))
    weighted_nfev_total = int(sum(h["nfev"] for h in stages_all if h.get("weighted")))
    total_nfev = int(sum(h["nfev"] for h in stages_all))
    info = {
        "method": cfg["name"], "k_mode": cfg["k_mode"], "f_mode": cfg["f_mode"], "param_mode": cfg["param_mode"],
        "robust_mode": extra.get("robust_mode"), "loss": final_stage["loss"], "final_f_scale_px": final_fs,
        "objective_is_weighted": True, "final_weight_alpha": final_stage.get("weight_alpha", None),
        "reg_w_k": cfg.get("reg_w_k", 0.0), "reg_w_s": cfg.get("reg_w_s", 0.0), "r0_sq": float(r0_sq),
        "init": "pinhole_jointR",
        "n_points": int(len(pc["sel"])), "n_obs": int(len(obs[0])),
        "n_points_original": int(len(pc["sel"])), "n_obs_original": int(len(obs[0])),
        "n_params": int(final_stage["n_params"]), "n_center_free_params": int(final_stage["n_center_free_params"]),
        "n_point_params": int(final_stage["n_point_params"]), "n_rot_free_params": int(final_stage["n_rot_free_params"]),
        "n_intr_free_params": int(final_stage["n_intr_free_params"]), "n_k_free_params": int(final_stage["n_k_free_params"]),
        "n_f_free_params": int(final_stage["n_f_free_params"]),
        "gauge": {"root_idx": root, "root_node": nodes[root], "gauge_node_idx": int(g), "gauge_node": nodes[g],
                  "gauge_axis": int(a), "gauge_value_initial": float(gval), "gauge_value_after": float(C_f[g, a]),
                  "gauge_coord_abs_err": float(abs(C_f[g, a] - gval)), "root_center_max_abs": float(np.max(np.abs(C_f[root]))),
                  "root_rotation_change_deg": float(E33.geodesic_deg(R_f[root].T @ init_state["R"][root]))},
        "jacobian_checks": jac_checks, "stages": stages_all, "filters": [],
        "reweights": [rw_brief(rw) for rw in reweights_used],
        "rounds": rounds, "weight_transitions": transitions,
        "post_final_transition": post_transition, "post_final_weight_info": rw_brief(post_rw),
        "weight_diag_s3": extra.get("weight_diag_s3"), "weight_diag_final": weight_diag_final,
        "final_stage": final_stage["stage"], "final_stage_success": bool(final_stage["success"]),
        "final_stage_status": int(final_stage["status"]), "final_stage_message": final_stage["message"],
        "final_stage_nfev": int(final_stage["nfev"]), "final_stage_max_nfev": int(final_stage["max_nfev"]),
        "final_stage_iteration_cap_hit": bool(final_stage["nfev"] >= final_stage["max_nfev"]),
        "final_stage_strict_status2_noncap": strict_status2_final,
        "all_stages_success": all_stages_success, "any_stage_cap_hit": any_stage_cap_hit,
        "converged_final": conv_final, "weighted_stage_nfev_total": weighted_nfev_total,
        "weighted_stages_nfev": [int(h["nfev"]) for h in stages_all if h.get("weighted")],
        "total_nfev_all_stages": total_nfev,
        "cost_initial_final_dataset_fs4": cost_init_final_fs4, "cost_final_final_dataset_fs4": cost_final_final_fs4,
        "cost_initial_final_dataset_final_objective": cost_init_final_obj,
        "cost_final_final_dataset_final_objective": cost_final_final_obj,
        "unweighted_cost_fs4_initial_final_dataset": float(E33.robust_cost_soft_l1(M37.StagedRadialBAModel.data_residual(model_init_fin, x_init_fin), 4.0)),
        "unweighted_cost_fs4_final_final_dataset": float(E33.robust_cost_soft_l1(M37.StagedRadialBAModel.data_residual(model_fin, x_fin), 4.0)),
        "cost_decreased_fs4_from_init": overall_cost_decreased, "final_stage_cost_decreased": final_stage_cost_decreased,
        "reproj_before": stats_init_fin, "reproj_after": stats_fin,
        "weighted_reproj_before": stats_w_init_fin, "weighted_reproj_after": stats_w_fin,
        "reproj_improved_from_init": reproj_improved, "reproj_improved_unweighted_from_init": reproj_improved_unweighted,
        "min_depth_before": float(np.min(z_init_fin)), "min_depth_after": float(np.min(z_fin)),
        "all_depths_positive_after": depth_ok, "constraints_ok": constraints_ok, "finite_ok": finite_ok, "gauge_ok": gauge_ok,
        "k_stats": k_stats, "k_max_abs": float(np.max(np.abs(k_vec))), "k_per_node": k_per_node,
        "k_bound_hit_count": len(k_bound_hit), "k_at_bound_nodes": k_bound_hit,
        "f_ratio_stats": E33.stats(fr.tolist()), "f_ratio_per_node": f_ratio_per_node,
        "f_final_stats": E33.stats(f_vec.tolist()),
        "f_bound_hit_count": len(f_bound_hit), "f_at_bound_nodes": f_bound_hit,
        "corner_radial_scale_1_plus_k_r2": corner,
        "center_disp_vs_variant_init_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_disp_vs_variant_init_max": float(np.max(disp)),
        "rotation_change_vs_variant_init_nonroot_deg": E33.stats(
            rot_change[[i for i in range(len(nodes)) if i != root]].tolist()),
        "rotation_matrix_orthogonality_err": ortho_err,
        "time_opt_s": time_opt_s, "time_variant_total_s": float(time.perf_counter() - time_var0),
        "ok_ba_converged": ok_ba_converged, "strict_converged_all_stages": strict_converged_all_stages,
        "coverage_before": cov_no_w, "coverage_after": cov_after,
        "coverage_integrity": {
            "zero_obs_images": cov_no_w["zero_obs_images"],
            "min_obs_image": int(counts.min()),
            "min_retained_obs_frac": 1.0,
            "min_retained_weight_frac": float((wsum / np.maximum(counts, 1)).min()),
            "n_tracks_after": int(len(pc["sel"])), "n_obs_after": int(len(obs[0])),
            "n_tracks_original": int(len(pc["sel"])), "n_obs_original": int(len(obs[0])),
            "all_tracks_and_obs_retained": True,
        },
    }
    info.update({k: v for k, v in extra.items() if k != "weight_diag_s3"})
    return info


# ---------------------------------------------------------------------------
# S1-S3 unweighted stages mirroring EXP-041 runner exactly; returns exact S3 model residual
# ---------------------------------------------------------------------------
def run_s1_s3_044(cfg, pc, init_state, r0_sq, nodes):
    comp = pc["comp"]
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    root = int(root_idx)
    cur_pc = pc
    state = copy_state(init_state)
    stages = [
        {"name": "S1_intrinsics_only", "active": "intr", "cap": S1_CAP, "loss": "soft_l1", "f_scale": 4.0},
        {"name": "S2_pose_points_fixed_intrinsics", "active": "pose", "cap": S2_CAP, "loss": "soft_l1", "f_scale": 4.0},
        {"name": "S3_joint_all", "active": "all", "cap": S3_CAP, "loss": "soft_l1", "f_scale": 4.0},
    ]
    history = []
    jac_checks = []
    err_s3 = None
    z_s3 = None
    for stg in stages:
        obs = cur_pc["obs"]
        obs_point = obs[0]
        model = M40.build_model_040(cfg, state, cur_pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=None)
        x_base = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
        akind = stg["active"]
        if akind == "intr":
            active = model.intr_cols.copy()
        elif akind == "pose":
            active = np.arange(model.intr_offset, dtype=np.int64)
        elif akind == "all":
            active = np.arange(model.n_params, dtype=np.int64)
        else:
            raise ValueError(akind)
        jac_this = M37.directional_jacobian_check(model, x_base, seed=SEED + 303, n_random=4)
        jac_checks.append({"stage": stg["name"], "weighted": False, **jac_this})
        fs = float(stg["f_scale"])
        loss = stg["loss"]
        r_eff0 = model.residual(x_base)
        cost_obj0 = float(E33.robust_cost_soft_l1(r_eff0, fs))
        cost_obj0_fs4 = float(E33.robust_cost_soft_l1(r_eff0, 4.0))
        ru0 = M37.StagedRadialBAModel.data_residual(model, x_base)
        cost_unw0_fs4 = float(E33.robust_cost_soft_l1(ru0, 4.0))
        err0, z0 = model.obs_errors_px(x_base)
        stats0 = E35.reproj_stats(err0, obs_point, state["X"].shape[0])
        x_new, rinfo, _ = M41.solve_subset_041(model, x_base, active, int(stg["cap"]), loss, fs,
                                               x_scale=BA_TOLS["x_scale"], xtol=BA_TOLS["xtol"],
                                               ftol=BA_TOLS["ftol"], gtol=BA_TOLS["gtol"], trace=None)
        r_eff1 = model.residual(x_new)
        cost_obj1 = float(E33.robust_cost_soft_l1(r_eff1, fs))
        cost_obj1_fs4 = float(E33.robust_cost_soft_l1(r_eff1, 4.0))
        ru1 = M37.StagedRadialBAModel.data_residual(model, x_new)
        cost_unw1_fs4 = float(E33.robust_cost_soft_l1(ru1, 4.0))
        err1, z1 = model.obs_errors_px(x_new)
        stats1 = E35.reproj_stats(err1, obs_point, state["X"].shape[0])
        C, X, R_cur, delta, k_vec, f_vec, s_vec = model.unpack(x_new)
        R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
        state = {"C": C, "R": R_fin, "X": X, "k": k_vec, "f": f_vec}
        g, a, gval = gauge_fixed
        rec = {
            "stage": stg["name"], "active": akind, "n_active": int(active.size), "max_nfev": int(stg["cap"]),
            "loss": loss, "f_scale_px": fs, "weighted": False, "weight_alpha": None,
            "n_tracks": int(len(cur_pc["sel"])), "n_obs": int(len(obs_point)),
            "n_params": int(model.n_params), "n_center_free_params": int(model.n_center_free),
            "n_point_params": int(3 * model.P), "n_rot_free_params": int(3 * model.n_rot_free),
            "n_intr_free_params": int(model.n_intr_free), "n_k_free_params": int(model.n_k_free),
            "n_f_free_params": int(model.n_f_free),
            "success": bool(rinfo["success"]), "status": int(rinfo["status"]), "message": rinfo["message"],
            "nfev": int(rinfo["nfev"]), "njev": int(rinfo["njev"]), "optimality": float(rinfo["optimality"]),
            "time_s": float(rinfo["time_s"]), "scipy_cost": float(rinfo["cost"]),
            "data_cost_before": cost_obj0, "data_cost_after": cost_obj1,
            "data_cost_before_fs4": cost_obj0_fs4, "data_cost_after_fs4": cost_obj1_fs4,
            "unweighted_cost_fs4_before": cost_unw0_fs4, "unweighted_cost_fs4_after": cost_unw1_fs4,
            "obs_median_before_px": float(stats0["obs"]["median_px"]), "obs_median_after_px": float(stats1["obs"]["median_px"]),
            "obs_rms_before_px": float(stats0["obs"]["rms_px"]), "obs_rms_after_px": float(stats1["obs"]["rms_px"]),
            "track_rms_before_px": float(stats0["track_rms"]["rms_px"]), "track_rms_after_px": float(stats1["track_rms"]["rms_px"]),
            "weighted_obs_median_before_px": float(stats0["obs"]["median_px"]), "weighted_obs_median_after_px": float(stats1["obs"]["median_px"]),
            "weighted_obs_rms_before_px": float(stats0["obs"]["rms_px"]), "weighted_obs_rms_after_px": float(stats1["obs"]["rms_px"]),
            "weighted_track_rms_before_px": float(stats0["track_rms"]["rms_px"]), "weighted_track_rms_after_px": float(stats1["track_rms"]["rms_px"]),
            "min_depth_after": float(np.min(z1)), "all_depths_positive_after": bool(np.all(z1 > 1e-9)),
            "k_min": float(np.min(k_vec)), "k_max": float(np.max(k_vec)), "k_max_abs": float(np.max(np.abs(k_vec))),
            "f_ratio_min": float(np.min(f_vec / f_nodes)), "f_ratio_max": float(np.max(f_vec / f_nodes)),
            "gauge_coord_abs_err": float(abs(C[g, a] - gval)),
            "root_center_max_abs": float(np.max(np.abs(C[root]))),
            "root_rotation_change_deg": float(E33.geodesic_deg(R_fin[root].T @ model.R0[root])),
            "jacobian_check": (jac_checks[0] if stg["name"] == stages[0]["name"] else None),
            "jacobian_check_this_stage": jac_this,
        }
        history.append(rec)
        if stg["name"] == "S3_joint_all":
            err_s3 = err1.copy()
            z_s3 = z1.copy()
    return state, history, jac_checks, err_s3, z_s3


# ---------------------------------------------------------------------------
# Main radial runner: S1-S3 (exact model residual at S3) + weighted IRLS / adaptive rounds
# ---------------------------------------------------------------------------
def run_radial_044(cfg, pc, init_state, r0_sq, nodes, Kinfo, mode="irls"):
    t_var0 = time.perf_counter()
    comp = pc["comp"]
    component_id = int(comp["component_id"])
    ev_pin = M40.eval_state_on_040(pc, init_state, r0_sq, (4.0,), sqrt_w=None)
    checkpoints = {"pinhole": {"state": copy_state(init_state), "err": ev_pin["err"].copy(), "weights": None}}
    state, stages_all, jac_checks, err_s3, z_s3 = run_s1_s3_044(cfg, pc, init_state, r0_sq, nodes)
    checkpoints["S3"] = {"state": copy_state(state), "err": err_s3.copy(), "weights": None}
    transitions = []
    post_transition = None
    post_rw = None
    early_stop = False
    if mode == "irls":
        rw, weights = M40.compute_cov_weights(pc, err_s3, nodes)
        rw = dict(rw); rw["after_stage"] = "S3_joint_all"; rw["used_for_round"] = "IRLS1"
        reweights_used = [rw]
        weight_diag_s3 = M41.compute_extra_weight_diag(pc, err_s3, nodes, weights, fs=4.0, label="s3_unweighted_residual")
        rounds = []
        round_names = []
        cur_weights = weights
        max_rounds = 1 + MAX_EXTRA_REWEIGHTS
        for r in range(1, max_rounds + 1):
            stage_name = f"S4_irls{r}_weighted"
            rec, state, err1, z1, stats1, statsw1, x_new = solve_weighted_stage_044(
                cfg, pc, state, cur_weights, r0_sq, S4_CAP, stage_name, round_index=r)
            stages_all.append(rec)
            jac_checks.append({"stage": stage_name, "weighted": True, **rec["jacobian_check_this_stage"]})
            round_names.append(f"IRLS{r}")
            checkpoints[f"IRLS{r}"] = {"state": copy_state(state), "err": err1.copy(), "weights": cur_weights.copy()}
            rounds.append({
                "round_idx": r, "round_name": f"IRLS{r}", "stage": stage_name, "cap": int(S4_CAP),
                "nfev": int(rec["nfev"]), "njev": int(rec["njev"]), "status": int(rec["status"]),
                "success": bool(rec["success"]), "optimality": float(rec["optimality"]),
                "data_cost_before": float(rec["data_cost_before"]), "data_cost_after": float(rec["data_cost_after"]),
                "data_cost_after_fs4": float(rec["data_cost_after_fs4"]),
                "unweighted_cost_fs4_after": float(rec["unweighted_cost_fs4_after"]),
                "weighted_obs_rms_before_px": float(rec["weighted_obs_rms_before_px"]),
                "weighted_obs_rms_after_px": float(rec["weighted_obs_rms_after_px"]),
                "weighted_obs_median_after_px": float(rec["weighted_obs_median_after_px"]),
                "weighted_track_rms_after_px": float(rec["weighted_track_rms_after_px"]),
                "unweighted_obs_rms_after_px": float(rec["obs_rms_after_px"]),
                "unweighted_obs_median_after_px": float(rec["obs_median_after_px"]),
                "unweighted_track_rms_after_px": float(rec["track_rms_after_px"]),
                "k_min": float(rec["k_min"]), "k_max": float(rec["k_max"]),
                "f_ratio_min": float(rec["f_ratio_min"]), "f_ratio_max": float(rec["f_ratio_max"]),
                "min_depth_after": float(rec["min_depth_after"]),
                "weight_loss_fraction": float(1.0 - cur_weights.mean()),
                "n_obs_over_thr": int(reweights_used[-1].get("n_obs_over_thr", 0)),
                "n_downweighted_lt1": int((cur_weights < 1.0 - 1e-12).sum()),
                "n_w_lt_0.5": int((cur_weights < 0.5).sum()),
                "n_w_lt_0.1": int((cur_weights < 0.1).sum()),
                "min_retained_weight_frac_image": float(reweights_used[-1].get("min_retained_weight_frac_image", 1.0)),
                "guard_binding_images": list(reweights_used[-1].get("guard_binding_images", [])),
                "weight_min": float(cur_weights.min()), "weight_max": float(cur_weights.max()),
                "jacobian_check_passed": bool(rec["jacobian_check_this_stage"]["passed"]),
                "time_s": float(rec["time_s"]), "message": rec["message"],
            })
            rw_next, w_next = M40.compute_cov_weights(pc, err1, nodes)
            rw_next = dict(rw_next)
            trans = compute_weight_transition(cur_weights, w_next, reweights_used[-1], rw_next)
            if r < max_rounds:
                trans["after_round"] = r
                trans["next_round"] = r + 1
                if trans["stable_below_max_abs_tol"]:
                    trans["used_for_next_solve"] = False
                    trans["note"] = "weights numerically stable before next solve; early stop (pre-registered), last solved round is final"
                    transitions.append(trans)
                    post_transition = trans
                    early_stop = True
                    break
                trans["used_for_next_solve"] = True
                transitions.append(trans)
                rw_next["after_stage"] = stage_name
                rw_next["used_for_round"] = f"IRLS{r + 1}"
                cur_weights = w_next
                reweights_used.append(rw_next)
            else:
                trans["after_round"] = r
                trans["next_round"] = None
                trans["used_for_next_solve"] = False
                trans["note"] = "diagnostic weight update after final pre-registered IRLS round (not solved)"
                post_transition = trans
                rw_next["after_stage"] = stage_name
                rw_next["used_for_round"] = "post_final_diagnostic"
                post_rw = rw_next
        final_weights = cur_weights
        extra = {
            "robust_mode": "reweight_cov_irls", "max_extra_reweights": MAX_EXTRA_REWEIGHTS,
            "early_stop_weights_stable": bool(early_stop), "final_round_index": int(len(round_names)),
            "n_weighted_rounds_run": int(len(round_names)), "round_names": round_names,
            "stable_max_abs_dw_tolerance": STABLE_MAX_ABS_DW, "weight_diag_s3": weight_diag_s3,
            "post_final_weight_info_brief": rw_brief(post_rw),
        }
    else:
        rw, weights = compute_adaptive_mad_weights(pc, err_s3, nodes)
        rw = dict(rw); rw["used_for_round"] = "A1"
        reweights_used = [rw]
        weight_diag_s3 = M41.compute_extra_weight_diag(pc, err_s3, nodes, weights, fs=4.0,
                                                      label="s3_unweighted_residual_vs_adaptive_weights")
        stage_name = "S4_adaptive_mad_weighted"
        rec, state, err1, z1, stats1, statsw1, x_new = solve_weighted_stage_044(
            cfg, pc, state, weights, r0_sq, S4_CAP, stage_name, round_index=1)
        rec["weight_alpha"] = None
        stages_all.append(rec)
        jac_checks.append({"stage": stage_name, "weighted": True, **rec["jacobian_check_this_stage"]})
        round_names = ["A1"]
        checkpoints["A1"] = {"state": copy_state(state), "err": err1.copy(), "weights": weights.copy()}
        rounds = [{
            "round_idx": 1, "round_name": "A1", "stage": stage_name, "cap": int(S4_CAP),
            "nfev": int(rec["nfev"]), "njev": int(rec["njev"]), "status": int(rec["status"]),
            "success": bool(rec["success"]), "optimality": float(rec["optimality"]),
            "data_cost_before": float(rec["data_cost_before"]), "data_cost_after": float(rec["data_cost_after"]),
            "data_cost_after_fs4": float(rec["data_cost_after_fs4"]),
            "unweighted_cost_fs4_after": float(rec["unweighted_cost_fs4_after"]),
            "weighted_obs_rms_before_px": float(rec["weighted_obs_rms_before_px"]),
            "weighted_obs_rms_after_px": float(rec["weighted_obs_rms_after_px"]),
            "weighted_obs_median_after_px": float(rec["weighted_obs_median_after_px"]),
            "weighted_track_rms_after_px": float(rec["weighted_track_rms_after_px"]),
            "unweighted_obs_rms_after_px": float(rec["obs_rms_after_px"]),
            "unweighted_obs_median_after_px": float(rec["obs_median_after_px"]),
            "unweighted_track_rms_after_px": float(rec["track_rms_after_px"]),
            "k_min": float(rec["k_min"]), "k_max": float(rec["k_max"]),
            "f_ratio_min": float(rec["f_ratio_min"]), "f_ratio_max": float(rec["f_ratio_max"]),
            "min_depth_after": float(rec["min_depth_after"]),
            "weight_loss_fraction": float(1.0 - weights.mean()),
            "n_obs_over_thr": int(rw.get("n_obs_over_thr", 0)),
            "n_downweighted_lt1": int((weights < 1.0 - 1e-12).sum()),
            "n_w_lt_0.5": int((weights < 0.5).sum()), "n_w_lt_0.1": int((weights < 0.1).sum()),
            "min_retained_weight_frac_image": float(rw.get("min_retained_weight_frac_image", 1.0)),
            "guard_binding_images": list(rw.get("guard_binding_images", [])),
            "weight_min": float(weights.min()), "weight_max": float(weights.max()),
            "jacobian_check_passed": bool(rec["jacobian_check_this_stage"]["passed"]),
            "time_s": float(rec["time_s"]), "message": rec["message"],
        }]
        final_weights = weights
        extra = {
            "robust_mode": "reweight_cov_adaptive_mad", "adaptive_rule": rw["adaptive_rule"],
            "adaptive_sigma": float(rw["sigma"]), "adaptive_median": float(rw["residual_median"]),
            "adaptive_mad": float(rw["residual_mad"]), "adaptive_scale_px": float(rw["scale_px"]),
            "adaptive_threshold_px": float(rw["thr_px"]), "n_weighted_rounds_run": 1,
            "final_round_index": 1, "round_names": round_names, "early_stop_weights_stable": False,
            "weight_diag_s3": weight_diag_s3,
        }
        post_transition = None
        post_rw = None
    info = finalize_info_044(cfg, pc, init_state, state, final_weights, stages_all, reweights_used,
                             rounds, transitions, post_transition, post_rw, extra, r0_sq, nodes, Kinfo,
                             t_var0, jac_checks)
    return {"state": state, "info": info, "final_pc": pc, "checkpoints": checkpoints,
            "round_names": round_names, "init_state": init_state, "final_weights": final_weights}

# ---------------------------------------------------------------------------
# One full run: selection -> pinhole BA -> radial S1-S3 + weighted rounds -> eval/diag
# ---------------------------------------------------------------------------
def run_flow_044(tag, role, sel_mode, seed, mode, out_sub_name, base, pipe, eval_rounds=True):
    t0 = time.perf_counter()
    timings = {}
    t = time.perf_counter()
    selected = {}
    sel_stats = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        sel, sst = M39.select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
        selected[cid] = sel
        sel_stats[f"comp{cid}"] = sst
    timings["selection_s"] = float(time.perf_counter() - t)
    t = time.perf_counter()
    pinhole = M39.build_pinhole_context(base, pipe, selected)
    timings["pinhole_ba_s"] = float(time.perf_counter() - t)
    pin_summary = {f"comp{cid}": {"fixedR": M39.compact_pinhole_info(pinhole[cid]["rF"]["info"]),
                                  "jointR": M39.compact_pinhole_info(pinhole[cid]["rJ"]["info"])}
                   for cid in sorted(pinhole)}
    t = time.perf_counter()
    comp_results = {}
    r0_info = {}
    ba_infos = {}
    for cid in sorted(pinhole):
        pc = pinhole[cid]
        nodes = pc["comp"]["nodes"]
        init_state = M39.make_init_state_jointR(pc)
        r0_used, mean_r2_true = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
        rr = run_radial_044(M41.PRIMARY_CFG, pc, init_state, r0_used, nodes, base["Kinfo"], mode=mode)
        comp_results[cid] = rr
        ba_infos[f"comp{cid}"] = rr["info"]
        r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": float(mean_r2_true),
                                 "r0_source": "pinhole_jointR via EXP-037 compute_r0_sq code path"}
    timings["radial_ba_s"] = float(time.perf_counter() - t)
    t = time.perf_counter()
    round_names_per_comp = {f"comp{cid}": comp_results[cid]["round_names"] for cid in sorted(comp_results)}
    max_round = max(len(v) for v in round_names_per_comp.values())
    nodes_by_comp = {cid: pinhole[cid]["comp"]["nodes"] for cid in sorted(pinhole)}
    rounds_eval = {}
    poses_by_round = {}
    first_comp_key = sorted(round_names_per_comp.keys())[0]
    for r_idx in range(1, max_round + 1):
        rname = round_names_per_comp[first_comp_key][min(r_idx, len(round_names_per_comp[first_comp_key])) - 1]
        if rname != f"IRLS{r_idx}" and mode == "irls":
            rname = f"IRLS{r_idx}"
        states = {}
        per_comp_round = {}
        poses = {}
        for cid in sorted(comp_results):
            rr = comp_results[cid]
            names = rr["round_names"]
            ri = min(r_idx, len(names))
            ck = rr["checkpoints"][names[ri - 1]]
            states[cid] = {"C": ck["state"]["C"].copy(), "R": ck["state"]["R"].copy()}
            per_comp_round[f"comp{cid}"] = {"round_idx": int(ri), "round_name": names[ri - 1],
                                             "weights_loss_fraction": float(1.0 - ck["weights"].mean())}
            for i, nm in enumerate(nodes_by_comp[cid]):
                poses[nm] = {"c": ck["state"]["C"][i].copy(), "R": ck["state"]["R"][i].copy()}
        is_final = bool(r_idx == max_round)
        if is_final:
            out_path = os.path.join(EXP_DIR, out_sub_name)
        else:
            out_path = os.path.join(TMP_DIR, f"sub_{tag}_r{r_idx}.csv")
        ev = M39.evaluate_states_039(base, pipe["scene_map"], states, nodes_by_comp, f"{tag}_r{r_idx}", out_path)
        summ = summarize_eval_044(ev)
        summ["submission_sha256"] = ev["submission_sha256"]
        summ["csv_path"] = out_path
        rounds_eval[r_idx] = {"round_name": rname, "round_idx": int(r_idx), "is_final": is_final,
                              "summary": summ, "per_comp_round": per_comp_round}
        poses_by_round[rname] = poses
    timings["eval_s"] = float(time.perf_counter() - t)
    t = time.perf_counter()
    local_diag = {}
    for cid in sorted(comp_results):
        pc = pinhole[cid]
        nodes = pc["comp"]["nodes"]
        rr = comp_results[cid]
        init_state = rr["init_state"]
        comp_diag = {}
        ck_names = ["pinhole", "S3"] + list(rr["round_names"])
        for ck_name in ck_names:
            ck = rr["checkpoints"][ck_name]
            comp_diag[ck_name] = camera_local_diag(pc, ck["state"], ck["err"], ck["weights"], nodes, init_state)
        local_diag[f"comp{cid}"] = comp_diag
    timings["local_diag_s"] = float(time.perf_counter() - t)
    final_eval = rounds_eval[max_round]["summary"]
    final_poses = poses_by_round[rounds_eval[max_round]["round_name"]]
    cov_checks = {f"comp{cid}": check_coverage_044(ba_infos[f"comp{cid}"], label=f"{tag}/comp{cid}")
                  for cid in sorted(comp_results)}
    timings["total_s"] = float(time.perf_counter() - t0)
    rec = {
        "tag": tag, "role": role, "sel_mode": sel_mode, "seed": (None if seed is None else int(seed)),
        "mode": mode, "config": M41.PRIMARY_CFG,
        "selection": sel_stats, "r0_sq": r0_info, "pinhole_ba_summary": pin_summary,
        "ba": ba_infos, "rounds_eval": rounds_eval, "max_round_global": int(max_round),
        "round_names_per_comp": round_names_per_comp,
        "final_round_name": rounds_eval[max_round]["round_name"],
        "final_eval_summary": final_eval, "poses_by_round": poses_by_round, "final_poses": final_poses,
        "local_diag": local_diag, "coverage_checks": cov_checks,
        "coverage_ok_all": bool(all(v["coverage_ok"] for v in cov_checks.values())),
        "submission_file": os.path.basename(final_eval["csv_path"]),
        "submission_sha256": final_eval["submission_sha256"],
        "timings_s": timings,
    }
    return rec


def log_run_044(rec):
    log(f"\n--- {rec['tag']} [{rec['role']}] mode={rec['mode']} sel={rec['sel_mode']} seed={rec['seed']} ---")
    for cid in (0, 1):
        ck = f"comp{cid}"
        ss = rec["selection"][ck]
        log(f"  [{ck}] selection: pool_ge3={ss['n_pool_multiview_len3plus']} -> {ss['n_selected_tracks']} tracks / {ss['n_selected_observations']} obs (mean len {ss['selected_mean_length']:.3f}, ids_sha16={ss['selected_track_ids_sha256_16']})")
        info = rec["ba"][ck]
        log(f"  [{ck}] radial stages: weighted rounds={info.get('round_names')} final_stage={info['final_stage']} status={info['final_stage_status']} nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} cap_hit={info['final_stage_iteration_cap_hit']} strict2={info['final_stage_strict_status2_noncap']} all_stages_success={info['all_stages_success']} any_cap={info['any_stage_cap_hit']} ok={info['ok_ba_converged']} strict_all={info['strict_converged_all_stages']} weighted_nfev={info['weighted_stages_nfev']} total_nfev={info['total_nfev_all_stages']}")
        for h in info["stages"]:
            tagw = f" weighted(r{h.get('weight_round')})" if h.get("weighted") else " unweighted"
            log(f"      [{h['stage']}]{tagw} cap={h['max_nfev']}: status={h['status']} success={h['success']} nfev={h['nfev']} njev={h['njev']} opt={h['optimality']:.2e} cost {h['data_cost_before']:.4f}->{h['data_cost_after']:.4f} | w_obs_rms {h['weighted_obs_rms_before_px']:.4f}->{h['weighted_obs_rms_after_px']:.4f} u_obs_rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} px | k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] t={h['time_s']:.2f}s jac={h['jacobian_check_this_stage']['passed']}")
        for ri, rw in enumerate(info.get("reweights", [])):
            log(f"      [WEIGHTS used round {ri+1}] after {rw.get('after_stage')} thr={rw.get('thr_px')} scale={rw.get('scale_px')} floor={rw.get('w_floor')}: obs_over={rw.get('n_obs_over_thr')} ({rw.get('frac_obs_over_thr')*100:.3f}%) downweighted={rw.get('n_obs_weight_lt_0p5')} w<0.5 / {rw.get('n_obs_weight_lt_0p1')} w<0.1 | weight_loss={rw.get('weight_loss_fraction')*100:.3f}% | min_retained_weight_frac={rw.get('min_retained_weight_frac_image'):.4f} guard_bind={rw.get('n_guard_binding_images')} track_floor={rw.get('track_floor_applied_tracks')} min_active/track={rw.get('min_obs_active_ge_0p5_per_track')}")
        for tr in info.get("weight_transitions", []):
            log(f"      [WEIGHT DELTA after round {tr['after_round']} -> next={tr['next_round']} used={tr['used_for_next_solve']}] max|dw|={tr['max_abs_delta']:.4e} mean|dw|={tr['mean_abs_delta']:.4e} frac(|dw|>1e-4)={tr['frac_changed_gt_1e-4']*100:.3f}% frac(|dw|>1e-2)={tr['frac_changed_gt_1e-2']*100:.3f}% newly_down={tr['n_newly_downweighted']} newly_up={tr['n_newly_upweighted']} loss {tr['weight_loss_old']*100:.3f}%->{tr['weight_loss_new']*100:.3f}% over_thr {tr['n_over_thr_old']}->{tr['n_over_thr_new']} guard_new={tr['n_guard_binding_images_new']} minWfrac_new={tr['min_retained_weight_frac_new']:.4f} stable={tr['stable_below_max_abs_tol']}")
        if info.get("post_final_transition"):
            tr = info["post_final_transition"]
            log(f"      [POST-FINAL weight diag after round {tr['after_round']}] max|dw|={tr['max_abs_delta']:.4e} mean|dw|={tr['mean_abs_delta']:.4e} frac(|dw|>1e-4)={tr['frac_changed_gt_1e-4']*100:.3f}% loss {tr['weight_loss_old']*100:.3f}%->{tr['weight_loss_new']*100:.3f}% over_thr {tr['n_over_thr_old']}->{tr['n_over_thr_new']} guard_new={tr['n_guard_binding_images_new']} stable={tr['stable_below_max_abs_tol']}")
        if info.get("adaptive_rule"):
            log(f"      [ADAPTIVE] {info['adaptive_rule']} med={info['adaptive_median']:.4f} mad={info['adaptive_mad']:.4f} sigma={info['adaptive_sigma']:.4f} scale={info['adaptive_scale_px']:.4f} thr={info['adaptive_threshold_px']:.4f}")
        for r in info.get("rounds", []):
            log(f"      [ROUND {r['round_name']}] status={r['status']} success={r['success']} nfev={r['nfev']}/{r['cap']} cost {r['data_cost_before']:.4f}->{r['data_cost_after']:.4f} | wRMS_after={r['weighted_obs_rms_after_px']:.4f} uRMS_after={r['unweighted_obs_rms_after_px']:.4f} wLoss={r['weight_loss_fraction']*100:.3f}% over={r['n_obs_over_thr']} down<0.5={r['n_w_lt_0.5']} minWfrac={r['min_retained_weight_frac_image']:.4f} guard={len(r['guard_binding_images'])} | k=[{r['k_min']:+.5f},{r['k_max']:+.5f}] fr=[{r['f_ratio_min']:.5f},{r['f_ratio_max']:.5f}] t={r['time_s']:.2f}s")
        rb, ra = info["reproj_before"], info["reproj_after"]
        wb, wa = info["weighted_reproj_before"], info["weighted_reproj_after"]
        ca = info["coverage_after"]
        ci = info["coverage_integrity"]
        log(f"      final dataset ({info['n_points']} tracks/{info['n_obs']} obs): final obj {info['cost_initial_final_dataset_final_objective']:.4f}->{info['cost_final_final_dataset_final_objective']:.4f} | u_obs med {rb['obs']['median_px']:.4f}->{ra['obs']['median_px']:.4f} rms {rb['obs']['rms_px']:.4f}->{ra['obs']['rms_px']:.4f} | w_obs rms {wb['obs']['rms_px']:.4f}->{wa['obs']['rms_px']:.4f} | w_track rms {wb['track_rms']['rms_px']:.4f}->{wa['track_rms']['rms_px']:.4f} px")
        log(f"      params: k [{info['k_stats']['min']:+.5f},{info['k_stats']['max']:+.5f}] f_ratio [{info['f_ratio_stats']['min']:.5f},{info['f_ratio_stats']['max']:.5f}] hits={info['k_bound_hit_count']}/{info['f_bound_hit_count']} minDepth={info['min_depth_after']:.4f} depths_ok={info['all_depths_positive_after']} bounds_ok={info['constraints_ok']} gauge_ok={info['gauge_ok']} finite_ok={info['finite_ok']} | coverage zero_obs={len(ci['zero_obs_images'])} min_obs={ci['min_obs_image']} minWfrac={ci['min_retained_weight_frac']:.4f} all_retained={ci['all_tracks_and_obs_retained']} pair={ca['pair_covered']}/{ca['pair_possible']} pairs_lt5={ca['pairs_lt5']} obs min/med/max={ca['min_obs_image']}/{ca['median_obs_image']:.1f}/{ca['max_obs_image']} | opt_time={info['time_opt_s']:.2f}s")
    for r_idx in sorted(rec["rounds_eval"].keys()):
        r = rec["rounds_eval"][r_idx]
        s = r["summary"]
        log(f"  EVAL {rec['tag']} round {r['round_name']}: score={s['score_percent']:.4f}% mAA={s['mAA_percent']:.4f}% cluster={s['clusterness_percent']:.1f}% A={s['A_over_52'][0]}/{s['A_over_52'][1]} | absMed={s['abs_median_m']:.6f} absRMS={s['abs_rms_m']:.6f} relMed={s['rel_median']*100:.4f}% relRMS={s['rel_rms']*100:.4f}% | rotMed={s['rotation_median_deg']:.4f} rotRMS={s['rotation_rms_deg']:.4f}deg | worst_center={s['worst_center']['image']} {s['worst_center']['abs_m']*1000:.2f}mm | sha={s['submission_sha256'][:16]}..")
        for sc, d in s["per_scene"].items():
            if "abs_median_m" in d:
                log(f"      [{sc}] absMed={d['abs_median_m']:.5f} relMed={d['rel_median']*100:.4f}% relRMS={d['rel_rms']*100:.4f}% Horn mAA={d['horn_mAA']} hits={d['horn_hits']}")
        for pg, d in s["metric_per_gt_scene"].items():
            log(f"      metric[{pg}] -> {d['user_scene']}: mAA={d['mAA']*100:.2f}% beyond={d['hits_beyond_to_dec']} hits={d['hits_by_threshold']}")
    log(f"  timings ({rec['tag']}): total={rec['timings_s']['total_s']:.2f}s selection={rec['timings_s']['selection_s']:.2f} pinhole={rec['timings_s']['pinhole_ba_s']:.2f} radial={rec['timings_s']['radial_ba_s']:.2f} eval={rec['timings_s']['eval_s']:.2f} diag={rec['timings_s']['local_diag_s']:.2f}")


def check_irls1_repro_044(run, stored_run, archived_csv_path, label):
    checks = {}
    # stage 0..3 comparison (S1,S2,S3,S4_irls1 vs stored S1,S2,S3,S4)
    for ck in ("comp0", "comp1"):
        rb = run["ba"][ck]
        sb = stored_run["ba"][ck]
        rs, ss = rb["stages"][:4], sb["stages"]
        checks[f"{ck}_n_stages_stored"] = {"stored": len(ss), "ok": bool(len(ss) >= 4)}
        for i in range(min(4, len(rs), len(ss))):
            a, b = rs[i], ss[i]
            checks[f"{ck}_stage{i}_nfev"] = {"now": int(a["nfev"]), "stored": int(b["nfev"]), "ok": bool(int(a["nfev"]) == int(b["nfev"]))}
            checks[f"{ck}_stage{i}_status"] = {"now": int(a["status"]), "stored": int(b["status"]), "ok": bool(int(a["status"]) == int(b["status"]))}
            checks[f"{ck}_stage{i}_success"] = {"now": bool(a["success"]), "stored": bool(b["success"]), "ok": bool(bool(a["success"]) == bool(b["success"]))}
            checks[f"{ck}_stage{i}_cost"] = {"now": float(a["data_cost_after"]), "stored": float(b["data_cost_after"]), "absdiff": float(abs(a["data_cost_after"] - b["data_cost_after"])), "ok": bool(abs(a["data_cost_after"] - b["data_cost_after"]) < 1e-6)}
            checks[f"{ck}_stage{i}_cost_fs4"] = {"absdiff": float(abs(a["data_cost_after_fs4"] - b["data_cost_after_fs4"])), "ok": bool(abs(a["data_cost_after_fs4"] - b["data_cost_after_fs4"]) < 1e-6)}
        rw, sw = rb["reweights"][0], sb["reweights"][0]
        checks[f"{ck}_weights_loss"] = {"now": float(rw["weight_loss_fraction"]), "stored": float(sw["weight_loss_fraction"]), "absdiff": float(abs(rw["weight_loss_fraction"] - sw["weight_loss_fraction"])), "ok": bool(abs(rw["weight_loss_fraction"] - sw["weight_loss_fraction"]) < 1e-9)}
        now_counts = [int(rw["n_obs_over_thr"]), int(rw["n_obs_weight_lt_0p5"]), int(rw["n_obs_weight_lt_0p1"]), int(rw["n_guard_binding_images"]), int(rw["track_floor_applied_tracks"])]
        st_counts = [int(sw["n_obs_over_thr"]), int(sw["n_obs_weight_lt_0p5"]), int(sw["n_obs_weight_lt_0p1"]), int(sw["n_guard_binding_images"]), int(sw["track_floor_applied_tracks"])]
        checks[f"{ck}_weights_counts"] = {"now": now_counts, "stored": st_counts, "ok": bool(now_counts == st_counts)}
        checks[f"{ck}_min_weight_frac"] = {"absdiff": float(abs(rw["min_retained_weight_frac_image"] - sw["min_retained_weight_frac_image"])), "ok": bool(abs(rw["min_retained_weight_frac_image"] - sw["min_retained_weight_frac_image"]) < 1e-9)}
    s = run["rounds_eval"][1]["summary"]
    sb = stored_run
    exp = {
        "score": float(sb["metric"]["metric_score_percent"]), "mAA": float(sb["metric"]["breakdown"]["mAA_percent"]),
        "clusterness": float(sb["metric"]["breakdown"]["clusterness_percent"]),
        "abs_med": float(sb["centers_eval"]["overall"]["abs_err"]["median"]),
        "abs_rms": float(sb["centers_eval"]["overall"]["abs_err_rms"]),
        "rel_med": float(sb["centers_eval"]["overall"]["rel_err_median"]),
        "rel_rms": float(sb["centers_eval"]["overall"]["rel_err_rms"]),
        "rot_med": float(sb["rotation_global_median_deg"]),
        "sha": sb["submission_sha256"],
    }
    now = {"score": s["score_percent"], "mAA": s["mAA_percent"], "clusterness": s["clusterness_percent"],
           "abs_med": s["abs_median_m"], "abs_rms": s["abs_rms_m"], "rel_med": s["rel_median"], "rel_rms": s["rel_rms"],
           "rot_med": s["rotation_median_deg"], "sha": s["submission_sha256"]}
    for k in ("score", "mAA", "clusterness", "abs_med", "abs_rms", "rel_med", "rel_rms", "rot_med"):
        checks[f"eval_{k}"] = {"now": now[k], "stored": exp[k], "absdiff": float(abs(now[k] - exp[k])), "ok": bool(abs(now[k] - exp[k]) < (1e-6 if k in ("rot_med",) else 1e-9))}
    arch_sha = sha256_file(archived_csv_path)
    checks["submission_sha"] = {"now": now["sha"], "stored": exp["sha"], "archived_csv_sha": arch_sha,
                                "ok": bool(now["sha"] == exp["sha"] == arch_sha)}
    ok = True
    for k, v in checks.items():
        if isinstance(v, dict) and "ok" in v and not v["ok"]:
            ok = False
    return {"label": label, "passed": bool(ok), "now": now, "stored_expected": exp, "checks": checks}


def write_summary_csv_044(path, runs):
    cols = ["run_tag", "role", "mode", "sel_mode", "seed", "round_name", "round_idx", "is_final",
            "comp0_round_idx", "comp1_round_idx", "comp0_last_nfev", "comp1_last_nfev", "cap",
            "comp0_status", "comp1_status", "comp0_strict2", "comp1_strict2", "comp0_ok", "comp1_ok",
            "comp0_all_stages_success", "comp1_all_stages_success", "comp0_any_cap", "comp1_any_cap",
            "comp0_weighted_nfev_total", "comp1_weighted_nfev_total", "comp0_obs", "comp0_tracks", "comp1_obs", "comp1_tracks",
            "comp0_round_weight_loss_frac", "comp1_round_weight_loss_frac",
            "comp0_round_obs_over_thr", "comp1_round_obs_over_thr",
            "comp0_round_min_weight_frac_image", "comp1_round_min_weight_frac_image",
            "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
            "comp0_unweighted_obs_rms_after_px", "comp1_unweighted_obs_rms_after_px",
            "score_pct", "mAA_pct", "clusterness_pct", "A_over_52", "abs_median_m", "abs_rms_m",
            "rel_median_pct", "rel_rms_pct", "rot_median_deg", "rot_rms_deg",
            "worst_center_image", "worst_center_abs_m", "worst_rotation_image", "worst_rotation_deg",
            "coverage_ok_all", "total_s", "radial_ba_s", "pinhole_ba_s", "submission_file", "submission_sha256"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for tag in runs:
            rec = runs[tag]
            for r_idx in sorted(rec["rounds_eval"].keys()):
                r = rec["rounds_eval"][r_idx]
                s = r["summary"]
                b0, b1 = rec["ba"]["comp0"], rec["ba"]["comp1"]
                def _round_at(bi, idx):
                    rr = bi.get("rounds", [])
                    return rr[min(idx, len(rr)) - 1] if rr else {}
                r0 = _round_at(b0, r["per_comp_round"]["comp0"]["round_idx"])
                r1 = _round_at(b1, r["per_comp_round"]["comp1"]["round_idx"])
                rf0 = r0
                rf1 = r1
                row = {
                    "run_tag": tag, "role": rec["role"], "mode": rec["mode"], "sel_mode": rec["sel_mode"],
                    "seed": rec["seed"], "round_name": r["round_name"], "round_idx": r_idx, "is_final": r["is_final"],
                    "comp0_round_idx": r["per_comp_round"]["comp0"]["round_idx"],
                    "comp1_round_idx": r["per_comp_round"]["comp1"]["round_idx"],
                    "comp0_last_nfev": rf0.get("nfev"), "comp1_last_nfev": rf1.get("nfev"), "cap": S4_CAP,
                    "comp0_status": rf0.get("status"), "comp1_status": rf1.get("status"),
                    "comp0_strict2": bool(rf0.get("success") and rf0.get("status") == 2 and rf0.get("nfev", S4_CAP) < S4_CAP),
                    "comp1_strict2": bool(rf1.get("success") and rf1.get("status") == 2 and rf1.get("nfev", S4_CAP) < S4_CAP),
                    "comp0_ok": b0["ok_ba_converged"], "comp1_ok": b1["ok_ba_converged"],
                    "comp0_all_stages_success": b0["all_stages_success"], "comp1_all_stages_success": b1["all_stages_success"],
                    "comp0_any_cap": b0["any_stage_cap_hit"], "comp1_any_cap": b1["any_stage_cap_hit"],
                    "comp0_weighted_nfev_total": b0["weighted_stage_nfev_total"],
                    "comp1_weighted_nfev_total": b1["weighted_stage_nfev_total"],
                    "comp0_obs": b0["n_obs"], "comp0_tracks": b0["n_points"], "comp1_obs": b1["n_obs"], "comp1_tracks": b1["n_points"],
                    "comp0_round_weight_loss_frac": rf0.get("weight_loss_fraction"),
                    "comp1_round_weight_loss_frac": rf1.get("weight_loss_fraction"),
                    "comp0_round_obs_over_thr": rf0.get("n_obs_over_thr"), "comp1_round_obs_over_thr": rf1.get("n_obs_over_thr"),
                    "comp0_round_min_weight_frac_image": rf0.get("min_retained_weight_frac_image"),
                    "comp1_round_min_weight_frac_image": rf1.get("min_retained_weight_frac_image"),
                    "comp0_weighted_obs_rms_after_px": rf0.get("weighted_obs_rms_after_px"),
                    "comp1_weighted_obs_rms_after_px": rf1.get("weighted_obs_rms_after_px"),
                    "comp0_unweighted_obs_rms_after_px": rf0.get("unweighted_obs_rms_after_px"),
                    "comp1_unweighted_obs_rms_after_px": rf1.get("unweighted_obs_rms_after_px"),
                    "score_pct": s["score_percent"], "mAA_pct": s["mAA_percent"], "clusterness_pct": s["clusterness_percent"],
                    "A_over_52": f"{s['A_over_52'][0]}/{s['A_over_52'][1]}",
                    "abs_median_m": s["abs_median_m"], "abs_rms_m": s["abs_rms_m"],
                    "rel_median_pct": s["rel_median"] * 100.0, "rel_rms_pct": s["rel_rms"] * 100.0,
                    "rot_median_deg": s["rotation_median_deg"], "rot_rms_deg": s["rotation_rms_deg"],
                    "worst_center_image": s["worst_center"]["image"], "worst_center_abs_m": s["worst_center"]["abs_m"],
                    "worst_rotation_image": s["worst_rotation"]["image"], "worst_rotation_deg": s["worst_rotation"]["rot_deg"],
                    "coverage_ok_all": rec["coverage_ok_all"],
                    "total_s": rec["timings_s"]["total_s"], "radial_ba_s": rec["timings_s"]["radial_ba_s"],
                    "pinhole_ba_s": rec["timings_s"]["pinhole_ba_s"],
                    "submission_file": os.path.basename(s["csv_path"]), "submission_sha256": s["submission_sha256"],
                }
                w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in cols})

# ---------------------------------------------------------------------------
# Diagnosis aggregation (GT-free features; GT labels eval-only)
# ---------------------------------------------------------------------------
KEY_WORST_CAMERAS = ["et_et004.png", "et_et003.png", "et_et000.png", "another_et_another_et008.png"]
DIAG_FEATURES = [
    "obs", "n_tracks", "track_len_mean", "track_len_median", "frac_len_ge4",
    "parallax_median_deg", "parallax_p25_deg", "frac_parallax_ge2", "frac_parallax_ge5",
    "baseline_median_rel_scene_radius", "depth_median_rel_scene_radius", "baseline_over_depth_median",
    "pair_ge5", "pair_possible",
    "init_resid_median", "init_resid_rms", "init_frac_gt8",
    "s3_resid_median", "s3_resid_rms", "s3_p90", "s3_frac_gt4", "s3_frac_gt8", "s3_n_gt8",
    "r1_resid_median", "r1_resid_rms", "r1_p90", "r1_max", "r1_frac_gt4", "r1_frac_gt8", "r1_n_gt8",
    "r1_weight_loss", "r1_retained_weight_frac", "r1_n_downweighted", "r1_n_w_lt0p5", "r1_n_w_lt0p1",
    "r1_eff_weight_mean", "r1_weight_min", "r1_tracks_touching_with_any_downweight",
    "r1_k", "r1_f_ratio", "r1_center_disp_vs_init_m", "r1_rot_change_vs_init_deg",
    "fin_resid_median", "fin_resid_rms", "fin_frac_gt8", "fin_weight_loss", "fin_retained_weight_frac",
    "fin_n_downweighted", "fin_center_disp_vs_init_m", "fin_rot_change_vs_init_deg",
    "gt_r1_abs", "gt_r1_rel", "gt_r1_rot", "gt_fin_abs", "gt_fin_rel", "gt_fin_rot",
]


def _rankdata(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), float)
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _pearson(xs, ys):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if len(xs) < 3 or np.std(xs) < 1e-15 or np.std(ys) < 1e-15:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def _spearman(xs, ys):
    r = _pearson(_rankdata(xs), _rankdata(ys))
    return r


def _flatten_local_diag(rec):
    flat = {}
    for ck in ("comp0", "comp1"):
        for ck_name, cams in rec["local_diag"][ck].items():
            for nm, d in cams.items():
                flat.setdefault(nm, {})[ck_name] = d
    return flat


def build_diagnosis_044(runs, tags, nodes_by_comp):
    det_tag = tags[0]
    per_run_feat = {}
    for tag in tags:
        rec = runs[tag]
        flat = _flatten_local_diag(rec)
        s1 = rec["rounds_eval"][1]["summary"]
        sfin = rec["final_eval_summary"]
        feats = {}
        for nm, d in flat.items():
            pin = d["pinhole"]; s3 = d["S3"]; r1 = d.get("IRLS1")
            if r1 is None:
                # adaptive mode safety: use final round name as r1
                r1 = d[rec["round_names_per_comp"][f"comp{int(d['pinhole']['component'])}"][0]]
            comp_id = int(r1["component"])
            fin_name = rec["round_names_per_comp"][f"comp{comp_id}"][-1]
            fin = d[fin_name]
            g1 = s1["per_image_center"][nm]
            gf = sfin["per_image_center"][nm]
            f = {
                "obs": r1["geometry"]["n_obs"], "n_tracks": r1["geometry"]["n_tracks"],
                "track_len_mean": r1["geometry"]["track_len_mean"],
                "track_len_median": r1["geometry"]["track_len_median"],
                "frac_len_ge4": r1["geometry"]["frac_tracks_len_ge4"],
                "parallax_median_deg": r1["geometry"]["parallax_median_deg"],
                "parallax_p25_deg": r1["geometry"]["parallax_p25_deg"],
                "frac_parallax_ge2": r1["geometry"]["frac_parallax_ge2"],
                "frac_parallax_ge5": r1["geometry"]["frac_parallax_ge5"],
                "baseline_median_rel_scene_radius": r1["geometry"]["baseline_median_rel_scene_radius"],
                "depth_median_rel_scene_radius": r1["geometry"]["depth_median_rel_scene_radius"],
                "baseline_over_depth_median": r1["geometry"]["baseline_over_depth_median"],
                "pair_ge5": r1["geometry"]["pair_ge5"], "pair_possible": r1["geometry"]["pair_possible"],
                "init_resid_median": pin["residual"]["median"], "init_resid_rms": pin["residual"]["rms"],
                "init_frac_gt8": pin["residual"]["frac_gt8"],
                "s3_resid_median": s3["residual"]["median"], "s3_resid_rms": s3["residual"]["rms"],
                "s3_p90": s3["residual"]["p90"], "s3_frac_gt4": s3["residual"]["frac_gt4"],
                "s3_frac_gt8": s3["residual"]["frac_gt8"], "s3_n_gt8": s3["residual"]["n_gt8"],
                "r1_resid_median": r1["residual"]["median"], "r1_resid_rms": r1["residual"]["rms"],
                "r1_p90": r1["residual"]["p90"], "r1_max": r1["residual"]["max"],
                "r1_frac_gt4": r1["residual"]["frac_gt4"], "r1_frac_gt8": r1["residual"]["frac_gt8"],
                "r1_n_gt8": r1["residual"]["n_gt8"],
                "r1_weight_loss": r1["weights"]["weight_loss_frac"],
                "r1_retained_weight_frac": r1["weights"]["retained_weight_frac"],
                "r1_n_downweighted": r1["weights"]["n_downweighted_lt1"],
                "r1_n_w_lt0p5": r1["weights"]["n_w_lt0.5"], "r1_n_w_lt0p1": r1["weights"]["n_w_lt0.1"],
                "r1_eff_weight_mean": r1["weights"]["eff_weight_mean"],
                "r1_weight_min": r1["weights"]["weight_min"],
                "r1_tracks_touching_with_any_downweight": r1["weights"]["tracks_touching_with_any_downweight"],
                "r1_k": r1["k"], "r1_f_ratio": r1["f_ratio"],
                "r1_center_disp_vs_init_m": r1["center_disp_vs_init_m"],
                "r1_rot_change_vs_init_deg": r1["rot_change_vs_init_deg"],
                "fin_resid_median": fin["residual"]["median"], "fin_resid_rms": fin["residual"]["rms"],
                "fin_frac_gt8": fin["residual"]["frac_gt8"],
                "fin_weight_loss": fin["weights"]["weight_loss_frac"],
                "fin_retained_weight_frac": fin["weights"]["retained_weight_frac"],
                "fin_n_downweighted": fin["weights"]["n_downweighted_lt1"],
                "fin_center_disp_vs_init_m": fin["center_disp_vs_init_m"],
                "fin_rot_change_vs_init_deg": fin["rot_change_vs_init_deg"],
                "gt_r1_abs": g1["abs"], "gt_r1_rel": g1["rel"], "gt_r1_rot": s1["per_image_rotation_deg"][nm],
                "gt_fin_abs": gf["abs"], "gt_fin_rel": gf["rel"], "gt_fin_rot": sfin["per_image_rotation_deg"][nm],
            }
            feats[nm] = f
        per_run_feat[tag] = feats
    valid_names = sorted(per_run_feat[det_tag].keys())
    # cross-solution GT-free spread: C1 (IRLS1) and final IRLS
    ref1 = runs[det_tag]["poses_by_round"]["IRLS1"]
    ref1_norm = {nm: {"c": ref1[nm]["c"], "R": ref1[nm]["R"]} for nm in valid_names}
    scale1 = scene_scales_044(ref1, nodes_by_comp)
    spread_c1, aligned_c1 = cross_solution_spread([runs[t]["poses_by_round"]["IRLS1"] for t in tags], ref1, nodes_by_comp, scale1)
    reff = runs[det_tag]["final_poses"]
    scale_f = scene_scales_044(reff, nodes_by_comp)
    spread_fin, aligned_fin = cross_solution_spread([runs[t]["final_poses"] for t in tags], reff, nodes_by_comp, scale_f)
    # per-camera aggregate
    per_cam = {}
    for nm in valid_names:
        agg = {}
        for k in DIAG_FEATURES:
            vals = [per_run_feat[t][nm][k] for t in tags]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "min": float(np.min(vals)),
                      "max": float(np.max(vals))}
        per_cam[nm] = {
            "component": int(runs[det_tag]["local_diag"]["comp0"]["IRLS1"][nm]["component"]) if nm in runs[det_tag]["local_diag"]["comp0"]["IRLS1"] else 1,
            "per_run": {t: per_run_feat[t][nm] for t in tags}, "mean": agg,
            "spread_c1": spread_c1[nm], "spread_final": spread_fin[nm],
            "gt_r1_mean_abs": float(np.mean([per_run_feat[t][nm]["gt_r1_abs"] for t in tags])),
            "gt_fin_mean_abs": float(np.mean([per_run_feat[t][nm]["gt_fin_abs"] for t in tags])),
            "gt_r1_mean_rot": float(np.mean([per_run_feat[t][nm]["gt_r1_rot"] for t in tags])),
        }
    # correlations across 19 cameras (GT-free features vs spread; GT only to validate)
    corr_features = [k for k in DIAG_FEATURES if not k.startswith("gt_")]
    corr = {}
    for k in corr_features:
        xs = [per_cam[nm]["mean"][k]["mean"] for nm in valid_names]
        corr[k] = {
            "vs_c1_spread_center_rel": {"pearson": _pearson(xs, [per_cam[nm]["spread_c1"]["center_spread_rel_rms"] for nm in valid_names]),
                                         "spearman": _spearman(xs, [per_cam[nm]["spread_c1"]["center_spread_rel_rms"] for nm in valid_names])},
            "vs_final_spread_center_rel": {"pearson": _pearson(xs, [per_cam[nm]["spread_final"]["center_spread_rel_rms"] for nm in valid_names]),
                                            "spearman": _spearman(xs, [per_cam[nm]["spread_final"]["center_spread_rel_rms"] for nm in valid_names])},
            "vs_gt_r1_abs": {"pearson": _pearson(xs, [per_cam[nm]["gt_r1_mean_abs"] for nm in valid_names]),
                             "spearman": _spearman(xs, [per_cam[nm]["gt_r1_mean_abs"] for nm in valid_names])},
            "vs_gt_fin_abs": {"pearson": _pearson(xs, [per_cam[nm]["gt_fin_mean_abs"] for nm in valid_names]),
                              "spearman": _spearman(xs, [per_cam[nm]["gt_fin_mean_abs"] for nm in valid_names])},
        }
    corr["spread_c1_center_rel_vs_gt_r1_abs"] = {
        "pearson": _pearson([per_cam[nm]["spread_c1"]["center_spread_rel_rms"] for nm in valid_names],
                            [per_cam[nm]["gt_r1_mean_abs"] for nm in valid_names]),
        "spearman": _spearman([per_cam[nm]["spread_c1"]["center_spread_rel_rms"] for nm in valid_names],
                              [per_cam[nm]["gt_r1_mean_abs"] for nm in valid_names])}
    # groups
    by_spread = sorted(valid_names, key=lambda nm: -per_cam[nm]["spread_c1"]["center_spread_rel_rms"])
    stable4 = sorted(valid_names, key=lambda nm: per_cam[nm]["spread_c1"]["center_spread_rel_rms"])[:4]
    worst_gt4 = sorted(valid_names, key=lambda nm: -per_cam[nm]["gt_r1_mean_abs"])[:4]
    best_gt4 = sorted(valid_names, key=lambda nm: per_cam[nm]["gt_r1_mean_abs"])[:4]
    worst4 = [nm for nm in KEY_WORST_CAMERAS if nm in per_cam]
    group_keys = ["obs", "n_tracks", "track_len_mean", "parallax_median_deg", "frac_parallax_ge5",
                  "baseline_median_rel_scene_radius", "baseline_over_depth_median", "pair_ge5",
                  "init_resid_rms", "s3_resid_median", "s3_resid_rms", "s3_frac_gt8", "s3_n_gt8",
                  "r1_weight_loss", "r1_n_downweighted", "r1_n_w_lt0p5", "r1_retained_weight_frac",
                  "r1_resid_median", "r1_resid_rms", "r1_frac_gt8", "fin_weight_loss", "fin_retained_weight_frac"]

    def group_summary(names):
        out = {"cameras": list(names), "n": len(names)}
        for k in group_keys:
            out[k] = float(np.mean([per_cam[nm]["mean"][k]["mean"] for nm in names]))
        out["spread_c1_center_rel_rms_pct"] = float(np.mean([per_cam[nm]["spread_c1"]["center_spread_rel_rms"] * 100 for nm in names]))
        out["spread_c1_center_rms_mm"] = float(np.mean([per_cam[nm]["spread_c1"]["center_spread_rms_m"] * 1000 for nm in names]))
        out["spread_c1_rot_rms_deg"] = float(np.mean([per_cam[nm]["spread_c1"]["rot_spread_rms_deg"] for nm in names]))
        out["spread_final_center_rel_rms_pct"] = float(np.mean([per_cam[nm]["spread_final"]["center_spread_rel_rms"] * 100 for nm in names]))
        out["spread_final_center_rms_mm"] = float(np.mean([per_cam[nm]["spread_final"]["center_spread_rms_m"] * 1000 for nm in names]))
        out["spread_final_rot_rms_deg"] = float(np.mean([per_cam[nm]["spread_final"]["rot_spread_rms_deg"] for nm in names]))
        out["gt_r1_mean_abs_mm"] = float(np.mean([per_cam[nm]["gt_r1_mean_abs"] * 1000 for nm in names]))
        out["gt_fin_mean_abs_mm"] = float(np.mean([per_cam[nm]["gt_fin_mean_abs"] * 1000 for nm in names]))
        out["gt_r1_mean_rot_deg"] = float(np.mean([per_cam[nm]["gt_r1_mean_rot"] for nm in names]))
        return out
    rest = [nm for nm in valid_names if nm not in worst4]
    groups = {"worst4_spread_key_cameras": group_summary(worst4), "stable4_lowest_spread": group_summary(stable4),
              "worst4_by_gt_error": group_summary(worst_gt4), "best4_by_gt_error": group_summary(best_gt4),
              "all_other_than_worst4": group_summary(rest), "all_19": group_summary(valid_names)}
    # seed202 (bad metric seed) vs good seeds 101/303
    good_tags = [t for t in tags if "seed101" in t or "seed303" in t]
    bad_tag = [t for t in tags if "seed202" in t][0]
    seed202 = {"good_seed_tags": good_tags, "bad_seed_tag": bad_tag, "per_camera": {}}
    deltas = []
    for nm in valid_names:
        fb = per_run_feat[bad_tag][nm]
        fg = {k: float(np.mean([per_run_feat[t][nm][k] for t in good_tags])) for k in DIAG_FEATURES}
        d = {f"delta_{k}": float(fb[k] - fg[k]) for k in
             ["gt_r1_abs", "gt_r1_rel", "gt_r1_rot", "gt_fin_abs", "gt_fin_rel", "gt_fin_rot", "obs", "n_tracks",
              "parallax_median_deg", "frac_parallax_ge5", "baseline_over_depth_median", "pair_ge5",
              "s3_resid_median", "s3_resid_rms", "s3_frac_gt8", "r1_weight_loss", "r1_n_downweighted",
              "r1_resid_rms", "fin_weight_loss", "fin_resid_rms"]}
        seed202["per_camera"][nm] = {"bad": {k: fb[k] for k in ["gt_r1_abs", "gt_r1_rel", "gt_r1_rot", "obs", "n_tracks",
                                                                "parallax_median_deg", "s3_resid_rms", "s3_frac_gt8",
                                                                "r1_weight_loss", "r1_n_downweighted"]},
                                      "good_seed_mean": {k: fg[k] for k in ["gt_r1_abs", "gt_r1_rel", "gt_r1_rot", "obs",
                                                                            "n_tracks", "parallax_median_deg", "s3_resid_rms",
                                                                            "s3_frac_gt8", "r1_weight_loss", "r1_n_downweighted"]},
                                      **d}
        deltas.append((nm, d))
    seed202["correlations_delta"] = {}
    for k in ["delta_obs", "delta_n_tracks", "delta_parallax_median_deg", "delta_frac_parallax_ge5",
              "delta_baseline_over_depth_median", "delta_pair_ge5", "delta_s3_resid_rms", "delta_s3_frac_gt8",
              "delta_r1_weight_loss", "delta_r1_n_downweighted"]:
        xs = [seed202["per_camera"][nm][k] for nm in valid_names]
        ys = [seed202["per_camera"][nm]["delta_gt_r1_abs"] for nm in valid_names]
        seed202["correlations_delta"][f"{k}_vs_delta_gt_r1_abs"] = {"pearson": _pearson(xs, ys), "spearman": _spearman(xs, ys)}
    seed202["top_delta_gt_abs"] = [{"image": nm, **{k: v for k, v in d.items() if k in ("delta_gt_r1_abs", "delta_gt_r1_rot", "delta_obs", "delta_s3_resid_rms", "delta_r1_weight_loss", "delta_n_tracks", "delta_parallax_median_deg")}}
                                   for nm, d in sorted(deltas, key=lambda kv: -kv[1]["delta_gt_r1_abs"])[:5]]
    seed202["total_obs_comp0_comp1"] = {
        t: [int(per_run_feat[t][nm]["obs"]) for nm in valid_names] for t in tags}
    # compact best/worst camera tables
    table = {}
    for nm in valid_names:
        pc = per_cam[nm]
        table[nm] = {
            "component": pc["component"],
            "spread_c1_center_rms_mm": pc["spread_c1"]["center_spread_rms_m"] * 1000,
            "spread_c1_center_rel_pct": pc["spread_c1"]["center_spread_rel_rms"] * 100,
            "spread_c1_rot_rms_deg": pc["spread_c1"]["rot_spread_rms_deg"],
            "spread_final_center_rms_mm": pc["spread_final"]["center_spread_rms_m"] * 1000,
            "spread_final_center_rel_pct": pc["spread_final"]["center_spread_rel_rms"] * 100,
            "spread_final_rot_rms_deg": pc["spread_final"]["rot_spread_rms_deg"],
            "gt_r1_mean_abs_mm": pc["gt_r1_mean_abs"] * 1000, "gt_fin_mean_abs_mm": pc["gt_fin_mean_abs"] * 1000,
            "gt_r1_mean_rot_deg": pc["gt_r1_mean_rot"],
            "mean": {k: pc["mean"][k]["mean"] for k in DIAG_FEATURES},
            "per_run_core": {t: {k: pc["per_run"][t][k] for k in
                                 ["obs", "parallax_median_deg", "frac_parallax_ge5", "baseline_over_depth_median", "pair_ge5",
                                  "init_resid_rms", "s3_resid_median", "s3_resid_rms", "s3_frac_gt8", "s3_n_gt8",
                                  "r1_weight_loss", "r1_n_downweighted", "r1_retained_weight_frac", "r1_resid_rms",
                                  "r1_frac_gt8", "fin_weight_loss", "fin_resid_rms", "fin_frac_gt8",
                                  "gt_r1_abs", "gt_r1_rel", "gt_r1_rot", "gt_fin_abs", "gt_fin_rel", "gt_fin_rot"]}
                             for t in tags},
        }
    summary_spread = {
        "c1_mean_center_rel_pct": float(np.mean([per_cam[nm]["spread_c1"]["center_spread_rel_rms"] * 100 for nm in valid_names])),
        "final_mean_center_rel_pct": float(np.mean([per_cam[nm]["spread_final"]["center_spread_rel_rms"] * 100 for nm in valid_names])),
        "c1_mean_rot_deg": float(np.mean([per_cam[nm]["spread_c1"]["rot_spread_rms_deg"] for nm in valid_names])),
        "final_mean_rot_deg": float(np.mean([per_cam[nm]["spread_final"]["rot_spread_rms_deg"] for nm in valid_names])),
        "without_ref_bias_note": "spread over det + 3 seeds aligned to det per component (GT-free)",
    }
    return {
        "tags": tags, "valid_names": valid_names, "per_camera_full": per_cam, "table": table,
        "correlations": corr, "groups": groups, "seed202_vs_good_seeds": seed202,
        "worst_spread_order": by_spread, "stable4_spread": stable4, "worst_gt4": worst_gt4, "best_gt4": best_gt4,
        "spread_summary": summary_spread,
    }


def log_diagnosis_044(diag):
    log("\n[DIAG] Per-camera GT-free features averaged over det + 3 seeds at IRLS-1 (baseline C1-equivalent)")
    hdr = "cam | obs | ntrk | len | par_med | par>=5% | base/depth | pair>=5 | initRMS | S3med | S3RMS | S3>8% | r1WLoss% | r1dw | r1Wfrac | r1RMS | finRMS | finWLoss% | spreadC1mm | spreadC1% | rotC1 | spreadFin% | GTabs_mm | GTfin_mm"
    log("  " + hdr)
    for nm in diag["worst_spread_order"]:
        t = diag["table"][nm]
        m = t["mean"]
        log(f"  {nm.replace('.png',''):<18} | {m['obs']:.0f} | {m['n_tracks']:.0f} | {m['track_len_mean']:.2f} | {m['parallax_median_deg']:.2f} | {m['frac_parallax_ge5']*100:.1f} | {m['baseline_over_depth_median']:.3f} | {m['pair_ge5']:.1f} | {m['init_resid_rms']:.2f} | {m['s3_resid_median']:.2f} | {m['s3_resid_rms']:.2f} | {m['s3_frac_gt8']*100:.2f} | {m['r1_weight_loss']*100:.3f} | {m['r1_n_downweighted']:.1f} | {m['r1_retained_weight_frac']:.4f} | {m['r1_resid_rms']:.2f} | {m['fin_resid_rms']:.2f} | {m['fin_weight_loss']*100:.3f} | {t['spread_c1_center_rms_mm']:.2f} | {t['spread_c1_center_rel_pct']:.3f} | {t['spread_c1_rot_rms_deg']:.3f} | {t['spread_final_center_rel_pct']:.3f} | {t['gt_r1_mean_abs_mm']:.1f} | {t['gt_fin_mean_abs_mm']:.1f}")
    log("\n[DIAG] Group summaries (worst4 spread cameras vs stable4 vs GT-worst4 vs rest):")
    for gname in ("worst4_spread_key_cameras", "stable4_lowest_spread", "worst4_by_gt_error", "best4_by_gt_error", "all_other_than_worst4"):
        g = diag["groups"][gname]
        log(f"  {gname}: cams={[c.replace('.png','') for c in g['cameras']]} | obs={g['obs']:.0f} tracks={g['n_tracks']:.0f} len={g['track_len_mean']:.2f} par_med={g['parallax_median_deg']:.2f} par>=5={g['frac_parallax_ge5']*100:.1f}% base/depth={g['baseline_over_depth_median']:.3f} pair>=5={g['pair_ge5']:.1f} | initRMS={g['init_resid_rms']:.2f} S3med={g['s3_resid_median']:.2f} S3RMS={g['s3_resid_rms']:.2f} S3>8={g['s3_frac_gt8']*100:.2f}% r1WLoss={g['r1_weight_loss']*100:.3f}% finWLoss={g['fin_weight_loss']*100:.3f}% | spreadC1={g['spread_c1_center_rel_rms_pct']:.3f}% ({g['spread_c1_center_rms_mm']:.2f}mm) rot={g['spread_c1_rot_rms_deg']:.3f}deg -> spreadFinal={g['spread_final_center_rel_rms_pct']:.3f}% ({g['spread_final_center_rms_mm']:.2f}mm) | GT r1={g['gt_r1_mean_abs_mm']:.1f}mm -> final={g['gt_fin_mean_abs_mm']:.1f}mm")
    log("\n[DIAG] Cross-camera correlations (19 cameras, means over 4 runs): feature vs C1 spread rel / final spread rel / GT r1 abs / GT final abs (Pearson, Spearman)")
    for k in ["obs", "n_tracks", "track_len_mean", "parallax_median_deg", "frac_parallax_ge5", "baseline_over_depth_median",
              "pair_ge5", "init_resid_rms", "s3_resid_median", "s3_resid_rms", "s3_frac_gt8", "r1_weight_loss",
              "r1_n_downweighted", "r1_resid_rms", "fin_weight_loss"]:
        c = diag["correlations"][k]
        log(f"  {k:<28}: vs spreadC1 P={c['vs_c1_spread_center_rel']['pearson']} S={c['vs_c1_spread_center_rel']['spearman']} | vs spreadFin P={c['vs_final_spread_center_rel']['pearson']} S={c['vs_final_spread_center_rel']['spearman']} | vs GT_r1 P={c['vs_gt_r1_abs']['pearson']} S={c['vs_gt_r1_abs']['spearman']} | vs GT_fin P={c['vs_gt_fin_abs']['pearson']} S={c['vs_gt_fin_abs']['spearman']}")
    log(f"  spreadC1_center_rel vs GT_r1_abs: {diag['correlations']['spread_c1_center_rel_vs_gt_r1_abs']}")
    s = diag["spread_summary"]
    log(f"  overall mean per-camera spread: C1 center rel={s['c1_mean_center_rel_pct']:.4f}% rot={s['c1_mean_rot_deg']:.4f}deg -> final IRLS center rel={s['final_mean_center_rel_pct']:.4f}% rot={s['final_mean_rot_deg']:.4f}deg")
    log("\n[DIAG] Bad seed (202) vs good seeds (101,303) mean per camera: top delta GT abs")
    for item in diag["seed202_vs_good_seeds"]["top_delta_gt_abs"]:
        log(f"  {item['image'].replace('.png',''):<18}: dGTabs={item['delta_gt_r1_abs']*1000:+.2f}mm dGTrot={item['delta_gt_r1_rot']:+.3f}deg dObs={item['delta_obs']:+.1f} dParallax={item['delta_parallax_median_deg']:+.2f} dS3RMS={item['delta_s3_resid_rms']:+.3f} dxWeightLoss={item['delta_r1_weight_loss']*100:+.3f}pp")
    for k, v in diag["seed202_vs_good_seeds"]["correlations_delta"].items():
        log(f"  {k}: pearson={v['pearson']} spearman={v['spearman']}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global M41, M40, M39, M38, M37, E33, E34, E35
    t_script0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    if os.path.isdir(TMP_DIR):
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    M41 = _load_module("exp044_ref_exp041", E41_PATH)
    M40 = M41.M40
    M39 = M40.M39
    M38 = M40.M38
    M37 = M40.M37
    E33 = M40.E33
    E34 = M40.E34
    E35 = M40.E35
    for mod in (M41, M40, M39, M38, M37, getattr(M37, "M", None)):
        if mod is not None and hasattr(mod, "TMP_DIR"):
            mod.TMP_DIR = TMP_DIR

    if os.environ.get("EXP044_SMOKE") == "1":
        print("[SMOKE] loading static data + pipeline ...", flush=True)
        base = M38.prepare_static()
        pipe = M38.run_pipeline_datasets(base)
        selected = {}
        for comp in pipe["comp_records"]:
            cid = comp["component_id"]
            sel, _ = M39.select_tracks_039(pipe["pools"][cid], "baseline_top2000", None, cid)
            selected[cid] = sel
        pinhole = M39.build_pinhole_context(base, pipe, selected)
        states = {}
        nodes_by_comp = {cid: pinhole[cid]["comp"]["nodes"] for cid in sorted(pinhole)}
        for cid in sorted(pinhole):
            pc = pinhole[cid]
            init = M39.make_init_state_jointR(pc)
            r0, _ = M38.compute_r0_exp037_code(pc, init, base["Kinfo"])
            ev = M40.eval_state_on_040(pc, init, r0, (4.0,), sqrt_w=None)
            d = camera_local_diag(pc, init, ev["err"], None, pc["comp"]["nodes"], init)
            nm0 = pc["comp"]["nodes"][0]
            print("[SMOKE] diag", nm0, sorted(d[nm0].keys()), "obs", d[nm0]["geometry"]["n_obs"],
                  "par_med", round(d[nm0]["geometry"]["parallax_median_deg"], 3), flush=True)
            ainfo, aw = compute_adaptive_mad_weights(pc, ev["err"], pc["comp"]["nodes"])
            tinfo, tw = M40.compute_cov_weights(pc, ev["err"], pc["comp"]["nodes"])
            tr = compute_weight_transition(aw, tw, ainfo, tinfo)
            print("[SMOKE] adaptive keys", sorted(ainfo.keys())[:8], "sigma", round(ainfo["sigma"], 4),
                  "thr", round(ainfo["thr_px"], 4), "guard", ainfo["n_guard_binding_images"],
                  "trans max|dw|", round(tr["max_abs_delta"], 4), flush=True)
            states[cid] = {"C": init["C"], "R": init["R"]}
        evs = M39.evaluate_states_039(base, pipe["scene_map"], states, nodes_by_comp, "smoke_pinhole", os.path.join(TMP_DIR, "smoke.csv"))
        sm = summarize_eval_044(evs)
        print("[SMOKE] eval summarize:", sm["score_percent"], sm["mAA_percent"], sm["clusterness_percent"],
              sm["abs_median_m"], sm["rel_rms"], sm["worst_center"]["image"], sorted(sm["per_image_center"].keys())[:2], flush=True)
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        print("[SMOKE] OK", flush=True)
        return

    if os.environ.get("EXP044_SMOKE") == "2":
        print("[SMOKE2] loading static data + pipeline ...", flush=True)
        base = M38.prepare_static()
        pipe = M38.run_pipeline_datasets(base)
        selected = {}
        for comp in pipe["comp_records"]:
            cid = comp["component_id"]
            sel, _ = M39.select_tracks_039(pipe["pools"][cid], "baseline_top2000", None, cid)
            selected[cid] = sel
        pinhole = M39.build_pinhole_context(base, pipe, selected)
        cid = 0
        pc = pinhole[cid]
        init = M39.make_init_state_jointR(pc)
        r0, _ = M38.compute_r0_exp037_code(pc, init, base["Kinfo"])
        rr = run_radial_044(M41.PRIMARY_CFG, pc, init, r0, pc["comp"]["nodes"], base["Kinfo"], mode="irls")
        info = rr["info"]
        print("[SMOKE2] comp0 mode=irls rounds", rr["round_names"], "stages", [(h["stage"], h["nfev"], h["status"], round(h["data_cost_after"], 4)) for h in info["stages"]],
              "final_stage", info["final_stage"], "status", info["final_stage_status"], "nfev", info["final_stage_nfev"],
              "ok", info["ok_ba_converged"], "strict", info["strict_converged_all_stages"], "cov", check_coverage_044(info)["coverage_ok"],
              "trans", [(t["after_round"], round(t["max_abs_delta"], 5), t["frac_changed_gt_1e-4"]) for t in info["weight_transitions"]],
              "post", None if info["post_final_transition"] is None else round(info["post_final_transition"]["max_abs_delta"], 5), flush=True)
        print("[SMOKE2] keys ok:", sorted(info.keys())[:10], "n_keys", len(info), "stages", len(info["stages"]), "jac", all(j["passed"] for j in info["jacobian_checks"]), flush=True)
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        print("[SMOKE2] OK", flush=True)
        return

    # pre-registration written before any real-data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)

    base_targets, base_paths, extra_paths = build_integrity_targets()
    snap_prot_before = snapshot_targets(base_paths)
    snap_all_before = snapshot_targets(base_paths + extra_paths)
    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-044: Unstable-camera local diagnostics + multi-round IRLS / adaptive robust soft reweighting (ETs)")
    log(f"started UTC: {started_utc} | prereg sha256={prereg_sha} | script sha256={script_sha_start}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2={cv2.getNumThreads()} CPU only")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-044", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start, "started_utc": started_utc,
                 "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
                 "pre_registration": PRE_REG, "seed_list": SEEDS,
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                 "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()}},
        "sanity": {}, "flow_reproduction": {}, "reference": {}, "runs": {}, "reproduction": {},
        "diagnosis": {}, "criteria": {}, "seed_summary": {}, "secondary": {}, "comparisons": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity (orientation / pycolmap radial formula / synthetic radial BA / pinhole equivalence)")
    t0 = time.perf_counter()
    unit_or = M37.orientation_unit_test_037()
    formula = M37.M.pycolmap_simple_radial_validation()
    syn_rad = M37.M.synthetic_radial_ba_sanity()
    equiv = M37.M.pinhole_model_equivalence_check()
    static_ok = bool(unit_or["passed"] and formula["passed"] and syn_rad["passed"] and equiv["passed"])
    res["sanity"] = {"orientation_h5_unit_test": unit_or, "simple_radial_pycolmap_validation": formula,
                     "synthetic_radial_ba_reuse": syn_rad, "radial_model_pinhole_equivalence_reuse": equiv,
                     "static_sanity_passed": static_ok}
    log(f"  orientation={unit_or['passed']} radial_formula={formula['passed']} max_diff={formula['max_abs_diff_px']:.2e}px | synthetic_radial_BA={syn_rad['passed']} | pinhole_equiv={equiv['passed']} -> static_ok={static_ok}")
    timings["static_sanity_s"] = float(time.perf_counter() - t0)

    # ---------------- 1. setup + flow reproduction ----------------
    log("\n[1] ETs data load + EXP-033 RA / EXP-034 TA / EXP-035 tracks pool reproduction")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    nodes_by_comp = {int(c["component_id"]): list(c["nodes"]) for c in pipe["comp_records"]}
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    log(f"  images={len(base['names'])} RA_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) TA_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} -> flow_ok={flow_repro_ok}")

    # stored EXP-041 C1 references
    res41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    stored_det = res41["runs"]["C1_v2_budget4800"]
    res["reference"]["exp041_C1_det"] = {
        "score": float(stored_det["metric"]["metric_score_percent"]),
        "mAA": float(stored_det["metric"]["breakdown"]["mAA_percent"]),
        "clusterness": float(stored_det["metric"]["breakdown"]["clusterness_percent"]),
        "A_over_52": [int(stored_det["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]), int(stored_det["metric"]["breakdown"]["mAA_denominator"])],
        "abs_med": float(stored_det["centers_eval"]["overall"]["abs_err"]["median"]),
        "abs_rms": float(stored_det["centers_eval"]["overall"]["abs_err_rms"]),
        "rel_med": float(stored_det["centers_eval"]["overall"]["rel_err_median"]),
        "rel_rms": float(stored_det["centers_eval"]["overall"]["rel_err_rms"]),
        "rot_med": float(stored_det["rotation_global_median_deg"]),
        "submission_file": stored_det["submission_file"], "submission_sha256": stored_det["submission_sha256"]}
    C1_SEEDS = {}
    for sd in SEEDS:
        rr = res41["runs"][f"seed_{sd}_C1"]
        C1_SEEDS[sd] = {
            "score": float(rr["metric"]["metric_score_percent"]),
            "mAA": float(rr["metric"]["breakdown"]["mAA_percent"]),
            "clusterness": float(rr["metric"]["breakdown"]["clusterness_percent"]),
            "A_over_52": [int(rr["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]), int(rr["metric"]["breakdown"]["mAA_denominator"])],
            "abs_med": float(rr["centers_eval"]["overall"]["abs_err"]["median"]),
            "abs_rms": float(rr["centers_eval"]["overall"]["abs_err_rms"]),
            "rel_med": float(rr["centers_eval"]["overall"]["rel_err_median"]),
            "rel_rms": float(rr["centers_eval"]["overall"]["rel_err_rms"]),
            "rot_med": float(rr["rotation_global_median_deg"]),
            "submission_file": rr["submission_file"], "submission_sha256": rr["submission_sha256"]}
    res["reference"]["exp041_C1_seeds"] = C1_SEEDS
    mean_score_chk = float(np.mean([C1_SEEDS[sd]["score"] for sd in SEEDS]))
    mean_maa_chk = float(np.mean([C1_SEEDS[sd]["mAA"] for sd in SEEDS]))
    mean_rel_chk = float(np.mean([C1_SEEDS[sd]["rel_rms"] for sd in SEEDS]))
    res["reference"]["exp041_C1_3mean_check"] = {
        "score": mean_score_chk, "mAA": mean_maa_chk, "rel_rms": mean_rel_chk,
        "abs_med": float(np.mean([C1_SEEDS[sd]["abs_med"] for sd in SEEDS])),
        "abs_rms": float(np.mean([C1_SEEDS[sd]["abs_rms"] for sd in SEEDS])),
        "rel_rms_pct": mean_rel_chk * 100.0,
        "matches_nominal": bool(abs(mean_score_chk - C1_3MEAN["score"]) < 1e-6 and abs(mean_maa_chk - C1_3MEAN["mAA"]) < 1e-6
                                and abs(mean_rel_chk - C1_3MEAN["rel_rms"]) < 1e-9)}
    log(f"  stored EXP-041 C1 det: score={C1_DET['score']:.4f} mAA={C1_DET['mAA']:.4f} relRMS={C1_DET['rel_rms']*100:.4f}% sha={stored_det['submission_sha256'][:16]}..")
    log(f"  stored EXP-041 C1 3-seed mean: score={mean_score_chk:.4f} mAA={mean_maa_chk:.4f} relRMS={mean_rel_chk*100:.4f}% (matches nominal={res['reference']['exp041_C1_3mean_check']['matches_nominal']})")

    # ---------------- 2. deterministic primary IRLS run ----------------
    log("\n[2] Deterministic primary IRLS run (IRLS-1 = exact C1 reproduction; up to 2 extra V2-weight recomputations)")
    det_rec = run_flow_044("det_IRLS", "deterministic_primary", "baseline_top2000", None, "irls",
                           "EXP-044_submission_det_IRLS.csv", base, pipe)
    res["runs"]["det_IRLS"] = det_rec
    log_run_044(det_rec)
    timings["run_det_IRLS_s"] = float(det_rec["timings_s"]["total_s"])
    det_repro = check_irls1_repro_044(det_rec, stored_det, os.path.join(EXP_DIR, stored_det["submission_file"]), "det_IRLS1_vs_EXP041_C1")
    res["reproduction"]["det_IRLS1"] = det_repro
    log(f"  [REPRO] det IRLS-1 vs EXP-041 C1: passed={det_repro['passed']} score={det_repro['now']['score']:.4f} ({det_repro['stored_expected']['score']:.4f}) relRMS={det_repro['now']['rel_rms']*100:.4f}% ({det_repro['stored_expected']['rel_rms']*100:.4f}%) sha={det_repro['now']['sha'][:16]}.. arch={det_repro['checks']['submission_sha']['archived_csv_sha'][:16]}..")
    for k, v in det_repro["checks"].items():
        if isinstance(v, dict) and "ok" in v and not v["ok"]:
            log(f"    MISMATCH {k}: {v}")
    write_json(OUT_JSON, res)

    # ---------------- 3. multi-seed replication of primary IRLS ----------------
    log("\n[3] Multi-seed replication of primary IRLS on seeds 101/202/303 (EXP-038 random rule)")
    seed_repros = {}
    for sd in SEEDS:
        tag = f"seed{sd}_IRLS"
        out_sub = f"EXP-044_submission_seed{sd}_IRLS.csv"
        rec = run_flow_044(tag, "seed_replication_primary", "random_uniform_multiview_2000", sd, "irls", out_sub, base, pipe)
        res["runs"][tag] = rec
        log_run_044(rec)
        timings[f"run_{tag}_s"] = float(rec["timings_s"]["total_s"])
        stored_seed = res41["runs"][f"seed_{sd}_C1"]
        sr = check_irls1_repro_044(rec, stored_seed, os.path.join(EXP_DIR, stored_seed["submission_file"]), f"seed{sd}_IRLS1_vs_EXP041_C1")
        seed_repros[sd] = sr
        res["reproduction"][f"seed{sd}_IRLS1"] = sr
        log(f"  [REPRO] seed{sd} IRLS-1 vs EXP-041 C1 seed{sd}: passed={sr['passed']} score={sr['now']['score']:.4f} relRMS={sr['now']['rel_rms']*100:.4f}% sha={sr['now']['sha'][:16]}.. arch={sr['checks']['submission_sha']['archived_csv_sha'][:16]}..")
        for k, v in sr["checks"].items():
            if isinstance(v, dict) and "ok" in v and not v["ok"]:
                log(f"    MISMATCH {k}: {v}")
        write_json(OUT_JSON, res)
    log(f"  timings so far: " + ", ".join(f"{k}={v:.2f}s" for k, v in timings.items()))

    # ---------------- 4. local diagnosis ----------------
    log("\n[4] Local diagnosis across deterministic + seeds (IRLS-1 baseline; GT labels eval-only)")
    t_diag0 = time.perf_counter()
    tags = ["det_IRLS", "seed101_IRLS", "seed202_IRLS", "seed303_IRLS"]
    diag = build_diagnosis_044(res["runs"], tags, nodes_by_comp)
    log_diagnosis_044(diag)
    res["diagnosis"] = diag
    timings["diagnosis_aggregation_s"] = float(time.perf_counter() - t_diag0)
    write_json(OUT_JSON, res)

    # ---------------- 5. criteria (primary) ----------------
    def run_gate(rec):
        b0, b1 = rec["ba"]["comp0"], rec["ba"]["comp1"]
        return {
            "comp0_final_strict_status2_noncap": bool(b0["final_stage_strict_status2_noncap"]),
            "comp1_final_strict_status2_noncap": bool(b1["final_stage_strict_status2_noncap"]),
            "comp0_ok_ba_converged": bool(b0["ok_ba_converged"]),
            "comp1_ok_ba_converged": bool(b1["ok_ba_converged"]),
            "comp0_all_stages_success": bool(b0["all_stages_success"]),
            "comp1_all_stages_success": bool(b1["all_stages_success"]),
            "comp0_any_stage_cap_hit": bool(b0["any_stage_cap_hit"]),
            "comp1_any_stage_cap_hit": bool(b1["any_stage_cap_hit"]),
            "final_nfev_cap": {"comp0": [int(b0["final_stage_nfev"]), int(b0["final_stage_max_nfev"])],
                               "comp1": [int(b1["final_stage_nfev"]), int(b1["final_stage_max_nfev"])]},
            "weighted_stages_nfev": {"comp0": b0["weighted_stages_nfev"], "comp1": b1["weighted_stages_nfev"]},
            "round_names": {"comp0": b0.get("round_names"), "comp1": b1.get("round_names")},
            "final_round_index": {"comp0": b0.get("final_round_index"), "comp1": b1.get("final_round_index")},
            "clusterness_100": bool(rec["final_eval_summary"]["clusterness_percent"] >= 100.0 - 1e-9),
            "coverage_ok_all": bool(rec["coverage_ok_all"]),
            "coverage_reasons": {ck: v["reasons"] for ck, v in rec["coverage_checks"].items()},
            "strict_final_both": bool(b0["final_stage_strict_status2_noncap"] and b1["final_stage_strict_status2_noncap"]),
            "all_stages_clean_both": bool(b0["all_stages_success"] and b1["all_stages_success"]
                                          and not b0["any_stage_cap_hit"] and not b1["any_stage_cap_hit"]),
            "ok_both": bool(b0["ok_ba_converged"] and b1["ok_ba_converged"]),
        }

    def jac_all_ok(rec):
        for ck in ("comp0", "comp1"):
            if not all(j.get("passed") for j in rec["ba"][ck].get("jacobian_checks", [])):
                return False
        return True

    core_runs = [det_rec] + [res["runs"][f"seed{sd}_IRLS"] for sd in SEEDS]
    core_jac_ok = all(jac_all_ok(r) for r in core_runs)
    all_seed_repro_ok = all(seed_repros[sd]["passed"] for sd in SEEDS)
    sanity_baseline_repro = bool(static_ok and flow_repro_ok and core_jac_ok and det_repro["passed"] and all_seed_repro_ok)

    det_sum = det_rec["final_eval_summary"]
    det_gate_d = run_gate(det_rec)
    det_ba_gate_ok = bool(det_gate_d["strict_final_both"] and det_gate_d["ok_both"] and det_gate_d["all_stages_clean_both"]
                          and det_gate_d["clusterness_100"] and det_gate_d["coverage_ok_all"])
    det_gate_ok = bool(sanity_baseline_repro and det_ba_gate_ok)
    seed_stats = {}
    seed_gates = {}
    for sd in SEEDS:
        rec = res["runs"][f"seed{sd}_IRLS"]
        s = rec["final_eval_summary"]
        g = run_gate(rec)
        seed_gates[sd] = g
        seed_stats[sd] = {
            "score_percent": s["score_percent"], "mAA_percent": s["mAA_percent"],
            "clusterness_percent": s["clusterness_percent"], "A_over_52": s["A_over_52"],
            "abs_median_m": s["abs_median_m"], "abs_rms_m": s["abs_rms_m"],
            "rel_median": s["rel_median"], "rel_rms": s["rel_rms"],
            "rot_median_deg": s["rotation_median_deg"], "rot_rms_deg": s["rotation_rms_deg"],
            "rotation_max_deg": s["rotation_max_deg"],
            "per_scene": s["per_scene"], "metric_per_gt_scene": s["metric_per_gt_scene"],
            "worst_center": s["worst_center"], "worst_rotation": s["worst_rotation"],
            "comp0_final_nfev": int(rec["ba"]["comp0"]["final_stage_nfev"]),
            "comp1_final_nfev": int(rec["ba"]["comp1"]["final_stage_nfev"]),
            "comp0_final_status": int(rec["ba"]["comp0"]["final_stage_status"]),
            "comp1_final_status": int(rec["ba"]["comp1"]["final_stage_status"]),
            "weighted_stages_nfev": g["weighted_stages_nfev"],
            "round_names": g["round_names"], "final_round_index": g["final_round_index"],
            "early_stop": {"comp0": bool(rec["ba"]["comp0"].get("early_stop_weights_stable")),
                           "comp1": bool(rec["ba"]["comp1"].get("early_stop_weights_stable"))},
            "weight_loss_fraction": [rec["ba"][f"comp{c}"]["reweights"][-1]["weight_loss_fraction"] for c in (0, 1)],
            "n_obs_over_thr": [rec["ba"][f"comp{c}"]["reweights"][-1]["n_obs_over_thr"] for c in (0, 1)],
            "min_retained_weight_frac": [rec["ba"][f"comp{c}"]["reweights"][-1]["min_retained_weight_frac_image"] for c in (0, 1)],
            "weighted_obs_rms_after_px": [rec["ba"][f"comp{c}"]["weighted_reproj_after"]["obs"]["rms_px"] for c in (0, 1)],
            "unweighted_obs_rms_after_px": [rec["ba"][f"comp{c}"]["reproj_after"]["obs"]["rms_px"] for c in (0, 1)],
            "k_range": [[float(rec["ba"][f"comp{c}"]["k_stats"]["min"]), float(rec["ba"][f"comp{c}"]["k_stats"]["max"])] for c in (0, 1)],
            "f_ratio_range": [[float(rec["ba"][f"comp{c}"]["f_ratio_stats"]["min"]), float(rec["ba"][f"comp{c}"]["f_ratio_stats"]["max"])] for c in (0, 1)],
            "submission_sha256": s["submission_sha256"], "total_s": rec["timings_s"]["total_s"],
            "gate": g,
        }
    # 3-seed summaries
    def _ms(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
                "min": float(np.min(vals)), "max": float(np.max(vals)), "values": [float(v) for v in vals]}
    seed_summary = {}
    for k in ("score_percent", "mAA_percent", "clusterness_percent", "abs_median_m", "abs_rms_m",
              "rel_median", "rel_rms", "rot_median_deg", "rot_rms_deg"):
        seed_summary[k] = _ms([seed_stats[sd][k] for sd in SEEDS])
    ref_abs_med_mean = float(np.mean([C1_SEEDS[sd]["abs_med"] for sd in SEEDS]))
    ref_abs_rms_mean = float(np.mean([C1_SEEDS[sd]["abs_rms"] for sd in SEEDS]))
    seed_summary["ref_c1_same_seeds"] = {
        "score_percent_mean": C1_3MEAN["score"], "mAA_percent_mean": C1_3MEAN["mAA"],
        "rel_rms_mean": C1_3MEAN["rel_rms"], "rel_rms_mean_pct": C1_3MEAN["rel_rms"] * 100.0,
        "abs_median_m_mean": ref_abs_med_mean, "abs_rms_m_mean": ref_abs_rms_mean,
        "per_seed": C1_SEEDS}
    seed_summary["abs_median_m"]["vs_ref_mean"] = seed_summary["abs_median_m"]["mean"] - ref_abs_med_mean
    seed_summary["rel_rms"]["vs_ref_mean"] = seed_summary["rel_rms"]["mean"] - C1_3MEAN["rel_rms"]
    seed_summary["score_percent"]["vs_ref_mean_pp"] = seed_summary["score_percent"]["mean"] - C1_3MEAN["score"]
    seed_summary["mAA_percent"]["vs_ref_mean_pp"] = seed_summary["mAA_percent"]["mean"] - C1_3MEAN["mAA"]
    mean_score = seed_summary["score_percent"]["mean"]
    mean_maa = seed_summary["mAA_percent"]["mean"]
    mean_rel = seed_summary["rel_rms"]["mean"]
    mean_absmed = seed_summary["abs_median_m"]["mean"]
    mean_absrms = seed_summary["abs_rms_m"]["mean"]
    seeds_strict_ok = all(seed_gates[sd]["strict_final_both"] and seed_gates[sd]["ok_both"] and seed_gates[sd]["all_stages_clean_both"]
                          and seed_gates[sd]["clusterness_100"] and seed_gates[sd]["coverage_ok_all"] for sd in SEEDS)

    det_strong_metric = bool(det_sum["score_percent"] > C1_DET["score"] + 1e-9 and det_sum["mAA_percent"] > C1_DET["mAA"] + 1e-9
                             and det_sum["rel_rms"] <= C1_DET["rel_rms"] + 1e-12)
    mean_strong_metric = bool(mean_score > C1_3MEAN["score"] + 1e-9 and mean_maa > C1_3MEAN["mAA"] + 1e-9
                              and mean_rel <= C1_3MEAN["rel_rms"] + 1e-12)
    strong_positive = bool(sanity_baseline_repro and det_gate_ok and seeds_strict_ok and det_gate_d["clusterness_100"]
                           and det_gate_d["coverage_ok_all"] and (det_strong_metric or mean_strong_metric))
    det_partial_metric = bool(det_sum["score_percent"] >= C1_DET["score"] - 1e-9 and det_sum["mAA_percent"] >= C1_DET["mAA"] - 1e-9
                              and det_sum["rel_rms"] < C1_DET["rel_rms"] - 1e-12)
    seeds_partial_improve = bool(seeds_strict_ok and (
        mean_score > C1_3MEAN["score"] + 1e-9 or mean_maa > C1_3MEAN["mAA"] + 1e-9
        or mean_rel < C1_3MEAN["rel_rms"] - 1e-12 or mean_absmed < ref_abs_med_mean - 1e-12
        or mean_absrms < ref_abs_rms_mean - 1e-12))
    partial_positive = bool(sanity_baseline_repro and det_gate_ok and not strong_positive
                            and (det_partial_metric or seeds_partial_improve))
    verdict = "positive_strong" if strong_positive else ("positive_partial" if partial_positive else "negative_or_partial")
    convergence_success = bool(sanity_baseline_repro and det_gate_ok and seeds_strict_ok)

    # best observed deterministic configuration (descriptive, post-hoc only)
    def config_rank(tag, label, round_idx=None):
        rec = res["runs"][tag]
        if round_idx is None:
            s = rec["final_eval_summary"]
            strict = run_gate(rec)["strict_final_both"] and run_gate(rec)["ok_both"]
            cov = rec["coverage_ok_all"]
        else:
            s = rec["rounds_eval"][round_idx]["summary"]
            strict = True
            cov = rec["coverage_ok_all"]
        return {"tag": tag, "label": label, "round_idx": round_idx, "score": s["score_percent"], "mAA": s["mAA_percent"],
                "rel_rms": s["rel_rms"], "abs_med": s["abs_median_m"], "abs_rms": s["abs_rms_m"],
                "strict_ok": bool(strict), "coverage_ok": bool(cov),
                "clusterness_100": bool(s["clusterness_percent"] >= 100 - 1e-9)}
    candidates_best = [config_rank("det_IRLS", "primary_IRLS_final")]
    for r_idx in sorted(det_rec["rounds_eval"].keys()):
        candidates_best.append(config_rank("det_IRLS", f"det_IRLS_round_{det_rec['rounds_eval'][r_idx]['round_name']}", r_idx))
    for sd in SEEDS:
        candidates_best.append(config_rank(f"seed{sd}_IRLS", f"seed{sd}_IRLS_final"))
    valid_best = [c for c in candidates_best if c["strict_ok"] and c["coverage_ok"] and c["clusterness_100"]]
    ranked_best = sorted(valid_best, key=lambda c: (-c["score"], -c["mAA"], c["rel_rms"], c["abs_med"]))
    primary_candidate = config_rank("det_IRLS", "primary_IRLS_final")
    primary_is_best = bool(ranked_best and ranked_best[0]["tag"] == "det_IRLS" and ranked_best[0]["round_idx"] is None)
    res["secondary"] = {"ran": False, "reason": "not yet evaluated"}
    res["criteria"] = {
        "sanity_baseline_repro": sanity_baseline_repro,
        "sanity_components": {"static_ok": static_ok, "flow_repro_ok": flow_repro_ok, "core_jacobian_fd_ok": core_jac_ok,
                              "det_IRLS1_repro_passed": det_repro["passed"],
                              "seeds_IRLS1_repro_passed": {str(sd): seed_repros[sd]["passed"] for sd in SEEDS}},
        "det_gate": {"passed": det_gate_ok, "ba_gate_ok": det_ba_gate_ok, **det_gate_d},
        "seed_gates": {str(sd): seed_gates[sd] for sd in SEEDS},
        "seeds_all_strict_ok": seeds_strict_ok,
        "det_primary": {"score_percent": det_sum["score_percent"], "mAA_percent": det_sum["mAA_percent"],
                        "clusterness_percent": det_sum["clusterness_percent"], "A_over_52": det_sum["A_over_52"],
                        "rel_rms": det_sum["rel_rms"], "rel_rms_pct": det_sum["rel_rms"] * 100.0,
                        "abs_median_m": det_sum["abs_median_m"], "abs_rms_m": det_sum["abs_rms_m"],
                        "rel_median": det_sum["rel_median"], "rot_median_deg": det_sum["rotation_median_deg"],
                        "rot_rms_deg": det_sum["rotation_rms_deg"],
                        "delta_score_pp_vs_C1": det_sum["score_percent"] - C1_DET["score"],
                        "delta_mAA_pp_vs_C1": det_sum["mAA_percent"] - C1_DET["mAA"],
                        "delta_relRMS_pp_vs_C1": (det_sum["rel_rms"] - C1_DET["rel_rms"]) * 100.0,
                        "delta_absMed_m_vs_C1": det_sum["abs_median_m"] - C1_DET["abs_med"],
                        "delta_absRMS_m_vs_C1": det_sum["abs_rms_m"] - C1_DET["abs_rms"]},
        "det_strong_metric": det_strong_metric, "mean_strong_metric": mean_strong_metric,
        "det_partial_metric": det_partial_metric, "seeds_partial_improve": seeds_partial_improve,
        "strong_positive": strong_positive, "partial_positive": partial_positive,
        "convergence_success": convergence_success,
        "overall_verdict": verdict,
        "primary_fixed_definition": "IRLS-3 (or earlier only if pre-registered max|dw|<1e-3 stability stop); never metric-selected",
        "best_observed_configuration": ranked_best[0] if ranked_best else None,
        "primary_is_best_observed": primary_is_best,
        "best_observed_note": "descriptive post-hoc ranking over evaluated complete configurations; does not replace primary criteria",
    }
    res["seed_summary"] = seed_summary
    log("\n[5] Multi-seed summary (primary IRLS final)")
    for sd in SEEDS:
        s = seed_stats[sd]
        log(f"  seed{sd}: score={s['score_percent']:.4f}% mAA={s['mAA_percent']:.4f}% cluster={s['clusterness_percent']:.1f}% A={s['A_over_52'][0]}/52 relRMS={s['rel_rms']*100:.4f}% absMed={s['abs_median_m']:.6f} absRMS={s['abs_rms_m']:.6f} rotMed={s['rot_median_deg']:.4f}deg | C1 ref score={C1_SEEDS[sd]['score']:.4f}% mAA={C1_SEEDS[sd]['mAA']:.4f}% relRMS={C1_SEEDS[sd]['rel_rms']*100:.4f}% | nfev={s['weighted_stages_nfev']} rounds={s['round_names']} early_stop={s['early_stop']} strict={s['gate']['strict_final_both']} ok={s['gate']['ok_both']} cov={s['gate']['coverage_ok_all']}")
    log(f"  3-seed mean: score={mean_score:.4f}+-{seed_summary['score_percent']['std']:.4f}% (C1 {C1_3MEAN['score']:.4f}%, d={mean_score-C1_3MEAN['score']:+.4f}pp) | mAA={mean_maa:.4f}+-{seed_summary['mAA_percent']['std']:.4f}% (C1 {C1_3MEAN['mAA']:.4f}%, d={mean_maa-C1_3MEAN['mAA']:+.4f}pp) | relRMS={mean_rel*100:.4f}+-{seed_summary['rel_rms']['std']*100:.4f}% (C1 {C1_3MEAN['rel_rms']*100:.4f}%, d={(mean_rel-C1_3MEAN['rel_rms'])*100:+.4f}pp) | absMed={mean_absmed:.6f} (C1 {ref_abs_med_mean:.6f}) absRMS={mean_absrms:.6f} (C1 {ref_abs_rms_mean:.6f})")
    log(f"  criteria: sanity_repro={sanity_baseline_repro} det_gate={det_gate_ok} seeds_strict_ok={seeds_strict_ok} det_strong_metric={det_strong_metric} mean_strong_metric={mean_strong_metric} det_partial_metric={det_partial_metric} seeds_partial_improve={seeds_partial_improve}")
    log(f"  VERDICT: strong_positive={strong_positive} partial_positive={partial_positive} convergence_success={convergence_success} overall={verdict}")
    write_json(OUT_JSON, res)

    # ---------------- 6. optional secondary deterministic adaptive-MAD variant ----------------
    elapsed_before_secondary = float(time.perf_counter() - t_script0)
    log(f"\n[6] Optional secondary deterministic variant A1_adaptive_mad (elapsed before={elapsed_before_secondary:.2f}s, gate <{SECONDARY_TIME_LIMIT_S:.0f}s)")
    if elapsed_before_secondary < SECONDARY_TIME_LIMIT_S:
        sec_rec = run_flow_044("det_adaptive_mad", "deterministic_secondary_adaptive_mad", "baseline_top2000", None, "adaptive",
                               "EXP-044_submission_det_adaptive_mad.csv", base, pipe)
        res["runs"]["det_adaptive_mad"] = sec_rec
        log_run_044(sec_rec)
        timings["run_det_adaptive_mad_s"] = float(sec_rec["timings_s"]["total_s"])
        sec_sum = sec_rec["final_eval_summary"]
        sec_gate = run_gate(sec_rec)
        sec_jac = jac_all_ok(sec_rec)
        res["secondary"] = {
            "ran": True, "tag": "det_adaptive_mad", "mode": "adaptive",
            "rule": "sigma=1.4826*MAD(r_S3), scale=2*sigma, thr=4*sigma, w=1/(1+((r-thr)/scale)^2) floor .02 + same guards; single weighted S4 cap4800",
            "adaptive_params": {ck: {k: res["runs"]["det_adaptive_mad"]["ba"][ck].get(k) for k in
                                     ("adaptive_median", "adaptive_mad", "adaptive_sigma", "adaptive_scale_px", "adaptive_threshold_px")}
                                for ck in ("comp0", "comp1")},
            "jacobian_fd_passed": sec_jac, "gate": sec_gate,
            "summary": {k: sec_sum[k] for k in ("score_percent", "mAA_percent", "clusterness_percent", "A_over_52",
                                                "abs_median_m", "abs_rms_m", "rel_median", "rel_rms",
                                                "rotation_median_deg", "rotation_rms_deg", "worst_center", "worst_rotation",
                                                "per_scene", "metric_per_gt_scene")},
            "delta_vs_C1_det": {"score_pp": sec_sum["score_percent"] - C1_DET["score"],
                                "mAA_pp": sec_sum["mAA_percent"] - C1_DET["mAA"],
                                "relRMS_pp": (sec_sum["rel_rms"] - C1_DET["rel_rms"]) * 100.0,
                                "absMed_m": sec_sum["abs_median_m"] - C1_DET["abs_med"],
                                "absRMS_m": sec_sum["abs_rms_m"] - C1_DET["abs_rms"]},
            "delta_vs_primary_det": {"score_pp": sec_sum["score_percent"] - det_sum["score_percent"],
                                    "mAA_pp": sec_sum["mAA_percent"] - det_sum["mAA_percent"],
                                    "relRMS_pp": (sec_sum["rel_rms"] - det_sum["rel_rms"]) * 100.0,
                                    "absMed_m": sec_sum["abs_median_m"] - det_sum["abs_median_m"],
                                    "absRMS_m": sec_sum["abs_rms_m"] - det_sum["abs_rms_m"]},
            "note": "exploratory deterministic secondary; does not replace primary criteria; single run, no seeds",
        }
        log(f"  [SECONDARY A1] score={sec_sum['score_percent']:.4f}% mAA={sec_sum['mAA_percent']:.4f}% relRMS={sec_sum['rel_rms']*100:.4f}% absMed={sec_sum['abs_median_m']:.6f} strict={sec_gate['strict_final_both']} ok={sec_gate['ok_both']} cov={sec_gate['coverage_ok_all']} jac={sec_jac}")
        # update best observed descriptive ranking
        candidates_best.append(config_rank("det_adaptive_mad", "secondary_A1_adaptive_mad_final"))
        valid_best = [c for c in candidates_best if c["strict_ok"] and c["coverage_ok"] and c["clusterness_100"]]
        ranked_best2 = sorted(valid_best, key=lambda c: (-c["score"], -c["mAA"], c["rel_rms"], c["abs_med"]))
        res["criteria"]["best_observed_configuration_all_runs"] = ranked_best2[0] if ranked_best2 else None
        res["criteria"]["secondary_does_not_replace_primary"] = True
    else:
        res["secondary"] = {"ran": False, "reason": f"skipped: elapsed {elapsed_before_secondary:.2f}s >= pre-registered {SECONDARY_TIME_LIMIT_S:.0f}s time gate"}
        log(f"  [SECONDARY A1] skipped by pre-registered time gate (elapsed {elapsed_before_secondary:.2f}s)")
    write_json(OUT_JSON, res)

    # ---------------- 7. summary CSV ----------------
    write_summary_csv_044(OUT_SUMMARY_CSV, res["runs"])
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)

    # comparisons bundle
    res["comparisons"] = {
        "exp037_primary_ref": {"score_percent": 51.42857142857143, "mAA_percent": 34.61538461538461, "relRMS_pct": 0.9416},
        "exp040_v2_stored_ref": {"score_percent": 57.5342, "mAA_percent": 40.3846, "relRMS_pct": 0.8718, "note": "comp1 cap 2400"},
        "exp041_C1_det_ref": res["reference"]["exp041_C1_det"],
        "exp041_C1_3seed_mean_ref": res["reference"]["exp041_C1_3mean_check"],
        "exp043_M2_S4_median_chordal_ref": {"score_percent": 55.5556, "mAA_percent": 38.4615, "relRMS_pct": 0.7844, "abs_median_m": 0.023866, "abs_rms_m": 0.032098},
        "exp043_oracle_per_camera_center_ref": {"score_percent": 63.1579, "mAA_percent": 46.1538, "relRMS_pct": 0.6700, "note": "GT oracle diagnostic only"},
        "colmap_pinhole_ref": COLMAP_PINHOLE_REF, "colmap_simple_radial_ref": COLMAP_RADIAL_REF,
        "primary_det": {"score_percent": det_sum["score_percent"], "mAA_percent": det_sum["mAA_percent"],
                        "clusterness_percent": det_sum["clusterness_percent"], "A_over_52": det_sum["A_over_52"],
                        "abs_median_m": det_sum["abs_median_m"], "abs_rms_m": det_sum["abs_rms_m"],
                        "rel_median": det_sum["rel_median"], "rel_rms": det_sum["rel_rms"],
                        "rot_median_deg": det_sum["rotation_median_deg"],
                        "delta_score_pp_vs_C1": det_sum["score_percent"] - C1_DET["score"],
                        "delta_mAA_pp_vs_C1": det_sum["mAA_percent"] - C1_DET["mAA"],
                        "delta_relRMS_pp_vs_C1": (det_sum["rel_rms"] - C1_DET["rel_rms"]) * 100.0,
                        "gap_to_colmap_simple_radial_score_pp": COLMAP_RADIAL_REF["score"] - det_sum["score_percent"],
                        "gap_to_colmap_simple_radial_mAA_pp": COLMAP_RADIAL_REF["mAA"] - det_sum["mAA_percent"]},
        "primary_3seed_mean": {"score_percent": mean_score, "mAA_percent": mean_maa, "rel_rms": mean_rel,
                               "abs_median_m": mean_absmed, "abs_rms_m": mean_absrms},
    }

    # ---------------- 8. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-044_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    timings["cleanup_s"] = float(time.perf_counter() - t_clean0)
    res["cleanup"] = cleanup

    snap_prot_after = snapshot_targets(base_paths)
    snap_all_after = snapshot_targets(base_paths + extra_paths)
    integrity_prot = compare_snapshots(snap_prot_before, snap_prot_after)
    integrity_all = compare_snapshots(snap_all_before, snap_all_after)
    res["integrity"] = {
        "protected_targets": base_targets,
        "extra_readonly_targets": [os.path.relpath(p, ROOT).replace("\\", "/") for p in extra_paths],
        "protected_snapshot_compare": integrity_prot, "all_targets_snapshot_compare": integrity_all,
        "note": "EXPERIMENT_LOG.md is appended manually after script finishes; script does not modify protected files.",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["ok"] = True

    log("\n[7] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(sanitize(res_summary))}")
    log(f"  cleanup: removed_files={len(cleanup['removed_files'])} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']} files={cleanup['removed_files']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033..043 artifacts and __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log("\n[8] Done. Results JSON: work/experiments/EXP-044_results.json")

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
