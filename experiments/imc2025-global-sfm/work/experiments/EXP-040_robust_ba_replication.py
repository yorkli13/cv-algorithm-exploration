#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-040: Coverage-aware robust outlier rejection / soft reweighting + convergence budget
on top of EXP-037 primary staged radial f+k BA (staged_fk_scaled_centered) for ETs.

Reuses read-only in-memory:
  - EXP-033 RA / EXP-034 TA / EXP-035 tracks + pinhole BA / EXP-036 radial model
  - EXP-037 StagedRadialBAModel (sqc, analytic sparse Jacobian)
  - EXP-038 static data / pipeline / random-univariate seed selection / stored seed results
  - EXP-039 track selection / variant flow / evaluation helpers (not modified)
Pure CPU (4 threads), no GPU, no Kaggle, no external weights, GT only for evaluation.

Variants (frozen before real-data computation in EXP-040_preregistration.json):
  V1_cov_reject_cap800      : EXP-039 B1-style hard rejection (>8px obs, tracks left <2 obs) with explicit
                              coverage guard (per image keep >=80% obs AND >=50 obs; guard records binding),
                              then S4 joint sqc BA cap 800 (same budget as EXP-039 B1 control).
  V2_cov_soft_reweight_budget: coverage-aware soft reweighting after S3 (no observation/track deletion):
                              w=1 for r<=8px, w=1/(1+((r-8)/4)^2) for r>8px, floor 0.02; per-image retained
                              weight >=80%; per track >=2 obs with w>=0.5; S4 weighted joint sqc BA cap 2400
                              (plus S3 cap 1500) on the original all-observation dataset.
  V3_cov_reject_budget      : (pre-registered expected primary) coverage-aware hard rejection as V1,
                              with staged budget S3 cap 1500 / S4 cap 2400 to ensure final-stage convergence.
Multi-seed replication (>=3 seeds 101/202/303, same random rule as EXP-038) of the deterministic
best converged coverage-aware variant, compared against stored EXP-038 baseline on the same seeds
and EXP-038 4-seed reference. No threshold tuning after results.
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
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import cv2
import h5py
import scipy
from scipy import sparse as sp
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
TMP_DIR = os.path.join(EXP_DIR, "EXP-040_tmp")
E39_PATH = os.path.join(EXP_DIR, "EXP-039_robust_track_ba.py")
E37_PATH = os.path.join(EXP_DIR, "EXP-037_staged_radial_ba.py")
E38_PATH = os.path.join(EXP_DIR, "EXP-038_ba_repeatability.py")
E37_JSON_PATH = os.path.join(EXP_DIR, "EXP-037_results.json")
E38_JSON_PATH = os.path.join(EXP_DIR, "EXP-038_results.json")
E39_JSON_PATH = os.path.join(EXP_DIR, "EXP-039_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-040_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-040_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-040_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-040_runs_summary.csv")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M39 = _load_module("exp039_ref_for_exp040", E39_PATH)
M38 = M39.M38
M37 = M39.M37
E33 = M39.E33
E34 = M39.E34
E35 = M39.E35
# Redirect imported modules' temp outputs to EXP-040_tmp
for mod in (M39, M38, M37, getattr(M37, "M", None)):
    if mod is not None and hasattr(mod, "TMP_DIR"):
        mod.TMP_DIR = TMP_DIR

# ---------------------------------------------------------------------------
# Fixed design constants (GT-free; frozen before clean run)
# ---------------------------------------------------------------------------
SEED = 20261222
TRACK_CAP = 2000
OUTLIER_THR_PX = 8.0            # 2 * soft_l1 f_scale (same anchor as EXP-039 B1)
OUTLIER_MIN_OBS_TRACK = 2       # tracks need >=2 observations under hard rejection
COV_KEEP_FRAC = 0.80            # per-image: keep >=80% observations (hard) / >=80% total weight (soft)
COV_MIN_OBS_IMAGE = 50          # per-image: always keep >=50 observations (hard)
REWEIGHT_SCALE_PX = 4.0         # smooth weight scale for r>8px: w=1/(1+((r-8)/4)^2)
REWEIGHT_W_FLOOR = 0.02         # strictly soft: no observation weight becomes zero
REWEIGHT_TRACK_MIN_ACTIVE = 2   # per-track: >=2 observations with weight >=0.5
REWEIGHT_TRACK_MIN_WEIGHT = 0.5

S3_CAP_BASE = 800
S4_CAP_V1 = 800
S3_CAP_BUDGET = 1500
S4_CAP_BUDGET = 2400
SEEDS = [101, 202, 303]

COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}

PRIMARY_CFG = {k: v for k, v in dict(M39.PRIMARY_CFG).items() if k != "out_sub"}
PIN_CFG = M39.PIN_CFG

VARIANTS = [
    {"tag": "V1_cov_reject_cap800", "short": "V1", "category": "coverage_aware_rejection_control",
     "robust_mode": "filter_cov", "s3_cap": S3_CAP_BASE, "s4_cap": S4_CAP_V1,
     "out_sub": "EXP-040_submission_V1_cov_reject_cap800.csv",
     "label": "V1: coverage-aware hard rejection (>8px obs, keep >=80% & >=50 obs/image, tracks >=2 obs) + S4 joint sqc BA cap 800"},
    {"tag": "V2_cov_soft_reweight_budget", "short": "V2", "category": "coverage_aware_soft_reweight",
     "robust_mode": "reweight_cov", "s3_cap": S3_CAP_BUDGET, "s4_cap": S4_CAP_BUDGET,
     "out_sub": "EXP-040_submission_V2_cov_soft_reweight_budget.csv",
     "label": "V2: coverage-aware soft reweighting (r>8px smooth weight, per-image weight >=80%, tracks >=2 active) + S4 weighted joint sqc BA cap 2400"},
    {"tag": "V3_cov_reject_budget", "short": "V3", "category": "coverage_aware_rejection_budget",
     "robust_mode": "filter_cov", "s3_cap": S3_CAP_BUDGET, "s4_cap": S4_CAP_BUDGET,
     "out_sub": "EXP-040_submission_V3_cov_reject_budget.csv",
     "label": "V3 (expected primary): coverage-aware hard rejection as V1 + staged budget S3 cap 1500 / S4 cap 2400"},
]

PRE_REG = {
    "experiment_id": "EXP-040",
    "title": "Coverage-aware robust outlier rejection / soft reweighting + convergence budget on EXP-037 primary sqc radial BA (ETs) + multi-seed replication",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4, "NUMEXPR_NUM_THREADS": 4,
                "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, metric "
                 "scoring and eval-only diagnostics. GT never participates in selection, outlier thresholds/weights/guards, BA variables/"
                 "residuals/loss/weights/bounds/initialization/stopping, scene labels or submission generation."),
    "development_note": ("Design informed by EXP-039 stored results and a GT-free residual probe on baseline S3 (deleted): per-image "
                         "outlier fractions >8px were 0.0-0.84% (comp0) and 0.0-1.97% (comp1), so an 80%/50-obs hard coverage guard is "
                         "expected to be non-binding on the deterministic subset and B1 itself did not delete any camera's coverage; "
                         "B1 instability across seeds is therefore hypothesized to be optimization/sensitivity to hard deletion rather than "
                         "coverage collapse. Threshold 8px=2*f_scale inherited from EXP-039; weight scale 4px=f_scale; no GT used for any choice."),
    "hypotheses": {
        "H1_V1_coverage_guard_control": ("Explicit per-image coverage guard on hard rejection keeps coverage intact; because actual outlier "
                                         "fractions are <2% per image on deterministic baseline, V1 should reproduce EXP-039 B1 deterministic "
                                         "result (55.56/38.46, relRMS 0.879%) but comp1 S4 cap 800 remains unconverged and seed metric gain "
                                         "was not reproducible in EXP-039."),
        "H2_V2_soft_reweight": ("Instead of hard deletion, smoothly downweight observations with residual >8px while preserving all images/"
                                "tracks and a coverage weight floor. Preserving constraints/coverage should stabilize metric across seeds and "
                                "retain part/all of the deterministic gain; if weighted S4 converges within budget, check metric/center."),
        "H3_V3_reject_plus_budget": ("Coverage-aware rejection with sufficient staged budget (S3 cap 1500, S4 cap 2400) should remove EXP-039 "
                                     "B1's cap failure (deterministic comp1 S4 needed 1860/2000 in EXP-039 posthoc) and preserve the deterministic "
                                     "+4.13pp metric / -6.9% relRMS improvement with true final-stage convergence. Multi-seed replication will "
                                     "test whether the metric gain is stable or was subset-specific."),
    },
    "fixed_design": {
        "reuse": "EXP-033..039 read-only in-memory modules; ETs featureout keypoints/matches; per variant recompute pinhole fixedR+jointR on that variant's selected tracks; sqc radial config identical to EXP-037 PRIMARY.",
        "primary_radial_config": PRIMARY_CFG,
        "stages_common": {"S1": ["intr", 60, "soft_l1", 4.0], "S2": ["pose", 150, "soft_l1", 4.0]},
        "variant_stages": {v["tag"]: {"S3_cap": v["s3_cap"], "S4_cap": v["s4_cap"], "robust_mode": v["robust_mode"]} for v in VARIANTS},
        "filter_cov_rule": {"thr_px": OUTLIER_THR_PX, "min_obs_per_track": OUTLIER_MIN_OBS_TRACK,
                            "per_image_keep_frac_min": COV_KEEP_FRAC, "per_image_min_obs": COV_MIN_OBS_IMAGE,
                            "rule": "candidate >8px obs; per image allow at most n_img - max(ceil(0.8*n_img),50) deletions (keep largest-residual candidates as dropped; restore smaller candidates if cap exceeded); then drop tracks left with <2 obs."},
        "soft_reweight_rule": {"thr_px": OUTLIER_THR_PX, "scale_px": REWEIGHT_SCALE_PX, "w_floor": REWEIGHT_W_FLOOR,
                               "per_image_retained_weight_frac_min": COV_KEEP_FRAC,
                               "per_track_min_active": REWEIGHT_TRACK_MIN_ACTIVE, "per_track_min_weight": REWEIGHT_TRACK_MIN_WEIGHT,
                               "formula": "w=1 if r<=8px else 1/(1+((r-8)/4)^2), floor 0.02; if per-image sum(w)/n_img<0.8 raise weights toward 1 to meet 0.8; per track raise lowest-residual weights to >=0.5 until >=2 active; residual rows scaled by sqrt(w), loss soft_l1 f_scale=4; weights frozen at S3 (single IRLS outer step); all 2000 tracks/obs retained."},
        "selection": "deterministic top-2000 baseline for V1/V2/V3 (same as EXP-037/039); multi-seed uses EXP-038 random_uniform_multiview_2000 rule with seeds 101/202/303.",
        "r0_sq": "EXP-037/038 compute_r0_sq code path at each run's pinhole jointR state (preconditioning scalar only; model unchanged).",
        "evaluation": "EXP-035..039 Umeyama center eval + third_party/metric.py via EXP-034 helpers (temporary filtered GT/threshold in EXP-040_tmp, cleaned); GT-free labels cluster0/cluster1/outliers.",
    },
    "criteria": {
        "sanity": "static sanity (orientation unit test, pycolmap SIMPLE_RADIAL formula, synthetic radial BA, pinhole equivalence) + RA/TA/tracks-pool reproduction + every run first-stage (and weighted-stage when present) analytic Jacobian FD passed.",
        "baseline_reproduction": "baseline_repro matches stored EXP-037 primary: nfev/status 94/474 status 2, cost 8563.931/10864.001, k/f diff <1e-7, four center metrics diff <1e-6, metric 51.4286/34.6154/100 diff <1e-6, submission sha256 identical.",
        "coverage_ok": "for both components: zero images with zero observations; hard-rejection per-image retained observations >=80% and >=50; soft-reweight per-image retained effective weight fraction >=80% and all images retained; all tracks preserved in V2; record min/median/max obs, pair coverage, per-image deletion/weight fraction.",
        "ba_converged": "for both components ok_ba_converged=True: final stage success=True, status in {1,2,3,4}, nfev<cap, finite, final stage objective cost decreases, final dataset effective fs4 cost decreases from pinhole jointR init, effective obs RMS and track RMS decrease on final dataset (weighted residual stats for V2; cleaned dataset for V1/V3), all depths >0, gauge/root/root-rotation errors <1e-7/1e-9/1e-9, |k|<=1, f/f0 in [0.5,1.5]. all_stages_success and intermediate cap hits reported separately.",
        "deterministic_positive": "sanity & baseline_reproduction & ba_converged & clusterness==100% & coverage_ok & (score > 51.4286% AND mAA > 34.6154%) & overall relRMS <= 0.9416% & per-GT-scene rel-median ratio <=1.25 vs reproduced baseline.",
        "best_variant_rule": "among V1,V2,V3 passing ba_converged & clusterness 100% & coverage_ok, pick highest score, then mAA, then lowest relRMS, then absMed; if none, same ranking over all V1/V2/V3. Multi-seed replication is run for this deterministic best variant (expected V3).",
        "multi_seed_positive": ("seeds 101/202/303 with EXP-038 random rule: all 3 seeds final stage converged (success, status in {1,2,3,4}, nfev<cap) for both components, clusterness 100%, coverage_ok; mean score > EXP-038 same-seed baseline mean (3 seeds 54.8031%) AND > EXP-038 4-seed mean (52.8670%); "
                                "mean mAA > same-seed mean (37.8205%) AND > 4-seed mean (36.0577%); mean relRMS <= same-seed mean (0.796894%) AND <= 4-seed mean (0.828672%); stability: at least 2/3 seeds have score >= same-seed baseline score and at least 2/3 seeds have relRMS <= same-seed baseline relRMS."),
        "overall": "positive iff sanity & baseline_reproduction & deterministic_positive on the deterministic best variant & multi_seed_positive on that variant. Otherwise negative with reasons; no threshold changes or post-hoc re-tuning.",
    },
    "resource_budget": {"cpu_threads": 4, "target_total_wall_s": [360, 480], "gpu": "none", "kaggle_submission": False, "seeds": SEEDS},
}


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


BASE_PROTECTED = [
    "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
    "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]


def build_extra_readonly():
    out = []
    pat = re.compile(r"^EXP-03[3-9]_")
    for fn in sorted(os.listdir(EXP_DIR)):
        p = os.path.join(EXP_DIR, fn)
        if os.path.isfile(p) and pat.match(fn):
            out.append("work/experiments/" + fn)
    out.append("work/experiments/__pycache__")
    return out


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
            "all_unchanged": bool(ka == kb and not changed)}


# ---------------------------------------------------------------------------
# Coverage statistics (GT-free)
# ---------------------------------------------------------------------------
def coverage_stats_040(nodes, obs_node, obs_point, n_tracks, sqrt_w=None):
    obs_node = np.asarray(obs_node, dtype=np.int64)
    obs_point = np.asarray(obs_point, dtype=np.int64)
    n = len(nodes)
    counts = [int(np.sum(obs_node == i)) for i in range(n)]
    per_obs = {nodes[i]: counts[i] for i in range(n)}
    w = None if sqrt_w is None else np.asarray(sqrt_w, dtype=np.float64) ** 2
    per_eff = None
    if w is not None:
        per_eff = {nodes[i]: float(w[obs_node == i].sum()) for i in range(n)}
    # image-pair track coverage
    order = np.argsort(obs_point, kind="stable")
    ps = obs_point[order]
    ns = obs_node[order]
    bounds = np.searchsorted(ps, np.arange(n_tracks + 1))
    pair_counts = defaultdict(int)
    for p in range(n_tracks):
        a, b = int(bounds[p]), int(bounds[p + 1])
        u = np.unique(ns[a:b])
        for i in range(len(u)):
            for j in range(i + 1, len(u)):
                pair_counts[(int(u[i]), int(u[j]))] += 1
    possible = n * (n - 1) // 2
    vals = list(pair_counts.values())
    zero_nodes = [nodes[i] for i in range(n) if counts[i] == 0]
    out = {
        "n_images": n, "n_obs": int(len(obs_node)), "n_tracks": int(n_tracks),
        "per_image_obs": per_obs, "zero_obs_images": zero_nodes, "n_zero_obs_images": len(zero_nodes),
        "min_obs_image": int(min(counts)), "median_obs_image": float(np.median(counts)), "max_obs_image": int(max(counts)),
        "pair_possible": int(possible), "pair_covered": int(len(pair_counts)), "pairs_lt5": int(sum(1 for v in vals if v < 5)),
        "pair_counts": {f"{nodes[a]}|{nodes[b]}": int(c) for (a, b), c in sorted(pair_counts.items())},
    }
    if per_eff is not None:
        ev = list(per_eff.values())
        frac = {nodes[i]: float(per_eff[nodes[i]] / counts[i]) if counts[i] > 0 else 0.0 for i in range(n)}
        out["per_image_effective_weight_sum"] = per_eff
        out["per_image_retained_weight_frac"] = frac
        out["min_effective_weight_image"] = float(min(ev))
        out["min_retained_weight_frac_image"] = float(min(frac.values()))
    return out


# ---------------------------------------------------------------------------
# Coverage-aware hard rejection
# ---------------------------------------------------------------------------
def apply_obs_filter_cov(pc, state, err, thr_px, min_obs, kps, Kinfo, nodes,
                         keep_frac=COV_KEEP_FRAC, min_obs_per_image=COV_MIN_OBS_IMAGE):
    comp = pc["comp"]
    sel = pc["sel"]
    obs = pc["obs"]
    obs_point = obs[0]
    obs_node = obs[1]
    P = len(sel)
    m = int(len(err))
    err = np.asarray(err, dtype=np.float64)
    keep_obs = err <= thr_px
    n_nodes = len(nodes)
    counts_before = np.bincount(obs_node, minlength=n_nodes)
    cand_per_node = np.array([int(np.sum((obs_node == i) & (err > thr_px))) for i in range(n_nodes)], dtype=np.int64)
    guard_limited_per_node = np.zeros(n_nodes, dtype=np.int64)
    allow_drop_per_node = np.zeros(n_nodes, dtype=np.int64)
    guard_bind = []
    for ci in range(n_nodes):
        n_img = int(counts_before[ci])
        max_drop = max(0, n_img - max(int(math.ceil(keep_frac * n_img)), int(min_obs_per_image)))
        allow_drop_per_node[ci] = max_drop
        idx = np.where(obs_node == ci)[0]
        cand = idx[err[idx] > thr_px]
        if cand.size > max_drop:
            # keep largest-residual candidates as dropped; restore smaller candidates
            order = cand[np.argsort(-err[cand], kind="stable")]
            restore = order[max_drop:]
            keep_obs[restore] = True
            guard_limited_per_node[ci] = int(cand.size - max_drop)
            guard_bind.append(nodes[ci])
    # drop tracks left with < min_obs observations
    lens = np.array([len(tr["members"]) for tr in sel], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    new_sel = []
    keep_track_idx = []
    track_rem = np.zeros(P, dtype=np.int64)
    for p, tr in enumerate(sel):
        a, b = int(offs[p]), int(offs[p + 1])
        loc = keep_obs[a:b]
        rem = int(loc.sum())
        track_rem[p] = rem
        if rem >= min_obs:
            new_members = [(im, int(kpi)) for (im, kpi), kp in zip(tr["members"], loc) if kp]
            ntr = dict(tr)
            ntr["length_orig"] = int(tr.get("length_orig", tr["length"]))
            ntr["length"] = int(len(new_members))
            ntr["members"] = new_members
            new_sel.append(ntr)
            keep_track_idx.append(p)
    keep_track_idx = np.asarray(keep_track_idx, dtype=np.int64)
    tr_keep = track_rem >= min_obs
    keep_obs2 = keep_obs & tr_keep[obs_point]
    new_obs = E35.build_obs_arrays(comp, new_sel, kps, Kinfo)
    old_to_new = np.full(P, -1, dtype=np.int64)
    old_to_new[keep_track_idx] = np.arange(len(keep_track_idx), dtype=np.int64)
    checks = {
        "n_obs_equal": bool(len(new_obs[0]) == int(keep_obs2.sum())),
        "obs_px_equal": bool(np.array_equal(new_obs[2], obs[2][keep_obs2])),
        "obs_node_equal": bool(np.array_equal(new_obs[1], obs[1][keep_obs2])),
        "obs_point_remap_equal": bool(np.array_equal(new_obs[0], old_to_new[obs_point[keep_obs2]])),
    }
    if not all(checks.values()):
        raise RuntimeError(f"observation filter consistency check failed: {checks}")
    dropped_err = err[~keep_obs2]
    kept_err = err[keep_obs2]
    dropped_per_track = np.bincount(obs_point[~keep_obs], minlength=P)
    counts_dropped = np.bincount(obs_node[~keep_obs2], minlength=n_nodes)
    counts_after = counts_before - counts_dropped
    dropped_per_node = counts_dropped
    per_image = {}
    for i, nm in enumerate(nodes):
        n_b = int(counts_before[i]); n_a = int(counts_after[i]); n_d = int(dropped_per_node[i])
        per_image[nm] = {"n_obs_before": n_b, "n_obs_after": n_a,
                         "candidates_gt_thr": int(cand_per_node[i]),
                         "max_allowed_drops": int(allow_drop_per_node[i]),
                         "guard_limited": int(guard_limited_per_node[i]),
                         "dropped_total": n_d,
                         "retained_frac": float(n_a / n_b) if n_b > 0 else 1.0,
                         "dropped_frac": float(n_d / n_b) if n_b > 0 else 0.0}
    n_dropped = int((~keep_obs2).sum())
    info = {
        "after_stage": None, "thr_px": float(thr_px), "min_obs_per_track": int(min_obs),
        "per_image_keep_frac_min": float(keep_frac), "per_image_min_obs": int(min_obs_per_image),
        "n_obs_before": m, "n_obs_after": int(keep_obs2.sum()),
        "n_obs_dropped_total": n_dropped,
        "n_obs_dropped_over_thr": int(((err > thr_px) & (~keep_obs2)).sum()),
        "n_obs_candidates_over_thr_before_guard": int(np.sum(err > thr_px)),
        "n_obs_guard_protected": int(guard_limited_per_node.sum()),
        "n_obs_dropped_with_short_tracks": int((keep_obs & (~keep_obs2)).sum()),
        "frac_obs_dropped": float(n_dropped / m) if m else 0.0,
        "n_tracks_before": int(P), "n_tracks_after": int(len(new_sel)),
        "n_tracks_dropped_lt_min_obs": int(P - len(new_sel)),
        "n_tracks_with_any_obs_over_thr": int((dropped_per_track > 0).sum()),
        "max_dropped_obs_in_one_track": int(dropped_per_track.max()) if P else 0,
        "guard_binding_images": guard_bind, "n_guard_binding_images": len(guard_bind),
        "per_image": per_image,
        "min_retained_obs_image": int(counts_after.min()),
        "min_retained_frac_image": float(min(counts_after[i] / counts_before[i] for i in range(n_nodes) if counts_before[i] > 0)),
        "max_dropped_frac_image": float(max(dropped_per_node[i] / counts_before[i] for i in range(n_nodes) if counts_before[i] > 0)),
        "dropped_obs_residual_px": E33.stats(dropped_err.tolist()) if dropped_err.size else {"n": 0},
        "kept_obs_residual_px": E33.stats(kept_err.tolist()) if kept_err.size else {"n": 0},
        "consistency_checks": checks,
        "coverage_after": coverage_stats_040(nodes, new_obs[1], new_obs[0], len(new_sel)),
        "coverage_before": coverage_stats_040(nodes, obs[1], obs[0], P),
    }
    new_pc = dict(pc)
    new_pc["sel"] = new_sel
    new_pc["obs"] = new_obs
    new_state = {"C": state["C"].copy(), "R": state["R"].copy(), "X": state["X"][keep_track_idx].copy(),
                 "k": state["k"].copy(), "f": state["f"].copy()}
    return new_pc, new_state, info, keep_track_idx


# ---------------------------------------------------------------------------
# Coverage-aware soft reweighting
# ---------------------------------------------------------------------------
def compute_cov_weights(pc, err, nodes, thr_px=OUTLIER_THR_PX, scale_px=REWEIGHT_SCALE_PX,
                        keep_frac=COV_KEEP_FRAC, w_floor=REWEIGHT_W_FLOOR,
                        track_min_active=REWEIGHT_TRACK_MIN_ACTIVE, track_min_weight=REWEIGHT_TRACK_MIN_WEIGHT):
    obs = pc["obs"]
    obs_point, obs_node = obs[0], obs[1]
    sel = pc["sel"]
    P = len(sel)
    m = int(len(err))
    err = np.asarray(err, dtype=np.float64)
    n_nodes = len(nodes)
    over = err > thr_px
    w_raw = np.ones(m, dtype=np.float64)
    w_raw[over] = 1.0 / (1.0 + ((err[over] - thr_px) / scale_px) ** 2)
    w_raw = np.maximum(w_raw, w_floor)
    w = w_raw.copy()
    counts = np.bincount(obs_node, minlength=n_nodes)
    per_image_raw = {nodes[i]: float(w[obs_node == i].sum()) for i in range(n_nodes)}
    per_image_raw_frac = {nodes[i]: float(per_image_raw[nodes[i]] / counts[i]) if counts[i] > 0 else 1.0 for i in range(n_nodes)}
    guard_bind = []
    for ci in range(n_nodes):
        idx = np.where(obs_node == ci)[0]
        n_img = len(idx)
        if n_img == 0:
            continue
        sw = float(w[idx].sum())
        if sw / n_img < keep_frac:
            # raise outlier weights toward 1 so retained weight fraction equals keep_frac
            loss = 1.0 - w[idx]
            target_loss = (1.0 - keep_frac) * n_img
            cur_loss = float(loss.sum())
            if cur_loss > 0:
                alpha = target_loss / cur_loss
                w[idx] = 1.0 - alpha * (1.0 - w[idx])
            w[idx] = np.maximum(w[idx], w_floor)
            guard_bind.append(nodes[ci])
    # per-track minimum active observations (weight >= track_min_weight)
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
    per_image_eff_obs = per_image_final
    per_image_frac = {nodes[i]: float(per_image_final[nodes[i]] / counts[i]) if counts[i] > 0 else 1.0 for i in range(n_nodes)}
    per_track_active = np.zeros(P, dtype=np.int64)
    for p in range(P):
        a, b = int(offs[p]), int(offs[p + 1])
        per_track_active[p] = int(np.sum(w[a:b] >= track_min_weight))
    info = {
        "after_stage": None, "thr_px": float(thr_px), "scale_px": float(scale_px), "w_floor": float(w_floor),
        "per_image_keep_frac_min": float(keep_frac), "per_track_min_active": int(track_min_active),
        "per_track_min_weight": float(track_min_weight),
        "n_obs": m, "n_obs_over_thr": int(over.sum()), "frac_obs_over_thr": float(over.mean()) if m else 0.0,
        "n_obs_removed": 0, "n_tracks_before": int(P), "n_tracks_after": int(P),
        "n_obs_weight_lt_0p5": int(np.sum(w < 0.5)), "n_obs_weight_lt_0p1": int(np.sum(w < 0.1)),
        "n_obs_weight_ge_0p999": int(np.sum(w >= 0.999)),
        "weight_stats": E33.stats(w.tolist()),
        "weight_loss_fraction": float(1.0 - w.mean()),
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
        "coverage_after": coverage_stats_040(nodes, obs[1], obs[0], P, sqrt_w=np.sqrt(w)),
    }
    return info, w


# ---------------------------------------------------------------------------
# Weighted radial model (row scaling by sqrt(w); subclass, read-only reuse)
# ---------------------------------------------------------------------------
class WeightedRadialModel(M37.StagedRadialBAModel):
    def __init__(self, *args, obs_sqrt_w=None, **kwargs):
        super().__init__(*args, **kwargs)
        sw = np.ones(self.m, dtype=np.float64) if obs_sqrt_w is None else np.asarray(obs_sqrt_w, dtype=np.float64).reshape(-1)
        if sw.size != self.m:
            raise ValueError("obs_sqrt_w size mismatch")
        self.obs_sqrt_w = sw
        self._row_w = np.repeat(sw, 2)

    def residual(self, x):
        r = super().residual(x)
        out = r.copy()
        out[:2 * self.m] *= self._row_w
        return out

    def jacobian(self, x):
        J = super().jacobian(x)
        if np.allclose(self._row_w, 1.0):
            return J
        D = sp.diags(self._row_w, format="csr")
        Jd = D @ J[:2 * self.m]
        if J.shape[0] > 2 * self.m:
            return sp.vstack([Jd, J[2 * self.m:]], format="csr").tocsr()
        return Jd.tocsr()


def build_model_040(cfg, state, pc, obs_arrays, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=None):
    obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy = obs_arrays
    kw = dict(joint=True, k_mode=cfg["k_mode"], f_mode=cfg["f_mode"], param_mode=cfg["param_mode"],
              gauge_fixed=gauge_fixed, reg_w_k=cfg.get("reg_w_k", 0.0), reg_w_s=cfg.get("reg_w_s", 0.0), r0_sq=r0_sq)
    if sqrt_w is None:
        return M37.StagedRadialBAModel(state["C"], state["R"], root_idx, obs_point, obs_node, obs_px,
                                       obs_f, obs_cx, obs_cy, f_nodes, **kw)
    return WeightedRadialModel(state["C"], state["R"], root_idx, obs_point, obs_node, obs_px,
                               obs_f, obs_cx, obs_cy, f_nodes, obs_sqrt_w=sqrt_w, **kw)


def eval_state_on_040(pc, state, r0_sq, f_scales=(4.0,), sqrt_w=None):
    comp = pc["comp"]
    m = build_model_040(PRIMARY_CFG, state, pc, pc["obs"], pc["f_nodes"], comp["root_idx"], pc["gauge_fixed"], r0_sq, sqrt_w=sqrt_w)
    x = m.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err, z = m.obs_errors_px(x)
    r_unw = M37.StagedRadialBAModel.data_residual(m, x)
    stats = E35.reproj_stats(err, pc["obs"][0], state["X"].shape[0])
    costs = {f"{float(fs):g}": float(E33.robust_cost_soft_l1(r_unw, fs)) for fs in f_scales}
    return {"err": err, "z": z, "stats": stats, "costs": costs}


# ---------------------------------------------------------------------------
# Radial BA runner (S1/S2/S3 + optional filter/reweight + S4)
# ---------------------------------------------------------------------------
def make_stages_040(s3_cap, s4_cap, after_action=None, s4_name="S4_joint_all_post_robust"):
    stages = [
        {"name": "S1_intrinsics_only", "active": "intr", "cap": 60, "loss": "soft_l1", "f_scale": 4.0},
        {"name": "S2_pose_points_fixed_intrinsics", "active": "pose", "cap": 150, "loss": "soft_l1", "f_scale": 4.0},
        {"name": "S3_joint_all", "active": "all", "cap": int(s3_cap), "loss": "soft_l1", "f_scale": 4.0},
    ]
    if after_action:
        stages[2]["after_action"] = after_action
    stages.append({"name": s4_name, "active": "all", "cap": int(s4_cap), "loss": "soft_l1", "f_scale": 4.0})
    return stages


def run_radial_variant_040(cfg, pc, init_state, r0_sq, nodes, Kinfo, stages, robust_mode=None, kps=None):
    t_var0 = time.perf_counter()
    comp = pc["comp"]
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    root = int(root_idx)
    orig_pc = pc
    cur_pc = pc
    state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in init_state.items()}
    weights = None
    history = []
    filter_infos = []
    reweight_infos = []
    jac_checks = []
    jac_first = None
    X_before_filter = None
    keep_track_idx = None
    ev_init_orig_pin = eval_state_on_040(orig_pc, init_state, 0.0, (4.0,), sqrt_w=None)
    cov_before = {f"comp{comp['component_id']}": coverage_stats_040(nodes, orig_pc["obs"][1], orig_pc["obs"][0], len(orig_pc["sel"]))}

    for stg in stages:
        obs = cur_pc["obs"]
        obs_point = obs[0]
        sqrt_w = None if weights is None else np.sqrt(weights)
        is_weighted = sqrt_w is not None
        model = build_model_040(cfg, state, cur_pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w)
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
        jac_checks.append({"stage": stg["name"], "weighted": bool(is_weighted), **jac_this})
        if jac_first is None:
            jac_first = jac_this
        fs = float(stg["f_scale"])
        loss = stg["loss"]
        r_eff0 = model.residual(x_base)
        cost_obj0 = float(E33.robust_cost_soft_l1(r_eff0, fs))
        cost_obj0_fs4 = float(E33.robust_cost_soft_l1(r_eff0, 4.0))
        ru0 = M37.StagedRadialBAModel.data_residual(model, x_base)
        cost_unw0_fs4 = float(E33.robust_cost_soft_l1(ru0, 4.0))
        err0, z0 = model.obs_errors_px(x_base)
        stats0 = E35.reproj_stats(err0, obs_point, state["X"].shape[0])
        if is_weighted:
            statsw0 = E35.reproj_stats(err0 * sqrt_w, obs_point, state["X"].shape[0])
        else:
            statsw0 = stats0
        x_new, rinfo = M37.solve_subset(model, x_base, active, int(stg["cap"]), loss, fs)
        r_eff1 = model.residual(x_new)
        cost_obj1 = float(E33.robust_cost_soft_l1(r_eff1, fs))
        cost_obj1_fs4 = float(E33.robust_cost_soft_l1(r_eff1, 4.0))
        ru1 = M37.StagedRadialBAModel.data_residual(model, x_new)
        cost_unw1_fs4 = float(E33.robust_cost_soft_l1(ru1, 4.0))
        err1, z1 = model.obs_errors_px(x_new)
        stats1 = E35.reproj_stats(err1, obs_point, state["X"].shape[0])
        if is_weighted:
            statsw1 = E35.reproj_stats(err1 * sqrt_w, obs_point, state["X"].shape[0])
        else:
            statsw1 = stats1
        C, X, R_cur, delta, k_vec, f_vec, s_vec = model.unpack(x_new)
        R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
        state = {"C": C, "R": R_fin, "X": X, "k": k_vec, "f": f_vec}
        g, a, gval = gauge_fixed
        rec = {
            "stage": stg["name"], "active": akind, "n_active": int(active.size), "max_nfev": int(stg["cap"]),
            "loss": loss, "f_scale_px": fs, "weighted": bool(is_weighted),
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
            "weighted_obs_median_before_px": float(statsw0["obs"]["median_px"]), "weighted_obs_median_after_px": float(statsw1["obs"]["median_px"]),
            "weighted_obs_rms_before_px": float(statsw0["obs"]["rms_px"]), "weighted_obs_rms_after_px": float(statsw1["obs"]["rms_px"]),
            "weighted_track_rms_before_px": float(statsw0["track_rms"]["rms_px"]), "weighted_track_rms_after_px": float(statsw1["track_rms"]["rms_px"]),
            "min_depth_after": float(np.min(z1)), "all_depths_positive_after": bool(np.all(z1 > 1e-9)),
            "k_min": float(np.min(k_vec)), "k_max": float(np.max(k_vec)), "k_max_abs": float(np.max(np.abs(k_vec))),
            "f_ratio_min": float(np.min(f_vec / f_nodes)), "f_ratio_max": float(np.max(f_vec / f_nodes)),
            "gauge_coord_abs_err": float(abs(C[g, a] - gval)),
            "root_center_max_abs": float(np.max(np.abs(C[root]))),
            "root_rotation_change_deg": float(E33.geodesic_deg(R_fin[root].T @ model.R0[root])),
            "jacobian_check": (jac_first if stg["name"] == stages[0]["name"] else None),
            "jacobian_check_this_stage": jac_this,
        }
        history.append(rec)
        act = stg.get("after_action")
        if act == "filter_cov":
            X_before_filter = state["X"].copy()
            new_pc, new_state, finfo, kti = apply_obs_filter_cov(cur_pc, state, err1, OUTLIER_THR_PX,
                                                                 OUTLIER_MIN_OBS_TRACK, kps, Kinfo, nodes)
            finfo["after_stage"] = stg["name"]
            finfo["rule"] = ("coverage-aware hard rejection: candidates residual>8px; per image keep >=80% & >=50 obs; "
                             "drop tracks left with <2 obs; keep 3D points/poses/intrinsics")
            filter_infos.append(finfo)
            cur_pc = new_pc
            state = new_state
            keep_track_idx = kti
            cov_before = {f"comp{comp['component_id']}": finfo["coverage_before"]}
        elif act == "reweight_cov":
            winfo, w_new = compute_cov_weights(cur_pc, err1, nodes)
            winfo["after_stage"] = stg["name"]
            winfo["rule"] = ("coverage-aware soft reweighting: w=1 for r<=8px, 1/(1+((r-8)/4)^2) for r>8px, floor 0.02; "
                             "per-image retained weight >=80%; per-track >=2 obs weight>=0.5; row scaling sqrt(w); no obs/track deletion")
            reweight_infos.append(winfo)
            weights = w_new
            cov_before = {f"comp{comp['component_id']}": winfo["coverage_after"]}

    final_stage = history[-1]
    final_fs = float(final_stage["f_scale_px"])
    final_pc = cur_pc
    sqrt_w_final = None if weights is None else np.sqrt(weights)
    is_weighted_final = sqrt_w_final is not None
    model_fin = build_model_040(cfg, state, final_pc, final_pc["obs"], f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w_final)
    x_fin = model_fin.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err_fin, z_fin = model_fin.obs_errors_px(x_fin)
    stats_fin = E35.reproj_stats(err_fin, final_pc["obs"][0], state["X"].shape[0])
    if is_weighted_final:
        stats_w_fin = E35.reproj_stats(err_fin * sqrt_w_final, final_pc["obs"][0], state["X"].shape[0])
    else:
        stats_w_fin = stats_fin
    r_obj_fin = model_fin.residual(x_fin)

    if keep_track_idx is not None:
        X_init_final = init_state["X"][keep_track_idx].copy()
    else:
        X_init_final = init_state["X"].copy()
    init_state_final = {"C": init_state["C"].copy(), "R": init_state["R"].copy(), "X": X_init_final,
                        "k": init_state["k"].copy(), "f": init_state["f"].copy()}
    model_init_fin = build_model_040(cfg, init_state_final, final_pc, final_pc["obs"], f_nodes, root_idx, gauge_fixed,
                                     r0_sq, sqrt_w=sqrt_w_final)
    x_init_fin = model_init_fin.initial_x(init_state_final["X"], k_init=init_state_final["k"], f_init=init_state_final["f"])
    err_init_fin, z_init_fin = model_init_fin.obs_errors_px(x_init_fin)
    stats_init_fin = E35.reproj_stats(err_init_fin, final_pc["obs"][0], X_init_final.shape[0])
    if is_weighted_final:
        stats_w_init_fin = E35.reproj_stats(err_init_fin * sqrt_w_final, final_pc["obs"][0], X_init_final.shape[0])
    else:
        stats_w_init_fin = stats_init_fin
    r_obj_init = model_init_fin.residual(x_init_fin)

    full_obs_final = None
    if keep_track_idx is not None:
        X_full = X_before_filter.copy()
        X_full[keep_track_idx] = state["X"]
        state_full = {"C": state["C"], "R": state["R"], "X": X_full, "k": state["k"], "f": state["f"]}
        ev_full = eval_state_on_040(orig_pc, state_full, r0_sq, (4.0,), sqrt_w=None)
        full_obs_final = {"reproj": ev_full["stats"], "cost_fs4": ev_full["costs"]["4"]}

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
    all_stages_success = bool(all(h["success"] and h["status"] in (1, 2, 3, 4) for h in history))
    any_stage_cap_hit = bool(any(h["nfev"] >= h["max_nfev"] for h in history))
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

    unweighted_cost_initial = float(E33.robust_cost_soft_l1(M37.StagedRadialBAModel.data_residual(model_init_fin, x_init_fin), 4.0))
    unweighted_cost_final = float(E33.robust_cost_soft_l1(M37.StagedRadialBAModel.data_residual(model_fin, x_fin), 4.0))
    info = {
        "method": cfg["name"], "k_mode": cfg["k_mode"], "f_mode": cfg["f_mode"], "param_mode": cfg["param_mode"],
        "robust_mode": robust_mode, "loss": final_stage["loss"], "final_f_scale_px": final_fs,
        "objective_is_weighted": bool(is_weighted_final),
        "reg_w_k": cfg.get("reg_w_k", 0.0), "reg_w_s": cfg.get("reg_w_s", 0.0), "r0_sq": float(r0_sq),
        "init": "pinhole_jointR",
        "n_points": int(len(final_pc["sel"])), "n_obs": int(len(final_pc["obs"][0])),
        "n_points_original": int(len(orig_pc["sel"])), "n_obs_original": int(len(orig_pc["obs"][0])),
        "n_params": int(history[-1]["n_params"]), "n_center_free_params": int(history[-1]["n_center_free_params"]),
        "n_point_params": int(history[-1]["n_point_params"]), "n_rot_free_params": int(history[-1]["n_rot_free_params"]),
        "n_intr_free_params": int(history[-1]["n_intr_free_params"]), "n_k_free_params": int(history[-1]["n_k_free_params"]),
        "n_f_free_params": int(history[-1]["n_f_free_params"]),
        "gauge": {"root_idx": root, "root_node": nodes[root], "gauge_node_idx": int(g), "gauge_node": nodes[g],
                  "gauge_axis": int(a), "gauge_value_initial": float(gval), "gauge_value_after": float(C_f[g, a]),
                  "gauge_coord_abs_err": float(abs(C_f[g, a] - gval)), "root_center_max_abs": float(np.max(np.abs(C_f[root]))),
                  "root_rotation_change_deg": float(E33.geodesic_deg(R_f[root].T @ init_state["R"][root]))},
        "jacobian_checks": jac_checks, "jacobian_check": jac_first, "stages": history,
        "filters": filter_infos, "reweights": reweight_infos,
        "final_stage": final_stage["stage"], "final_stage_success": bool(final_stage["success"]),
        "final_stage_status": int(final_stage["status"]), "final_stage_nfev": int(final_stage["nfev"]),
        "final_stage_max_nfev": int(final_stage["max_nfev"]),
        "final_stage_iteration_cap_hit": bool(final_stage["nfev"] >= final_stage["max_nfev"]),
        "all_stages_success": all_stages_success, "any_stage_cap_hit": any_stage_cap_hit, "converged_final": conv_final,
        "cost_initial_final_dataset_fs4": cost_init_final_fs4, "cost_final_final_dataset_fs4": cost_final_final_fs4,
        "cost_initial_final_dataset_final_objective": cost_init_final_obj,
        "cost_final_final_dataset_final_objective": cost_final_final_obj,
        "unweighted_cost_fs4_initial_final_dataset": unweighted_cost_initial,
        "unweighted_cost_fs4_final_final_dataset": unweighted_cost_final,
        "cost_initial_original_dataset_fs4": float(ev_init_orig_pin["costs"]["4"]),
        "cost_decreased_fs4_from_init": overall_cost_decreased,
        "final_stage_cost_decreased": final_stage_cost_decreased,
        "reproj_before": stats_init_fin, "reproj_after": stats_fin,
        "weighted_reproj_before": stats_w_init_fin, "weighted_reproj_after": stats_w_fin,
        "reproj_before_original_dataset": ev_init_orig_pin["stats"],
        "reproj_improved_from_init": reproj_improved,
        "reproj_improved_unweighted_from_init": reproj_improved_unweighted,
        "full_obs_final_after_filter": full_obs_final,
        "min_depth_before": float(np.min(z_init_fin)), "min_depth_after": float(np.min(z_fin)),
        "all_depths_positive_after": depth_ok, "constraints_ok": constraints_ok, "finite_ok": finite_ok, "gauge_ok": gauge_ok,
        "k_stats": k_stats, "k_max_abs": float(np.max(np.abs(k_vec))), "k_per_node": k_per_node,
        "k_bound_hit_count": len(k_bound_hit), "k_at_bound_nodes": k_bound_hit, "shared_k_value": None,
        "f_ratio_stats": E33.stats(fr.tolist()), "f_ratio_per_node": f_ratio_per_node,
        "f_final_stats": E33.stats(f_vec.tolist()),
        "f_bound_hit_count": len(f_bound_hit), "f_at_bound_nodes": f_bound_hit,
        "corner_radial_scale_1_plus_k_r2": corner,
        "center_disp_vs_variant_init_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_disp_vs_variant_init_max": float(np.max(disp)),
        "rotation_change_vs_variant_init_nonroot_deg": E33.stats(
            rot_change[[i for i in range(len(nodes)) if i != root]].tolist()),
        "rotation_matrix_orthogonality_err": ortho_err,
        "time_opt_s": float(sum(h["time_s"] for h in history)),
        "time_variant_total_s": float(time.perf_counter() - t_var0),
        "ok_ba_converged": ok_ba_converged,
        "strict_converged_all_stages": strict_converged_all_stages,
        "coverage_before": cov_before[f"comp{comp['component_id']}"],
        "coverage_after": coverage_stats_040(nodes, final_pc["obs"][1], final_pc["obs"][0], len(final_pc["sel"]),
                                             sqrt_w=sqrt_w_final),
        "coverage_integrity": {
            "zero_obs_images": coverage_stats_040(nodes, final_pc["obs"][1], final_pc["obs"][0], len(final_pc["sel"]))["zero_obs_images"],
            "min_obs_image": int(np.bincount(final_pc["obs"][1], minlength=len(nodes)).min()),
            "min_retained_obs_frac": float((np.bincount(final_pc["obs"][1], minlength=len(nodes))
                                            / np.maximum(np.bincount(orig_pc["obs"][1], minlength=len(nodes)), 1)).min()),
            "min_retained_weight_frac": (None if not is_weighted_final else
                                         float((np.bincount(final_pc["obs"][1], weights=weights, minlength=len(nodes))
                                                / np.maximum(np.bincount(orig_pc["obs"][1], minlength=len(nodes)), 1)).min())),
            "n_tracks_after": int(len(final_pc["sel"])), "n_obs_after": int(len(final_pc["obs"][0])),
        },
    }
    return {"state": state, "info": info, "final_pc": final_pc}


# ---------------------------------------------------------------------------
# Flow one variant / seed run
# ---------------------------------------------------------------------------
def run_flow_040(tag, category, label, sel_mode, seed, variant, out_sub_name, base, pipe):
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
                                  "jointR": M39.compact_pinhole_info(pinhole[cid]["rJ"]["info"])} for cid in sorted(pinhole)}

    t = time.perf_counter()
    states = {}
    ba_infos = {}
    r0_info = {}
    stages = make_stages_040(variant["s3_cap"], variant["s4_cap"],
                             after_action=("filter_cov" if variant["robust_mode"] == "filter_cov" else "reweight_cov"),
                             s4_name=("S4_joint_all_after_cov_reject" if variant["robust_mode"] == "filter_cov"
                                      else "S4_joint_all_weighted_reweight"))
    for cid in sorted(pinhole):
        pc = pinhole[cid]
        nodes = pc["comp"]["nodes"]
        init_state = M39.make_init_state_jointR(pc)
        r0_used, mean_r2_true = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
        rr = run_radial_variant_040(PRIMARY_CFG, pc, init_state, r0_used, nodes, base["Kinfo"], stages,
                                    robust_mode=variant["robust_mode"], kps=base["kps"])
        states[cid] = rr["state"]
        ba_infos[f"comp{cid}"] = rr["info"]
        r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": float(mean_r2_true),
                                 "r0_source": "pinhole_jointR via EXP-037 compute_r0_sq code path"}
    timings["radial_ba_s"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    out_sub = os.path.join(EXP_DIR, out_sub_name) if out_sub_name else os.path.join(TMP_DIR, f"sub_{tag}.csv")
    ev = M39.evaluate_states_039(base, pipe["scene_map"], states,
                                 {cid: pinhole[cid]["comp"]["nodes"] for cid in pinhole}, tag, out_sub)
    timings["eval_s"] = float(time.perf_counter() - t)
    timings["total_s"] = float(time.perf_counter() - t0)
    rec = {
        "tag": tag, "category": category, "label": label, "sel_mode": sel_mode,
        "seed": (None if seed is None else int(seed)),
        "variant_tag": variant["tag"], "robust_mode": variant["robust_mode"],
        "s3_cap": int(variant["s3_cap"]), "s4_cap": int(variant["s4_cap"]),
        "config": PRIMARY_CFG, "stages_spec": stages,
        "selection": sel_stats, "r0_sq": r0_info, "pinhole_ba_summary": pin_summary,
        "ba": ba_infos,
        "centers_summary": M39.center_summary_039(ev["centers_eval"]),
        "metric_summary": M39.metric_summary_039(ev["metric"]),
        "centers_eval": ev["centers_eval"], "metric": ev["metric"], "rotation_eval": ev["rotation_eval"],
        "rotation_global_median_deg": float(ev["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]),
        "submission_file": os.path.basename(out_sub), "submission_sha256": ev["submission_sha256"],
        "timings_s": timings,
    }
    return rec


def log_run_040(rec):
    M39.log_run(rec)
    for cid in (0, 1):
        info = rec["ba"][f"comp{cid}"]
        for rw in info.get("reweights", []):
            log(f"      [REWEIGHT after {rw['after_stage']}] thr={rw['thr_px']}px scale={rw['scale_px']}px floor={rw['w_floor']} minKeepFrac={rw['per_image_keep_frac_min']} trackMinActive={rw['per_track_min_active']}@w>={rw['per_track_min_weight']}: obs {rw['n_obs']} (>thr {rw['n_obs_over_thr']}, {rw['frac_obs_over_thr']*100:.3f}%) removed={rw['n_obs_removed']} tracks {rw['n_tracks_before']}->{rw['n_tracks_after']} | weights min/med/mean/max={rw['weight_stats']['min']:.4f}/{rw['weight_stats']['median']:.4f}/{rw['weight_stats']['mean']:.4f}/{rw['weight_stats']['max']:.4f} loss_frac={rw['weight_loss_fraction']*100:.3f}% | w<0.5: {rw['n_obs_weight_lt_0p5']}, w<0.1: {rw['n_obs_weight_lt_0p1']} | per-image retained weight frac min/med/max={min(rw['per_image_retained_weight_frac'].values()):.4f}/{float(np.median(list(rw['per_image_retained_weight_frac'].values()))):.4f}/{max(rw['per_image_retained_weight_frac'].values()):.4f} guard_bind={rw['n_guard_binding_images']} | track_floor_tracks={rw['track_floor_applied_tracks']} min_active/track={rw['min_obs_active_ge_0p5_per_track']} | >thr residual med/max={rw['residual_stats_over_thr']['median'] if rw['residual_stats_over_thr'] else None}/{rw['residual_stats_over_thr']['max'] if rw['residual_stats_over_thr'] else None}")
        for fi in info.get("filters", []):
            log(f"      [COVERAGE after {fi['after_stage']}] per-image retained obs min/med/max={fi['min_retained_obs_image']}/{float(np.median([d['n_obs_after'] for d in fi['per_image'].values()])):.1f}/{max(d['n_obs_after'] for d in fi['per_image'].values())} | min retained frac={fi['min_retained_frac_image']:.4f} max dropped frac={fi['max_dropped_frac_image']*100:.3f}% | guard_limited={fi['n_obs_guard_protected']} guard_bind_images={fi['guard_binding_images']} | pair coverage={fi['coverage_after']['pair_covered']}/{fi['coverage_after']['pair_possible']} pairs_lt5={fi['coverage_after']['pairs_lt5']} zero_obs_images={fi['coverage_after']['zero_obs_images']}")
        ca = info["coverage_after"]
        log(f"      coverage_after: obs per image min/med/max={ca['min_obs_image']}/{ca['median_obs_image']:.1f}/{ca['max_obs_image']} zero={ca['n_zero_obs_images']} pair={ca['pair_covered']}/{ca['pair_possible']} pairs_lt5={ca['pairs_lt5']} | perf_model_objective_weighted={info['objective_is_weighted']} weighted_reproj_obs_rms {info['weighted_reproj_before']['obs']['rms_px']:.4f}->{info['weighted_reproj_after']['obs']['rms_px']:.4f} px, weighted_track_rms {info['weighted_reproj_before']['track_rms']['rms_px']:.4f}->{info['weighted_reproj_after']['track_rms']['rms_px']:.4f} px | unweighted_reproj_obs_rms {info['reproj_before']['obs']['rms_px']:.4f}->{info['reproj_after']['obs']['rms_px']:.4f} px | unweighted_fs4_cost {info['unweighted_cost_fs4_initial_final_dataset']:.3f}->{info['unweighted_cost_fs4_final_final_dataset']:.3f} | reproj_improved(objective)={info['reproj_improved_from_init']} unweighted={info['reproj_improved_unweighted_from_init']} | jac_checks={[(j['stage'], j['weighted'], round(j['max_rel_err'], 10), j['passed']) for j in info['jacobian_checks']]}")


# ---------------------------------------------------------------------------
# Criteria helpers
# ---------------------------------------------------------------------------
def eval_criteria_040(rec, base_rec, sanity_ok, baseline_ok):
    ov = rec["centers_eval"]["overall"]
    base_ov = base_rec["centers_eval"]["overall"]
    met = rec["metric"]
    base_met = base_rec["metric"]
    metrics4 = {}
    for k, v, bv in (("abs_median", ov["abs_err"]["median"], base_ov["abs_err"]["median"]),
                     ("abs_rms", ov["abs_err_rms"], base_ov["abs_err_rms"]),
                     ("rel_median", ov["rel_err_median"], base_ov["rel_err_median"]),
                     ("rel_rms", ov["rel_err_rms"], base_ov["rel_err_rms"])):
        metrics4[k] = {"method": float(v), "baseline": float(bv), "diff": float(v - bv),
                       "reduction": float(1.0 - v / bv), "improved": bool(v < bv - 1e-12)}
    score = float(met["metric_score_percent"])
    maa = float(met["breakdown"]["mAA_percent"])
    cluster = float(met["breakdown"]["clusterness_percent"])
    base_score = float(base_met["metric_score_percent"])
    base_maa = float(base_met["breakdown"]["mAA_percent"])
    metric_strict_up = bool(score > base_score + 1e-9 and maa > base_maa + 1e-9)
    metric_not_lower = bool(score >= base_score - 1e-9 and maa >= base_maa - 1e-9)
    rel_rms_improved = bool(ov["rel_err_rms"] < base_ov["rel_err_rms"] - 1e-12)
    conv_comp = {ck: bool(rec["ba"][ck]["converged_final"]) for ck in ("comp0", "comp1")}
    ok_comp = {ck: bool(rec["ba"][ck]["ok_ba_converged"]) for ck in ("comp0", "comp1")}
    strict_comp = {ck: bool(rec["ba"][ck]["strict_converged_all_stages"]) for ck in ("comp0", "comp1")}
    ba_ok = bool(all(ok_comp.values()))
    strict_all = bool(all(strict_comp.values()))
    cov_detail = {ck: rec["ba"][ck]["coverage_integrity"] for ck in ("comp0", "comp1")}
    # explicit coverage check: zero images, retained fraction >=0.8, min obs >=50 for hard, weight frac >=0.8 for soft
    cov_ok = True
    cov_reasons = []
    for ck in ("comp0", "comp1"):
        ci = rec["ba"][ck]["coverage_integrity"]
        if len(ci["zero_obs_images"]) > 0:
            cov_ok = False; cov_reasons.append(f"{ck}:{len(ci['zero_obs_images'])} zero-obs images")
        if ci["min_retained_obs_frac"] < COV_KEEP_FRAC - 1e-9:
            cov_ok = False; cov_reasons.append(f"{ck}: min retained obs frac {ci['min_retained_obs_frac']:.4f}<0.8")
        if ci["min_obs_image"] < COV_MIN_OBS_IMAGE:
            cov_ok = False; cov_reasons.append(f"{ck}: min obs/image {ci['min_obs_image']}<{COV_MIN_OBS_IMAGE}")
        if rec["ba"][ck]["objective_is_weighted"]:
            if ci["min_retained_weight_frac"] is None or ci["min_retained_weight_frac"] < COV_KEEP_FRAC - 1e-9:
                cov_ok = False; cov_reasons.append(f"{ck}: min retained weight frac {ci['min_retained_weight_frac']}<0.8")
    scene_detail = {}
    for sc, ms in rec["centers_eval"]["per_scene"].items():
        bs = base_rec["centers_eval"]["per_scene"].get(sc, {})
        if "umeyama_center_err_abs" not in ms or "umeyama_center_err_abs" not in bs:
            continue
        rel_ratio = float(ms["umeyama_center_err_rel_median"] / bs["umeyama_center_err_rel_median"])
        abs_ratio = float(ms["umeyama_center_err_abs"]["median"] / bs["umeyama_center_err_abs"]["median"])
        scene_detail[sc] = {
            "rel_median_ratio_vs_baseline": rel_ratio, "abs_median_ratio_vs_baseline": abs_ratio,
            "rel_median_reduction": 1.0 - rel_ratio, "abs_median_reduction": 1.0 - abs_ratio,
            "guard_ratio_le_1p25": bool(rel_ratio <= 1.25),
            "method_abs_median": float(ms["umeyama_center_err_abs"]["median"]),
            "method_rel_median": float(ms["umeyama_center_err_rel_median"]),
            "method_rel_rms": float(ms["umeyama_center_err_rel_rms"]),
        }
    scene_guard_ok = bool(all(d["guard_ratio_le_1p25"] for d in scene_detail.values())) if scene_detail else False
    per_scene_metric = {}
    bs_m = base_rec["metric"]["breakdown"]["per_gt_scene"]
    base_pg = {pg["gt_scene"]: pg["selected"] for pg in bs_m}
    for pg in met["breakdown"]["per_gt_scene"]:
        gs = pg["gt_scene"]; selpg = pg["selected"]; bsel = base_pg.get(gs, {})
        per_scene_metric[gs] = {
            "user_scene": selpg["user_scene"], "mAA": selpg["mAA"], "baseline_mAA": bsel.get("mAA"),
            "hits_beyond_to_dec": selpg["hits_beyond_to_dec"], "baseline_hits_beyond_to_dec": bsel.get("hits_beyond_to_dec"),
            "hits_by_threshold": selpg["hits_by_threshold"],
        }
    det_positive = bool(sanity_ok and baseline_ok and ba_ok and cluster >= 100.0 - 1e-9 and cov_ok
                        and metric_strict_up and ov["rel_err_rms"] <= base_ov["rel_err_rms"] + 1e-12
                        and scene_guard_ok)
    any_imp = bool(any(x["improved"] for x in metrics4.values()) or metric_strict_up)
    verdict = "positive" if det_positive else ("partial" if (ba_ok and any_imp and cov_ok) else "negative")
    return {
        "sanity_ok": bool(sanity_ok), "baseline_reproduction_ok": bool(baseline_ok),
        "coverage_ok": cov_ok, "coverage_reasons": cov_reasons, "coverage_integrity": cov_detail,
        "ba_converged": ba_ok, "final_stage_converged_components": conv_comp,
        "ok_ba_converged_components": ok_comp, "strict_converged_all_stages": strict_all, "strict_components": strict_comp,
        "center_metrics": metrics4, "any_center_metric_improved": bool(any(x["improved"] for x in metrics4.values())),
        "all4_center_metrics_improved": bool(all(x["improved"] for x in metrics4.values())),
        "scene_detail": scene_detail, "scene_guard_ok": scene_guard_ok,
        "metric_score_percent": score, "metric_mAA_percent": maa, "metric_clusterness_percent": cluster,
        "A_over_52": [int(met["breakdown"]["numerator_hits_beyond_to_dec"]), int(met["breakdown"]["mAA_denominator"])],
        "delta_score_pp_vs_exp037": float(score - base_score), "delta_mAA_pp_vs_exp037": float(maa - base_maa),
        "metric_strictly_up": metric_strict_up, "metric_not_lower": metric_not_lower,
        "rel_rms_improved": rel_rms_improved,
        "delta_vs_colmap_pinhole_score_pp": float(score - COLMAP_PINHOLE_REF["score_percent"]),
        "delta_vs_colmap_pinhole_mAA_pp": float(maa - COLMAP_PINHOLE_REF["mAA_percent"]),
        "gap_to_colmap_simple_radial_score_pp": float(COLMAP_RADIAL_REF["score_percent"] - score),
        "gap_to_colmap_simple_radial_mAA_pp": float(COLMAP_RADIAL_REF["mAA_percent"] - maa),
        "per_scene_metric": per_scene_metric,
        "deterministic_positive": det_positive, "verdict": verdict,
    }


def write_summary_csv_040(path, runs):
    cols = ["tag", "category", "variant_tag", "robust_mode", "sel_mode", "seed",
            "comp0_nfev", "comp0_cap", "comp0_status", "comp0_success", "comp0_cap_hit", "comp0_ok", "comp0_strict",
            "comp1_nfev", "comp1_cap", "comp1_status", "comp1_success", "comp1_cap_hit", "comp1_ok", "comp1_strict",
            "comp0_obs_dropped", "comp1_obs_dropped", "comp0_tracks", "comp1_tracks", "comp0_obs", "comp1_obs",
            "comp0_weight_loss_frac", "comp1_weight_loss_frac",
            "comp0_obs_rms_after_px", "comp1_obs_rms_after_px", "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
            "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max", "comp0_fr_min", "comp0_fr_max", "comp1_fr_min", "comp1_fr_max",
            "abs_median_m", "abs_rms_m", "rel_median_pct", "rel_rms_pct",
            "score_pct", "mAA_pct", "clusterness_pct", "A_over_52", "rotation_median_deg",
            "total_s", "radial_ba_s", "pinhole_ba_s", "submission_file", "submission_sha256"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for tag in sorted(runs.keys()):
            rec = runs[tag]
            b0, b1 = rec["ba"].get("comp0", {}), rec["ba"].get("comp1", {})
            cs = rec.get("centers_summary", {})
            ms = rec.get("metric_summary", {})
            def _drop(bi):
                if bi.get("filters"):
                    return bi["filters"][-1]["n_obs_dropped_total"]
                return 0
            def _wloss(bi):
                if bi.get("reweights"):
                    return bi["reweights"][-1]["weight_loss_fraction"]
                return 0.0
            row = {
                "tag": tag, "category": rec.get("category"), "variant_tag": rec.get("variant_tag", "baseline_repro"),
                "robust_mode": rec.get("robust_mode", "none"), "sel_mode": rec.get("sel_mode"), "seed": rec.get("seed"),
                "comp0_nfev": b0.get("final_stage_nfev"), "comp0_cap": b0.get("final_stage_max_nfev"), "comp0_status": b0.get("final_stage_status"),
                "comp0_success": b0.get("final_stage_success"), "comp0_cap_hit": b0.get("final_stage_iteration_cap_hit"),
                "comp0_ok": b0.get("ok_ba_converged"), "comp0_strict": b0.get("strict_converged_all_stages"),
                "comp1_nfev": b1.get("final_stage_nfev"), "comp1_cap": b1.get("final_stage_max_nfev"), "comp1_status": b1.get("final_stage_status"),
                "comp1_success": b1.get("final_stage_success"), "comp1_cap_hit": b1.get("final_stage_iteration_cap_hit"),
                "comp1_ok": b1.get("ok_ba_converged"), "comp1_strict": b1.get("strict_converged_all_stages"),
                "comp0_obs_dropped": _drop(b0), "comp1_obs_dropped": _drop(b1),
                "comp0_tracks": b0.get("n_points"), "comp1_tracks": b1.get("n_points"),
                "comp0_obs": b0.get("n_obs"), "comp1_obs": b1.get("n_obs"),
                "comp0_weight_loss_frac": _wloss(b0), "comp1_weight_loss_frac": _wloss(b1),
                "comp0_obs_rms_after_px": b0.get("reproj_after", {}).get("obs", {}).get("rms_px"),
                "comp1_obs_rms_after_px": b1.get("reproj_after", {}).get("obs", {}).get("rms_px"),
                "comp0_weighted_obs_rms_after_px": b0.get("weighted_reproj_after", {}).get("obs", {}).get("rms_px"),
                "comp1_weighted_obs_rms_after_px": b1.get("weighted_reproj_after", {}).get("obs", {}).get("rms_px"),
                "comp0_k_min": b0.get("k_stats", {}).get("min"), "comp0_k_max": b0.get("k_stats", {}).get("max"),
                "comp1_k_min": b1.get("k_stats", {}).get("min"), "comp1_k_max": b1.get("k_stats", {}).get("max"),
                "comp0_fr_min": b0.get("f_ratio_stats", {}).get("min"), "comp0_fr_max": b0.get("f_ratio_stats", {}).get("max"),
                "comp1_fr_min": b1.get("f_ratio_stats", {}).get("min"), "comp1_fr_max": b1.get("f_ratio_stats", {}).get("max"),
                "abs_median_m": cs.get("abs_median"), "abs_rms_m": cs.get("abs_rms"),
                "rel_median_pct": (cs.get("rel_median") * 100.0 if cs.get("rel_median") is not None else None),
                "rel_rms_pct": (cs.get("rel_rms") * 100.0 if cs.get("rel_rms") is not None else None),
                "score_pct": ms.get("score_percent"), "mAA_pct": ms.get("mAA_percent"),
                "clusterness_pct": ms.get("clusterness_percent"),
                "A_over_52": f"{ms.get('A_over_52', ['', ''])[0]}/{ms.get('A_over_52', ['', ''])[1]}" if ms.get("A_over_52") else "",
                "rotation_median_deg": rec.get("rotation_global_median_deg"),
                "total_s": rec.get("timings_s", {}).get("total_s"), "radial_ba_s": rec.get("timings_s", {}).get("radial_ba_s"),
                "pinhole_ba_s": rec.get("timings_s", {}).get("pinhole_ba_s"),
                "submission_file": rec.get("submission_file"), "submission_sha256": rec.get("submission_sha256"),
            }
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in cols})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    if os.path.isdir(TMP_DIR):
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # Pre-registration written BEFORE any real data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    e37_sha = sha256_file(E37_PATH)
    e38_sha = sha256_file(E38_PATH)
    e39_sha = sha256_file(E39_PATH)
    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                      "size": int(os.stat(exp_log_path).st_size)}
    extra_readonly = build_extra_readonly()
    snap_targets = BASE_PROTECTED + extra_readonly
    snap_before = snapshot_targets(snap_targets)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-040: Coverage-aware robust outlier rejection / soft reweighting + convergence budget on EXP-037 sqc radial BA + multi-seed replication (ETs)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: EXP-037={e37_sha[:16]}.. EXP-038={e38_sha[:16]}.. EXP-039={e39_sha[:16]}.. | pre-registration sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-040", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start,
                 "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": {"EXP-037": e37_sha, "EXP-038": e38_sha, "EXP-039": e39_sha},
                 "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
                 "pre_registration": PRE_REG, "variants_fixed_order": [v["tag"] for v in VARIANTS],
                 "seed_list": SEEDS},
        "sanity": {}, "flow_reproduction": {}, "runs": {}, "baseline_reproduction": {},
        "criteria": {}, "seed_check": {}, "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 0. static sanity ----------------
    log("\n[0] Static sanity: orientation unit test / pycolmap SIMPLE_RADIAL validation / synthetic radial BA / pinhole equivalence")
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

    # ---------------- 1. static data + RA/TA/tracks pool reproduction ----------------
    log("\n[1] ETs data load + EXP-033 RA / EXP-034 TA / EXP-035 tracks & triangulation pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']}")
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r37 = json.load(open(E37_JSON_PATH, "r", encoding="utf-8"))
    r38 = json.load(open(E38_JSON_PATH, "r", encoding="utf-8"))
    r39 = json.load(open(E39_JSON_PATH, "r", encoding="utf-8"))

    # ---------------- 2. baseline reproduction ----------------
    log("\n[2] Baseline reproduction: deterministic EXP-035/037 top-2000 + EXP-037 primary staged_fk_scaled_centered")
    rec0 = M39.run_variant_flow("baseline_repro", "baseline_reproduction",
                                "baseline reproduction: EXP-035/037 deterministic top-2000 + EXP-037 primary sqc",
                                "baseline_top2000", None, M39.STAGE_BASE, None,
                                "EXP-040_submission_baseline_repro.csv", base, pipe)
    M39.log_run(rec0)
    brep = M39.baseline_reproduction_check(rec0, r37)
    res["runs"]["baseline_repro"] = rec0
    res["baseline_reproduction"] = brep
    log(f"  baseline reproduction check vs stored EXP-037: passed={brep['passed']} | comp0 nfev={brep['components']['comp0']['nfev_now_vs_stored']} status={brep['components']['comp0']['status_now_vs_stored']} cost_diff={brep['components']['comp0']['cost_abs_diff']:.2e} kdiff={brep['components']['comp0']['max_abs_k_diff']:.2e} | comp1 nfev={brep['components']['comp1']['nfev_now_vs_stored']} status={brep['components']['comp1']['status_now_vs_stored']} cost_diff={brep['components']['comp1']['cost_abs_diff']:.2e} kdiff={brep['components']['comp1']['max_abs_k_diff']:.2e}")
    log(f"    center diffs vs stored: {brep['center_abs_diffs']} ok={brep['center_ok']} | metric diffs: {brep['metric_abs_diffs']} ok={brep['metric_ok']} | submission sha equal={brep['submission_sha_equal']} ({brep['submission_sha_now'][:16]}.. vs {brep['submission_sha_exp037'][:16]}..)")

    # ---------------- 3. deterministic variants ----------------
    log("\n[3] Coverage-aware robust variants V1/V2/V3 on deterministic top-2000 tracks")
    for v in VARIANTS:
        rec = run_flow_040(v["tag"], v["category"], v["label"], "baseline_top2000", None, v, v["out_sub"], base, pipe)
        log_run_040(rec)
        res["runs"][v["tag"]] = rec
        timings[f"run_{v['tag']}_s"] = float(rec["timings_s"]["total_s"])

    # ---------------- 4. deterministic criteria + best variant selection ----------------
    log("\n[4] Deterministic criteria vs reproduced EXP-037 primary")
    all_jac_ok = True
    jac_fail = []
    for rtag, r in res["runs"].items():
        for ck in ("comp0", "comp1"):
            info = r["ba"][ck]
            checks = info.get("jacobian_checks")
            if checks is None:
                jc = info.get("jacobian_check") or info.get("stages", [{}])[0].get("jacobian_check")
                checks = [jc] if jc else []
            if not checks or not all(j.get("passed") for j in checks):
                all_jac_ok = False
                jac_fail.append(f"{rtag}/{ck}")
    sanity_ok = bool(static_ok and flow_repro_ok and all_jac_ok)
    res["criteria"]["sanity_ok"] = sanity_ok
    res["criteria"]["sanity_detail"] = {"static_sanity": static_ok, "flow_reproduction": flow_repro_ok,
                                        "all_runs_all_stage_jacobian_fd_passed": all_jac_ok, "jac_fail": jac_fail}
    baseline_ok = bool(brep["passed"])
    res["criteria"]["baseline_reproduction_ok"] = baseline_ok
    base_rec = res["runs"]["baseline_repro"]
    per_var = {}
    for v in VARIANTS:
        tag = v["tag"]
        cr = eval_criteria_040(res["runs"][tag], base_rec, sanity_ok, baseline_ok)
        cr["category"] = v["category"]
        cr["label"] = v["label"]
        per_var[tag] = cr
        log(f"  [{tag}] final_converged={cr['final_stage_converged_components']} ok_ba_converged={cr['ba_converged']} (comp0/1={cr['ok_ba_converged_components']}) strict_all_stages={cr['strict_converged_all_stages']} coverage_ok={cr['coverage_ok']} {cr['coverage_reasons']} | center: absMed {cr['center_metrics']['abs_median']['reduction']*100:+.2f}% absRMS {cr['center_metrics']['abs_rms']['reduction']*100:+.2f}% relMed {cr['center_metrics']['rel_median']['reduction']*100:+.2f}% relRMS {cr['center_metrics']['rel_rms']['reduction']*100:+.2f}% | metric score={cr['metric_score_percent']:.4f}% mAA={cr['metric_mAA_percent']:.4f}% cluster={cr['metric_clusterness_percent']:.1f}% A={cr['A_over_52']} dScore={cr['delta_score_pp_vs_exp037']:+.4f}pp dmAA={cr['delta_mAA_pp_vs_exp037']:+.4f}pp | det_positive={cr['deterministic_positive']} verdict={cr['verdict']}")
        for sc, sd in cr["scene_detail"].items():
            log(f"      [{sc}] relMed ratio={sd['rel_median_ratio_vs_baseline']:.3f} absMed ratio={sd['abs_median_ratio_vs_baseline']:.3f} guard<=1.25={sd['guard_ratio_le_1p25']} | absMed={sd['method_abs_median']:.5f} relMed={sd['method_rel_median']*100:.4f}% relRMS={sd['method_rel_rms']*100:.4f}%")
    cand_tags = [v["tag"] for v in VARIANTS]
    conv_pool = [t for t in cand_tags if per_var[t]["ba_converged"] and per_var[t]["metric_clusterness_percent"] >= 100.0 - 1e-9 and per_var[t]["coverage_ok"]]
    pool = conv_pool if conv_pool else cand_tags
    best_tag = sorted(pool, key=lambda t: (-per_var[t]["metric_score_percent"], -per_var[t]["metric_mAA_percent"],
                                           per_var[t]["center_metrics"]["rel_rms"]["method"],
                                           per_var[t]["center_metrics"]["abs_median"]["method"]))[0]
    best_variant = [v for v in VARIANTS if v["tag"] == best_tag][0]
    det_best_positive = bool(per_var[best_tag]["deterministic_positive"])
    res["criteria"].update({
        "per_variant": per_var, "candidate_tags": cand_tags, "converged_coverage_clusterness_pool": conv_pool,
        "best_variant": best_tag, "best_variant_rule": PRE_REG["criteria"]["best_variant_rule"],
        "deterministic_best_positive": det_best_positive,
        "baseline_ref_reproduced": {
            "score_percent": base_rec["metric"]["metric_score_percent"],
            "mAA_percent": base_rec["metric"]["breakdown"]["mAA_percent"],
            "clusterness_percent": base_rec["metric"]["breakdown"]["clusterness_percent"],
            "abs_median": base_rec["centers_eval"]["overall"]["abs_err"]["median"],
            "abs_rms": base_rec["centers_eval"]["overall"]["abs_err_rms"],
            "rel_median": base_rec["centers_eval"]["overall"]["rel_err_median"],
            "rel_rms": base_rec["centers_eval"]["overall"]["rel_err_rms"]},
        "exp037_stored_ref": M39.REF_EXP037, "colmap_pinhole_ref": COLMAP_PINHOLE_REF,
        "colmap_simple_radial_ref": COLMAP_RADIAL_REF,
    })
    log(f"  deterministic best_variant={best_tag} (converged pool={conv_pool}); det_best_positive={det_best_positive}")

    # ---------------- 5. multi-seed replication of deterministic best variant ----------------
    log("\n[5] Multi-seed replication of deterministic best coverage-aware variant on seeds 101/202/303 (EXP-038 random rule)")
    seed_res = {"variant_tag": best_tag, "robust_mode": best_variant["robust_mode"], "seeds": SEEDS,
                "per_seed": {}, "comparison_vs_exp038_same_seed": {}, "runs": {}}
    for sd in SEEDS:
        tag = f"seed_{sd}_{best_variant['short']}"
        out_sub = f"EXP-040_submission_seed{sd}_{best_variant['short']}.csv"
        rec = run_flow_040(tag, "seed_replication_best_variant",
                           f"seed replication of {best_tag} on EXP-038 seed_{sd} random_uniform_multiview_2000 tracks",
                           "random_uniform_multiview_2000", sd, best_variant, out_sub, base, pipe)
        log_run_040(rec)
        res["runs"][tag] = rec
        seed_res["runs"][tag] = tag
        timings[f"run_{tag}_s"] = float(rec["timings_s"]["total_s"])
        ref = r38["runs"][f"seed_{sd}"]
        base_seed = {
            "score_percent": float(ref["metric"]["score_percent"]),
            "mAA_percent": float(ref["metric"]["mAA_percent"]),
            "clusterness_percent": float(ref["metric"]["clusterness_percent"]),
            "abs_median": float(ref["centers_eval"]["abs_median"]),
            "abs_rms": float(ref["centers_eval"]["abs_rms"]),
            "rel_median": float(ref["centers_eval"]["rel_median"]),
            "rel_rms": float(ref["centers_eval"]["rel_rms"]),
            "comp0_final_nfev": int(ref["ba"]["comp0"]["final_stage_nfev"]),
            "comp0_status": int(ref["ba"]["comp0"]["final_stage_status"]),
            "comp0_ok": bool(ref["ba"]["comp0"]["ok_ba_converged"]),
            "comp1_final_nfev": int(ref["ba"]["comp1"]["final_stage_nfev"]),
            "comp1_status": int(ref["ba"]["comp1"]["final_stage_status"]),
            "comp1_ok": bool(ref["ba"]["comp1"]["ok_ba_converged"]),
        }
        b0, b1 = rec["ba"]["comp0"], rec["ba"]["comp1"]
        cs, ms = rec["centers_summary"], rec["metric_summary"]
        final_conv = {ck: bool(rec["ba"][ck]["final_stage_success"] and rec["ba"][ck]["final_stage_status"] in (1, 2, 3, 4)
                               and rec["ba"][ck]["final_stage_nfev"] < rec["ba"][ck]["final_stage_max_nfev"]) for ck in ("comp0", "comp1")}
        cov_ok_seed = True
        for ck in ("comp0", "comp1"):
            ci = rec["ba"][ck]["coverage_integrity"]
            if len(ci["zero_obs_images"]) > 0 or ci["min_retained_obs_frac"] < COV_KEEP_FRAC - 1e-9 or ci["min_obs_image"] < COV_MIN_OBS_IMAGE:
                cov_ok_seed = False
            if rec["ba"][ck]["objective_is_weighted"] and (ci["min_retained_weight_frac"] is None or ci["min_retained_weight_frac"] < COV_KEEP_FRAC - 1e-9):
                cov_ok_seed = False
        this = {
            "score_percent": float(ms["score_percent"]), "mAA_percent": float(ms["mAA_percent"]),
            "clusterness_percent": float(ms["clusterness_percent"]), "A_over_52": ms["A_over_52"],
            "abs_median": float(cs["abs_median"]), "abs_rms": float(cs["abs_rms"]),
            "rel_median": float(cs["rel_median"]), "rel_rms": float(cs["rel_rms"]),
            "comp0_final_nfev": int(b0["final_stage_nfev"]), "comp0_final_cap": int(b0["final_stage_max_nfev"]),
            "comp0_status": int(b0["final_stage_status"]), "comp0_success": bool(b0["final_stage_success"]),
            "comp0_final_converged": final_conv["comp0"], "comp0_ok": bool(b0["ok_ba_converged"]),
            "comp0_strict": bool(b0["strict_converged_all_stages"]), "comp0_all_stages_success": bool(b0["all_stages_success"]),
            "comp1_final_nfev": int(b1["final_stage_nfev"]), "comp1_final_cap": int(b1["final_stage_max_nfev"]),
            "comp1_status": int(b1["final_stage_status"]), "comp1_success": bool(b1["final_stage_success"]),
            "comp1_final_converged": final_conv["comp1"], "comp1_ok": bool(b1["ok_ba_converged"]),
            "comp1_strict": bool(b1["strict_converged_all_stages"]), "comp1_all_stages_success": bool(b1["all_stages_success"]),
            "coverage_ok": bool(cov_ok_seed),
            "n_obs_dropped": [int(b0["filters"][-1]["n_obs_dropped_total"]) if b0["filters"] else 0,
                              int(b1["filters"][-1]["n_obs_dropped_total"]) if b1["filters"] else 0],
            "weight_loss_frac": [float(b0["reweights"][-1]["weight_loss_fraction"]) if b0["reweights"] else 0.0,
                                 float(b1["reweights"][-1]["weight_loss_fraction"]) if b1["reweights"] else 0.0],
            "rotation_global_median_deg": float(rec["rotation_global_median_deg"]),
            "total_s": float(rec["timings_s"]["total_s"]), "radial_ba_s": float(rec["timings_s"]["radial_ba_s"]),
            "submission_sha256": rec["submission_sha256"],
        }
        cmp = {"exp038_baseline_same_seed": base_seed, "this_run": this,
               "delta_score_pp": this["score_percent"] - base_seed["score_percent"],
               "delta_mAA_pp": this["mAA_percent"] - base_seed["mAA_percent"],
               "delta_rel_rms_pp": (this["rel_rms"] - base_seed["rel_rms"]) * 100.0,
               "delta_abs_median_m": this["abs_median"] - base_seed["abs_median"],
               "score_nonlower": bool(this["score_percent"] >= base_seed["score_percent"] - 1e-9),
               "mAA_nonlower": bool(this["mAA_percent"] >= base_seed["mAA_percent"] - 1e-9),
               "rel_rms_noninferior": bool(this["rel_rms"] <= base_seed["rel_rms"] + 1e-12)}
        seed_res["per_seed"][sd] = {"tag": tag, "this": this, "exp038_baseline": base_seed,
                                    "final_converged_both": bool(all(final_conv.values())),
                                    "final_ok_both": bool(b0["ok_ba_converged"] and b1["ok_ba_converged"]),
                                    "final_strict_both": bool(b0["strict_converged_all_stages"] and b1["strict_converged_all_stages"])}
        seed_res["comparison_vs_exp038_same_seed"][sd] = cmp
        log(f"  seed comparison [seed_{sd}_{best_variant['short']}] vs EXP-038 seed_{sd}: score {base_seed['score_percent']:.4f}%->{this['score_percent']:.4f}% ({cmp['delta_score_pp']:+.4f}pp), mAA {base_seed['mAA_percent']:.4f}%->{this['mAA_percent']:.4f}% ({cmp['delta_mAA_pp']:+.4f}pp), relRMS {base_seed['rel_rms']*100:.4f}%->{this['rel_rms']*100:.4f}% ({cmp['delta_rel_rms_pp']:+.4f}pp), absMed {base_seed['abs_median']:.5f}->{this['abs_median']:.5f} m ({cmp['delta_abs_median_m']:+.5f}); final_conv={final_conv} ok={this['comp0_ok']}/{this['comp1_ok']} strict={this['comp0_strict']}/{this['comp1_strict']}")

    def _mean(vals):
        return float(np.mean(vals))

    seeds_all = list(SEEDS)
    this_runs = [seed_res["per_seed"][sd]["this"] for sd in seeds_all]
    base_same_runs = [seed_res["per_seed"][sd]["exp038_baseline"] for sd in seeds_all]
    ref4_runs = []
    for sd in (101, 202, 303, 404):
        rr = r38["runs"][f"seed_{sd}"]
        ref4_runs.append({"score_percent": float(rr["metric"]["score_percent"]), "mAA_percent": float(rr["metric"]["mAA_percent"]),
                          "clusterness_percent": float(rr["metric"]["clusterness_percent"]),
                          "abs_median": float(rr["centers_eval"]["abs_median"]), "abs_rms": float(rr["centers_eval"]["abs_rms"]),
                          "rel_median": float(rr["centers_eval"]["rel_median"]), "rel_rms": float(rr["centers_eval"]["rel_rms"])})
    summary = {}
    for nm, rs in (("this_run_3seeds", this_runs), ("exp038_same_3seeds", base_same_runs), ("exp038_all_4seeds", ref4_runs)):
        summary[nm] = {}
        for key in ("score_percent", "mAA_percent", "clusterness_percent", "abs_median", "abs_rms", "rel_median", "rel_rms"):
            vals = [r[key] for r in rs]
            summary[nm][key] = {"mean": _mean(vals), "std": float(np.std(vals, ddof=0)),
                                "min": float(np.min(vals)), "max": float(np.max(vals)), "values": vals}
    n_score_nl = int(sum(1 for sd in seeds_all if seed_res["comparison_vs_exp038_same_seed"][sd]["score_nonlower"]))
    n_rel_noninferior = int(sum(1 for sd in seeds_all if seed_res["comparison_vs_exp038_same_seed"][sd]["rel_rms_noninferior"]))
    all_seed_final_conv = bool(all(seed_res["per_seed"][sd]["final_converged_both"] for sd in seeds_all))
    all_seed_ok = bool(all(seed_res["per_seed"][sd]["final_ok_both"] for sd in seeds_all))
    all_seed_cov = bool(all(seed_res["per_seed"][sd]["this"]["coverage_ok"] for sd in seeds_all))
    all_seed_cluster = bool(all(abs(seed_res["per_seed"][sd]["this"]["clusterness_percent"] - 100.0) < 1e-9 for sd in seeds_all))
    mean_score = summary["this_run_3seeds"]["score_percent"]["mean"]
    mean_maa = summary["this_run_3seeds"]["mAA_percent"]["mean"]
    mean_rel = summary["this_run_3seeds"]["rel_rms"]["mean"]
    same_score = summary["exp038_same_3seeds"]["score_percent"]["mean"]
    same_maa = summary["exp038_same_3seeds"]["mAA_percent"]["mean"]
    same_rel = summary["exp038_same_3seeds"]["rel_rms"]["mean"]
    all4_score = summary["exp038_all_4seeds"]["score_percent"]["mean"]
    all4_maa = summary["exp038_all_4seeds"]["mAA_percent"]["mean"]
    all4_rel = summary["exp038_all_4seeds"]["rel_rms"]["mean"]
    cond = {
        "all_seed_final_converged": all_seed_final_conv,
        "all_seed_ok_ba_converged": all_seed_ok,
        "all_seed_clusterness_100": all_seed_cluster,
        "all_seed_coverage_ok": all_seed_cov,
        "mean_score_gt_same_seed_mean": bool(mean_score > same_score + 1e-9),
        "mean_mAA_gt_same_seed_mean": bool(mean_maa > same_maa + 1e-9),
        "mean_score_gt_exp038_4seed_mean": bool(mean_score > all4_score + 1e-9),
        "mean_mAA_gt_exp038_4seed_mean": bool(mean_maa > all4_maa + 1e-9),
        "mean_relRMS_le_same_seed_mean": bool(mean_rel <= same_rel + 1e-12),
        "mean_relRMS_le_exp038_4seed_mean": bool(mean_rel <= all4_rel + 1e-12),
        "score_nonlower_seeds_ge_2": bool(n_score_nl >= 2),
        "relRMS_noninferior_seeds_ge_2": bool(n_rel_noninferior >= 2),
    }
    multi_seed_ok = bool(all(cond.values()))
    seed_res["summary"] = summary
    seed_res["n_score_nonlower_seed"] = n_score_nl
    seed_res["n_relRMS_noninferior_seed"] = n_rel_noninferior
    seed_res["conditions"] = cond
    seed_res["multi_seed_positive"] = multi_seed_ok
    res["seed_check"] = seed_res
    res["criteria"]["seed_check"] = {k: v for k, v in seed_res.items() if k not in ("runs",)}
    res["criteria"]["seed_check"]["runs_tags"] = list(seed_res["runs"].keys())
    res["criteria"]["multi_seed_positive"] = multi_seed_ok
    res["criteria"]["overall_positive"] = bool(sanity_ok and baseline_ok and det_best_positive and multi_seed_ok)
    res["criteria"]["overall_verdict"] = "positive" if res["criteria"]["overall_positive"] else "negative"
    log(f"  seed summary 3 seeds [{best_tag}]: score {mean_score:.4f}±{summary['this_run_3seeds']['score_percent']['std']:.4f}% (same-seed ref {same_score:.4f}%, 4seed ref {all4_score:.4f}%); mAA {mean_maa:.4f}±{summary['this_run_3seeds']['mAA_percent']['std']:.4f}% (ref {same_maa:.4f}%, {all4_maa:.4f}%); relRMS {mean_rel*100:.4f}±{summary['this_run_3seeds']['rel_rms']['std']*100:.4f}% (ref {same_rel*100:.4f}%, {all4_rel*100:.4f}%)")
    log(f"  seed conditions: {cond}")
    log(f"  OVERALL: sanity_ok={sanity_ok} baseline_ok={baseline_ok} deterministic_best_positive={det_best_positive} multi_seed_positive={multi_seed_ok} -> overall_positive={res['criteria']['overall_positive']} verdict={res['criteria']['overall_verdict']}")

    # ---------------- 6. summary CSV ----------------
    write_summary_csv_040(OUT_SUMMARY_CSV, res["runs"])
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)

    # ---------------- 7. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-040_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    res["integrity"] = {
        "protected_targets": BASE_PROTECTED, "extra_readonly_targets": extra_readonly,
        "protected_snapshot_compare": integrity_prot, "all_targets_snapshot_compare": integrity_all,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after_script),
        "experiment_log_before": exp_log_before, "experiment_log_after_script": exp_log_after_script,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change); EXP-033..039 artifacts and __pycache__ are extra read-only checks.",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["ok"] = True

    log("\n[6] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033..039 artifacts and __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {res['integrity']['experiment_log_untouched_by_script']}")
    log("\n[7] Done. Results JSON: work/experiments/EXP-040_results.json")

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
