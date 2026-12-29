#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-041: EXP-040 V2 soft-reweighting radial BA convergence-stability, bottleneck diagnosis,
motivated convergence strategies (C1 same-objective sufficient budget; C2 optional IRLS weight
continuation), coverage-constraint verification and multi-seed replication (ETs).

Read-only reuse (in-memory):
  - EXP-033 RA / EXP-034 TA / EXP-035 tracks+pinhole BA / EXP-036 SIMPLE_RADIAL model
  - EXP-037 StagedRadialBAModel (sqc, analytic sparse Jacobian)
  - EXP-038 static data / pipeline / random-univariate seed selection / stored seed results
  - EXP-039 evaluation / persistence helpers
  - EXP-040 V2 soft-reweighting rule & WeightedRadialModel & deterministic reference results
Pure CPU 4 threads, no GPU, no external weights, no Kaggle, GT only for evaluation.

Fixed design (frozen in EXP-041_preregistration.json before real-data computation):
  V2_repro : deterministic EXP-040 V2 reproduction (S1 60 / S2 150 / S3 1500 / S4 weighted 2400)
             with instrumentation/trace for comp1 S4 convergence diagnosis.
  C1       : exact V2 objective/weights, single weighted S4 stage with cap 2400 -> 4800 (same loss,
             bounds, x_scale='jac', xtol=ftol=gtol=1e-7).
  C2       : optional single-motivation continuation from S3: half-strength weights w^0.5
             (cap 400) then exact V2 weights w (cap 2400); final stage optimizes the exact V2 objective.
  Multi-seed: deterministic main strategy (prefer C1 if deterministic gate passes) on seeds 101/202/303
             using the EXP-038 random_uniform_multiview_2000 rule; full pipeline each seed.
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
from scipy import sparse as sp
from scipy.optimize import least_squares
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
TMP_DIR = os.path.join(EXP_DIR, "EXP-041_tmp")
E40_PATH = os.path.join(EXP_DIR, "EXP-040_robust_ba_replication.py")
E40_JSON_PATH = os.path.join(EXP_DIR, "EXP-040_results.json")
E38_JSON_PATH = os.path.join(EXP_DIR, "EXP-038_results.json")
E37_JSON_PATH = os.path.join(EXP_DIR, "EXP-037_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-041_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-041_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-041_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-041_runs_summary.csv")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M40 = _load_module("exp040_ref_for_exp041", E40_PATH)
M39 = M40.M39
M38 = M40.M38
M37 = M40.M37
E33 = M40.E33
E34 = M40.E34
E35 = M40.E35
for _mod in (M40, M39, M38, M37, getattr(M37, "M", None)):
    if _mod is not None and hasattr(_mod, "TMP_DIR"):
        _mod.TMP_DIR = TMP_DIR

# ---------------------------------------------------------------------------
# Fixed design constants (GT-free; frozen in preregistration)
# ---------------------------------------------------------------------------
SEED = 20261222
TRACK_CAP = 2000
OUTLIER_THR_PX = M40.OUTLIER_THR_PX          # 8 px (2 * f_scale)
REWEIGHT_SCALE_PX = M40.REWEIGHT_SCALE_PX    # 4 px (= f_scale)
REWEIGHT_W_FLOOR = M40.REWEIGHT_W_FLOOR      # 0.02
COV_KEEP_FRAC = M40.COV_KEEP_FRAC            # 0.80
COV_MIN_OBS_IMAGE = M40.COV_MIN_OBS_IMAGE    # 50

S1_CAP = 60
S2_CAP = 150
S3_CAP = 1500
V2_S4_CAP = 2400
C1_S4_CAP = 4800
C2_STAGES = [
    {"name": "S4a_weighted_alpha0.5", "active": "all", "cap": 400, "loss": "soft_l1", "f_scale": 4.0,
     "weight_alpha": 0.5},
    {"name": "S4b_weighted_alpha1.0", "active": "all", "cap": 2400, "loss": "soft_l1", "f_scale": 4.0,
     "weight_alpha": 1.0},
]
SEEDS = [101, 202, 303]

PRIMARY_CFG = {k: v for k, v in dict(M39.PRIMARY_CFG).items() if k != "out_sub"}
BA_TOLS = {"xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7, "x_scale": "jac"}

# Stored EXP-040 deterministic V2 reference numbers (also loaded from JSON for exact checks)
EXP040_V2_REF = {
    "score_percent": 57.53424657534247,
    "mAA_percent": 40.38461538461539,
    "clusterness_percent": 100.0,
    "A_over_52": [21, 52],
    "abs_median_m": 0.025173863647785073,
    "abs_rms_m": 0.036093360775894846,
    "rel_median": 0.005711321691581184,
    "rel_rms": 0.008717904838672377,
    "submission_sha256": "a341c3219d2b248827b0d044f84983a4cfceefcec2696c76a9eed7fcc0db1d2c",
    "comp0_s4_nfev": 82, "comp0_s4_status": 2, "comp0_s4_cost": 6265.5361,
    "comp1_s4_nfev": 2400, "comp1_s4_status": 0, "comp1_s4_cost": 6259.8134,
}
EXP037_BASELINE_REF = {"score_percent": 51.42857142857143, "mAA_percent": 34.61538461538461,
                       "clusterness_percent": 100.0, "rel_rms": 0.009415623689514483}
EXP038_SAME_SEED_REF = {
    101: {"score_percent": 59.45945945945945, "mAA_percent": 42.30769230769231, "rel_rms": 0.007602646576304776},
    202: {"score_percent": 53.52112676056338, "mAA_percent": 36.538461538461526, "rel_rms": 0.008119816855359374},
    303: {"score_percent": 51.42857142857143, "mAA_percent": 34.61538461538461, "rel_rms": 0.008184349641583277},
}
EXP038_4SEED_REF = {"score_percent_mean": 52.8670, "mAA_percent_mean": 36.0577, "rel_rms_mean": 0.00828672}
EXP040_V3_3SEED_REF = {"score_percent_mean": 54.0124, "mAA_percent_mean": 37.1795, "rel_rms_mean": 0.008017}
COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}


def _base_stages(s4_stage_list):
    stages = [
        {"name": "S1_intrinsics_only", "active": "intr", "cap": S1_CAP, "loss": "soft_l1", "f_scale": 4.0},
        {"name": "S2_pose_points_fixed_intrinsics", "active": "pose", "cap": S2_CAP, "loss": "soft_l1", "f_scale": 4.0},
        {"name": "S3_joint_all", "active": "all", "cap": S3_CAP, "loss": "soft_l1", "f_scale": 4.0,
         "after_action": "reweight_cov"},
    ]
    for st in s4_stage_list:
        stages.append(dict(st))
    return stages


VARIANTS = {
    "V2_repro": {
        "tag": "V2_repro", "short": "V2_repro", "category": "v2_baseline_reproduction_diagnosis",
        "robust_mode": "reweight_cov", "s3_cap": S3_CAP, "s4_cap": V2_S4_CAP,
        "stages": _base_stages([
            {"name": "S4_joint_all_weighted_reweight", "active": "all", "cap": V2_S4_CAP,
             "loss": "soft_l1", "f_scale": 4.0, "weight_alpha": 1.0}]),
        "out_sub": "EXP-041_submission_V2_repro.csv",
        "label": "V2 baseline reproduction: EXP-040 soft reweighting (r>8px w=1/(1+((r-8)/4)^2), floor .02, weight>=80%/image, >=2 active/track), S3 cap1500, S4 weighted cap2400",
    },
    "C1_v2_budget4800": {
        "tag": "C1_v2_budget4800", "short": "C1", "category": "convergence_strategy_exact_v2_objective",
        "robust_mode": "reweight_cov", "s3_cap": S3_CAP, "s4_cap": C1_S4_CAP,
        "stages": _base_stages([
            {"name": "S4_joint_all_weighted_reweight", "active": "all", "cap": C1_S4_CAP,
             "loss": "soft_l1", "f_scale": 4.0, "weight_alpha": 1.0}]),
        "out_sub": "EXP-041_submission_C1_v2_budget4800.csv",
        "label": "C1 (preferred): exact V2 objective/weights unchanged, single weighted S4 stage cap 2400->4800, all else identical",
    },
    "C2_irls_continuation": {
        "tag": "C2_irls_continuation", "short": "C2", "category": "convergence_strategy_weight_continuation",
        "robust_mode": "reweight_cov_continuation", "s3_cap": S3_CAP, "s4_cap": "alpha0.5x400+alpha1.0x2400",
        "stages": _base_stages(C2_STAGES),
        "out_sub": "EXP-041_submission_C2_irls_continuation.csv",
        "label": "C2 (secondary): from S3, weights w^0.5 (cap400) then exact V2 weights w=w^1.0 (cap2400); final stage optimizes exact V2 objective",
    },
}

PRE_REG = {
    "experiment_id": "EXP-041",
    "title": "EXP-040 V2 coverage-aware soft-reweighting radial BA: convergence-stability diagnosis, same-objective convergence strategy, coverage verification and multi-seed replication (ETs)",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4, "NUMEXPR_NUM_THREADS": 4,
                "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, "
                 "metric scoring and eval-only diagnostics. GT never participates in track selection, residual weights/guards, "
                 "BA variables/residuals/loss/weights/bounds/initialization/stopping, convergence diagnosis, scene labels or "
                 "submission generation. Weights/guards use only S3 residuals; stopping uses scipy ftol/xtol/gtol only."),
    "development_note": ("Design based on stored EXP-040 results plus two transparent GT-free development probes using a temporary "
                         "script (deleted before delivery; no GT/metric used): (a) comp1 deterministic S3 -> weighted S4 exact V2 "
                         "objective cap 4500 converged at nfev 2437 (status=2 ftol, cost 6259.7159), so 2400 was only 37 evals short; "
                         "continued-weight probes alpha=[0.25,0.5,1.0] and [0.5,1.0] saved ~590/463 final-stage evals but spent "
                         "300+300 / 400 intermediate evals (total 2445/2374 nfev; no total saving), motivating C1 cap4800 and the "
                         "simplest 2-stage C2 [0.5(cap400) -> 1.0(cap2400)]; (b) seed202/303 comp1 exact V2 weights converged at "
                         "2412/2184 nfev (<4800). No threshold/weight grid, no GT-guided choice; caps fixed before the clean run."),
    "hypotheses": {
        "H0_v2_reproduction": ("Deterministic EXP-040 V2 (S1/S2/S3 60/150/1500 unweighted + weights frozen at S3 + weighted S4 cap2400) "
                               "reproduces stored EXP-040 V2 exactly: comp0/comp1 S4 nfev 82/2400, status 2/0, cost 6265.536/6259.813, "
                               "weights loss 0.265%/0.639% (>8px obs 44/98, w<0.5 28/54, w<0.1 13/31, guard 0, track floor 1/5), "
                               "metric 57.5342%/40.3846%/100% (A=21/52), centers absMed 0.025174 m/relRMS 0.8718%, submission sha equal."),
        "H1_bottleneck_diagnosis": ("V2 comp1 weighted S4 cap 2400 is a flat-valley slow-tail convergence issue, not divergence/local-min: "
                                    "cost keeps decreasing, last-step relative cost reduction is still above ftol=1e-7, so only a small "
                                    "fraction of extra iterations is needed for ftol termination; xtol/gtol are not binding. Weighting "
                                    "only 1.128% of obs modestly worsens effective-weight spread/Gauss-Newton conditioning but the base BA "
                                    "already has a huge scaled condition number and a long flat valley (unweighted S3 needed 474 evals). "
                                    "No GT used for diagnosis/stopping."),
        "H2_C1_same_objective_budget": ("Exact V2 objective and weights with S4 cap raised 2400->4800 (single stage, same loss/bounds/"
                                        "x_scale='jac'/tolerances) yields final strict convergence status=2, nfev<4800 on both components "
                                        "and metric/center not worse than V2 (expected comp1 nfev ~2.44k). No tolerance relaxation."),
        "H3_C2_weight_continuation": ("Secondary: continuation w^0.5 (cap400) then exact V2 w (cap2400) from S3 converges final stage "
                                      "status=2 with fewer final-stage evals (~1.97k) but similar or greater total weighted nfev (~2.37k) and "
                                      "time than C1; final stage minimizes the exact V2 objective. Intermediate stages are warm-start only."),
        "H4_coverage": ("All runs retain 2000/2000 tracks and all observations; zero zero-observation images; per-image retained weight "
                        "fraction >=0.80; per-track >=2 obs with weight>=0.5; pair coverage full or nearly full; guard never needs to bind; "
                        "coverage is identical in nature across C1/C2/seeds (no GT-derived weighting)."),
        "H5_multi_seed": ("C1 on seeds 101/202/303 (EXP-038 random_uniform_multiview_2000 rule) full flow yields 3/3 final strict "
                          "convergence status=2 non-cap and coverage/clusterness 100%; mean score/mAA and relRMS compared against "
                          "EXP-038 same-seed baseline (54.8031/37.8205/0.7969%) with no post-hoc tuning."),
    },
    "fixed_design": {
        "reuse": "EXP-033..040 read-only in-memory modules; ETs featureout keypoints/matches; pinhole jointR per selection; EXP-037 sqc radial config; EXP-040 V2 weight rule.",
        "primary_radial_config": PRIMARY_CFG,
        "ba_optimizer": {"method": "trf", "loss": "soft_l1", "f_scale": 4.0, "x_scale": "jac",
                         "xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7, "bounds": "same as EXP-037 sqc (s' in [0.55,1.45], |q|<=0.4, f/f0 in [0.5,1.5], |k|<=1)"},
        "stages_common": {"S1": ["intr", 60], "S2": ["pose", 150], "S3": ["all", 1500, "after_action=reweight_cov"]},
        "soft_reweight_rule": {
            "identical_to_EXP_040_V2": True,
            "thr_px": OUTLIER_THR_PX, "scale_px": REWEIGHT_SCALE_PX, "w_floor": REWEIGHT_W_FLOOR,
            "per_image_retained_weight_frac_min": COV_KEEP_FRAC, "per_track_min_active": 2, "per_track_min_weight": 0.5,
            "formula": "w=1 if r<=8px else 1/(1+((r-8)/4)^2), floor 0.02 at S3 residuals; if per-image sum(w)/n_img<0.8 raise toward 1; per track raise lowest-residual weights to >=0.5 until >=2 active; frozen at S3; residual rows scaled by sqrt(w), loss soft_l1 f_scale=4; no obs/track deletion.",
        },
        "variants": {
            "V2_repro": {"S4_cap": V2_S4_CAP, "weight_alpha": 1.0, "note": "baseline reproduction with trace/condition diagnostics"},
            "C1_v2_budget4800": {"S4_cap": C1_S4_CAP, "weight_alpha": 1.0, "note": "exact V2 objective, same weights/model/loss/bounds/tolerances; only S4 budget raised"},
            "C2_irls_continuation": {"stages": C2_STAGES, "note": "w^0.5 cap400 then exact w^1.0 cap2400; final stage exact V2 objective; intermediate stage differs (warm start only)"},
        },
        "diagnosis": "V2_repro comp1/comp0 S4 solver trace (accepted cost/step/gradient samples, last steps), weight distribution/downweighted counts/effective IRLS weights, S3 unweighted vs S4-start/final weighted Gauss-Newton Hessian condition number via exact block Schur complement (column-normalized and unscaled), parameter column norms/x_scale, stage costs/RMS, guard/coverage. All GT-free.",
        "selection": "main strategy chosen after deterministic evaluation before multi-seed: deterministic gate requires both components final-stage success/status=2/nfev<cap, ok_ba_converged, clusterness 100%, coverage_ok, metric/center non-inferior to reproduced V2 within numerical tolerance (score/mAA >= V2 - 1e-4 pp; rel/abs center metrics <= V2 + 1e-4 pp / +1e-4 m), scene guard<=1.25. Prefer C1 if it passes gate (exact V2 objective throughout, simplest); else C2 if it passes; else fallback to best converged candidate or C1 and mark overall negative.",
        "seeds": SEEDS,
        "seed_rule": "EXP-038 random_uniform_multiview_2000: np.random.default_rng([seed,cid]).choice(valid len>=3 pool, 2000, replace=False), same rule as EXP-038/040.",
        "evaluation": "EXP-035..040 Umeyama center eval + third_party/metric.py via EXP-034 helpers (temporary filtered GT/threshold in EXP-041_tmp, cleaned); GT-free labels cluster0/cluster1/outliers.",
    },
    "criteria": {
        "sanity": "static sanity (orientation unit test, pycolmap SIMPLE_RADIAL formula, synthetic radial BA, pinhole equivalence) + RA/TA/tracks-pool reproduction + every run/stage analytic Jacobian FD passed.",
        "v2_reproduction": "V2_repro matches stored EXP-040 V2: S4 comp0/comp1 nfev 82/2400, status 2/0, costs 6265.536/6259.813 (within 1e-6), weight loss/over-threshold/guard stats, four center metrics (<1e-9), metric 57.5342/40.3846/100 (<1e-9), submission sha256 identical.",
        "coverage_ok": "every run/component: zero_obs_images=0; all 2000 tracks and all selected observations retained; per-image retained weight fraction >=0.80; per-track >=2 obs weight>=0.5; pair coverage recorded; no weight derived from GT.",
        "deterministic_candidate_positive": "candidate (C1/C2) both components final stage success, status=2 (ftol) and nfev<cap, ok_ba_converged=True; clusterness=100%; coverage_ok; metric/center non-inferior to reproduced V2: score >= V2_score-1e-4 pp, mAA >= V2_mAA-1e-4 pp, abs_median <= V2_abs_median+1e-4 m, abs_rms <= V2_abs_rms+1e-4 m, rel_median <= V2_rel_median+1e-4 pp, rel_rms <= V2_rel_rms+1e-4 pp; per-GT-scene rel-median ratio <=1.25.",
        "main_selection": "prefer C1 if deterministic_candidate_positive; else C2 if deterministic_candidate_positive; else C1 (mark failure).",
        "multi_seed_positive": ("main strategy seeds 101/202/303 full pipeline: 3/3 seeds both components final stage success, status=2 and nfev<cap (non-cap); 3/3 clusterness=100%; 3/3 coverage_ok; 3-seed mean score > 54.8031% (EXP-038 same-seed mean) AND mean mAA > 37.8205%; 3-seed mean relRMS <= 0.796894% (EXP-038 same-seed mean). Report mean+-std/range, per-seed deltas vs same-seed EXP-038, vs EXP-038 4-seed ref, EXP-040 V3 and COLMAP refs, any seed collapse/anomaly; no threshold/weight tuning."),
        "classification": "overall_positive = sanity & v2_reproduction & deterministic_main_positive & multi_seed_positive. convergence_success = deterministic main strict convergence & 3/3 seeds final strict convergence & clusterness/coverage ok. metric_positive = deterministic metric/center non-inferior & multi-seed mean metric/center criteria. Verdict positive if overall_positive; partial/convergence_success_metric_partial if convergence_success and not metric_positive; negative otherwise.",
    },
    "resource_budget": {"cpu_threads": 4, "target_total_wall_s": [360, 540], "gpu": "none", "kaggle_submission": False, "seeds": SEEDS},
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
    pat = re.compile(r"^EXP-0(3[3-9]|40)_")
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
# Condition number / parameter-scale diagnostics (GT-free, exact block Schur)
# ---------------------------------------------------------------------------
def gn_condition_diag(model, x, fs=4.0):
    t0 = time.perf_counter()
    r = np.asarray(model.residual(x), dtype=np.float64).reshape(-1)
    nr = len(r)
    rho_sqrt = (1.0 + (r / fs) ** 2) ** (-0.25)  # sqrt of soft_l1 IRLS weight rho'(z), z=(r/fs)^2
    J = model.jacobian(x)
    if J.shape[0] > nr:
        J = J[:nr]
    Je = (sp.diags(rho_sqrt, format="csr") @ J).tocsr()
    n_p = model.n_params
    P = model.P
    p0 = model.point_offset
    p1 = model.rot_offset
    cam_cols = np.concatenate([np.arange(0, p0, dtype=np.int64), np.arange(p1, n_p, dtype=np.int64)])
    n_cam = len(cam_cols)
    Jp = Je[:, p0:p1].tocsr()
    Jc = Je[:, cam_cols].tocsr()
    col_norms = np.sqrt(np.asarray(Je.power(2).sum(axis=0)).ravel())
    stats = {
        "n_params": int(n_p), "n_cam_params": int(n_cam), "n_point_params": int(3 * P),
        "n_residual_rows": int(nr),
        "col_norm_min": float(col_norms.min()), "col_norm_median": float(np.median(col_norms)),
        "col_norm_max": float(col_norms.max()),
        "col_norm_max_over_min": float(col_norms.max() / max(col_norms.min(), 1e-30)),
        "col_norm_cam_min_max": [float(col_norms[cam_cols].min()), float(col_norms[cam_cols].max())],
        "col_norm_point_min_max": [float(col_norms[p0:p1].min()), float(col_norms[p0:p1].max())],
    }
    Hpp_sp = (Jp.T @ Jp).tocoo()
    Hpp = np.zeros((P, 3, 3), dtype=np.float64)
    np.add.at(Hpp, (Hpp_sp.row // 3, Hpp_sp.row % 3, Hpp_sp.col % 3), Hpp_sp.data)
    Hcc_raw = (Jc.T @ Jc).toarray()
    Hcp_dense = (Jc.T @ Jp).toarray()

    def _cond_from_blocks(Hpp_b, Hcc_b, Hcp_b):
        invHpp = np.linalg.pinv(Hpp_b, rcond=1e-12, hermitian=True)
        M = np.einsum("ipj,pjk->ipk", Hcp_b, invHpp, optimize=True)
        S = Hcc_b - np.einsum("ipl,kpl->ik", M, Hcp_b, optimize=True)
        S = 0.5 * (S + S.T)
        evS = np.linalg.eigvalsh(S)
        evP = np.linalg.eigvalsh(Hpp_b).reshape(-1)
        ev = np.concatenate([evS, evP])
        pos = ev[ev > max(float(ev.max()), 1.0) * 1e-14]
        if pos.size == 0:
            return {"cond": None, "n_pos": 0}
        emax = float(ev.max()); emin = float(pos.min())
        return {"cond": float(emax / emin), "lambda_max": emax, "lambda_min_positive": emin,
                "n_pos": int(pos.size),
                "n_neg_below_tol": int(np.sum(ev < -max(float(ev.max()), 1.0) * 1e-9)),
                "cond_schur_only": float(np.linalg.cond(S)) if np.all(np.isfinite(S)) else None}

    Hcp_3 = Hcp_dense.reshape(n_cam, P, 3)
    stats["unscaled"] = _cond_from_blocks(Hpp, Hcc_raw, Hcp_3)
    cs = 1.0 / np.where(col_norms > 0, col_norms, 1.0)
    cs_p = cs[p0:p1].reshape(P, 3)
    cs_c = cs[cam_cols]
    Hpp_s = Hpp * (cs_p[:, :, None] * cs_p[:, None, :])
    Hcc_s = Hcc_raw * (cs_c[:, None] * cs_c[None, :])
    Hcp_s = Hcp_3 * (cs_c[:, None, None] * cs_p[None, :, :])
    stats["column_normalized"] = _cond_from_blocks(Hpp_s, Hcc_s, Hcp_s)
    stats["time_s"] = float(time.perf_counter() - t0)
    return stats


# ---------------------------------------------------------------------------
# Solver with optional GT-free convergence trace
# ---------------------------------------------------------------------------
def solve_subset_041(model, x_full, active, max_nfev, loss, f_scale, x_scale="jac",
                     xtol=1e-7, ftol=1e-7, gtol=1e-7, trace=None):
    active = np.asarray(active, dtype=np.int64)
    base = x_full.copy()
    if active.size == 0:
        return x_full, {"success": True, "status": 99, "message": "no free variables", "nfev": 0, "njev": 0,
                        "optimality": 0.0, "cost": None, "time_s": 0.0}, trace
    if trace is not None:
        trace.setdefault("accepted", [])
        trace.setdefault("fun_costs", [])
        trace.setdefault("n_fun_calls", 0)
        trace.setdefault("n_jac_calls", 0)
        trace.setdefault("prev_u", None)
        trace["grad_stride"] = int(trace.get("grad_stride", 20))

    def fun(u):
        x = base.copy(); x[active] = u
        r = model.residual(x)
        if trace is not None:
            trace["n_fun_calls"] += 1
            k = trace["n_fun_calls"]
            if k <= 30 or k % 10 == 0:
                trace["fun_costs"].append((int(k), float(E33.robust_cost_soft_l1(r, f_scale))))
        return r

    def jac(u):
        x = base.copy(); x[active] = u
        J = model.jacobian(x)[:, active]
        if trace is not None:
            k = trace["n_jac_calls"]
            trace["n_jac_calls"] += 1
            xa = np.asarray(u, dtype=np.float64).copy()
            step_norm = 0.0; step_max = 0.0; rel_step = 0.0
            if trace["prev_u"] is not None:
                du = xa - trace["prev_u"]
                step_norm = float(np.linalg.norm(du)); step_max = float(np.max(np.abs(du)))
                rel_step = float(np.linalg.norm(du / np.maximum(np.abs(xa), 1e-12)))
            trace["prev_u"] = xa
            do_grad = (k < 3) or (k % trace["grad_stride"] == 0)
            rec = {"iter": int(k), "nfev_at_jac": int(trace["n_fun_calls"]),
                   "step_norm": step_norm, "step_max": step_max, "rel_step": rel_step}
            if do_grad:
                rr = model.residual(x)
                c_acc = float(E33.robust_cost_soft_l1(rr, f_scale))
                zz = (rr / f_scale) ** 2
                g = np.asarray(J.T @ (rr / np.sqrt(1.0 + zz))).reshape(-1)
                rec.update({"cost": c_acc, "grad_inf": float(np.max(np.abs(g))) if g.size else 0.0,
                            "grad_l2": float(np.linalg.norm(g)) if g.size else 0.0,
                            "jtr_inf": float(np.max(np.abs(J.T @ rr))) if g.size else 0.0})
            else:
                rec["cost"] = None
            trace["accepted"].append(rec)
        return J

    lb, ub = model.bounds(); lb = lb[active]; ub = ub[active]
    u0 = base[active].copy()
    t0 = time.perf_counter()
    res = least_squares(fun, u0, jac=jac, method="trf", loss=loss, f_scale=f_scale, x_scale=x_scale,
                        max_nfev=max_nfev, xtol=xtol, ftol=ftol, gtol=gtol, bounds=(lb, ub), verbose=0)
    dt = time.perf_counter() - t0
    x_new = base.copy(); x_new[active] = res.x
    rinfo = {"success": bool(res.success), "status": int(res.status), "message": str(res.message),
             "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
             "cost": float(res.cost), "time_s": float(dt)}
    return x_new, rinfo, trace


def summarize_trace(trace, rinfo, model, x_final, active, fs=4.0):
    if trace is None:
        return None
    acc = trace["accepted"]
    # interpolate/search nearest sample costs for reporting at key jac iterations
    costs_at = {r["iter"]: r["cost"] for r in acc if r.get("cost") is not None}
    iters = sorted(costs_at.keys())
    sample_iters = [0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1200, 1600, 1800, 2000, 2100, 2200, 2300, 2350, 2400]
    samples = []
    for it in sample_iters:
        if it in costs_at:
            rec = next(r for r in acc if r["iter"] == it)
            samples.append({"iter": int(it), "nfev_at_jac": rec.get("nfev_at_jac"), "cost": costs_at[it],
                            "step_norm": rec.get("step_norm"), "grad_inf": rec.get("grad_inf")})
    # last 12 unique accepted samples (prefer every-jac step info even if cost None)
    last = [dict(r) for r in acc[-12:]]
    # fill cost for entries with None by nearest previous known
    last_cost = None
    for r in last:
        if r.get("cost") is not None:
            last_cost = r["cost"]
        elif last_cost is not None:
            r["cost_prev_known"] = last_cost
    # final state diagnostics
    r_fin = np.asarray(model.residual(x_final), dtype=np.float64).reshape(-1)
    cost_fin_calc = float(E33.robust_cost_soft_l1(r_fin, fs))
    J_fin = model.jacobian(x_final)[:, active]
    z_fin = (r_fin / fs) ** 2
    g_fin = np.asarray(J_fin.T @ (r_fin / np.sqrt(1.0 + z_fin))).reshape(-1)
    # consecutive known cost differences
    known = [(r["iter"], r["cost"]) for r in acc if r.get("cost") is not None]
    if len(known) >= 2:
        it0, c0 = known[-2]; it1, c1 = known[-1]
        dF = c0 - c1
        rel_dF = dF / max(abs(c0), 1e-30)
        dF_per_iter = dF / max(it1 - it0, 1)
    else:
        dF = rel_dF = dF_per_iter = None
    # final actual reduction vs scipy rinfo cost
    out = {
        "n_fun_calls": int(trace["n_fun_calls"]), "n_jac_calls": int(trace["n_jac_calls"]),
        "njev_reported": int(rinfo["njev"]), "nfev_reported": int(rinfo["nfev"]),
        "status": int(rinfo["status"]), "success": bool(rinfo["success"]), "message": rinfo["message"],
        "scipy_optimality": float(rinfo["optimality"]), "scipy_cost": float(rinfo["cost"]),
        "cost_final_calc": cost_fin_calc,
        "final_grad_inf_calc": float(np.max(np.abs(g_fin))) if g_fin.size else 0.0,
        "final_grad_l2_calc": float(np.linalg.norm(g_fin)) if g_fin.size else 0.0,
        "final_jtr_inf_calc": float(np.max(np.abs(J_fin.T @ r_fin))) if g_fin.size else 0.0,
        "last_known_cost_pair": {"iter0": int(it0), "cost0": c0, "iter1": int(it1), "cost1": c1,
                                 "dF": dF, "rel_dF": rel_dF, "dF_per_iter": dF_per_iter,
                                 "rel_dF_over_ftol_1e-7": (rel_dF / 1e-7 if rel_dF is not None else None)} if len(known) >= 2 else None,
        "samples": samples,
        "last_12_accepted": last,
        "fun_costs_head": trace["fun_costs"][:12],
        "fun_costs_tail": trace["fun_costs"][-12:],
    }
    return out


# ---------------------------------------------------------------------------
# Extra GT-free weight / coverage diagnostics
# ---------------------------------------------------------------------------
def compute_extra_weight_diag(pc, err, nodes, w_base, fs=4.0, label="s3"):
    obs = pc["obs"]; obs_point, obs_node = obs[0], obs[1]; sel = pc["sel"]
    err = np.asarray(err, dtype=np.float64)
    w = np.asarray(w_base, dtype=np.float64)
    n_nodes = len(nodes); P = len(sel)
    stats_w = E33.stats(w.tolist())
    pct = {f"p{q}": float(np.percentile(w, q)) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)}
    w_eff = w / np.sqrt(1.0 + w * (err ** 2) / (fs ** 2))
    w_eff_unw = 1.0 / np.sqrt(1.0 + (err ** 2) / (fs ** 2))
    def _q(a):
        return {"min": float(a.min()), "p1": float(np.percentile(a, 1)), "median": float(np.median(a)),
                "mean": float(a.mean()), "p99": float(np.percentile(a, 99)), "max": float(a.max()),
                "max_over_min": float(a.max() / max(a.min(), 1e-30)),
                "frac_lt_0.1": float((a < 0.1).mean()), "frac_lt_0.5": float((a < 0.5).mean())}
    per_image = {}
    max_loss_frac = 0.0; max_loss_node = None
    for ci, nm in enumerate(nodes):
        idx = np.where(obs_node == ci)[0]
        n_i = int(len(idx))
        wi = w[idx]; ei = err[idx]
        retain = float(wi.sum() / n_i) if n_i else 1.0
        loss = 1.0 - retain
        if loss > max_loss_frac:
            max_loss_frac = loss; max_loss_node = nm
        per_image[nm] = {
            "n_obs": n_i, "n_w_lt_1": int((wi < 1.0 - 1e-12).sum()),
            "n_w_le_0.5": int((wi <= 0.5).sum()), "n_w_lt_0.5": int((wi < 0.5).sum()),
            "n_w_lt_0.1": int((wi < 0.1).sum()), "n_gt_8px": int((ei > 8.0).sum()),
            "n_gt_8px_frac": float((ei > 8.0).mean()) if n_i else 0.0,
            "weight_sum": float(wi.sum()), "retained_weight_frac": retain,
            "eff_weight_frac": float(w_eff[idx].sum() / n_i) if n_i else 1.0,
            "weight_min": float(wi.min()) if n_i else 1.0,
            "weight_mean": float(wi.mean()) if n_i else 1.0,
            "residual_max_px": float(ei.max()) if n_i else 0.0,
        }
    lens = np.array([len(tr["members"]) for tr in sel], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    per_track_dw = np.zeros(P, dtype=np.int64)
    per_track_active = np.zeros(P, dtype=np.int64)
    for p in range(P):
        a, b = int(offs[p]), int(offs[p + 1])
        per_track_dw[p] = int((w[a:b] < 1.0 - 1e-12).sum())
        per_track_active[p] = int((w[a:b] >= 0.5).sum())
    return {
        "label": label, "fs": float(fs),
        "thresholds": {"thr_px": OUTLIER_THR_PX, "scale_px": REWEIGHT_SCALE_PX, "w_floor": REWEIGHT_W_FLOOR},
        "n_obs": int(len(w)), "n_tracks": int(P),
        "n_downweighted_lt1": int((w < 1.0 - 1e-12).sum()),
        "n_at_floor": int((w <= REWEIGHT_W_FLOOR + 1e-12).sum()),
        "n_obs_gt_8px": int((err > 8.0).sum()),
        "frac_obs_gt_8px": float((err > 8.0).mean()),
        "n_w_lt_0.5": int((w < 0.5).sum()), "n_w_lt_0.1": int((w < 0.1).sum()),
        "weight_stats": stats_w, "weight_percentiles": pct,
        "weight_loss_fraction": float(1.0 - w.mean()),
        "effective_irls_weight_stats_weighted": _q(w_eff),
        "effective_irls_weight_stats_unweighted": _q(w_eff_unw),
        "downweighted_tracks": int((per_track_dw > 0).sum()),
        "max_downweighted_obs_in_one_track": int(per_track_dw.max()) if P else 0,
        "min_active_ge_0_5_per_track": int(per_track_active.min()) if P else 0,
        "per_image": per_image,
        "max_single_image_weight_loss_frac": float(max_loss_frac),
        "max_single_image_weight_loss_node": max_loss_node,
    }


# ---------------------------------------------------------------------------
# Radial variant runner (adapted read-only from EXP-040; V2 exact path preserved)
# ---------------------------------------------------------------------------
def run_radial_variant_041(cfg, pc, init_state, r0_sq, nodes, Kinfo, stages, robust_mode="reweight_cov",
                           kps=None, trace_stage_names=(), do_cond=True):
    t_var0 = time.perf_counter()
    comp = pc["comp"]
    component_id = int(comp["component_id"])
    root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    gauge_fixed = pc["gauge_fixed"]
    root = int(root_idx)
    orig_pc = pc
    cur_pc = pc
    state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in init_state.items()}
    base_weights = None
    final_weights = None
    history = []
    filter_infos = []
    reweight_infos = []
    jac_checks = []
    jac_first = None
    traces = {}
    cond_diag = {}
    weight_diag_s3 = None
    ev_init_orig_pin = M40.eval_state_on_040(orig_pc, init_state, r0_sq, (4.0,), sqrt_w=None)
    cov_before = {f"comp{component_id}": M40.coverage_stats_040(nodes, orig_pc["obs"][1], orig_pc["obs"][0], len(orig_pc["sel"]))}

    for stg in stages:
        obs = cur_pc["obs"]
        obs_point = obs[0]
        alpha = stg.get("weight_alpha", None)
        if alpha is not None:
            if base_weights is None:
                raise RuntimeError("weighted stage requested before weights computed")
            weights = base_weights if float(alpha) == 1.0 else (base_weights ** float(alpha))
            sqrt_w = np.sqrt(weights)
            is_weighted = True
        else:
            weights = None
            sqrt_w = None
            is_weighted = False
        model = M40.build_model_040(cfg, state, cur_pc, obs, f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w)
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
        trace = {"accepted": [], "fun_costs": [], "n_fun_calls": 0, "n_jac_calls": 0, "prev_u": None,
                 "grad_stride": 20} if stg["name"] in trace_stage_names else None
        x_new, rinfo, trace = solve_subset_041(model, x_base, active, int(stg["cap"]), loss, fs,
                                                x_scale=BA_TOLS["x_scale"], xtol=BA_TOLS["xtol"],
                                                ftol=BA_TOLS["ftol"], gtol=BA_TOLS["gtol"], trace=trace)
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
            "weight_alpha": (None if alpha is None else float(alpha)),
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
        if weights is not None:
            rec["stage_weight_loss_fraction"] = float(1.0 - weights.mean())
            rec["stage_weight_stats"] = E33.stats(weights.tolist())
        if trace is not None:
            tr_sum = summarize_trace(trace, rinfo, model, x_new, active, fs)
            rec["solver_trace"] = tr_sum
            traces[stg["name"]] = tr_sum
        history.append(rec)
        act = stg.get("after_action")
        if act == "reweight_cov":
            winfo, w_new = M40.compute_cov_weights(cur_pc, err1, nodes)
            winfo["after_stage"] = stg["name"]
            winfo["rule"] = ("coverage-aware soft reweighting: w=1 for r<=8px, 1/(1+((r-8)/4)^2) for r>8px, floor 0.02; "
                             "per-image retained weight >=80%; per-track >=2 obs weight>=0.5; row scaling sqrt(w); no obs/track deletion")
            reweight_infos.append(winfo)
            base_weights = w_new
            weight_diag_s3 = compute_extra_weight_diag(cur_pc, err1, nodes, base_weights, fs=4.0, label="s3_unweighted_residual")
            cov_before = {f"comp{component_id}": winfo["coverage_after"]}
            if do_cond:
                try:
                    cond_diag["s3_unweighted"] = gn_condition_diag(model, x_new, 4.0)
                    m_w_start = M40.build_model_040(cfg, state, cur_pc, cur_pc["obs"], f_nodes, root_idx,
                                                    gauge_fixed, r0_sq, sqrt_w=np.sqrt(base_weights))
                    x_w_start = m_w_start.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
                    cond_diag["weighted_v2_start_at_s3"] = gn_condition_diag(m_w_start, x_w_start, 4.0)
                except Exception as ex:
                    cond_diag["error_at_s3"] = str(ex)

    final_stage = history[-1]
    final_fs = float(final_stage["f_scale_px"])
    final_pc = cur_pc
    final_alpha = final_stage.get("weight_alpha", None)
    if final_alpha is not None:
        final_weights = base_weights if float(final_alpha) == 1.0 else (base_weights ** float(final_alpha))
        sqrt_w_final = np.sqrt(final_weights)
        is_weighted_final = True
    else:
        final_weights = None
        sqrt_w_final = None
        is_weighted_final = False
    model_fin = M40.build_model_040(cfg, state, final_pc, final_pc["obs"], f_nodes, root_idx, gauge_fixed, r0_sq, sqrt_w=sqrt_w_final)
    x_fin = model_fin.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err_fin, z_fin = model_fin.obs_errors_px(x_fin)
    stats_fin = E35.reproj_stats(err_fin, final_pc["obs"][0], state["X"].shape[0])
    if is_weighted_final:
        stats_w_fin = E35.reproj_stats(err_fin * sqrt_w_final, final_pc["obs"][0], state["X"].shape[0])
    else:
        stats_w_fin = stats_fin
    r_obj_fin = model_fin.residual(x_fin)
    X_init_final = init_state["X"].copy()
    init_state_final = {"C": init_state["C"].copy(), "R": init_state["R"].copy(), "X": X_init_final,
                        "k": init_state["k"].copy(), "f": init_state["f"].copy()}
    model_init_fin = M40.build_model_040(cfg, init_state_final, final_pc, final_pc["obs"], f_nodes, root_idx, gauge_fixed,
                                         r0_sq, sqrt_w=sqrt_w_final)
    x_init_fin = model_init_fin.initial_x(init_state_final["X"], k_init=init_state_final["k"], f_init=init_state_final["f"])
    err_init_fin, z_init_fin = model_init_fin.obs_errors_px(x_init_fin)
    stats_init_fin = E35.reproj_stats(err_init_fin, final_pc["obs"][0], X_init_final.shape[0])
    if is_weighted_final:
        stats_w_init_fin = E35.reproj_stats(err_init_fin * sqrt_w_final, final_pc["obs"][0], X_init_final.shape[0])
    else:
        stats_w_init_fin = stats_init_fin
    r_obj_init = model_init_fin.residual(x_init_fin)
    if do_cond and is_weighted_final:
        try:
            cond_diag["weighted_final_at_final_state"] = gn_condition_diag(model_fin, x_fin, final_fs)
        except Exception as ex:
            cond_diag["error_at_final"] = str(ex)
    weight_diag_final = None
    if is_weighted_final:
        weight_diag_final = compute_extra_weight_diag(final_pc, err_fin, nodes, final_weights, fs=final_fs, label="final_weighted_residual")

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
    weighted_stage_nfev_total = int(sum(h["nfev"] for h in history if h.get("weighted")))
    total_nfev_all_stages = int(sum(h["nfev"] for h in history))
    info = {
        "method": cfg["name"], "k_mode": cfg["k_mode"], "f_mode": cfg["f_mode"], "param_mode": cfg["param_mode"],
        "robust_mode": robust_mode, "loss": final_stage["loss"], "final_f_scale_px": final_fs,
        "objective_is_weighted": bool(is_weighted_final), "final_weight_alpha": final_alpha,
        "final_stage_is_exact_v2_objective": bool(is_weighted_final and final_alpha is not None and float(final_alpha) == 1.0),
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
        "weight_diag_s3": weight_diag_s3, "weight_diag_final": weight_diag_final,
        "conditioning": cond_diag, "solver_traces": traces,
        "final_stage": final_stage["stage"], "final_stage_success": bool(final_stage["success"]),
        "final_stage_status": int(final_stage["status"]), "final_stage_nfev": int(final_stage["nfev"]),
        "final_stage_max_nfev": int(final_stage["max_nfev"]),
        "final_stage_iteration_cap_hit": bool(final_stage["nfev"] >= final_stage["max_nfev"]),
        "final_stage_strict_status2_noncap": strict_status2_final,
        "all_stages_success": all_stages_success, "any_stage_cap_hit": any_stage_cap_hit, "converged_final": conv_final,
        "weighted_stage_nfev_total": weighted_stage_nfev_total,
        "total_nfev_all_stages": total_nfev_all_stages,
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
        "full_obs_final_after_filter": None,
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
        "coverage_before": cov_before[f"comp{component_id}"],
        "coverage_after": M40.coverage_stats_040(nodes, final_pc["obs"][1], final_pc["obs"][0], len(final_pc["sel"]),
                                                 sqrt_w=sqrt_w_final),
        "coverage_integrity": {
            "zero_obs_images": M40.coverage_stats_040(nodes, final_pc["obs"][1], final_pc["obs"][0], len(final_pc["sel"]))["zero_obs_images"],
            "min_obs_image": int(np.bincount(final_pc["obs"][1], minlength=len(nodes)).min()),
            "min_retained_obs_frac": float((np.bincount(final_pc["obs"][1], minlength=len(nodes))
                                            / np.maximum(np.bincount(orig_pc["obs"][1], minlength=len(nodes)), 1)).min()),
            "min_retained_weight_frac": (None if not is_weighted_final else
                                         float((np.bincount(final_pc["obs"][1], weights=final_weights, minlength=len(nodes))
                                                / np.maximum(np.bincount(orig_pc["obs"][1], minlength=len(nodes)), 1)).min())),
            "n_tracks_after": int(len(final_pc["sel"])), "n_obs_after": int(len(final_pc["obs"][0])),
            "n_tracks_original": int(len(orig_pc["sel"])), "n_obs_original": int(len(orig_pc["obs"][0])),
            "all_tracks_and_obs_retained": bool(len(final_pc["sel"]) == len(orig_pc["sel"]) and len(final_pc["obs"][0]) == len(orig_pc["obs"][0])),
        },
    }
    return {"state": state, "info": info, "final_pc": final_pc}


# ---------------------------------------------------------------------------
# Flow one run (selection -> pinhole BA -> radial BA -> eval)
# ---------------------------------------------------------------------------
def run_flow_041(tag, category, label, sel_mode, seed, variant, out_sub_name, base, pipe,
                 trace_stage_names=(), trace_comps=(0, 1), do_cond=True):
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
    stages = [dict(s) for s in variant["stages"]]
    for cid in sorted(pinhole):
        pc = pinhole[cid]
        nodes = pc["comp"]["nodes"]
        init_state = M39.make_init_state_jointR(pc)
        r0_used, mean_r2_true = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
        t_names = tuple(trace_stage_names) if cid in trace_comps else ()
        rr = run_radial_variant_041(PRIMARY_CFG, pc, init_state, r0_used, nodes, base["Kinfo"], stages,
                                    robust_mode=variant["robust_mode"], kps=base["kps"],
                                    trace_stage_names=t_names, do_cond=do_cond)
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
        "s3_cap": int(variant["s3_cap"]), "s4_cap": variant["s4_cap"],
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


def log_run_041(rec):
    log(f"\n--- {rec['tag']} [{rec['category']}] {rec['label']} ---")
    for cid in (0, 1):
        sk = f"comp{cid}"
        ss = rec["selection"][sk]
        log(f"  [{sk}] selection: mode={ss['sampling_mode']} seed={ss['sampling_seed']} pool_valid={ss['n_pool_valid']} pool_len>=3={ss['n_pool_multiview_len3plus']} -> selected={ss['n_selected_tracks']} tracks / {ss['n_selected_observations']} obs (mean len {ss['selected_mean_length']:.3f}; ids_sha16={ss['selected_track_ids_sha256_16']})")
        ps = rec["pinhole_ba_summary"][sk]
        log(f"  [{sk}] pinhole fixedR nfev={ps['fixedR']['nfev']} status={ps['fixedR']['status']} cost {ps['fixedR']['cost_initial']:.3f}->{ps['fixedR']['cost_final']:.3f} | jointR nfev={ps['jointR']['nfev']} status={ps['jointR']['status']} cost {ps['jointR']['cost_initial']:.3f}->{ps['jointR']['cost_final']:.3f}")
        info = rec["ba"][sk]
        log(f"  [{sk}] radial: final_stage={info['final_stage']} success={info['final_stage_success']} status={info['final_stage_status']} nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} cap_hit={info['final_stage_iteration_cap_hit']} strict_status2_noncap={info['final_stage_strict_status2_noncap']} all_stages_success={info['all_stages_success']} any_stage_cap_hit={info['any_stage_cap_hit']} ok_ba_converged={info['ok_ba_converged']} strict_all_stages={info['strict_converged_all_stages']} weighted_stage_nfev_total={info['weighted_stage_nfev_total']} total_nfev_all_stages={info['total_nfev_all_stages']} exact_v2_objective={info['final_stage_is_exact_v2_objective']}")
        for h in info["stages"]:
            wtag = f" weighted(alpha={h['weight_alpha']})" if h["weighted"] else " unweighted"
            log(f"      [{h['stage']}]{wtag} cap={h['max_nfev']}: success={h['success']} status={h['status']} nfev={h['nfev']} njev={h['njev']} opt={h['optimality']:.3e} cost {h['data_cost_before']:.4f}->{h['data_cost_after']:.4f} (fs4 {h['data_cost_before_fs4']:.4f}->{h['data_cost_after_fs4']:.4f}; unw_fs4 {h['unweighted_cost_fs4_before']:.4f}->{h['unweighted_cost_fs4_after']:.4f}) | obs med {h['obs_median_before_px']:.4f}->{h['obs_median_after_px']:.4f} rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} | w_obs rms {h['weighted_obs_rms_before_px']:.4f}->{h['weighted_obs_rms_after_px']:.4f} | track rms {h['track_rms_before_px']:.4f}->{h['track_rms_after_px']:.4f} px | k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] t={h['time_s']:.2f}s jac_fd={h['jacobian_check_this_stage']['max_rel_err']:.2e} pass={h['jacobian_check_this_stage']['passed']}")
        for rw in info.get("reweights", []):
            log(f"      [REWEIGHT after {rw['after_stage']}] thr={rw['thr_px']}px scale={rw['scale_px']}px floor={rw['w_floor']} minKeepFrac={rw['per_image_keep_frac_min']}: obs {rw['n_obs']} (>thr {rw['n_obs_over_thr']}, {rw['frac_obs_over_thr']*100:.3f}%) removed={rw['n_obs_removed']} tracks {rw['n_tracks_before']}->{rw['n_tracks_after']} | weights min/med/mean/max={rw['weight_stats']['min']:.4f}/{rw['weight_stats']['median']:.4f}/{rw['weight_stats']['mean']:.4f}/{rw['weight_stats']['max']:.4f} loss_frac={rw['weight_loss_fraction']*100:.3f}% | w<0.5: {rw['n_obs_weight_lt_0p5']}, w<0.1: {rw['n_obs_weight_lt_0p1']} | per-image retained weight frac min/med/max={min(rw['per_image_retained_weight_frac'].values()):.4f}/{float(np.median(list(rw['per_image_retained_weight_frac'].values()))):.4f}/{max(rw['per_image_retained_weight_frac'].values()):.4f} guard_bind={rw['n_guard_binding_images']} | track_floor_tracks={rw['track_floor_applied_tracks']} min_active/track={rw['min_obs_active_ge_0p5_per_track']}")
        wd = info.get("weight_diag_s3")
        if wd:
            pe = wd["per_image"]
            log(f"      [WEIGHT DIAG S3] n_obs={wd['n_obs']} n_downweighted(w<1)={wd['n_downweighted_lt1']} n_at_floor={wd['n_at_floor']} >8px={wd['n_obs_gt_8px']} ({wd['frac_obs_gt_8px']*100:.3f}%) w<0.5={wd['n_w_lt_0.5']} w<0.1={wd['n_w_lt_0.1']} loss={wd['weight_loss_fraction']*100:.3f}% | per-image weight loss max={wd['max_single_image_weight_loss_frac']*100:.3f}% ({wd['max_single_image_weight_loss_node']}) | downweighted_tracks={wd['downweighted_tracks']} max_dw_obs/track={wd['max_downweighted_obs_in_one_track']} min_active>=0.5/track={wd['min_active_ge_0_5_per_track']} | eff IRLS w: min={wd['effective_irls_weight_stats_weighted']['min']:.5f} med={wd['effective_irls_weight_stats_weighted']['median']:.5f} max/min={wd['effective_irls_weight_stats_weighted']['max_over_min']:.1f} frac<0.1={wd['effective_irls_weight_stats_weighted']['frac_lt_0.1']*100:.3f}% frac<0.5={wd['effective_irls_weight_stats_weighted']['frac_lt_0.5']*100:.3f}% (unweighted max/min={wd['effective_irls_weight_stats_unweighted']['max_over_min']:.1f})")
            log("      [WEIGHT DIAG S3 per-image n_obs / w<1 / w<0.5 / w<0.1 / max_r / retained_frac]: " + "; ".join(f"{nm}:{d['n_obs']}/{d['n_w_lt_1']}/{d['n_w_lt_0.5']}/{d['n_w_lt_0.1']}/{d['residual_max_px']:.1f}/{d['retained_weight_frac']:.4f}" for nm, d in pe.items()))
        cdiag = info.get("conditioning") or {}
        for ck in ("s3_unweighted", "weighted_v2_start_at_s3", "weighted_final_at_final_state"):
            if ck in cdiag:
                cd = cdiag[ck]
                log(f"      [COND {ck}] n_params={cd['n_params']} (cam {cd['n_cam_params']}, pts {cd['n_point_params']}) col_norm min/med/max={cd['col_norm_min']:.2f}/{cd['col_norm_median']:.2f}/{cd['col_norm_max']:.2f} (ratio {cd['col_norm_max_over_min']:.1f}) | GN cond unscaled={cd['unscaled'].get('cond'):.3e} column_normalized={cd['column_normalized'].get('cond'):.3e} lambda_max_norm={cd['column_normalized'].get('lambda_max'):.3f} lambda_min_pos_norm={cd['column_normalized'].get('lambda_min_positive'):.3e}")
        wdf = info.get("weight_diag_final")
        if wdf:
            log(f"      [WEIGHT DIAG FINAL] n_downweighted={wdf['n_downweighted_lt1']} w<0.5={wdf['n_w_lt_0.5']} w<0.1={wdf['n_w_lt_0.1']} loss={wdf['weight_loss_fraction']*100:.3f}% eff IRLS w min={wdf['effective_irls_weight_stats_weighted']['min']:.5f} max/min={wdf['effective_irls_weight_stats_weighted']['max_over_min']:.1f} frac<0.1={wdf['effective_irls_weight_stats_weighted']['frac_lt_0.1']*100:.3f}% per-image max weight loss={wdf['max_single_image_weight_loss_frac']*100:.3f}% ({wdf['max_single_image_weight_loss_node']})")
        for tname, tr in (info.get("solver_traces") or {}).items():
            log(f"      [TRACE {tname}] nfev={tr['nfev_reported']} njev={tr['njev_reported']} status={tr['status']} success={tr['success']} scipy_opt={tr['scipy_optimality']:.3e} cost_final_calc={tr['cost_final_calc']:.4f} final_grad_inf_calc={tr['final_grad_inf_calc']:.3e} final_jtr_inf={tr['final_jtr_inf_calc']:.3e}")
            if tr.get("last_known_cost_pair"):
                lp = tr["last_known_cost_pair"]
                log(f"        last known accepted samples: iter {lp['iter0']}->{lp['iter1']} cost {lp['cost0']:.4f}->{lp['cost1']:.4f} dF={lp['dF']:.3e} rel_dF={lp['rel_dF']:.3e} rel_dF/ftol(1e-7)={lp['rel_dF_over_ftol_1e-7']:.2f}")
            log("        samples(iter:nfev_at_jac:cost:step_norm:grad_inf): " + "; ".join(f"{s['iter']}:{s.get('nfev_at_jac')}:{s['cost']:.4f}:{(s['step_norm'] or 0):.2e}:{('%.2e' % s['grad_inf']) if s.get('grad_inf') is not None else 'NA'}" for s in tr.get("samples", [])))
            if tr.get("last_12_accepted"):
                log("        last12(iter:nfev:cost_or_prev:step_norm:max_step): " + "; ".join(f"{r['iter']}:{r['nfev_at_jac']}:{('%.4f' % r['cost']) if r.get('cost') is not None else ('prev=%.4f' % r['cost_prev_known'] if r.get('cost_prev_known') is not None else 'NA')}:{r['step_norm']:.2e}:{r['step_max']:.2e}" for r in tr["last_12_accepted"]))
        rb, ra = info["reproj_before"], info["reproj_after"]
        wb, wa = info["weighted_reproj_before"], info["weighted_reproj_after"]
        log(f"      final dataset ({info['n_points']} tracks/{info['n_obs']} obs): cost_final_obj {info['cost_initial_final_dataset_final_objective']:.4f}->{info['cost_final_final_dataset_final_objective']:.4f} (fs4 {info['cost_initial_final_dataset_fs4']:.4f}->{info['cost_final_final_dataset_fs4']:.4f}, unw_fs4 {info['unweighted_cost_fs4_initial_final_dataset']:.4f}->{info['unweighted_cost_fs4_final_final_dataset']:.4f}) | obs med {rb['obs']['median_px']:.4f}->{ra['obs']['median_px']:.4f} rms {rb['obs']['rms_px']:.4f}->{ra['obs']['rms_px']:.4f} | weighted obs med {wb['obs']['median_px']:.4f}->{wa['obs']['median_px']:.4f} rms {wb['obs']['rms_px']:.4f}->{wa['obs']['rms_px']:.4f} | track rms {rb['track_rms']['rms_px']:.4f}->{ra['track_rms']['rms_px']:.4f} (weighted {wb['track_rms']['rms_px']:.4f}->{wa['track_rms']['rms_px']:.4f}) | improved(obj)={info['reproj_improved_from_init']} improved(unw)={info['reproj_improved_unweighted_from_init']}")
        ks, frs = info["k_stats"], info["f_ratio_stats"]
        ca = info["coverage_after"]
        ci = info["coverage_integrity"]
        log(f"      params: k [{ks['min']:+.5f},{ks['max']:+.5f}] max|k|={info['k_max_abs']:.5f} k_hits={info['k_bound_hit_count']} | f_ratio [{frs['min']:.5f},{frs['max']:.5f}] f_hits={info['f_bound_hit_count']} | corner_scale [{info['corner_radial_scale_1_plus_k_r2']['min']:.4f},{info['corner_radial_scale_1_plus_k_r2']['max']:.4f}] | minDepth={info['min_depth_after']:.4f} | gauge={info['gauge']['gauge_coord_abs_err']:.1e} root={info['gauge']['root_center_max_abs']:.1e} rootrot={info['gauge']['root_rotation_change_deg']:.1e} | depths_ok={info['all_depths_positive_after']} bounds_ok={info['constraints_ok']} gauge_ok={info['gauge_ok']} finite_ok={info['finite_ok']} | opt_time={info['time_opt_s']:.2f}s")
        log(f"      coverage: obs/tracks={current_nobs_tracks(info)} zero_obs={len(ci['zero_obs_images'])} min_obs_image={ci['min_obs_image']} min_retained_obs_frac={ci['min_retained_obs_frac']:.4f} min_retained_weight_frac={ci['min_retained_weight_frac']} all_tracks_obs_retained={ci['all_tracks_and_obs_retained']} | per-image obs min/med/max={ca['min_obs_image']}/{ca['median_obs_image']:.1f}/{ca['max_obs_image']} pair={ca['pair_covered']}/{ca['pair_possible']} pairs_lt5={ca['pairs_lt5']}")
    cs = rec["centers_summary"]; ms = rec["metric_summary"]
    log(f"  EVAL {rec['tag']}: absMed={cs['abs_median']:.6f} absRMS={cs['abs_rms']:.6f} relMed={cs['rel_median']*100:.4f}% relRMS={cs['rel_rms']*100:.4f}% | score={ms['score_percent']:.4f}% mAA={ms['mAA_percent']:.4f}% cluster={ms['clusterness_percent']:.1f}% A={ms['A_over_52'][0]}/{ms['A_over_52'][1]} | rot_med={rec['rotation_global_median_deg']:.3f}deg | sub={rec['submission_file']} sha={rec['submission_sha256'][:16]}.. | time={rec['timings_s']['total_s']:.2f}s (pinhole {rec['timings_s']['pinhole_ba_s']:.2f}, radial {rec['timings_s']['radial_ba_s']:.2f}, eval {rec['timings_s']['eval_s']:.2f})")
    for sc, d in cs["per_scene"].items():
        if "abs_median" in d:
            log(f"      [{sc}] absMed={d['abs_median']:.5f} relMed={d['rel_median']*100:.4f}% relRMS={d['rel_rms']*100:.4f}% Horn mAA={d['horn_mAA']} hits={d['horn_hits']}")
    for pg, d in ms["per_gt_scene"].items():
        log(f"      metric[{pg}] -> {d['user_scene']}: mAA={d['mAA']*100:.2f}% beyond={d['hits_beyond_to_dec']} hits={d['hits_by_threshold']}")


def current_nobs_tracks(info):
    return f"{info['n_obs']}/{info['n_points']} (orig {info['n_obs_original']}/{info['n_points_original']})"


# ---------------------------------------------------------------------------
# Checks / criteria helpers
# ---------------------------------------------------------------------------
def check_coverage_041(rec):
    reasons = []
    per_comp = {}
    for ck in ("comp0", "comp1"):
        info = rec["ba"][ck]
        ci = info["coverage_integrity"]
        ca = info["coverage_after"]
        ok = True
        if len(ci["zero_obs_images"]) > 0:
            ok = False; reasons.append(f"{ck}: zero_obs_images={len(ci['zero_obs_images'])}")
        if not ci["all_tracks_and_obs_retained"]:
            ok = False; reasons.append(f"{ck}: tracks/obs not all retained")
        if ci["min_retained_obs_frac"] < COV_KEEP_FRAC - 1e-9:
            ok = False; reasons.append(f"{ck}: min_retained_obs_frac={ci['min_retained_obs_frac']:.4f}<0.8")
        if ci["min_obs_image"] < COV_MIN_OBS_IMAGE:
            ok = False; reasons.append(f"{ck}: min_obs_image={ci['min_obs_image']}<{COV_MIN_OBS_IMAGE}")
        if info["objective_is_weighted"]:
            if ci["min_retained_weight_frac"] is None or ci["min_retained_weight_frac"] < COV_KEEP_FRAC - 1e-9:
                ok = False; reasons.append(f"{ck}: min_retained_weight_frac={ci['min_retained_weight_frac']}<0.8")
            wd = info.get("weight_diag_s3") or {}
            if wd and wd.get("min_active_ge_0_5_per_track", 2) < 2:
                ok = False; reasons.append(f"{ck}: min_active_per_track={wd.get('min_active_ge_0_5_per_track')}<2")
        per_comp[ck] = {
            "ok": bool(ok),
            "zero_obs_images": ci["zero_obs_images"],
            "n_obs": ci["n_obs_after"], "n_obs_original": ci["n_obs_original"],
            "n_tracks": ci["n_tracks_after"], "n_tracks_original": ci["n_tracks_original"],
            "all_tracks_and_obs_retained": ci["all_tracks_and_obs_retained"],
            "min_obs_image": ci["min_obs_image"],
            "min_retained_obs_frac": ci["min_retained_obs_frac"],
            "min_retained_weight_frac": ci["min_retained_weight_frac"],
            "pair_covered": ca["pair_covered"], "pair_possible": ca["pair_possible"],
            "pairs_lt5": ca["pairs_lt5"],
            "obs_min_median_max": [ca["min_obs_image"], ca["median_obs_image"], ca["max_obs_image"]],
            "weight_loss_fraction": (info["reweights"][-1]["weight_loss_fraction"] if info.get("reweights") else 0.0),
            "n_obs_over_thr": (info["reweights"][-1]["n_obs_over_thr"] if info.get("reweights") else 0),
            "min_active_ge_0_5_per_track": (info.get("weight_diag_s3") or {}).get("min_active_ge_0_5_per_track"),
            "max_single_image_weight_loss_frac": (info.get("weight_diag_s3") or {}).get("max_single_image_weight_loss_frac"),
            "max_single_image_weight_loss_node": (info.get("weight_diag_s3") or {}).get("max_single_image_weight_loss_node"),
        }
    return {"coverage_ok": bool(all(v["ok"] for v in per_comp.values())), "reasons": reasons, "per_component": per_comp}


def eval_criteria_041(rec, v2_rec, sanity_baseline_ok):
    ov = rec["centers_eval"]["overall"]
    v2_ov = v2_rec["centers_eval"]["overall"]
    met = rec["metric"]; v2_met = v2_rec["metric"]
    metrics4 = {}
    for key, v, bv, tol in (
        ("abs_median", ov["abs_err"]["median"], v2_ov["abs_err"]["median"], 1e-4),
        ("abs_rms", ov["abs_err_rms"], v2_ov["abs_err_rms"], 1e-4),
        ("rel_median", ov["rel_err_median"], v2_ov["rel_err_median"], 1e-6),
        ("rel_rms", ov["rel_err_rms"], v2_ov["rel_err_rms"], 1e-6),
    ):
        metrics4[key] = {"method": float(v), "v2": float(bv), "diff": float(v - bv),
                         "reduction": float(1.0 - v / bv), "improved": bool(v < bv - 1e-12),
                         "noninferior_tol": float(tol), "noninferior": bool(v <= bv + tol)}
    score = float(met["metric_score_percent"]); maa = float(met["breakdown"]["mAA_percent"])
    cluster = float(met["breakdown"]["clusterness_percent"])
    v2_score = float(v2_met["metric_score_percent"]); v2_maa = float(v2_met["breakdown"]["mAA_percent"])
    A = [int(met["breakdown"]["numerator_hits_beyond_to_dec"]), int(met["breakdown"]["mAA_denominator"])]
    metric_noninferior = bool(score >= v2_score - 1e-4 and maa >= v2_maa - 1e-4)
    center_noninferior = bool(all(x["noninferior"] for x in metrics4.values()))
    coverage = check_coverage_041(rec)
    conv_comp = {}; strict2_comp = {}; ok_comp = {}
    for ck in ("comp0", "comp1"):
        b = rec["ba"][ck]
        conv_comp[ck] = bool(b["final_stage_success"] and b["final_stage_status"] in (1, 2, 3, 4)
                             and b["final_stage_nfev"] < b["final_stage_max_nfev"])
        strict2_comp[ck] = bool(b["final_stage_success"] and b["final_stage_status"] == 2
                                and b["final_stage_nfev"] < b["final_stage_max_nfev"])
        ok_comp[ck] = bool(b["ok_ba_converged"])
    ba_final_ok = bool(all(conv_comp.values()) and all(strict2_comp.values()) and all(ok_comp.values()))
    scene_detail = {}
    guard_ok = True
    for sc, ms in rec["centers_eval"]["per_scene"].items():
        bs = v2_rec["centers_eval"]["per_scene"].get(sc, {})
        if "umeyama_center_err_abs" not in ms or "umeyama_center_err_abs" not in bs:
            continue
        rel_ratio = float(ms["umeyama_center_err_rel_median"] / bs["umeyama_center_err_rel_median"])
        abs_ratio = float(ms["umeyama_center_err_abs"]["median"] / bs["umeyama_center_err_abs"]["median"])
        g = bool(rel_ratio <= 1.25)
        guard_ok = guard_ok and g
        scene_detail[sc] = {
            "rel_median_ratio_vs_v2": rel_ratio, "abs_median_ratio_vs_v2": abs_ratio,
            "rel_median_reduction": 1.0 - rel_ratio, "abs_median_reduction": 1.0 - abs_ratio,
            "guard_ratio_le_1p25": g,
            "method_abs_median": float(ms["umeyama_center_err_abs"]["median"]),
            "method_rel_median": float(ms["umeyama_center_err_rel_median"]),
            "method_rel_rms": float(ms["umeyama_center_err_rel_rms"]),
        }
    per_scene_metric = {}
    v2_pg = {pg["gt_scene"]: pg["selected"] for pg in v2_met["breakdown"]["per_gt_scene"]}
    for pg in met["breakdown"]["per_gt_scene"]:
        gs = pg["gt_scene"]; selpg = pg["selected"]; bsel = v2_pg.get(gs, {})
        per_scene_metric[gs] = {
            "user_scene": selpg["user_scene"], "mAA": selpg["mAA"], "v2_mAA": bsel.get("mAA"),
            "hits_beyond_to_dec": selpg["hits_beyond_to_dec"],
            "v2_hits_beyond_to_dec": bsel.get("hits_beyond_to_dec"),
            "hits_by_threshold": selpg["hits_by_threshold"],
        }
    deterministic_positive = bool(sanity_baseline_ok and ba_final_ok and cluster >= 100.0 - 1e-9 and coverage["coverage_ok"]
                                  and metric_noninferior and center_noninferior and guard_ok)
    return {
        "sanity_baseline_ok": bool(sanity_baseline_ok),
        "coverage_ok": coverage["coverage_ok"], "coverage": coverage,
        "final_stage_converged_components": conv_comp,
        "final_stage_strict_status2_noncap_components": strict2_comp,
        "ok_ba_converged_components": ok_comp,
        "ba_final_strict_ok": ba_final_ok,
        "all_stages_success": {ck: bool(rec["ba"][ck]["all_stages_success"]) for ck in ("comp0", "comp1")},
        "any_stage_cap_hit": {ck: bool(rec["ba"][ck]["any_stage_cap_hit"]) for ck in ("comp0", "comp1")},
        "final_stage_nfev_cap": {ck: [int(rec["ba"][ck]["final_stage_nfev"]), int(rec["ba"][ck]["final_stage_max_nfev"])] for ck in ("comp0", "comp1")},
        "weighted_stage_nfev_total": {ck: int(rec["ba"][ck]["weighted_stage_nfev_total"]) for ck in ("comp0", "comp1")},
        "center_metrics": metrics4, "center_noninferior_vs_v2": center_noninferior,
        "scene_detail": scene_detail, "scene_guard_ok": bool(guard_ok),
        "metric_score_percent": score, "metric_mAA_percent": maa, "metric_clusterness_percent": cluster,
        "A_over_52": A, "metric_noninferior_vs_v2": metric_noninferior,
        "delta_score_pp_vs_v2": float(score - v2_score), "delta_mAA_pp_vs_v2": float(maa - v2_maa),
        "delta_score_pp_vs_exp037": float(score - EXP037_BASELINE_REF["score_percent"]),
        "delta_mAA_pp_vs_exp037": float(maa - EXP037_BASELINE_REF["mAA_percent"]),
        "delta_vs_colmap_pinhole_score_pp": float(score - COLMAP_PINHOLE_REF["score_percent"]),
        "delta_vs_colmap_pinhole_mAA_pp": float(maa - COLMAP_PINHOLE_REF["mAA_percent"]),
        "gap_to_colmap_simple_radial_score_pp": float(COLMAP_RADIAL_REF["score_percent"] - score),
        "gap_to_colmap_simple_radial_mAA_pp": float(COLMAP_RADIAL_REF["mAA_percent"] - maa),
        "per_scene_metric": per_scene_metric,
        "deterministic_candidate_positive": deterministic_positive,
        "verdict": "positive" if deterministic_positive else "negative",
    }


def check_v2_reproduction(rec, stored):
    checks = {}
    # stage-by-stage nfev/status/success/cost for comp0/comp1
    for ck in ("comp0", "comp1"):
        rb = rec["ba"][ck]; sb = stored["ba"][ck]
        rs, ss = rb["stages"], sb["stages"]
        checks[f"{ck}_n_stages"] = {"now": len(rs), "stored": len(ss), "equal": bool(len(rs) == len(ss))}
        for i, (a, b) in enumerate(zip(rs, ss)):
            checks[f"{ck}_stage{i}_{b['stage']}_nfev"] = {"now": int(a["nfev"]), "stored": int(b["nfev"]), "equal": bool(int(a["nfev"]) == int(b["nfev"]))}
            checks[f"{ck}_stage{i}_{b['stage']}_status"] = {"now": int(a["status"]), "stored": int(b["status"]), "equal": bool(int(a["status"]) == int(b["status"]))}
            checks[f"{ck}_stage{i}_{b['stage']}_success"] = {"now": bool(a["success"]), "stored": bool(b["success"]), "equal": bool(bool(a["success"]) == bool(b["success"]))}
            checks[f"{ck}_stage{i}_{b['stage']}_cost_absdiff"] = {"absdiff": float(abs(a["data_cost_after"] - b["data_cost_after"])), "ok": bool(abs(a["data_cost_after"] - b["data_cost_after"]) < 1e-6)}
            checks[f"{ck}_stage{i}_{b['stage']}_cost_fs4_absdiff"] = {"absdiff": float(abs(a["data_cost_after_fs4"] - b["data_cost_after_fs4"])), "ok": bool(abs(a["data_cost_after_fs4"] - b["data_cost_after_fs4"]) < 1e-6)}
        checks[f"{ck}_final_stage_nfev"] = {"now": int(rb["final_stage_nfev"]), "stored": int(sb["final_stage_nfev"]), "equal": bool(int(rb["final_stage_nfev"]) == int(sb["final_stage_nfev"]))}
        checks[f"{ck}_final_stage_status"] = {"now": int(rb["final_stage_status"]), "stored": int(sb["final_stage_status"]), "equal": bool(int(rb["final_stage_status"]) == int(sb["final_stage_status"]))}
        checks[f"{ck}_final_stage_success"] = {"now": bool(rb["final_stage_success"]), "stored": bool(sb["final_stage_success"]), "equal": bool(bool(rb["final_stage_success"]) == bool(sb["final_stage_success"]))}
        checks[f"{ck}_ok_ba_converged"] = {"now": bool(rb["ok_ba_converged"]), "stored": bool(sb["ok_ba_converged"]), "equal": bool(bool(rb["ok_ba_converged"]) == bool(sb["ok_ba_converged"]))}
        checks[f"{ck}_cost_final_obj_absdiff"] = {"now": float(rb["cost_final_final_dataset_final_objective"]), "stored": float(sb["cost_final_final_dataset_final_objective"]), "absdiff": float(abs(rb["cost_final_final_dataset_final_objective"] - sb["cost_final_final_dataset_final_objective"])), "ok": bool(abs(rb["cost_final_final_dataset_final_objective"] - sb["cost_final_final_dataset_final_objective"]) < 1e-6)}
        checks[f"{ck}_cost_final_fs4_absdiff"] = {"now": float(rb["cost_final_final_dataset_fs4"]), "stored": float(sb["cost_final_final_dataset_fs4"]), "absdiff": float(abs(rb["cost_final_final_dataset_fs4"] - sb["cost_final_final_dataset_fs4"])), "ok": bool(abs(rb["cost_final_final_dataset_fs4"] - sb["cost_final_final_dataset_fs4"]) < 1e-6)}
        checks[f"{ck}_weighted_obs_rms_after_absdiff"] = {"absdiff": float(abs(rb["weighted_reproj_after"]["obs"]["rms_px"] - sb["weighted_reproj_after"]["obs"]["rms_px"])), "ok": bool(abs(rb["weighted_reproj_after"]["obs"]["rms_px"] - sb["weighted_reproj_after"]["obs"]["rms_px"]) < 1e-9)}
        checks[f"{ck}_weighted_track_rms_after_absdiff"] = {"absdiff": float(abs(rb["weighted_reproj_after"]["track_rms"]["rms_px"] - sb["weighted_reproj_after"]["track_rms"]["rms_px"])), "ok": bool(abs(rb["weighted_reproj_after"]["track_rms"]["rms_px"] - sb["weighted_reproj_after"]["track_rms"]["rms_px"]) < 1e-9)}
        checks[f"{ck}_k_range_absdiff"] = {"absdiff": float(max(abs(rb["k_stats"]["min"] - sb["k_stats"]["min"]), abs(rb["k_stats"]["max"] - sb["k_stats"]["max"]))), "ok": bool(max(abs(rb["k_stats"]["min"] - sb["k_stats"]["min"]), abs(rb["k_stats"]["max"] - sb["k_stats"]["max"])) < 1e-8)}
        checks[f"{ck}_f_ratio_range_absdiff"] = {"absdiff": float(max(abs(rb["f_ratio_stats"]["min"] - sb["f_ratio_stats"]["min"]), abs(rb["f_ratio_stats"]["max"] - sb["f_ratio_stats"]["max"]))), "ok": bool(max(abs(rb["f_ratio_stats"]["min"] - sb["f_ratio_stats"]["min"]), abs(rb["f_ratio_stats"]["max"] - sb["f_ratio_stats"]["max"])) < 1e-8)}
        if sb.get("reweights"):
            rw, sw = rb["reweights"][-1], sb["reweights"][-1]
            checks[f"{ck}_rew_loss_frac_absdiff"] = {"now": float(rw["weight_loss_fraction"]), "stored": float(sw["weight_loss_fraction"]), "absdiff": float(abs(rw["weight_loss_fraction"] - sw["weight_loss_fraction"])), "ok": bool(abs(rw["weight_loss_fraction"] - sw["weight_loss_fraction"]) < 1e-9)}
            checks[f"{ck}_rew_counts"] = {"now": [int(rw["n_obs_over_thr"]), int(rw["n_obs_weight_lt_0p5"]), int(rw["n_obs_weight_lt_0p1"]), int(rw["n_guard_binding_images"]), int(rw["track_floor_applied_tracks"])], "stored": [int(sw["n_obs_over_thr"]), int(sw["n_obs_weight_lt_0p5"]), int(sw["n_obs_weight_lt_0p1"]), int(sw["n_guard_binding_images"]), int(sw["track_floor_applied_tracks"])], "equal": bool([int(rw["n_obs_over_thr"]), int(rw["n_obs_weight_lt_0p5"]), int(rw["n_obs_weight_lt_0p1"]), int(rw["n_guard_binding_images"]), int(rw["track_floor_applied_tracks"])] == [int(sw["n_obs_over_thr"]), int(sw["n_obs_weight_lt_0p5"]), int(sw["n_obs_weight_lt_0p1"]), int(sw["n_guard_binding_images"]), int(sw["track_floor_applied_tracks"])])}
            checks[f"{ck}_rew_min_frac_absdiff"] = {"absdiff": float(abs(rw["min_retained_weight_frac_image"] - sw["min_retained_weight_frac_image"])), "ok": bool(abs(rw["min_retained_weight_frac_image"] - sw["min_retained_weight_frac_image"]) < 1e-9)}
        checks[f"{ck}_coverage_equal"] = {"now": [int(rb["coverage_integrity"]["n_tracks_after"]), int(rb["coverage_integrity"]["n_obs_after"]), int(rb["coverage_integrity"]["min_obs_image"]), len(rb["coverage_integrity"]["zero_obs_images"])], "stored": [int(sb["coverage_integrity"]["n_tracks_after"]), int(sb["coverage_integrity"]["n_obs_after"]), int(sb["coverage_integrity"]["min_obs_image"]), len(sb["coverage_integrity"]["zero_obs_images"])], "equal": bool([int(rb["coverage_integrity"]["n_tracks_after"]), int(rb["coverage_integrity"]["n_obs_after"]), int(rb["coverage_integrity"]["min_obs_image"]), len(rb["coverage_integrity"]["zero_obs_images"])] == [int(sb["coverage_integrity"]["n_tracks_after"]), int(sb["coverage_integrity"]["n_obs_after"]), int(sb["coverage_integrity"]["min_obs_image"]), len(sb["coverage_integrity"]["zero_obs_images"])])}
    # center & metric
    center_diffs = {
        "abs_median": float(abs(rec["centers_eval"]["overall"]["abs_err"]["median"] - stored["centers_eval"]["overall"]["abs_err"]["median"])),
        "abs_rms": float(abs(rec["centers_eval"]["overall"]["abs_err_rms"] - stored["centers_eval"]["overall"]["abs_err_rms"])),
        "rel_median": float(abs(rec["centers_eval"]["overall"]["rel_err_median"] - stored["centers_eval"]["overall"]["rel_err_median"])),
        "rel_rms": float(abs(rec["centers_eval"]["overall"]["rel_err_rms"] - stored["centers_eval"]["overall"]["rel_err_rms"])),
    }
    checks["center_diffs"] = {"diffs": center_diffs, "ok": bool(all(v < 1e-9 for v in center_diffs.values()))}
    metric_diffs = {
        "score_percent": float(abs(rec["metric"]["metric_score_percent"] - stored["metric"]["metric_score_percent"])),
        "mAA_percent": float(abs(rec["metric"]["breakdown"]["mAA_percent"] - stored["metric"]["breakdown"]["mAA_percent"])),
        "clusterness_percent": float(abs(rec["metric"]["breakdown"]["clusterness_percent"] - stored["metric"]["breakdown"]["clusterness_percent"])),
    }
    checks["metric_diffs"] = {"diffs": metric_diffs,
                              "now": [rec["metric"]["metric_score_percent"], rec["metric"]["breakdown"]["mAA_percent"], rec["metric"]["breakdown"]["clusterness_percent"]],
                              "stored": [stored["metric"]["metric_score_percent"], stored["metric"]["breakdown"]["mAA_percent"], stored["metric"]["breakdown"]["clusterness_percent"]],
                              "A_over_52_now": [int(rec["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]), int(rec["metric"]["breakdown"]["mAA_denominator"])],
                              "A_over_52_stored": [int(stored["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]), int(stored["metric"]["breakdown"]["mAA_denominator"])],
                              "ok": bool(all(v < 1e-9 for v in metric_diffs.values()) and int(rec["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]) == int(stored["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]))}
    checks["submission_sha"] = {"now": rec["submission_sha256"], "stored": stored["submission_sha256"],
                                "equal": bool(rec["submission_sha256"] == stored["submission_sha256"])}
    checks["stored_ids_sha16_selection"] = {
        "now": [rec["selection"]["comp0"]["selected_track_ids_sha256_16"], rec["selection"]["comp1"]["selected_track_ids_sha256_16"]],
        "stored": [stored["selection"]["comp0"]["selected_track_ids_sha256_16"], stored["selection"]["comp1"]["selected_track_ids_sha256_16"]],
        "equal": bool(all(rec["selection"][ck]["selected_track_ids_sha256_16"] == stored["selection"][ck]["selected_track_ids_sha256_16"] for ck in ("comp0", "comp1")))}
    ok = True
    for k, v in checks.items():
        if isinstance(v, dict):
            if "ok" in v:
                ok = ok and bool(v["ok"])
            if "equal" in v:
                ok = ok and bool(v["equal"])
    return {"passed": bool(ok), "checks": checks}


def write_summary_csv_041(path, runs):
    cols = ["tag", "category", "variant_tag", "robust_mode", "sel_mode", "seed",
            "comp0_stages_nfev", "comp1_stages_nfev",
            "comp0_nfev", "comp0_cap", "comp0_status", "comp0_success", "comp0_cap_hit", "comp0_strict_status2", "comp0_ok", "comp0_strict_all",
            "comp1_nfev", "comp1_cap", "comp1_status", "comp1_success", "comp1_cap_hit", "comp1_strict_status2", "comp1_ok", "comp1_strict_all",
            "comp0_weighted_nfev_total", "comp1_weighted_nfev_total",
            "comp0_obs", "comp0_tracks", "comp1_obs", "comp1_tracks",
            "comp0_obs_over_thr", "comp1_obs_over_thr", "comp0_weight_loss_frac", "comp1_weight_loss_frac",
            "comp0_min_weight_frac_image", "comp1_min_weight_frac_image",
            "comp0_min_obs_image", "comp1_min_obs_image", "comp0_pair_coverage", "comp1_pair_coverage",
            "comp0_zero_obs_images", "comp1_zero_obs_images",
            "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
            "comp0_unweighted_obs_rms_after_px", "comp1_unweighted_obs_rms_after_px",
            "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max",
            "comp0_fr_min", "comp0_fr_max", "comp1_fr_min", "comp1_fr_max",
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
            def _stages(bi):
                return "/".join(f"{h['nfev']}{'*' if h['nfev']>=h['max_nfev'] else ''}" for h in bi.get("stages", []))
            def _rw(bi, key, default=0):
                return bi["reweights"][-1][key] if bi.get("reweights") else default
            def _wd(bi, key, default=None):
                wd = bi.get("weight_diag_s3") or {}
                return wd.get(key, default)
            row = {
                "tag": tag, "category": rec.get("category"), "variant_tag": rec.get("variant_tag"),
                "robust_mode": rec.get("robust_mode"), "sel_mode": rec.get("sel_mode"), "seed": rec.get("seed"),
                "comp0_stages_nfev": _stages(b0), "comp1_stages_nfev": _stages(b1),
                "comp0_nfev": b0.get("final_stage_nfev"), "comp0_cap": b0.get("final_stage_max_nfev"),
                "comp0_status": b0.get("final_stage_status"), "comp0_success": b0.get("final_stage_success"),
                "comp0_cap_hit": b0.get("final_stage_iteration_cap_hit"),
                "comp0_strict_status2": b0.get("final_stage_strict_status2_noncap"), "comp0_ok": b0.get("ok_ba_converged"),
                "comp0_strict_all": b0.get("strict_converged_all_stages"),
                "comp1_nfev": b1.get("final_stage_nfev"), "comp1_cap": b1.get("final_stage_max_nfev"),
                "comp1_status": b1.get("final_stage_status"), "comp1_success": b1.get("final_stage_success"),
                "comp1_cap_hit": b1.get("final_stage_iteration_cap_hit"),
                "comp1_strict_status2": b1.get("final_stage_strict_status2_noncap"), "comp1_ok": b1.get("ok_ba_converged"),
                "comp1_strict_all": b1.get("strict_converged_all_stages"),
                "comp0_weighted_nfev_total": b0.get("weighted_stage_nfev_total"), "comp1_weighted_nfev_total": b1.get("weighted_stage_nfev_total"),
                "comp0_obs": b0.get("n_obs"), "comp0_tracks": b0.get("n_points"), "comp1_obs": b1.get("n_obs"), "comp1_tracks": b1.get("n_points"),
                "comp0_obs_over_thr": _rw(b0, "n_obs_over_thr"), "comp1_obs_over_thr": _rw(b1, "n_obs_over_thr"),
                "comp0_weight_loss_frac": _rw(b0, "weight_loss_fraction", 0.0), "comp1_weight_loss_frac": _rw(b1, "weight_loss_fraction", 0.0),
                "comp0_min_weight_frac_image": _rw(b0, "min_retained_weight_frac_image", None),
                "comp1_min_weight_frac_image": _rw(b1, "min_retained_weight_frac_image", None),
                "comp0_min_obs_image": (b0.get("coverage_integrity") or {}).get("min_obs_image"),
                "comp1_min_obs_image": (b1.get("coverage_integrity") or {}).get("min_obs_image"),
                "comp0_pair_coverage": f"{(b0.get('coverage_after') or {}).get('pair_covered')}/{(b0.get('coverage_after') or {}).get('pair_possible')}",
                "comp1_pair_coverage": f"{(b1.get('coverage_after') or {}).get('pair_covered')}/{(b1.get('coverage_after') or {}).get('pair_possible')}",
                "comp0_zero_obs_images": len((b0.get("coverage_integrity") or {}).get("zero_obs_images", [])),
                "comp1_zero_obs_images": len((b1.get("coverage_integrity") or {}).get("zero_obs_images", [])),
                "comp0_weighted_obs_rms_after_px": (b0.get("weighted_reproj_after") or {}).get("obs", {}).get("rms_px"),
                "comp1_weighted_obs_rms_after_px": (b1.get("weighted_reproj_after") or {}).get("obs", {}).get("rms_px"),
                "comp0_unweighted_obs_rms_after_px": (b0.get("reproj_after") or {}).get("obs", {}).get("rms_px"),
                "comp1_unweighted_obs_rms_after_px": (b1.get("reproj_after") or {}).get("obs", {}).get("rms_px"),
                "comp0_k_min": (b0.get("k_stats") or {}).get("min"), "comp0_k_max": (b0.get("k_stats") or {}).get("max"),
                "comp1_k_min": (b1.get("k_stats") or {}).get("min"), "comp1_k_max": (b1.get("k_stats") or {}).get("max"),
                "comp0_fr_min": (b0.get("f_ratio_stats") or {}).get("min"), "comp0_fr_max": (b0.get("f_ratio_stats") or {}).get("max"),
                "comp1_fr_min": (b1.get("f_ratio_stats") or {}).get("min"), "comp1_fr_max": (b1.get("f_ratio_stats") or {}).get("max"),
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
    e40_sha = sha256_file(E40_PATH)
    e39_sha = sha256_file(M39.__file__)
    e38_sha = sha256_file(M38.__file__)
    e37_sha = sha256_file(M37.__file__)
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
    log("EXP-041: EXP-040 V2 soft-reweighting radial BA convergence-stability / bottleneck diagnosis / convergence strategies + multi-seed replication (ETs)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: EXP-037={e37_sha[:16]}.. EXP-038={e38_sha[:16]}.. EXP-039={e39_sha[:16]}.. EXP-040={e40_sha[:16]}.. | pre-registration sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-041", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start,
                 "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": {"EXP-037": e37_sha, "EXP-038": e38_sha, "EXP-039": e39_sha, "EXP-040": e40_sha},
                 "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
                 "pre_registration": PRE_REG,
                 "variants_fixed_order": list(VARIANTS.keys()), "seed_list": SEEDS,
                 "development_probe_summary": {
                     "note": "GT-free temporary probes (deleted); no GT/metric used",
                     "comp1_deterministic_S3_to_weighted_S4_cap4500": {"nfev": 2437, "status": 2, "success": True,
                                                                        "message": "`ftol` termination condition is satisfied.",
                                                                        "cost_after_obj_fs4_calc": 6259.7159, "time_s": 51.52},
                     "comp1_C2_alpha_0.25_0.5_1.0_caps_300_300_2500": {"stage_nfev": [300, 300, 1845], "final_status": 2,
                                                                        "total_weighted_nfev": 2445, "time_s": 56.07},
                     "comp1_C2_alpha_0.5_1.0_caps_400_2500": {"stage_nfev": [400, 1974], "final_status": 2,
                                                               "total_weighted_nfev": 2374, "time_s": 52.32},
                     "seed202_comp1_S4_cap4800": {"nfev": 2412, "status": 2},
                     "seed303_comp1_S4_cap4800": {"nfev": 2184, "status": 2},
                 }},
        "sanity": {}, "flow_reproduction": {}, "runs": {}, "v2_reproduction": {},
        "diagnosis": {}, "criteria": {}, "seed_check": {}, "comparisons": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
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

    # ---------------- 1. static data + pipeline ----------------
    log("\n[1] ETs data load + EXP-033 RA / EXP-034 TA / EXP-035 tracks & triangulation pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']}")
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r40 = json.load(open(E40_JSON_PATH, "r", encoding="utf-8"))
    r38 = json.load(open(E38_JSON_PATH, "r", encoding="utf-8"))
    r37 = json.load(open(E37_JSON_PATH, "r", encoding="utf-8"))
    stored_v2 = r40["runs"]["V2_cov_soft_reweight_budget"]

    # ---------------- 2. V2 deterministic reproduction + diagnosis ----------------
    log("\n[2] EXP-040 V2 deterministic reproduction with GT-free convergence/weight/conditioning diagnostics")
    v2 = VARIANTS["V2_repro"]
    rec_v2 = run_flow_041("V2_repro", v2["category"], v2["label"], "baseline_top2000", None, v2, v2["out_sub"],
                          base, pipe, trace_stage_names=("S4_joint_all_weighted_reweight",), trace_comps=(0, 1), do_cond=True)
    log_run_041(rec_v2)
    res["runs"]["V2_repro"] = rec_v2
    timings["run_V2_repro_s"] = float(rec_v2["timings_s"]["total_s"])
    v2_check = check_v2_reproduction(rec_v2, stored_v2)
    res["v2_reproduction"] = v2_check
    log(f"  V2 reproduction check vs stored EXP-040 V2: passed={v2_check['passed']}")
    for k, v in v2_check["checks"].items():
        if isinstance(v, dict) and (("ok" in v and not v["ok"]) or ("equal" in v and not v["equal"])):
            log(f"    MISMATCH {k}: {v}")
    log(f"    summary: comp0 S1-S4 nfev={[h['nfev'] for h in rec_v2['ba']['comp0']['stages']]} status={[h['status'] for h in rec_v2['ba']['comp0']['stages']]} final_cost={rec_v2['ba']['comp0']['cost_final_final_dataset_final_objective']:.6f} ok={rec_v2['ba']['comp0']['ok_ba_converged']} | comp1 S1-S4 nfev={[h['nfev'] for h in rec_v2['ba']['comp1']['stages']]} status={[h['status'] for h in rec_v2['ba']['comp1']['stages']]} final_cost={rec_v2['ba']['comp1']['cost_final_final_dataset_final_objective']:.6f} ok={rec_v2['ba']['comp1']['ok_ba_converged']}")
    log(f"    centers diff={v2_check['checks']['center_diffs']['diffs']} | metric now={v2_check['checks']['metric_diffs']['now']} stored={v2_check['checks']['metric_diffs']['stored']} A={v2_check['checks']['metric_diffs']['A_over_52_now']} | submission sha equal={v2_check['checks']['submission_sha']['equal']}")

    # diagnosis compact summary
    diag = {"v2_repro": {}, "notes": {}}
    for ck in ("comp0", "comp1"):
        b = rec_v2["ba"][ck]
        s4 = b["stages"][-1]
        tr = (b.get("solver_traces") or {}).get("S4_joint_all_weighted_reweight")
        diag["v2_repro"][ck] = {
            "stage_nfev": [h["nfev"] for h in b["stages"]],
            "stage_status": [h["status"] for h in b["stages"]],
            "stage_cost_after": [h["data_cost_after"] for h in b["stages"]],
            "s4": {"nfev": b["final_stage_nfev"], "cap": b["final_stage_max_nfev"], "status": b["final_stage_status"],
                   "success": b["final_stage_success"], "message": b["final_stage_message"] if "final_stage_message" in b else s4["message"],
                   "optimality": b["stages"][-1]["optimality"], "cost_initial": b["cost_initial_final_dataset_final_objective"],
                   "cost_final": b["cost_final_final_dataset_final_objective"],
                   "weighted_obs_rms_before_px": b["weighted_reproj_before"]["obs"]["rms_px"],
                   "weighted_obs_rms_after_px": b["weighted_reproj_after"]["obs"]["rms_px"],
                   "unweighted_obs_rms_before_px": b["reproj_before"]["obs"]["rms_px"],
                   "unweighted_obs_rms_after_px": b["reproj_after"]["obs"]["rms_px"],
                   "weighted_track_rms_before_px": b["weighted_reproj_before"]["track_rms"]["rms_px"],
                   "weighted_track_rms_after_px": b["weighted_reproj_after"]["track_rms"]["rms_px"]},
            "weights_s3": {k: (b["weight_diag_s3"] or {}).get(k) for k in ("n_obs", "n_downweighted_lt1", "n_at_floor", "n_obs_gt_8px", "frac_obs_gt_8px", "n_w_lt_0.5", "n_w_lt_0.1", "weight_loss_fraction", "max_single_image_weight_loss_frac", "max_single_image_weight_loss_node", "downweighted_tracks", "max_downweighted_obs_in_one_track", "min_active_ge_0_5_per_track")} if b.get("weight_diag_s3") else None,
            "effective_weights_s3": {"weighted": (b.get("weight_diag_s3") or {}).get("effective_irls_weight_stats_weighted"), "unweighted": (b.get("weight_diag_s3") or {}).get("effective_irls_weight_stats_unweighted")},
            "conditioning": {k: {"col_norm_max_over_min": v.get("col_norm_max_over_min"), "unscaled_cond": (v.get("unscaled") or {}).get("cond"), "column_normalized_cond": (v.get("column_normalized") or {}).get("cond"), "lambda_max_norm": (v.get("column_normalized") or {}).get("lambda_max"), "lambda_min_pos_norm": (v.get("column_normalized") or {}).get("lambda_min_positive")} for k, v in (b.get("conditioning") or {}).items() if isinstance(v, dict) and "unscaled" in v},
            "s4_trace_summary": {k: tr.get(k) for k in ("n_fun_calls", "n_jac_calls", "scipy_optimality", "cost_final_calc", "final_grad_inf_calc", "final_grad_l2_calc", "final_jtr_inf_calc", "last_known_cost_pair")} if tr else None,
            "coverage_integrity": b["coverage_integrity"],
        }
    res["diagnosis"] = diag
    log("  [DIAGNOSIS SUMMARY]")
    for ck in ("comp0", "comp1"):
        d = diag["v2_repro"][ck]
        log(f"    {ck}: S4 nfev={d['s4']['nfev']}/{d['s4']['cap']} status={d['s4']['status']} opt={d['s4']['optimality']:.3e} cost {d['s4']['cost_initial']:.4f}->{d['s4']['cost_final']:.4f} | wRMS {d['s4']['weighted_obs_rms_before_px']:.4f}->{d['s4']['weighted_obs_rms_after_px']:.4f} | uRMS {d['s4']['unweighted_obs_rms_before_px']:.4f}->{d['s4']['unweighted_obs_rms_after_px']:.4f}")
        if d.get("s4_trace_summary"):
            lp = d["s4_trace_summary"].get("last_known_cost_pair")
            log(f"      trace: nfev={d['s4_trace_summary']['n_fun_calls']} njev={d['s4_trace_summary']['n_jac_calls']} last_pair={lp} final_grad_inf_calc={d['s4_trace_summary']['final_grad_inf_calc']:.3e} final_jtr_inf={d['s4_trace_summary']['final_jtr_inf_calc']:.3e}")
        log(f"      weights_s3={d['weights_s3']}")
        log(f"      conditioning={d['conditioning']}")

    # ---------------- 3. deterministic convergence candidates C1/C2 ----------------
    log("\n[3] Deterministic convergence candidates (C1 exact V2 objective cap4800; C2 weight continuation 0.5->1.0)")
    for vtag in ("C1_v2_budget4800", "C2_irls_continuation"):
        v = VARIANTS[vtag]
        tstage = ("S4_joint_all_weighted_reweight",) if vtag == "C1_v2_budget4800" else ("S4a_weighted_alpha0.5", "S4b_weighted_alpha1.0")
        rec = run_flow_041(vtag, v["category"], v["label"], "baseline_top2000", None, v, v["out_sub"],
                           base, pipe, trace_stage_names=tstage, trace_comps=(0, 1), do_cond=True)
        log_run_041(rec)
        res["runs"][vtag] = rec
        timings[f"run_{vtag}_s"] = float(rec["timings_s"]["total_s"])

    # sanity all stages jacobian
    all_jac_ok = True
    jac_fail = []
    for rtag, r in res["runs"].items():
        for ck in ("comp0", "comp1"):
            info = r["ba"][ck]
            checks = info.get("jacobian_checks")
            if not checks or not all(j.get("passed") for j in checks):
                all_jac_ok = False; jac_fail.append(f"{rtag}/{ck}")
    sanity_baseline_ok = bool(static_ok and flow_repro_ok and all_jac_ok and v2_check["passed"])
    res["criteria"]["sanity_baseline_ok"] = sanity_baseline_ok
    res["criteria"]["sanity_detail"] = {"static_sanity": static_ok, "flow_reproduction": flow_repro_ok,
                                        "all_runs_all_stage_jacobian_fd_passed": all_jac_ok, "jac_fail": jac_fail,
                                        "v2_reproduction_passed": bool(v2_check["passed"])}
    res["criteria"]["v2_reproduction_passed"] = bool(v2_check["passed"])

    log("\n[4] Deterministic candidate criteria vs reproduced EXP-040 V2")
    per_cand = {}
    for vtag in ("C1_v2_budget4800", "C2_irls_continuation"):
        cr = eval_criteria_041(res["runs"][vtag], rec_v2, sanity_baseline_ok)
        cr["label"] = VARIANTS[vtag]["label"]
        per_cand[vtag] = cr
        log(f"  [{vtag}] strict2={cr['final_stage_strict_status2_noncap_components']} conv={cr['final_stage_converged_components']} ok={cr['ok_ba_converged_components']} all_stages={cr['all_stages_success']} any_cap={cr['any_stage_cap_hit']} nfev_cap={cr['final_stage_nfev_cap']} weighted_nfev={cr['weighted_stage_nfev_total']} coverage_ok={cr['coverage_ok']} {cr['coverage']['reasons']} | center vs V2: absMed {cr['center_metrics']['abs_median']['reduction']*100:+.3f}% absRMS {cr['center_metrics']['abs_rms']['reduction']*100:+.3f}% relMed {cr['center_metrics']['rel_median']['reduction']*100:+.3f}% relRMS {cr['center_metrics']['rel_rms']['reduction']*100:+.3f}% noninferior={cr['center_noninferior_vs_v2']} | metric score={cr['metric_score_percent']:.4f}% mAA={cr['metric_mAA_percent']:.4f}% cluster={cr['metric_clusterness_percent']:.1f}% A={cr['A_over_52']} dScore_vs_V2={cr['delta_score_pp_vs_v2']:+.4f}pp dmAA={cr['delta_mAA_pp_vs_v2']:+.4f}pp noninferior={cr['metric_noninferior_vs_v2']} | scene_guard={cr['scene_guard_ok']} | candidate_positive={cr['deterministic_candidate_positive']}")
        for sc, sd in cr["scene_detail"].items():
            log(f"      [{sc}] relMed ratio vs V2={sd['rel_median_ratio_vs_v2']:.3f} absMed ratio={sd['abs_median_ratio_vs_v2']:.3f} guard<=1.25={sd['guard_ratio_le_1p25']} | absMed={sd['method_abs_median']:.5f} relMed={sd['method_rel_median']*100:.4f}% relRMS={sd['method_rel_rms']*100:.4f}%")

    # main strategy selection rule: prefer C1 if passes gate; else C2 if passes; else C1
    if per_cand["C1_v2_budget4800"]["deterministic_candidate_positive"]:
        main_tag = "C1_v2_budget4800"; selection_reason = "C1 passed deterministic gate; preferred (exact V2 objective throughout, simplest)"
    elif per_cand["C2_irls_continuation"]["deterministic_candidate_positive"]:
        main_tag = "C2_irls_continuation"; selection_reason = "C1 failed deterministic gate; C2 passed deterministic gate"
    else:
        main_tag = "C1_v2_budget4800"; selection_reason = "neither candidate passed deterministic gate; default C1 marked negative"
    res["criteria"]["deterministic_per_candidate"] = per_cand
    res["criteria"]["main_strategy_tag"] = main_tag
    res["criteria"]["main_strategy_selection_reason"] = selection_reason
    res["criteria"]["deterministic_main_positive"] = bool(per_cand[main_tag]["deterministic_candidate_positive"])
    log(f"  main_strategy={main_tag} ({selection_reason}); deterministic_main_positive={res['criteria']['deterministic_main_positive']}")

    # ---------------- 5. multi-seed replication ----------------
    main_variant = VARIANTS[main_tag]
    main_short = main_variant["short"]
    log(f"\n[5] Multi-seed replication of deterministic main strategy {main_tag} on seeds 101/202/303 (EXP-038 random rule)")
    seed_res = {"variant_tag": main_tag, "variant_short": main_short, "robust_mode": main_variant["robust_mode"],
                "seeds": SEEDS, "per_seed": {}, "comparison_vs_exp038_same_seed": {}, "runs": {}}
    for sd in SEEDS:
        tag = f"seed_{sd}_{main_short}"
        out_sub = f"EXP-041_submission_seed{sd}_{main_short}.csv"
        rec = run_flow_041(tag, "seed_replication_main_strategy",
                           f"seed replication of {main_tag} on EXP-038 seed_{sd} random_uniform_multiview_2000 tracks",
                           "random_uniform_multiview_2000", sd, main_variant, out_sub, base, pipe,
                           trace_stage_names=(), trace_comps=(), do_cond=True)
        log_run_041(rec)
        res["runs"][tag] = rec
        seed_res["runs"][tag] = tag
        timings[f"run_{tag}_s"] = float(rec["timings_s"]["total_s"])
        ref = r38["runs"][f"seed_{sd}"]
        base_seed = {
            "score_percent": float(ref["metric"]["score_percent"]), "mAA_percent": float(ref["metric"]["mAA_percent"]),
            "clusterness_percent": float(ref["metric"]["clusterness_percent"]),
            "abs_median": float(ref["centers_eval"]["abs_median"]), "abs_rms": float(ref["centers_eval"]["abs_rms"]),
            "rel_median": float(ref["centers_eval"]["rel_median"]), "rel_rms": float(ref["centers_eval"]["rel_rms"]),
            "comp0_final_nfev": int(ref["ba"]["comp0"]["final_stage_nfev"]), "comp0_status": int(ref["ba"]["comp0"]["final_stage_status"]),
            "comp0_ok": bool(ref["ba"]["comp0"]["ok_ba_converged"]),
            "comp1_final_nfev": int(ref["ba"]["comp1"]["final_stage_nfev"]), "comp1_status": int(ref["ba"]["comp1"]["final_stage_status"]),
            "comp1_ok": bool(ref["ba"]["comp1"]["ok_ba_converged"]),
        }
        b0, b1 = rec["ba"]["comp0"], rec["ba"]["comp1"]
        cs, ms = rec["centers_summary"], rec["metric_summary"]
        cov = check_coverage_041(rec)
        cov_ok_seed = bool(cov["coverage_ok"])
        conv_both = bool(b0["final_stage_strict_status2_noncap"] and b1["final_stage_strict_status2_noncap"])
        this = {
            "score_percent": float(ms["score_percent"]), "mAA_percent": float(ms["mAA_percent"]),
            "clusterness_percent": float(ms["clusterness_percent"]), "A_over_52": ms["A_over_52"],
            "abs_median": float(cs["abs_median"]), "abs_rms": float(cs["abs_rms"]),
            "rel_median": float(cs["rel_median"]), "rel_rms": float(cs["rel_rms"]),
            "comp0_stages_nfev": [int(h["nfev"]) for h in b0["stages"]],
            "comp1_stages_nfev": [int(h["nfev"]) for h in b1["stages"]],
            "comp0_final_nfev": int(b0["final_stage_nfev"]), "comp0_final_cap": int(b0["final_stage_max_nfev"]),
            "comp0_status": int(b0["final_stage_status"]), "comp0_success": bool(b0["final_stage_success"]),
            "comp0_strict_status2": bool(b0["final_stage_strict_status2_noncap"]), "comp0_ok": bool(b0["ok_ba_converged"]),
            "comp0_all_stages_success": bool(b0["all_stages_success"]), "comp0_any_cap_hit": bool(b0["any_stage_cap_hit"]),
            "comp1_final_nfev": int(b1["final_stage_nfev"]), "comp1_final_cap": int(b1["final_stage_max_nfev"]),
            "comp1_status": int(b1["final_stage_status"]), "comp1_success": bool(b1["final_stage_success"]),
            "comp1_strict_status2": bool(b1["final_stage_strict_status2_noncap"]), "comp1_ok": bool(b1["ok_ba_converged"]),
            "comp1_all_stages_success": bool(b1["all_stages_success"]), "comp1_any_cap_hit": bool(b1["any_stage_cap_hit"]),
            "coverage_ok": cov_ok_seed, "coverage_reasons": cov["reasons"],
            "coverage_per_component": cov["per_component"],
            "weight_loss_frac": [float(b0["reweights"][-1]["weight_loss_fraction"]), float(b1["reweights"][-1]["weight_loss_fraction"])],
            "obs_over_thr": [int(b0["reweights"][-1]["n_obs_over_thr"]), int(b1["reweights"][-1]["n_obs_over_thr"])],
            "min_weight_frac_image": [float(b0["reweights"][-1]["min_retained_weight_frac_image"]), float(b1["reweights"][-1]["min_retained_weight_frac_image"])],
            "weighted_obs_rms_after_px": [float(b0["weighted_reproj_after"]["obs"]["rms_px"]), float(b1["weighted_reproj_after"]["obs"]["rms_px"])],
            "unweighted_obs_rms_after_px": [float(b0["reproj_after"]["obs"]["rms_px"]), float(b1["reproj_after"]["obs"]["rms_px"])],
            "k_range": [[float(b0["k_stats"]["min"]), float(b0["k_stats"]["max"])], [float(b1["k_stats"]["min"]), float(b1["k_stats"]["max"])]],
            "f_ratio_range": [[float(b0["f_ratio_stats"]["min"]), float(b0["f_ratio_stats"]["max"])], [float(b1["f_ratio_stats"]["min"]), float(b1["f_ratio_stats"]["max"])]],
            "rotation_global_median_deg": float(rec["rotation_global_median_deg"]),
            "total_s": float(rec["timings_s"]["total_s"]), "radial_ba_s": float(rec["timings_s"]["radial_ba_s"]),
            "submission_sha256": rec["submission_sha256"],
            "selected_ids_sha16": [rec["selection"]["comp0"]["selected_track_ids_sha256_16"], rec["selection"]["comp1"]["selected_track_ids_sha256_16"]],
        }
        cmp = {"exp038_baseline_same_seed": base_seed, "this_run": this,
               "delta_score_pp": this["score_percent"] - base_seed["score_percent"],
               "delta_mAA_pp": this["mAA_percent"] - base_seed["mAA_percent"],
               "delta_rel_rms_pp": (this["rel_rms"] - base_seed["rel_rms"]) * 100.0,
               "delta_rel_median_pp": (this["rel_median"] - base_seed["rel_median"]) * 100.0,
               "delta_abs_median_m": this["abs_median"] - base_seed["abs_median"],
               "score_nonlower": bool(this["score_percent"] >= base_seed["score_percent"] - 1e-9),
               "mAA_nonlower": bool(this["mAA_percent"] >= base_seed["mAA_percent"] - 1e-9),
               "rel_rms_noninferior": bool(this["rel_rms"] <= base_seed["rel_rms"] + 1e-12)}
        seed_res["per_seed"][sd] = {"tag": tag, "this": this, "exp038_baseline": base_seed,
                                    "final_converged_both": conv_both, "final_ok_both": bool(b0["ok_ba_converged"] and b1["ok_ba_converged"]),
                                    "coverage_ok": cov_ok_seed}
        seed_res["comparison_vs_exp038_same_seed"][sd] = cmp
        log(f"  seed comparison [seed_{sd}_{main_short}] vs EXP-038 seed_{sd}: score {base_seed['score_percent']:.4f}%->{this['score_percent']:.4f}% ({cmp['delta_score_pp']:+.4f}pp), mAA {base_seed['mAA_percent']:.4f}%->{this['mAA_percent']:.4f}% ({cmp['delta_mAA_pp']:+.4f}pp), relRMS {base_seed['rel_rms']*100:.4f}%->{this['rel_rms']*100:.4f}% ({cmp['delta_rel_rms_pp']:+.4f}pp), absMed {base_seed['abs_median']:.5f}->{this['abs_median']:.5f} m ({cmp['delta_abs_median_m']:+.5f}); nfev={this['comp0_stages_nfev']}/{this['comp1_stages_nfev']} strict2={this['comp0_strict_status2']}/{this['comp1_strict_status2']} ok={this['comp0_ok']}/{this['comp1_ok']}")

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
    all_seed_final_strict2 = bool(all(seed_res["per_seed"][sd]["this"]["comp0_strict_status2"] and seed_res["per_seed"][sd]["this"]["comp1_strict_status2"] for sd in seeds_all))
    all_seed_final_conv = bool(all(seed_res["per_seed"][sd]["final_converged_both"] for sd in seeds_all))
    all_seed_ok = bool(all(seed_res["per_seed"][sd]["final_ok_both"] for sd in seeds_all))
    all_seed_cov = bool(all(seed_res["per_seed"][sd]["coverage_ok"] for sd in seeds_all))
    all_seed_cluster = bool(all(abs(seed_res["per_seed"][sd]["this"]["clusterness_percent"] - 100.0) < 1e-9 for sd in seeds_all))
    mean_score = summary["this_run_3seeds"]["score_percent"]["mean"]
    mean_maa = summary["this_run_3seeds"]["mAA_percent"]["mean"]
    mean_rel = summary["this_run_3seeds"]["rel_rms"]["mean"]
    same_score = _mean([EXP038_SAME_SEED_REF[sd]["score_percent"] for sd in seeds_all])
    same_maa = _mean([EXP038_SAME_SEED_REF[sd]["mAA_percent"] for sd in seeds_all])
    same_rel = _mean([EXP038_SAME_SEED_REF[sd]["rel_rms"] for sd in seeds_all])
    all4_score = summary["exp038_all_4seeds"]["score_percent"]["mean"]
    all4_maa = summary["exp038_all_4seeds"]["mAA_percent"]["mean"]
    all4_rel = summary["exp038_all_4seeds"]["rel_rms"]["mean"]
    cond = {
        "all_seed_final_strict_status2_noncap": all_seed_final_strict2,
        "all_seed_final_converged": all_seed_final_conv,
        "all_seed_ok_ba_converged": all_seed_ok,
        "all_seed_clusterness_100": all_seed_cluster,
        "all_seed_coverage_ok": all_seed_cov,
        "mean_score_gt_same_seed_mean": bool(mean_score > same_score + 1e-9),
        "mean_mAA_gt_same_seed_mean": bool(mean_maa > same_maa + 1e-9),
        "mean_relRMS_le_same_seed_mean": bool(mean_rel <= same_rel + 1e-12),
        "mean_score_gt_exp038_4seed_mean": bool(mean_score > all4_score + 1e-9),
        "mean_mAA_gt_exp038_4seed_mean": bool(mean_maa > all4_maa + 1e-9),
        "mean_relRMS_le_exp038_4seed_mean": bool(mean_rel <= all4_rel + 1e-12),
        "score_nonlower_seeds_ge_2": bool(n_score_nl >= 2),
        "relRMS_noninferior_seeds_ge_2": bool(n_rel_noninferior >= 2),
    }
    multi_seed_ok = bool(all_seed_final_strict2 and all_seed_cluster and all_seed_cov
                         and cond["mean_score_gt_same_seed_mean"] and cond["mean_mAA_gt_same_seed_mean"]
                         and cond["mean_relRMS_le_same_seed_mean"])
    seed_res["summary"] = summary
    seed_res["n_score_nonlower_seed"] = n_score_nl
    seed_res["n_relRMS_noninferior_seed"] = n_rel_noninferior
    seed_res["conditions"] = cond
    seed_res["multi_seed_positive"] = multi_seed_ok
    res["seed_check"] = seed_res
    res["criteria"]["seed_check"] = {k: v for k, v in seed_res.items() if k not in ("runs", "per_seed", "comparison_vs_exp038_same_seed")}
    res["criteria"]["multi_seed_positive"] = multi_seed_ok
    log(f"  seed summary 3 seeds [{main_tag}]: score {mean_score:.4f}±{summary['this_run_3seeds']['score_percent']['std']:.4f}% (same-seed ref {same_score:.4f}%, 4seed ref {all4_score:.4f}%); mAA {mean_maa:.4f}±{summary['this_run_3seeds']['mAA_percent']['std']:.4f}% (ref {same_maa:.4f}%, {all4_maa:.4f}%); relRMS {mean_rel*100:.4f}±{summary['this_run_3seeds']['rel_rms']['std']*100:.4f}% (ref {same_rel*100:.4f}%, {all4_rel*100:.4f}%)")
    log(f"  seed conditions: {cond}")
    log(f"  seed multi_seed_positive={multi_seed_ok}")

    # comparisons bundle
    res["comparisons"] = {
        "exp040_v2_stored_ref": {"score_percent": float(stored_v2["metric"]["metric_score_percent"]),
                                 "mAA_percent": float(stored_v2["metric"]["breakdown"]["mAA_percent"]),
                                 "clusterness_percent": float(stored_v2["metric"]["breakdown"]["clusterness_percent"]),
                                 "abs_median": float(stored_v2["centers_eval"]["overall"]["abs_err"]["median"]),
                                 "abs_rms": float(stored_v2["centers_eval"]["overall"]["abs_err_rms"]),
                                 "rel_median": float(stored_v2["centers_eval"]["overall"]["rel_err_median"]),
                                 "rel_rms": float(stored_v2["centers_eval"]["overall"]["rel_err_rms"])},
        "exp037_baseline": EXP037_BASELINE_REF, "exp038_same_seed": EXP038_SAME_SEED_REF,
        "exp038_4seed_mean_ref": EXP038_4SEED_REF,
        "exp040_v3_3seed_mean_ref": EXP040_V3_3SEED_REF,
        "colmap_pinhole": COLMAP_PINHOLE_REF, "colmap_simple_radial": COLMAP_RADIAL_REF,
        "exp040_v3_stored_seed_mean_check": {
            "score_percent": float(np.mean([r40["runs"][f"seed_{sd}_V3"]["metric"]["metric_score_percent"] for sd in SEEDS])),
            "mAA_percent": float(np.mean([r40["runs"][f"seed_{sd}_V3"]["metric"]["breakdown"]["mAA_percent"] for sd in SEEDS])),
            "rel_rms": float(np.mean([r40["runs"][f"seed_{sd}_V3"]["centers_eval"]["overall"]["rel_err_rms"] for sd in SEEDS])),
        },
    }

    det_main_cr = per_cand[main_tag]
    det_main_strict_conv_ok = bool(det_main_cr["ba_final_strict_ok"] and det_main_cr["coverage_ok"]
                                   and det_main_cr["metric_clusterness_percent"] >= 100.0 - 1e-9)
    convergence_success = bool(sanity_baseline_ok and det_main_strict_conv_ok
                               and all_seed_final_strict2 and all_seed_cov and all_seed_cluster)
    metric_positive = bool(det_main_cr["metric_noninferior_vs_v2"] and det_main_cr["center_noninferior_vs_v2"]
                           and multi_seed_ok)
    overall_positive = bool(sanity_baseline_ok and v2_check["passed"] and res["criteria"]["deterministic_main_positive"] and multi_seed_ok)
    if overall_positive:
        verdict = "positive"; classification = "positive"
    elif convergence_success and not metric_positive:
        verdict = "partial"; classification = "convergence_success_metric_partial"
    elif not all_seed_final_strict2:
        verdict = "negative"; classification = "convergence_failure_or_negative"
    else:
        verdict = "negative"; classification = "negative"
    res["criteria"].update({
        "all_runs_jacobian_fd_passed": all_jac_ok,
        "convergence_success": convergence_success,
        "metric_positive": metric_positive,
        "overall_positive": overall_positive,
        "overall_verdict": verdict,
        "classification": classification,
        "convergence_reasons": {
            "all_seed_final_strict_status2_noncap": all_seed_final_strict2,
            "all_seed_coverage_ok": all_seed_cov,
            "all_seed_clusterness_100": all_seed_cluster,
            "deterministic_main_positive": res["criteria"]["deterministic_main_positive"],
        },
    })
    log(f"  OVERALL: sanity_baseline_ok={sanity_baseline_ok} v2_repro_passed={v2_check['passed']} deterministic_main_positive={res['criteria']['deterministic_main_positive']} multi_seed_positive={multi_seed_ok} -> convergence_success={convergence_success} metric_positive={metric_positive} overall_positive={overall_positive} verdict={verdict} classification={classification}")

    # ---------------- 6. summary CSV ----------------
    write_summary_csv_041(OUT_SUMMARY_CSV, res["runs"])
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)

    # ---------------- 7. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-041_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes; EXP-033..040 artifacts and __pycache__ are extra read-only checks.",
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
    log(f"  integrity all targets (incl. EXP-033..040 artifacts and __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {res['integrity']['experiment_log_untouched_by_script']}")
    log("\n[7] Done. Results JSON: work/experiments/EXP-041_results.json")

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
