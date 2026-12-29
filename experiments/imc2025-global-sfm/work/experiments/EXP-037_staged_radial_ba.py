#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-037: Staged Bundle Adjustment, convergence budget, intrinsic parameterization/preconditioning and
weak regularization for SIMPLE_RADIAL radial BA in the self-implemented ETs Global SfM pipeline.

Reuses (read-only) EXP-033 RA / EXP-034 TA / EXP-035 tracks + pinhole BA / EXP-036 SIMPLE_RADIAL model
and validation; reuses ETs featureout keypoints/matches and the exact EXP-036 observations / initial state.
Pure CPU (4 threads), GT only for evaluation, no Kaggle submission, no core/protected file changes.

Variants (pre-registered in PRE_REG before any real data computation):
  PRIMARY  staged_fk_scaled_centered:
           per-image f + k reparameterized in a linear radial basis s=f/f0, q=s*k with r^2 centered at the
           component mean r^2 (sqc, orthogonalized focal-scale vs radial-quadratic columns), staged BA
           (S1 intrinsics only -> S2 poses/points with fixed intrinsics -> S3 joint all), max_nfev 60/150/800,
           soft_l1 f_scale=4px, x_scale='jac', analytic sparse Jacobian, |k|<=1, f/f0 in [0.5,1.5].
  secondary:
   1) staged_per_image_k            : staging + budget applied to EXP-036 main (per-image k, f fixed) -> convergence test
   2) staged_fk_scaled_uncentered   : same as primary without r^2 centering (preconditioning ablation)
   3) sharedk_perimage_f            : one shared k per component (single resolution group) + per-image f, staged
   4) staged_fk_scaled_reg20        : primary + weak L2 penalty on per-image k and s=f/f0 deviations from
                                      component/resolution-group mean (w_k=w_s=20 px)
   5) staged_fk_scaled_uncentered_cold_fixedR : uncentered linear basis (sq) cold-started from pinhole BA_fixedR
   6) staged_fk_scaled_centered_huber: primary with loss='huber' f_scale=4 (robust-loss ablation)

Outputs: EXP-037_preregistration.json, EXP-037_results.json, EXP-037_analysis.log,
         EXP-037_submission*.csv (report written separately).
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
import pycolmap
from scipy.optimize import least_squares
from scipy import sparse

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
TMP_DIR = os.path.join(EXP_DIR, "EXP-037_tmp")
DATA_ROOT = os.path.join(ROOT, "data")
E33_PATH = os.path.join(EXP_DIR, "EXP-033_rotation_averaging.py")
E34_PATH = os.path.join(EXP_DIR, "EXP-034_global_translation_averaging.py")
E35_PATH = os.path.join(EXP_DIR, "EXP-035_triangulation_ba.py")
E36_PATH = os.path.join(EXP_DIR, "EXP-036_radial_ba.py")
E33_JSON_PATH = os.path.join(EXP_DIR, "EXP-033_results.json")
E34_JSON_PATH = os.path.join(EXP_DIR, "EXP-034_results.json")
E35_JSON_PATH = os.path.join(EXP_DIR, "EXP-035_results.json")
E36_JSON_PATH = os.path.join(EXP_DIR, "EXP-036_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-037_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-037_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-037_preregistration.json")

# ---------------------------------------------------------------------------
# Fixed configuration (same observations / formulas / gauge as EXP-035/036)
# ---------------------------------------------------------------------------
SEED = 20261222
STAGE_C_RESID_THRESH_DEG = 5.0
BA_LOSS = "soft_l1"
BA_F_SCALE_PX = 4.0
BA_XTOL = 1e-7
BA_FTOL = 1e-7
BA_GTOL = 1e-7
BA_Z_MIN = 1e-4
BA_X_SCALE = "jac"
K_BOUND = 1.0
DF_BOUND = 0.5
S_MIN, S_MAX = 0.5, 1.5
Q_BOUND_SQ = 0.5        # sq: s in [0.5,1.5], |q|<=0.5 => |k|=|q/s| <= 1.0
S_MIN_SQC, S_MAX_SQC = 0.55, 1.45
Q_BOUND_SQC = 0.4       # sqc: r0^2 ~ 0.07-0.11 => s = s' - q r0^2 >= 0.55-0.4*0.25=0.45, |k|<=0.4/0.45<1
REG_W_K = 20.0
REG_W_S = 20.0
STAGE_CAPS = [("S1_intrinsics_only", "intr", 60),
              ("S2_pose_points_fixed_intrinsics", "pose", 150),
              ("S3_joint_all", "all", 800)]
EXP034_RA_MEDIAN_TOL_DEG = 0.05
EXP034_REPRO_TOL_CENTER = 1e-6
EXP034_REPRO_TOL_METRIC = 1e-6
EXP035_REPRO_TOL = 1e-6
EXP036_REPRO_TOL = 1e-6

COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}

VARIANTS = [
    {"name": "staged_fk_scaled_centered", "short": "primary_fk_sqc",
     "label": "PRIMARY: staged per-image f+k in centered linear radial basis (sqc), soft_l1, no reg, warm start pinhole jointR",
     "role": "primary", "k_mode": "per_image", "f_mode": "per_image", "param_mode": "sqc",
     "init": "pinhole_jointR", "r0_mode": "mean_r2", "reg_w_k": 0.0, "reg_w_s": 0.0,
     "loss": "soft_l1", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_primary_fk_sqc.csv")},
    {"name": "staged_per_image_k", "short": "staged_k",
     "label": "V1: staged per-image k (f fixed) with S1/S2/S3 and 800 budget (EXP-036 main under staging)",
     "role": "secondary_v1_staging", "k_mode": "per_image", "f_mode": "fixed", "param_mode": "direct",
     "init": "pinhole_jointR", "r0_mode": "none", "reg_w_k": 0.0, "reg_w_s": 0.0,
     "loss": "soft_l1", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_staged_k.csv")},
    {"name": "staged_fk_scaled_uncentered", "short": "fk_sq_uncentered",
     "label": "V2/3 ablation: staged per-image f+k in uncentered linear radial basis (s=f/f0, q=s*k, r^2 not centered)",
     "role": "secondary_ablation_uncentered", "k_mode": "per_image", "f_mode": "per_image", "param_mode": "sq",
     "init": "pinhole_jointR", "r0_mode": "zero", "reg_w_k": 0.0, "reg_w_s": 0.0,
     "loss": "soft_l1", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_fk_sq_uncentered.csv")},
    {"name": "sharedk_perimage_f", "short": "sharedk_perimagef",
     "label": "V2 sharing: one shared k per component/resolution group + per-image f, staged",
     "role": "secondary_v2_sharing", "k_mode": "shared", "f_mode": "per_image", "param_mode": "direct",
     "init": "pinhole_jointR", "r0_mode": "none", "reg_w_k": 0.0, "reg_w_s": 0.0,
     "loss": "soft_l1", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_sharedk_perimagef.csv")},
    {"name": "staged_fk_scaled_reg20", "short": "fk_sqc_reg20",
     "label": "V2 regularization: primary sqc + weak L2 penalty w_k=w_s=20 px on deviations of k and s=f/f0 from component mean",
     "role": "secondary_v2_reg", "k_mode": "per_image", "f_mode": "per_image", "param_mode": "sqc",
     "init": "pinhole_jointR", "r0_mode": "mean_r2", "reg_w_k": REG_W_K, "reg_w_s": REG_W_S,
     "loss": "soft_l1", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_fk_sqc_reg20.csv")},
    {"name": "staged_fk_scaled_uncentered_cold_fixedR", "short": "fk_sq_cold_fixedR",
     "label": "V3 initialization: staged per-image f+k in uncentered linear basis (sq) cold-started from pinhole BA_fixedR (C,X,RA rotations; k=0)",
     "role": "secondary_v3_init", "k_mode": "per_image", "f_mode": "per_image", "param_mode": "sq",
     "init": "pinhole_fixedR", "r0_mode": "none", "reg_w_k": 0.0, "reg_w_s": 0.0,
     "loss": "soft_l1", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_fk_sq_cold_fixedR.csv")},
    {"name": "staged_fk_scaled_centered_huber", "short": "fk_sqc_huber",
     "label": "V1/loss ablation: primary sqc with loss=huber f_scale=4px (same stages/caps)",
     "role": "secondary_loss_ablation", "k_mode": "per_image", "f_mode": "per_image", "param_mode": "sqc",
     "init": "pinhole_jointR", "r0_mode": "mean_r2", "reg_w_k": 0.0, "reg_w_s": 0.0,
     "loss": "huber", "f_scale": BA_F_SCALE_PX, "stages": STAGE_CAPS,
     "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_fk_sqc_huber.csv")},
]

EXP036_MAIN_CFG = {"name": "exp036_main_reproduction", "short": "exp036_main_repro",
                   "label": "EXP-036 main reproduction: per-image k, f fixed, direct, single stage all, max_nfev=50",
                   "role": "reproduction_baseline", "k_mode": "per_image", "f_mode": "fixed", "param_mode": "direct",
                   "init": "pinhole_jointR", "r0_mode": "none", "reg_w_k": 0.0, "reg_w_s": 0.0,
                   "loss": "soft_l1", "f_scale": BA_F_SCALE_PX,
                   "stages": [("S1_single_all_50", "all", 50)],
                   "out_sub": os.path.join(EXP_DIR, "EXP-037_submission_exp036_main_repro.csv")}

PRE_REG = {
    "experiment_id": "EXP-037",
    "title": "Staged optimization, convergence budget, intrinsic parameterization/preconditioning and weak regularization for SIMPLE_RADIAL radial BA (ETs, self-implemented Global SfM)",
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": "GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, metric scoring and eval-only diagnostics. GT never participates in model validation, track building, triangulation, sampling, BA variables/residuals/loss/bounds/initialization/regularization, stopping, scene labels or submission generation.",
    "development_note": "Method development used separate scratch scripts (EXP-037_dev*.py, deleted before delivery) on the same public ETs training data; GT was used there only for evaluation as well. All final variants/caps/loss/regularization/criteria were frozen in this pre-registration before this script's clean run; results reported come from this single clean run.",
    "hypotheses": {
        "H1_convergence_staging": "EXP-036 main radial per-image k (f/cx/cy fixed, k init 0, |k|<=1, soft_l1 f_scale=4px, max_nfev=50) hit the iteration cap on both components (status=0) and only low metric gain (40.00%/25.00%). Staging (S1 intrinsics only with poses/points fixed -> S2 pose/points with intrinsics fixed -> S3 joint all with max_nfev=800) should make per-image k converge (success=True). Prediction: convergence achieved, but metric stays near 40%/25% and center error does not improve because fixed f + single k cannot decouple focal length from radial distortion; thus V1 alone should not satisfy positive criteria.",
        "H2_parameterization_regularization": "In per-image f+k direct parameterization, f and k enter as f*(1+k r^2); the two Jacobian columns are strongly collinear (bilinear coupling), producing a flat valley in which EXP-036 post-hoc f+k had not converged after 400 iterations (metric 49.28%/32.69%). Reparameterizing each camera as s=f/f0 and q=s*k (projection f0*(s*x + q*x*r^2)+c) linearizes the radial basis, and centering r^2 by the component mean r^2 (sqc: s'=s+q*r0^2) orthogonalizes focal-scale vs radial-quadratic columns, improving conditioning without changing the model. Prediction: primary sqc with staged BA converges both components within 800 evals, lowers robust cost to ~8564/10864, reaches metric > COLMAP pinhole (42.42%/26.92%) around 51%/35%, and reduces overall center errors vs both EXP-035 pinhole jointR and EXP-036 main while keeping clusterness 100%. Sharing k per resolution group (within each component all images share one resolution) + per-image f reduces radial DOF; weak L2 regularization toward the component mean (w=20 px, penalty residual << f_scale so effectively quadratic) is expected to be unnecessary (20 intrinsic params vs 18,788 obs) and may slow the flat-valley tail rather than help.",
        "H3_initialization_preconditioning": "Warm start from pinhole jointR places the radial parameters at k=0 on a pinhole optimum; staged optimization from this basin should be stable. Cold start from pinhole BA_fixedR (different C/X/rotations, k=0) with the uncentered linear basis (sq, no data-dependent r0^2) tests basin robustness from a non-jointR solution: prediction is that staged sq from fixedR also converges within 800 evals and improves metric/center over EXP-035/036, possibly to a slightly different local optimum; a failure to converge or degradation would indicate initialization sensitivity.",
        "H4_loss": "soft_l1 with f_scale=4px was selected in EXP-035/036 for robustness to residual outliers; switching to huber with the same f_scale changes weighting of large residuals and may slow convergence or alter the solution. Ablation checks whether the robust loss choice is part of the bottleneck."
    },
    "reuse_and_fixed_pipeline": {
        "data": "ETs featureout keypoints.h5/matches.h5 (canonical orientation key1>key2 swap), primary recon_pinhole K (legality gate + DB prior fallback), 22 images; identical to EXP-033/034/035/036",
        "ra_ta": "EXP-033 Stage A + Stage B RA and EXP-034 Stage C edge filter (<5 deg) + 2-core + linear/nonlinear TA reproduced; checked against stored EXP-033/034 results",
        "tracks": "EXP-035 conflict-aware tracks + DLT triangulation + deterministic 2000 multi-view tracks per component (10,097 / 8,691 obs), identical to EXP-035/036; checked against stored EXP-035 results",
        "pinhole_baseline": "EXP-035 BA_fixedR and BA_jointR reproduced via E35 runners; pinhole jointR expected 34.9206% / 21.1538% / 100%, overall abs median ~0.03064 m, abs RMS ~0.04911 m, rel median ~0.7806%, rel RMS ~1.1604%",
        "exp036_main_reproduction": "direct per-image k, f fixed, warm start pinhole jointR, k=0 init, |k|<=1, trf soft_l1 f_scale=4px x_scale='jac' max_nfev=50, single joint stage; expected nfev=50 status=0 both, costs ~8582.496 / 11092.234, metric 40.0000%/25.0000%/100%, overall abs median ~0.03289 m, abs RMS ~0.04641 m, rel median ~0.7463%, rel RMS ~1.0962%",
        "radial_formula": "SIMPLE_RADIAL COLMAP convention validated against pycolmap in EXP-036: x=X/Z, y=Y/Z, r2=x^2+y^2, d=1+k*r2, u=f*x*d+cx, v=f*y*d+cy; k=0 equals SIMPLE_PINHOLE"
    },
    "ba_design": {
        "gauge": "identical to EXP-035/036 and shared across all variants: root center=0; gauge camera = non-root node farthest from root in TA init, its max-|coordinate| axis fixed to TA initial value; root rotation fixed",
        "parameters": "free camera centers + 3D points + non-root rotations (left perturbation R=exp(delta) R0, projected to SO(3) after each stage); intrinsics per variant",
        "parameterizations": {
            "direct": "f_i=f0_i*(1+df_i), k_i direct; df in [-0.5,0.5], k in [-1,1]",
            "sq": "per-image f+k: s=f/f0, q=s*k; residual f0*(s*x+q*x*r2); ds column f0*x, dq column f0*x*r2; s in [0.5,1.5], q in [-0.5,0.5] => |k|<=1",
            "sqc": "per-image f+k orthogonalized: s'=s+q*r0^2, q=s*k with r0^2 = per-component mean normalized r^2 at the pinhole jointR state (GT-free, recorded in results); residual f0*(s'*x+q*x*(r2-r0^2)); s' in [0.55,1.45], q in [-0.4,0.4] => s>=0.45 and |k|<=0.4/0.45<1 for r0^2<=0.25; |k| and f/f0 bounds verified post-hoc",
            "sharedk_perimagef": "one shared k per component (each component has a single image resolution: comp0 360x640, comp1 480x640) + per-image df"
        },
        "regularization": "optional weak L2 penalty toward component mean on per-image k and s=f/f0: residual rows w_k*(k_i - mean(k)) and w_s*(s_i - mean(s)), w_k=w_s=20 px; appended analytic sparse rows; small residual magnitude (<< f_scale) so soft_l1 acts quadratically; data-only robust cost reported separately",
        "stages": "S1_intrinsics_only: poses/points/rotations frozen, optimize only intrinsic params, max_nfev=60; S2_pose_points_fixed_intrinsics: optimize centers/points/non-root rotations with intrinsics frozen, max_nfev=150; S3_joint_all: optimize all params, max_nfev=800; same caps for all staged variants; S1/S2 start from the previous stage state (rotations re-based at current R, delta reset 0)",
        "optimizer": "scipy.optimize.least_squares(method='trf', loss=soft_l1 [primary/default], f_scale=4.0 px, x_scale='jac', xtol=ftol=gtol=1e-7, analytic sparse CSR Jacobian verified by finite differences, box bounds as above)",
        "no_grid_search": "variant configurations fixed in advance (1 primary + 6 motivated secondaries); no threshold/metric tuning, no post-hoc outlier trimming, no GT-based early stopping; stop solely via scipy ftol/xtol/gtol criteria"
    },
    "variants": [
        {k: v for k, v in var.items() if k != "out_sub"} for var in VARIANTS
    ],
    "evaluation": {
        "center_error": "per GT scene Umeyama similarity alignment of estimated camera centers to GT centers; overall over 19 estimated non-outlier images: abs median, abs RMS, rel median, rel RMS; identical to EXP-035/036",
        "metric": "ETs-only third_party/metric.py::score (harmonic, inl_cf=0, strict_cf=-1, skip_top_thresholds=2, to_dec=3) via temporary filtered GT/threshold files in EXP-037_tmp (cleaned) + explicit breakdown crosscheck; submission labels GT-free cluster0 (comp0)/cluster1 (comp1)/outliers NaN; t=-R c",
        "diagnostics": "global rotation error (per-scene Kabsch), component edge world-direction error, per-image center errors, k per image, f_ratio per image, radial scale at image corner 1+k*r_corner^2, Jacobian column-norm/cosine diagnostics at pinhole jointR state, stage-by-stage convergence/cost trace"
    },
    "criteria": {
        "sanity_reproduction": "orientation h5 unit test + pycolmap SIMPLE_RADIAL formula validation + model equivalence (pinhole/direct vs EXP-035/036; sqc vs SIMPLE_RADIAL formula) + analytic sparse Jacobian directional FD checks (<1e-4 rel err) + EXP-033 RA / EXP-034 TA+metric reproduction + EXP-035 tracks/pinhole BA reproduction + EXP-036 main 50-eval reproduction (nfev/status/cost/k/metric/centers within 1e-6)",
        "ba_converged": "for a variant, both components: final stage success=True, status in {1,2,3,4}, nfev < final-stage max_nfev (not stopped by iteration cap), finite values, final data robust cost < initial data cost of that variant's start state, selected-observation RMS and track RMS decrease from variant start to final, all final depths > 0, gauge/root/root-rotation errors < 1e-7/1e-9/1e-9, |k|<=1, f/f0 in [0.5,1.5] (no bound violations); all-stages-success reported separately",
        "center_ok": "all four overall center metrics (abs median, abs RMS, rel median, rel RMS) are <= reproduced EXP-035 pinhole jointR AND <= reproduced EXP-036 main (50-eval) values (+1e-9 tol), AND at least one of the four is reduced by >=10% vs EXP-035 pinhole jointR, AND scene guard: every GT scene rel-median ratio vs EXP-035 <= 1.25 and at least one scene has abs- or rel-median reduction >=20% (or all scenes' rel median not worse)",
        "metric_ok": "clusterness == 100% AND score > 42.42% (COLMAP pinhole reference) AND mAA > 26.92% (COLMAP pinhole reference), evaluated as strictly greater with 1e-9 tolerance; also reported: deltas vs EXP-036 main 40.00%/25.00% and gap to COLMAP simple-radial 61.94%/44.87%",
        "positive": "sanity_reproduction AND ba_converged AND center_ok AND metric_ok",
        "partial": "sanity_reproduction AND ba_converged AND (some center or metric improvement) but not positive",
        "negative": "otherwise",
        "overall_verdict": "verdict of the pre-registered PRIMARY variant staged_fk_scaled_centered; secondary variants reported with the same criteria separately; any secondary positives explicitly noted"
    }
}


# ---------------------------------------------------------------------------
# Logging / utils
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
        json.dump(sanitize(obj), f, ensure_ascii=False, indent=1)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_module("exp036_ref_for_exp037", E36_PATH)
E35 = M.E35
E33 = E35.E33
E34 = E35.E34


# ---------------------------------------------------------------------------
# Snapshot / integrity
# ---------------------------------------------------------------------------
BASE_PROTECTED = [
    "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
    "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
    "learning/experiments/EXPERIMENT_SESSION.md",
]
EXTRA_READONLY = [
    "work/experiments/EXP-033_rotation_averaging.py",
    "work/experiments/EXP-033_results.json",
    "work/experiments/EXP-033_report.md",
    "work/experiments/EXP-033_pairs.csv",
    "work/experiments/EXP-034_global_translation_averaging.py",
    "work/experiments/EXP-034_results.json",
    "work/experiments/EXP-034_report.md",
    "work/experiments/EXP-034_pairs.csv",
    "work/experiments/EXP-034_preregistration.json",
    "work/experiments/EXP-034_analysis.log",
    "work/experiments/EXP-034_submission.csv",
    "work/experiments/EXP-034_submission_linear.csv",
    "work/experiments/EXP-035_triangulation_ba.py",
    "work/experiments/EXP-035_preregistration.json",
    "work/experiments/EXP-035_results.json",
    "work/experiments/EXP-035_analysis.log",
    "work/experiments/EXP-035_tracks_summary.csv",
    "work/experiments/EXP-035_submission.csv",
    "work/experiments/EXP-035_submission_jointR.csv",
    "work/experiments/EXP-035_submission_baseline.csv",
    "work/experiments/EXP-035_report.md",
    "work/experiments/EXP-036_radial_ba.py",
    "work/experiments/EXP-036_preregistration.json",
    "work/experiments/EXP-036_results.json",
    "work/experiments/EXP-036_analysis.log",
    "work/experiments/EXP-036_submission.csv",
    "work/experiments/EXP-036_submission_pinhole_jointR.csv",
    "work/experiments/EXP-036_submission_pinhole_fixedR.csv",
    "work/experiments/EXP-036_submission_baseline.csv",
    "work/experiments/EXP-036_submission_shared_k.csv",
    "work/experiments/EXP-036_submission_fk.csv",
    "work/experiments/EXP-036_submission_cold_fixedR.csv",
    "work/experiments/EXP-036_posthoc_diag.py",
    "work/experiments/EXP-036_posthoc_convergence.json",
    "work/experiments/EXP-036_posthoc_analysis.log",
    "work/experiments/EXP-036_report.md",
    "work/experiments/__pycache__",
]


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
# StagedRadialBAModel: SIMPLE_RADIAL with direct / sq / sqc intrinsic parameterizations,
# optional shared k, optional weak L2 regularization toward component mean
# ---------------------------------------------------------------------------
class StagedRadialBAModel:
    def __init__(self, centers_init, R_init, root_idx, obs_point, obs_node, obs_px,
                 obs_f, obs_cx, obs_cy, f_nodes, joint=True, k_mode="none", f_mode="fixed",
                 param_mode="direct", gauge_fixed=None, reg_w_k=0.0, reg_w_s=0.0, r0_sq=0.0):
        self.C0 = np.asarray(centers_init, dtype=np.float64).copy()
        self.R0 = np.asarray(R_init, dtype=np.float64).copy()
        self.n = int(self.C0.shape[0])
        self.root = int(root_idx)
        self.obs_point = np.asarray(obs_point, dtype=np.int64)
        self.obs_node = np.asarray(obs_node, dtype=np.int64)
        self.obs_px = np.asarray(obs_px, dtype=np.float64)
        self.obs_cx = np.asarray(obs_cx, dtype=np.float64)
        self.obs_cy = np.asarray(obs_cy, dtype=np.float64)
        self.f0_nodes = np.asarray(f_nodes, dtype=np.float64).copy()
        self.obs_f0 = self.f0_nodes[self.obs_node]
        self.obs_f = np.asarray(obs_f, dtype=np.float64)
        if not np.allclose(self.obs_f, self.obs_f0, rtol=0.0, atol=1e-9):
            raise ValueError("obs_f inconsistent with f_nodes")
        self.m = int(self.obs_point.shape[0])
        self.P = int(self.obs_point.max()) + 1 if self.m > 0 else 0
        self.joint = bool(joint)
        self.k_mode = str(k_mode)
        self.f_mode = str(f_mode)
        self.param_mode = str(param_mode)
        if self.k_mode not in ("none", "per_image", "shared"):
            raise ValueError("bad k_mode")
        if self.f_mode not in ("fixed", "per_image", "shared"):
            raise ValueError("bad f_mode")
        if self.param_mode not in ("direct", "sq", "sqc"):
            raise ValueError("bad param_mode")
        if self.param_mode in ("sq", "sqc") and not (self.k_mode == "per_image" and self.f_mode == "per_image"):
            raise ValueError("sq/sqc parameterization requires per_image k and f")
        self.reg_w_k = float(reg_w_k)
        self.reg_w_s = float(reg_w_s)
        self.r0_sq = float(r0_sq)
        if gauge_fixed is not None:
            g, axis, gval = gauge_fixed
            self.gauge_node = int(g); self.gauge_axis = int(axis); self.gauge_value = float(gval)
        else:
            dist = np.linalg.norm(self.C0 - self.C0[self.root], axis=1)
            dist[self.root] = -1.0
            g = int(np.argmax(dist))
            if dist[g] <= 1e-9:
                raise ValueError("degenerate gauge: all centers equal root")
            axis = int(np.argmax(np.abs(self.C0[g] - self.C0[self.root])))
            self.gauge_node = g; self.gauge_axis = axis; self.gauge_value = float(self.C0[g, axis])
        self.C_template = np.zeros((self.n, 3), dtype=np.float64)
        self.C_template[self.root] = 0.0
        self.C_template[self.gauge_node, self.gauge_axis] = self.gauge_value
        self.col_center = np.full((self.n, 3), -1, dtype=np.int64)
        kk = 0
        for i in range(self.n):
            for c in range(3):
                if i == self.root:
                    continue
                if i == self.gauge_node and c == self.gauge_axis:
                    continue
                self.col_center[i, c] = kk; kk += 1
        self.n_center_free = kk
        self.point_offset = kk
        self.rot_offset = self.point_offset + 3 * self.P
        self.rot_local = np.full(self.n, -1, dtype=np.int64)
        self.nonroot_nodes = np.array([i for i in range(self.n) if i != self.root], dtype=np.int64)
        if self.joint:
            for rr, i in enumerate(self.nonroot_nodes):
                self.rot_local[i] = rr
            self.n_rot_free = int(len(self.nonroot_nodes))
        else:
            self.n_rot_free = 0
        off = self.rot_offset + 3 * self.n_rot_free
        self.intr_offset = off
        self.k_col_node = np.full(self.n, -1, dtype=np.int64)
        self.f_col_node = np.full(self.n, -1, dtype=np.int64)
        self.s_col_node = np.full(self.n, -1, dtype=np.int64)
        self.q_col_node = np.full(self.n, -1, dtype=np.int64)
        self.n_k_free = 0
        self.n_f_free = 0
        if self.param_mode in ("sq", "sqc"):
            self.s_col_node = off + np.arange(self.n, dtype=np.int64)
            self.q_col_node = off + self.n + np.arange(self.n, dtype=np.int64)
            self.n_k_free = self.n
            self.n_f_free = self.n
            self.n_intr_free = 2 * self.n
            self.n_params = off + 2 * self.n
            self.k_offset = off
            self.f_offset = off + self.n
            self.intr_cols = np.arange(off, self.n_params, dtype=np.int64)
        else:
            if self.k_mode == "none":
                self.n_k_free = 0
            elif self.k_mode == "per_image":
                self.k_col_node = off + np.arange(self.n, dtype=np.int64)
                self.n_k_free = self.n
            else:
                self.k_col_node = np.full(self.n, off, dtype=np.int64)
                self.n_k_free = 1
            foff = off + self.n_k_free
            if self.f_mode == "fixed":
                self.n_f_free = 0
            elif self.f_mode == "per_image":
                self.f_col_node = foff + np.arange(self.n, dtype=np.int64)
                self.n_f_free = self.n
            else:
                self.f_col_node = np.full(self.n, foff, dtype=np.int64)
                self.n_f_free = 1
            self.k_offset = off
            self.f_offset = foff
            self.n_intr_free = self.n_k_free + self.n_f_free
            self.n_params = foff + self.n_f_free
            self.intr_cols = np.arange(off, self.n_params, dtype=np.int64)
        self.n_pose_free = int(self.intr_offset)
        self._col3 = np.arange(3, dtype=np.int64)
        self._rows2 = np.arange(2, dtype=np.int64)

    def bounds(self):
        lb = np.full(self.n_params, -np.inf, dtype=np.float64)
        ub = np.full(self.n_params, np.inf, dtype=np.float64)
        if self.param_mode == "sq":
            lb[self.s_col_node] = S_MIN; ub[self.s_col_node] = S_MAX
            lb[self.q_col_node] = -Q_BOUND_SQ; ub[self.q_col_node] = Q_BOUND_SQ
        elif self.param_mode == "sqc":
            lb[self.s_col_node] = S_MIN_SQC; ub[self.s_col_node] = S_MAX_SQC
            lb[self.q_col_node] = -Q_BOUND_SQC; ub[self.q_col_node] = Q_BOUND_SQC
        else:
            if self.n_k_free > 0:
                cols = np.arange(self.k_offset, self.k_offset + self.n_k_free, dtype=np.int64)
                lb[cols] = -K_BOUND; ub[cols] = K_BOUND
            if self.n_f_free > 0:
                cols = np.arange(self.f_offset, self.f_offset + self.n_f_free, dtype=np.int64)
                lb[cols] = -DF_BOUND; ub[cols] = DF_BOUND
        return lb, ub

    def initial_x(self, X_init, k_init=None, f_init=None):
        x = np.zeros(self.n_params, dtype=np.float64)
        cols = self.col_center.ravel()
        mask = cols >= 0
        x[:self.n_center_free] = self.C0.ravel()[mask]
        x[self.point_offset:self.point_offset + 3 * self.P] = np.asarray(X_init, dtype=np.float64).reshape(-1)
        kvec = np.zeros(self.n) if k_init is None else np.asarray(k_init, dtype=np.float64).reshape(-1)
        if kvec.size == 1:
            kvec = np.full(self.n, float(kvec[0]))
        fvec = self.f0_nodes.copy() if f_init is None else np.asarray(f_init, dtype=np.float64).reshape(-1)
        if fvec.size == 1:
            fvec = np.full(self.n, float(fvec[0]))
        svec = fvec / self.f0_nodes
        if self.param_mode == "sq":
            x[self.s_col_node] = svec
            x[self.q_col_node] = svec * kvec
        elif self.param_mode == "sqc":
            qv = svec * kvec
            x[self.q_col_node] = qv
            x[self.s_col_node] = svec + qv * self.r0_sq
        else:
            if self.n_k_free > 0:
                for i in range(self.n):
                    c = self.k_col_node[i]
                    if c >= 0:
                        x[c] = kvec[i]
            if self.n_f_free > 0:
                df = svec - 1.0
                for i in range(self.n):
                    c = self.f_col_node[i]
                    if c >= 0:
                        x[c] = df[i]
        return x

    def unpack(self, x):
        Cflat = self.C_template.ravel().copy()
        cols = self.col_center.ravel()
        mask = cols >= 0
        Cflat[mask] = x[cols[mask]]
        C = Cflat.reshape(self.n, 3)
        X = x[self.point_offset:self.point_offset + 3 * self.P].reshape(self.P, 3)
        delta = np.zeros((self.n, 3), dtype=np.float64)
        if self.joint:
            raw = x[self.rot_offset:self.rot_offset + 3 * self.n_rot_free].reshape(self.n_rot_free, 3)
            delta[self.nonroot_nodes] = raw
            R_cur = np.einsum("nij,njk->nik", E33.so3_exp_batch(delta), self.R0)
        else:
            R_cur = self.R0
        if self.param_mode in ("sq", "sqc"):
            s_vec = x[self.s_col_node].copy()
            q_vec = x[self.q_col_node].copy()
            if self.param_mode == "sqc":
                s_vec = s_vec - q_vec * self.r0_sq
            f_vec = self.f0_nodes * s_vec
            k_vec = q_vec / s_vec
        else:
            k_vec = np.zeros(self.n, dtype=np.float64)
            if self.n_k_free > 0:
                for i in range(self.n):
                    c = self.k_col_node[i]
                    if c >= 0:
                        k_vec[i] = x[c]
            s_vec = np.ones(self.n, dtype=np.float64)
            if self.n_f_free > 0:
                for i in range(self.n):
                    c = self.f_col_node[i]
                    if c >= 0:
                        s_vec[i] = 1.0 + x[c]
            f_vec = self.f0_nodes * s_vec
        return C, X, R_cur, delta, k_vec, f_vec, s_vec

    def _forward(self, x):
        C, X, R_cur, delta, k_vec, f_vec, s_vec = self.unpack(x)
        d = X[self.obs_point] - C[self.obs_node]
        R_obs = R_cur[self.obs_node]
        w = np.einsum("mij,mj->mi", R_obs, d)
        z = w[:, 2]
        z_safe = np.maximum(z, BA_Z_MIN)
        invz = 1.0 / z_safe
        xn = w[:, 0] * invz
        yn = w[:, 1] * invz
        r2 = xn * xn + yn * yn
        k_obs = k_vec[self.obs_node]
        radial = 1.0 + k_obs * r2
        xd = xn * radial
        yd = yn * radial
        f_obs = f_vec[self.obs_node]
        u = f_obs * xd + self.obs_cx
        v = f_obs * yd + self.obs_cy
        return (C, X, R_cur, delta, k_vec, f_vec, s_vec, R_obs, w, z, z_safe, invz,
                xn, yn, r2, k_obs, radial, xd, yd, f_obs, u, v)

    def data_residual(self, x):
        fw = self._forward(x)
        r = np.empty(2 * self.m, dtype=np.float64)
        r[0::2] = fw[20] - self.obs_px[:, 0]
        r[1::2] = fw[21] - self.obs_px[:, 1]
        return r

    def _reg_rows(self, fw):
        (C, X, R_cur, delta, k_vec, f_vec, s_vec, R_obs, w, z, z_safe, invz,
         xn, yn, r2, k_obs, radial, xd, yd, f_obs, u, v) = fw
        rows = []
        if self.reg_w_k > 0 and self.k_mode == "per_image":
            rows.append(self.reg_w_k * (k_vec - np.mean(k_vec)))
        if self.reg_w_s > 0 and self.f_mode == "per_image":
            rows.append(self.reg_w_s * (s_vec - np.mean(s_vec)))
        if not rows:
            return np.zeros(0, dtype=np.float64)
        return np.concatenate(rows)

    def residual(self, x):
        fw = self._forward(x)
        r = np.empty(2 * self.m, dtype=np.float64)
        r[0::2] = fw[20] - self.obs_px[:, 0]
        r[1::2] = fw[21] - self.obs_px[:, 1]
        reg = self._reg_rows(fw)
        if reg.size:
            return np.concatenate([r, reg])
        return r

    def jacobian(self, x):
        fw = self._forward(x)
        (C, X, R_cur, delta, k_vec, f_vec, s_vec, R_obs, w, z, z_safe, invz,
         xn, yn, r2, k_obs, radial, xd, yd, f_obs, u, v) = fw
        m = self.m
        a11 = radial + 2.0 * k_obs * xn * xn
        a12 = 2.0 * k_obs * xn * yn
        a22 = radial + 2.0 * k_obs * yn * yn
        Jp = np.zeros((m, 2, 3), dtype=np.float64)
        Jp[:, 0, 0] = f_obs * a11 * invz
        Jp[:, 0, 1] = f_obs * a12 * invz
        Jp[:, 0, 2] = -f_obs * (xn * radial + 2.0 * k_obs * xn * r2) * invz
        Jp[:, 1, 0] = f_obs * a12 * invz
        Jp[:, 1, 1] = f_obs * a22 * invz
        Jp[:, 1, 2] = -f_obs * (yn * radial + 2.0 * k_obs * yn * r2) * invz
        JX = np.einsum("mab,mbc->mac", Jp, R_obs)
        rows_pt = (2 * np.arange(m, dtype=np.int64)[:, None, None]
                   + self._rows2[None, :, None] + np.zeros((1, 1, 3), dtype=np.int64))
        cols_pt = (self.point_offset + 3 * self.obs_point[:, None, None]
                   + self._col3[None, None, :] + np.zeros((1, 2, 1), dtype=np.int64))
        rows_list = [rows_pt.ravel()]
        cols_list = [cols_pt.ravel()]
        vals_list = [JX.ravel()]
        cc = self.col_center[self.obs_node]
        cc_b = np.broadcast_to(cc[:, None, :], (m, 2, 3))
        mask_c = cc_b >= 0
        rows_c = np.broadcast_to(rows_pt, (m, 2, 3))
        rows_list.append(rows_c[mask_c]); cols_list.append(cc_b[mask_c]); vals_list.append((-JX)[mask_c])
        if self.joint:
            delta_obs = delta[self.obs_node]
            Jl = E35.so3_left_jac_batch(delta_obs)
            Sk = E35.skew_batch(w)
            Jd = -np.einsum("mab,mbc,mcd->mad", Jp, Sk, Jl)
            rl = self.rot_local[self.obs_node]
            rc = np.where(rl[:, None] >= 0,
                          self.rot_offset + 3 * np.maximum(rl, 0)[:, None] + self._col3[None, :], -1)
            rc_b = np.broadcast_to(rc[:, None, :], (m, 2, 3))
            mask_r = rc_b >= 0
            rows_list.append(rows_c[mask_r]); cols_list.append(rc_b[mask_r]); vals_list.append(Jd[mask_r])
        kr = (2 * np.arange(m, dtype=np.int64)[:, None] + self._rows2[None, :]).ravel()
        if self.param_mode in ("sq", "sqc"):
            ds = np.empty((m, 2), dtype=np.float64)
            ds[:, 0] = self.obs_f0 * xn
            ds[:, 1] = self.obs_f0 * yn
            dq = np.empty((m, 2), dtype=np.float64)
            r2_term = r2 if self.param_mode == "sq" else (r2 - self.r0_sq)
            dq[:, 0] = self.obs_f0 * xn * r2_term
            dq[:, 1] = self.obs_f0 * yn * r2_term
            sc = np.repeat(self.s_col_node[self.obs_node], 2)
            qc = np.repeat(self.q_col_node[self.obs_node], 2)
            rows_list.append(kr); cols_list.append(sc); vals_list.append(ds.ravel())
            rows_list.append(kr); cols_list.append(qc); vals_list.append(dq.ravel())
        else:
            if self.n_k_free > 0:
                dk = np.empty((m, 2), dtype=np.float64)
                dk[:, 0] = f_obs * xn * r2
                dk[:, 1] = f_obs * yn * r2
                kc = np.repeat(self.k_col_node[self.obs_node], 2)
                mk = kc >= 0
                rows_list.append(kr[mk]); cols_list.append(kc[mk]); vals_list.append(dk.ravel()[mk])
            if self.n_f_free > 0:
                dfv = np.empty((m, 2), dtype=np.float64)
                dfv[:, 0] = self.obs_f0 * xd
                dfv[:, 1] = self.obs_f0 * yd
                fc = np.repeat(self.f_col_node[self.obs_node], 2)
                mf = fc >= 0
                rows_list.append(kr[mf]); cols_list.append(fc[mf]); vals_list.append(dfv.ravel()[mf])
        reg_r, reg_c, reg_v = [], [], []
        row0 = 2 * m

        def k_terms(j):
            if self.param_mode == "sq":
                sj = x[self.s_col_node[j]]; qj = x[self.q_col_node[j]]
                return [(int(self.q_col_node[j]), 1.0 / sj), (int(self.s_col_node[j]), -qj / (sj * sj))]
            if self.param_mode == "sqc":
                sp = x[self.s_col_node[j]]; qj = x[self.q_col_node[j]]
                sj = sp - qj * self.r0_sq
                return [(int(self.q_col_node[j]), sp / (sj * sj)), (int(self.s_col_node[j]), -qj / (sj * sj))]
            return [(int(self.k_col_node[j]), 1.0)]

        def s_terms(j):
            if self.param_mode == "sq":
                return [(int(self.s_col_node[j]), 1.0)]
            if self.param_mode == "sqc":
                return [(int(self.s_col_node[j]), 1.0), (int(self.q_col_node[j]), -self.r0_sq)]
            return [(int(self.f_col_node[j]), 1.0)]

        if self.reg_w_k > 0 and self.k_mode == "per_image":
            n = self.n
            for i in range(n):
                r_idx = row0 + i
                for j in range(n):
                    coeff = self.reg_w_k * ((1.0 if j == i else 0.0) - 1.0 / n)
                    for c, dv in k_terms(j):
                        if c >= 0:
                            reg_r.append(r_idx); reg_c.append(c); reg_v.append(coeff * dv)
        if self.reg_w_s > 0 and self.f_mode == "per_image":
            n = self.n
            row0b = row0 + (n if (self.reg_w_k > 0 and self.k_mode == "per_image") else 0)
            for i in range(n):
                r_idx = row0b + i
                for j in range(n):
                    coeff = self.reg_w_s * ((1.0 if j == i else 0.0) - 1.0 / n)
                    for c, dv in s_terms(j):
                        if c >= 0:
                            reg_r.append(r_idx); reg_c.append(c); reg_v.append(coeff * dv)
        if reg_r:
            rows_list.append(np.asarray(reg_r, dtype=np.int64))
            cols_list.append(np.asarray(reg_c, dtype=np.int64))
            vals_list.append(np.asarray(reg_v, dtype=np.float64))
        rows_all = np.concatenate(rows_list)
        cols_all = np.concatenate(cols_list)
        vals_all = np.concatenate(vals_list)
        n_rows = 2 * m + int(self._reg_rows(fw).size)
        return sparse.csr_matrix((vals_all, (rows_all, cols_all)), shape=(n_rows, self.n_params))

    def obs_errors_px(self, x):
        fw = self._forward(x)
        z, u, v = fw[9], fw[20], fw[21]
        err = np.hypot(u - self.obs_px[:, 0], v - self.obs_px[:, 1])
        return err, z


def directional_jacobian_check(model, x0, seed=SEED + 777, eps=1e-6, n_random=4):
    rng = np.random.default_rng(seed)
    J = model.jacobian(x0)
    dirs = []
    for idx in (0, min(model.point_offset, model.n_params - 1), model.point_offset):
        e = np.zeros(model.n_params); e[idx] = 1.0
        dirs.append(("e%d" % idx, e))
    if model.n_rot_free > 0:
        e = np.zeros(model.n_params); e[model.rot_offset] = 1.0
        dirs.append(("e_rot", e))
    for c in model.intr_cols:
        e = np.zeros(model.n_params); e[int(c)] = 1.0
        dirs.append(("e_intr%d" % int(c), e))
    for k in range(n_random):
        v = rng.normal(0.0, 1.0, model.n_params); v /= max(np.linalg.norm(v), 1e-12)
        dirs.append(("rand%d" % k, v))
    max_rel = 0.0
    for name, v in dirs:
        fd = (model.residual(x0 + eps * v) - model.residual(x0 - eps * v)) / (2.0 * eps)
        an = J @ v
        abs_err = float(np.max(np.abs(fd - an)))
        denom = max(float(np.max(np.abs(fd))), 1e-9)
        max_rel = max(max_rel, abs_err / denom)
    return {"max_rel_err": float(max_rel), "eps": eps, "n_dirs": len(dirs), "passed": bool(max_rel < 1e-4)}


def build_model(cfg, state, pc, obs_arrays, f_nodes, root_idx, gauge_fixed, r0_sq):
    obs_point, obs_node, obs_px, obs_f, obs_cx, obs_cy = obs_arrays
    return StagedRadialBAModel(state["C"], state["R"], root_idx, obs_point, obs_node, obs_px,
                               obs_f, obs_cx, obs_cy, f_nodes, joint=True, k_mode=cfg["k_mode"],
                               f_mode=cfg["f_mode"], param_mode=cfg["param_mode"], gauge_fixed=gauge_fixed,
                               reg_w_k=cfg.get("reg_w_k", 0.0), reg_w_s=cfg.get("reg_w_s", 0.0), r0_sq=r0_sq)


def solve_subset(model, x_full, active, max_nfev, loss, f_scale, x_scale=BA_X_SCALE,
                 xtol=BA_XTOL, ftol=BA_FTOL, gtol=BA_GTOL):
    active = np.asarray(active, dtype=np.int64)
    base = x_full.copy()
    if active.size == 0:
        return x_full, {"success": True, "status": 99, "message": "no free variables", "nfev": 0, "njev": 0,
                        "optimality": 0.0, "cost": None, "time_s": 0.0}

    def fun(u):
        x = base.copy(); x[active] = u
        return model.residual(x)

    def jac(u):
        x = base.copy(); x[active] = u
        return model.jacobian(x)[:, active]

    lb, ub = model.bounds(); lb = lb[active]; ub = ub[active]
    u0 = base[active].copy()
    t0 = time.perf_counter()
    res = least_squares(fun, u0, jac=jac, method="trf", loss=loss, f_scale=f_scale, x_scale=x_scale,
                        max_nfev=max_nfev, xtol=xtol, ftol=ftol, gtol=gtol, bounds=(lb, ub), verbose=0)
    dt = time.perf_counter() - t0
    x_new = base.copy(); x_new[active] = res.x
    return x_new, {"success": bool(res.success), "status": int(res.status), "message": str(res.message),
                   "nfev": int(res.nfev), "njev": int(res.njev), "optimality": float(res.optimality),
                   "cost": float(res.cost), "time_s": float(dt)}


def f_ratio_corner_scale(f_vec, k_vec, nodes, Kinfo):
    vals = []
    for i, nm in enumerate(nodes):
        w = float(Kinfo[nm]["width"]); h = float(Kinfo[nm]["height"])
        r2c = (0.5 * math.sqrt(w * w + h * h) / float(f_vec[i])) ** 2
        vals.append(float(1.0 + k_vec[i] * r2c))
    return {"min": float(min(vals)), "max": float(max(vals)), "per_node": {nodes[i]: vals[i] for i in range(len(nodes))}}


def run_variant(cfg, pc, init_state, r0_sq, nodes, Kinfo):
    """Run one variant on one component (staged)."""
    comp, sel, obs_arrays = pc["comp"], pc["sel"], pc["obs"]
    f_nodes = pc["f_nodes"]
    root_idx = comp["root_idx"]
    gauge_fixed = pc["gauge_fixed"]
    obs_point, obs_node = obs_arrays[0], obs_arrays[1]
    loss = cfg["loss"]; f_scale = float(cfg["f_scale"])
    state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in init_state.items()}
    history = []
    t_variant0 = time.perf_counter()
    jac_first = None
    for sname, akind, cap in cfg["stages"]:
        model = build_model(cfg, state, pc, obs_arrays, f_nodes, root_idx, gauge_fixed, r0_sq)
        x_base = model.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
        if akind == "intr":
            active = model.intr_cols.copy()
        elif akind == "pose":
            active = np.arange(model.intr_offset, dtype=np.int64)
        elif akind == "all":
            active = np.arange(model.n_params, dtype=np.int64)
        else:
            raise ValueError(akind)
        if jac_first is None:
            jac_first = directional_jacobian_check(model, x_base, seed=SEED + 303, n_random=4)
        r0 = model.data_residual(x_base)
        err0, z0 = model.obs_errors_px(x_base)
        cost0 = E33.robust_cost_soft_l1(r0, f_scale)
        reg0 = model._reg_rows(model._forward(x_base))
        x_new, rinfo = solve_subset(model, x_base, active, cap, loss, f_scale)
        r1 = model.data_residual(x_new)
        err1, z1 = model.obs_errors_px(x_new)
        cost1 = E33.robust_cost_soft_l1(r1, f_scale)
        reg1 = model._reg_rows(model._forward(x_new))
        C, X, R_cur, delta, k_vec, f_vec, s_vec = model.unpack(x_new)
        R_fin = np.stack([E33.project_so3(R_cur[i]) for i in range(R_cur.shape[0])], axis=0)
        g, a = model.gauge_node, model.gauge_axis
        root_rot_err = float(E33.geodesic_deg(R_fin[model.root].T @ model.R0[model.root]))
        # keep state; for next stage R becomes base (SO3) and delta resets to 0
        state = {"C": C, "R": R_fin, "X": X, "k": k_vec, "f": f_vec}
        rec = {
            "stage": sname, "active": akind, "n_active": int(active.size), "max_nfev": int(cap),
            "success": rinfo["success"], "status": rinfo["status"], "message": rinfo["message"],
            "nfev": rinfo["nfev"], "njev": rinfo["njev"], "optimality": rinfo["optimality"],
            "time_s": rinfo["time_s"], "scipy_cost": rinfo["cost"],
            "data_cost_before": float(cost0), "data_cost_after": float(cost1),
            "reg_rows_before_max_abs": float(np.max(np.abs(reg0))) if reg0.size else 0.0,
            "reg_rows_after_max_abs": float(np.max(np.abs(reg1))) if reg1.size else 0.0,
            "obs_median_before_px": float(np.median(err0)), "obs_median_after_px": float(np.median(err1)),
            "obs_rms_before_px": float(np.sqrt(np.mean(err0 ** 2))), "obs_rms_after_px": float(np.sqrt(np.mean(err1 ** 2))),
            "min_depth_after": float(np.min(z1)), "all_depths_positive_after": bool(np.all(z1 > 1e-9)),
            "k_min": float(np.min(k_vec)), "k_max": float(np.max(k_vec)), "k_max_abs": float(np.max(np.abs(k_vec))),
            "f_ratio_min": float(np.min(f_vec / f_nodes)), "f_ratio_max": float(np.max(f_vec / f_nodes)),
            "gauge_coord_abs_err": float(abs(C[g, a] - model.gauge_value)),
            "root_center_max_abs": float(np.max(np.abs(C[model.root]))),
            "root_rotation_change_deg": root_rot_err,
            "jacobian_check": (jac_first if sname == cfg["stages"][0][0] else None),
        }
        history.append(rec)
    # final state & stats via fresh model (delta=0, R0=state R)
    fm = build_model(cfg, state, pc, obs_arrays, f_nodes, root_idx, gauge_fixed, r0_sq)
    x_fin = fm.initial_x(state["X"], k_init=state["k"], f_init=state["f"])
    err_f, z_f = fm.obs_errors_px(x_fin)
    r_f = fm.data_residual(x_fin)
    cost_f = E33.robust_cost_soft_l1(r_f, f_scale)
    reg_f = fm._reg_rows(fm._forward(x_fin))
    stats_f = E35.reproj_stats(err_f, obs_point, len(sel))
    # initial state stats (variant start)
    im = build_model(cfg, init_state, pc, obs_arrays, f_nodes, root_idx, gauge_fixed, r0_sq)
    x_init = im.initial_x(init_state["X"], k_init=init_state["k"], f_init=init_state["f"])
    err_i, z_i = im.obs_errors_px(x_init)
    r_i = im.data_residual(x_init)
    cost_i = E33.robust_cost_soft_l1(r_i, f_scale)
    stats_i = E35.reproj_stats(err_i, obs_point, len(sel))
    C_f, X_f, R_f, delta_f, k_f, f_f, s_f = state["C"], state["X"], state["R"], None, state["k"], state["f"], None
    g, a = fm.gauge_node, fm.gauge_axis
    disp = np.linalg.norm(C_f - init_state["C"], axis=1)
    rot_change = np.array([E33.geodesic_deg(R_f[i].T @ init_state["R"][i]) for i in range(len(nodes))])
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", R_f, R_f) - np.eye(3)[None])))
    k_vec = state["k"]; f_vec = state["f"]
    fr = f_vec / f_nodes
    k_stats = E33.stats(k_vec.tolist());
    k_per_node = {nodes[i]: float(k_vec[i]) for i in range(len(nodes))}
    f_ratio_per_node = {nodes[i]: float(fr[i]) for i in range(len(nodes))}
    k_bound_hit = [nodes[i] for i in range(len(nodes)) if abs(abs(k_vec[i]) - K_BOUND) <= 1e-6]
    f_bound_hit = [nodes[i] for i in range(len(nodes)) if (fr[i] <= 1.0 - DF_BOUND + 1e-6 or fr[i] >= 1.0 + DF_BOUND - 1e-6)]
    corner = f_ratio_corner_scale(f_vec, k_vec, nodes, Kinfo)
    finite_ok = bool(np.all(np.isfinite(C_f)) and np.all(np.isfinite(X_f)) and np.all(np.isfinite(R_f))
                     and np.all(np.isfinite(k_vec)) and np.all(np.isfinite(f_vec)))
    final_stage = history[-1]
    # convergence checks: final stage converged & not at cap; health
    conv_final = bool(final_stage["success"] and final_stage["nfev"] < final_stage["max_nfev"]
                      and final_stage["status"] in (1, 2, 3, 4))
    all_stages_success = bool(all(h["success"] and h["status"] in (1, 2, 3, 4) for h in history))
    constraints_ok = bool(np.all(np.abs(k_vec) <= K_BOUND + 1e-9) and np.all(fr >= 1.0 - DF_BOUND - 1e-9)
                          and np.all(fr <= 1.0 + DF_BOUND + 1e-9))
    depth_ok = bool(np.all(z_f > 1e-9))
    gauge_ok = bool(abs(C_f[g, a] - fm.gauge_value) < 1e-7 and np.max(np.abs(C_f[fm.root])) < 1e-9
                    and float(E33.geodesic_deg(R_f[fm.root].T @ init_state["R"][fm.root])) < 1e-9)
    reproj_improved = bool(stats_f["obs"]["rms_px"] < stats_i["obs"]["rms_px"]
                           and stats_f["track_rms"]["rms_px"] < stats_i["track_rms"]["rms_px"])
    cost_decreased = bool(cost_f < cost_i)
    info = {
        "method": cfg["name"], "k_mode": cfg["k_mode"], "f_mode": cfg["f_mode"], "param_mode": cfg["param_mode"],
        "loss": loss, "f_scale_px": f_scale, "reg_w_k": cfg.get("reg_w_k", 0.0), "reg_w_s": cfg.get("reg_w_s", 0.0),
        "r0_sq": float(r0_sq), "init": cfg["init"],
        "n_points": len(sel), "n_obs": len(obs_point), "n_params": int(fm.n_params),
        "n_center_free_params": int(fm.n_center_free), "n_point_params": int(3 * fm.P),
        "n_rot_free_params": int(3 * fm.n_rot_free), "n_intr_free_params": int(fm.n_intr_free),
        "n_k_free_params": int(fm.n_k_free), "n_f_free_params": int(fm.n_f_free),
        "gauge": {"root_idx": int(fm.root), "root_node": nodes[fm.root], "gauge_node_idx": int(g),
                  "gauge_node": nodes[g], "gauge_axis": int(a), "gauge_value_initial": float(fm.gauge_value),
                  "gauge_value_after": float(C_f[g, a]),
                  "gauge_coord_abs_err": float(abs(C_f[g, a] - fm.gauge_value)),
                  "root_center_max_abs": float(np.max(np.abs(C_f[fm.root]))),
                  "root_rotation_change_deg": float(E33.geodesic_deg(R_f[fm.root].T @ init_state["R"][fm.root]))},
        "jacobian_check": jac_first,
        "stages": history,
        "final_stage": final_stage["stage"],
        "final_stage_success": final_stage["success"], "final_stage_status": final_stage["status"],
        "final_stage_nfev": final_stage["nfev"], "final_stage_max_nfev": final_stage["max_nfev"],
        "final_stage_iteration_cap_hit": bool(final_stage["nfev"] >= final_stage["max_nfev"]),
        "all_stages_success": all_stages_success,
        "converged_final": conv_final,
        "cost_initial_variant": float(cost_i), "cost_final_data": float(cost_f),
        "cost_decreased_from_variant_init": cost_decreased,
        "reg_rows_final_max_abs": float(np.max(np.abs(reg_f))) if reg_f.size else 0.0,
        "reproj_before": stats_i, "reproj_after": stats_f,
        "reproj_improved_from_variant_init": reproj_improved,
        "min_depth_before": float(np.min(z_i)), "min_depth_after": float(np.min(z_f)),
        "all_depths_positive_after": depth_ok,
        "constraints_ok": constraints_ok, "finite_ok": finite_ok,
        "gauge_ok": gauge_ok,
        "k_stats": k_stats, "k_max_abs": float(np.max(np.abs(k_vec))), "k_per_node": k_per_node,
        "k_bound_hit_count": len(k_bound_hit), "k_at_bound_nodes": k_bound_hit,
        "shared_k_value": float(k_vec[0]) if cfg["k_mode"] == "shared" else None,
        "f_ratio_stats": E33.stats(fr.tolist()), "f_ratio_per_node": f_ratio_per_node,
        "f_final_stats": E33.stats(f_vec.tolist()),
        "f_bound_hit_count": len(f_bound_hit), "f_at_bound_nodes": f_bound_hit,
        "corner_radial_scale_1_plus_k_r2": corner,
        "center_disp_vs_variant_init_rms": float(np.sqrt(np.mean(disp * disp))),
        "center_disp_vs_variant_init_max": float(np.max(disp)),
        "rotation_change_vs_variant_init_nonroot_deg": E33.stats(rot_change[fm.nonroot_nodes].tolist()),
        "rotation_matrix_orthogonality_err": ortho_err,
        "time_opt_s": float(sum(h["time_s"] for h in history)),
        "time_variant_total_s": float(time.perf_counter() - t_variant0),
        "ok_ba_converged": bool(conv_final and finite_ok and cost_decreased and reproj_improved and depth_ok
                                and gauge_ok and constraints_ok),
    }
    return {"state": state, "info": info}


# ---------------------------------------------------------------------------
# Evaluation helpers (GT eval only)
# ---------------------------------------------------------------------------
def edge_dir_summary(centers, rotations, comp_records, labels, scene_order):
    gt_c = {nm: -labels[nm]["R"].T @ labels[nm]["t"] for nm in labels if labels[nm]["R"] is not None}
    Q_by_scene = {}
    for scene in scene_order:
        imgs = sorted([nm for nm, lab in labels.items() if lab["scene"] == scene and rotations.get(nm) is not None])
        Q_by_scene[scene] = E33.kabsch_rotation([rotations[nm] for nm in imgs], [labels[nm]["R"] for nm in imgs])
    rows = []
    for comp in comp_records:
        for e in comp["edges"]:
            a, b = e["a"], e["b"]
            if labels[a]["scene"] != labels[b]["scene"] or labels[a]["is_outlier"]:
                continue
            if centers.get(a) is None or centers.get(b) is None:
                continue
            d = centers[b] - centers[a]
            nd = float(np.linalg.norm(d))
            if nd <= 1e-12:
                continue
            gt = gt_c[b] - gt_c[a]; gt = gt / np.linalg.norm(gt)
            scene = labels[a]["scene"]
            d_al = Q_by_scene[scene].T @ (d / nd)
            err = float(np.degrees(np.arccos(np.clip(np.dot(d_al, gt), -1.0, 1.0))))
            rows.append({"a": a, "b": b, "scene": scene, "world_dir_err_aligned_deg": err})
    by_scene = {}
    for scene in scene_order:
        vals = [r["world_dir_err_aligned_deg"] for r in rows if r["scene"] == scene]
        by_scene[scene] = {"n_edges": len(vals), "errors_deg": E33.stats(vals)}
    return {"overall_errors_deg": E33.stats([r["world_dir_err_aligned_deg"] for r in rows]), "per_scene": by_scene}


def eval_and_write_submission(ctx, tag, states_by_comp, out_sub_path):
    centers = {nm: None for nm in ctx["names"]}
    rotations = dict(ctx["ra"]["rotations"])
    for cid, st in states_by_comp.items():
        nodes = ctx["pinhole"][cid]["comp"]["nodes"]
        for i, nm in enumerate(nodes):
            centers[nm] = st["C"][i].copy()
            rotations[nm] = st["R"][i].copy()
    ev = E34.evaluate_centers(centers, ctx["labels"], ctx["names"], ctx["ths"], ctx["imc_metric"], ctx["scene_order"])
    met = E34.evaluate_submission_and_metric(tag, centers, ctx["scene_map"], {"rotations": rotations},
                                             ctx["names"], ctx["tmp_gt"], ctx["tmp_th"], ctx["imc_metric"], out_sub_path)
    rot_eval = E33.eval_global_rotations(rotations, ctx["labels"], ctx["scene_order"])
    edge_eval = edge_dir_summary(centers, rotations, ctx["comp_records"], ctx["labels"], ctx["scene_order"])
    return {"centers": centers, "rotations": rotations, "centers_eval": ev, "metric": met,
            "rotation_eval": rot_eval, "edge_direction_eval": edge_eval}


# ---------------------------------------------------------------------------
# Setup: load ETs, reproduce EXP-033 RA / EXP-034 TA / EXP-035 tracks + pinhole BA
# ---------------------------------------------------------------------------
def setup_and_reproduce(res):
    labels, _ = E33.load_labels("ETs")
    spec = E33.DS_SPECS["ETs"]
    kp_path = os.path.join(spec["feature_dir"], "keypoints.h5")
    mt_path = os.path.join(spec["feature_dir"], "matches.h5")
    names, kps = E33.load_keypoints_h5(kp_path)
    raw, mstats = E33.load_matches_h5(mt_path, apply_orientation=True)
    db_cams = E33.read_db_cameras("ETs")
    db_dims = {nm: (db_cams[nm]["width"], db_cams[nm]["height"]) for nm in db_cams}
    rec_cams, _ = E33.load_ets_recon_cameras("ETs", db_cams)
    Kinfo, Ksumm = E33.build_k_variant("ETs", "recon_pinhole", names, db_cams, db_dims, rec_cams=rec_cams)
    kp_norm = E33.normalise_keypoints(kps, Kinfo, names)
    raw_validation = E33.validate_raw_matches(raw, kps, db_dims)
    if not raw_validation["all_indices_in_range"]:
        raise RuntimeError("raw match validation failed")
    log(f"  ETs images={len(names)} keypoints={sum(len(v) for v in kps.values())} stored_pairs={mstats['n_stored_pairs']} key1>key2={mstats['n_key1_gt_key2']} raw_matches={mstats['total_matches']}")
    log(f"  K recon_pinhole: primary={Ksumm['n_primary_source']} fallback={Ksumm['n_fallback']} models={Ksumm['models']} f_range={Ksumm['f_range_px']} all_legal={Ksumm['all_legal_after_fallback']}")
    log(f"  source hashes: keypoints={sha256_file(kp_path)[:16]}.. matches={sha256_file(mt_path)[:16]}..")
    results_src = {"kp_sha256": sha256_file(kp_path), "matches_sha256": sha256_file(mt_path),
                   "mstats": {k: mstats[k] for k in ("n_stored_pairs", "n_key1_gt_key2", "total_matches")},
                   "raw_validation": raw_validation}
    k_inventory = {}
    for nm in names:
        c = Kinfo[nm]
        k_inventory[nm] = {"width": c["width"], "height": c["height"], "f": c["f"], "cx": c["cx"], "cy": c["cy"],
                           "source": c["source"]}
    res["sanity"]["intrinsics_inventory_recon_pinhole"] = k_inventory
    res["sanity"]["source_data"] = results_src

    # RA
    pair_rows, edges, a_summ, a_dt = E33.stage_a_run("ETs", "recon_pinhole", kp_norm, Kinfo, raw, labels)
    rel_edges = [e for e in edges if e["reliable"]]
    ra = E33.rotation_averaging(names, rel_edges, loss=E33.LOSS, f_scale=E33.F_SCALE_RAD, max_nfev=E33.MAX_NFEV)
    eval_global = E33.eval_global_rotations(ra["rotations"], labels, E33.DS_SPECS["ETs"]["scene_order"])
    ra_med = eval_global["overall_per_scene_aligned"]["errors_deg"]["median"]
    e33_res = json.load(open(E33_JSON_PATH, "r", encoding="utf-8"))
    stored_med = e33_res["stage_b"]["ETs_primary"]["global_rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"]
    stored_rots = e33_res["stage_b"]["ETs_primary"]["rotations_root_gauge"]
    max_rot_diff = 0.0; n_rot_cmp = 0
    for nm, R in ra["rotations"].items():
        if R is not None and stored_rots.get(nm) is not None:
            max_rot_diff = max(max_rot_diff, float(np.max(np.abs(R - np.asarray(stored_rots[nm], dtype=np.float64)))))
            n_rot_cmp += 1
    ra_diff = float(abs(ra_med - stored_med))
    ra_ok = bool(ra_diff < EXP034_RA_MEDIAN_TOL_DEG and max_rot_diff < 1e-6)
    log(f"  Stage A: pairs={a_summ['n_pairs_considered']} reliable={a_summ['n_reliable_edges']} | Stage B RA: median err={ra_med:.4f} deg vs stored {stored_med:.4f} (diff {ra_diff:.5f}); root-gauge dR max={max_rot_diff:.2e} -> passed={ra_ok}")

    # Stage C components + TA
    keep_edges = [e for e in rel_edges if ra["edge_solution"].get(id(e), {}).get("residual_after_deg", 1e9) < STAGE_C_RESID_THRESH_DEG]
    node_list = sorted(ra["rotations"].keys())
    comps = E33.connected_components(node_list, keep_edges)
    centers_base = {nm: None for nm in names}
    scene_map = {}
    comp_records = []
    for cid, comp in enumerate(comps):
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        active_nodes = set(comp)
        active_edges = [e for e in keep_edges if e["a"] in comp_set and e["b"] in comp_set]
        while len(active_nodes) >= 3:
            deg = {nm: 0 for nm in active_nodes}
            for e in active_edges:
                deg[e["a"]] += 1; deg[e["b"]] += 1
            remove = {nm for nm, dd in deg.items() if dd <= 1}
            if not remove:
                break
            active_nodes -= remove
            active_edges = [e for e in active_edges if e["a"] in active_nodes and e["b"] in active_nodes]
        if len(active_nodes) < 3 or not active_edges:
            continue
        nodes = sorted(active_nodes)
        specs, d_list, w_list = [], [], []
        for e in active_edges:
            d = -ra["rotations"][e["b"]].T @ e["t_ab"]
            nd = float(np.linalg.norm(d)); d = d / nd if nd > 1e-12 else d
            specs.append({"a": e["a"], "b": e["b"], "weight": float(e["weight"]), "nvalid": int(e["nvalid"]), "edge": e})
            d_list.append(d); w_list.append(float(e["weight"]))
        d_arr = np.stack(d_list, axis=0); w_raw = np.asarray(w_list, dtype=np.float64)
        lin = E34.ta_linear_component(nodes, specs, d_arr, w_raw)
        nl = E34.ta_nonlinear_component(nodes, specs, d_arr, lin["w_norm"], lin["C"], lin["root"])
        n_idx = lin["n_idx"]
        for i, nm in enumerate(nodes):
            centers_base[nm] = nl["C"][i].copy(); scene_map[nm] = f"cluster{cid}"
        comp_records.append({"component_id": cid, "nodes": nodes, "root": lin["root"], "root_idx": int(n_idx[lin["root"]]),
                             "edges": [{"a": sp["a"], "b": sp["b"], "nvalid": int(sp["nvalid"]), "weight": float(sp["weight"]), "t_ab": sp["edge"]["t_ab"]} for sp in specs]})
    images_with_centers = sorted([nm for nm in names if centers_base.get(nm) is not None])
    e34_res = json.load(open(E34_JSON_PATH, "r", encoding="utf-8"))
    stored_nl_centers = e34_res["stage_c"]["nonlinear"]["centers_root_gauge"]
    max_center_diff = max(float(np.max(np.abs(centers_base[nm] - np.asarray(stored_nl_centers[nm], dtype=np.float64)))) for nm in images_with_centers)
    stored_scene_map = e34_res["stage_c"]["scene_map_gt_free"]
    scene_map_ok = bool(all(scene_map.get(nm, "outliers") == stored_scene_map.get(nm) for nm in names))
    ta_ok = bool(max_center_diff < EXP034_REPRO_TOL_CENTER and scene_map_ok)
    log(f"  Stage C baseline TA: centers {len(images_with_centers)}/{len(names)} max|diff vs EXP-034|={max_center_diff:.2e} scene_map_equal={scene_map_ok} -> passed={ta_ok}")
    res["ra_ta_reproduction"] = {"ra_ok": ra_ok, "ra_median_err_deg": float(ra_med), "ra_stored_deg": float(stored_med),
                                 "ra_abs_diff_deg": ra_diff, "max_abs_rot_diff_vs_exp033": float(max_rot_diff),
                                 "stage_c_keep_edges": len(keep_edges), "ta_centers_max_abs_diff_vs_exp034": float(max_center_diff),
                                 "scene_map_equal": scene_map_ok, "ta_ok": ta_ok, "scene_map": scene_map,
                                 "component_nodes": {str(c["component_id"]): c["nodes"] for c in comp_records},
                                 "component_edges": {str(c["component_id"]): len(c["edges"]) for c in comp_records}}
    if not (ra_ok and ta_ok):
        raise RuntimeError("RA/TA reproduction failed")

    # evaluation plumbing
    sys.path.insert(0, os.path.join(ROOT, "third_party"))
    import metric as imc_metric
    ths = E33.load_thresholds("ETs")
    scene_order = spec["scene_order"]
    tmp_gt = os.path.join(TMP_DIR, "gt_ETs.csv")
    tmp_th = os.path.join(TMP_DIR, "th_ETs.csv")
    os.makedirs(TMP_DIR, exist_ok=True)
    with open(os.path.join(DATA_ROOT, "train_labels.csv"), newline="", encoding="utf-8") as fi, open(tmp_gt, "w", newline="", encoding="utf-8") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        for row in rd:
            if row["dataset"] == "ETs":
                wr.writerow(row)
    with open(os.path.join(DATA_ROOT, "train_thresholds.csv"), newline="", encoding="utf-8") as fi, open(tmp_th, "w", newline="", encoding="utf-8") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        for row in rd:
            if row["dataset"] == "ETs":
                wr.writerow(row)
    eval_base = E34.evaluate_centers(centers_base, labels, names, ths, imc_metric, scene_order)
    met_base = E34.evaluate_submission_and_metric("baseline_nonlinear_TA", centers_base, scene_map, {"rotations": ra["rotations"]},
                                                  names, tmp_gt, tmp_th, imc_metric, os.path.join(EXP_DIR, "EXP-037_submission_baseline_TA_repro.csv"))
    stored_metric = e34_res["stage_c"]["nonlinear"]["metric"]
    base_metric_ok = bool(abs(met_base["metric_score_percent"] - float(stored_metric["metric_score_percent"])) < EXP034_REPRO_TOL_METRIC
                          and abs(met_base["breakdown"]["mAA_percent"] - float(stored_metric["breakdown"]["mAA_percent"])) < EXP034_REPRO_TOL_METRIC)
    log(f"  Baseline TA metric: score={met_base['metric_score_percent']:.4f}% mAA={met_base['breakdown']['mAA_percent']:.4f}% cluster={met_base['breakdown']['clusterness_percent']:.2f}% (stored {stored_metric['metric_score_percent']:.4f}/{stored_metric['breakdown']['mAA_percent']:.4f}) -> passed={base_metric_ok}")
    if not base_metric_ok:
        raise RuntimeError("baseline metric reproduction failed")

    # tracks + triangulation
    comp_tracks, comp_stats = {}, {}
    for comp in comp_records:
        cid = comp["component_id"]
        sel, st = E35.build_tracks_and_triangulate(comp, raw, kps, kp_norm, Kinfo, ra["rotations"], centers_base, cid)
        comp_tracks[cid] = sel; comp_stats[cid] = st
        tr = st["triangulation"]; sm = st["ba_sampling"]
        log(f"  comp{cid} tracks: nodes={len(comp['nodes'])} edges={len(comp['edges'])} tracks>=2={st['n_tracks_ge2']} conflicts={st['n_conflicts_discarded']} valid_points={tr['n_valid_points']} (len>=3 {tr['n_valid_multiview_len3plus']}) sampled={sm['n_selected_tracks']} obs={sm['n_selected_observations']}")
    e35_res = json.load(open(E35_JSON_PATH, "r", encoding="utf-8"))
    tracks_repro_ok = True; tracks_detail = {}
    for cid in sorted(comp_stats):
        st_now = comp_stats[cid]; st_ref = e35_res["tracks_triangulation"]["components"][f"comp{cid}"]
        pairs = [("n_conflicts_discarded", st_now["n_conflicts_discarded"], st_ref["n_conflicts_discarded"]),
                 ("n_tracks_ge2", st_now["n_tracks_ge2"], st_ref["n_tracks_ge2"]),
                 ("n_valid_points", st_now["triangulation"]["n_valid_points"], st_ref["triangulation"]["n_valid_points"]),
                 ("n_valid_multiview_len3plus", st_now["triangulation"]["n_valid_multiview_len3plus"], st_ref["triangulation"]["n_valid_multiview_len3plus"]),
                 ("n_selected_tracks", st_now["ba_sampling"]["n_selected_tracks"], st_ref["ba_sampling"]["n_selected_tracks"]),
                 ("n_selected_observations", st_now["ba_sampling"]["n_selected_observations"], st_ref["ba_sampling"]["n_selected_observations"]),
                 ("selected_length_hist", st_now["ba_sampling"]["selected_length_hist"], st_ref["ba_sampling"]["selected_length_hist"])]
        ok_c = all(a == b for _, a, b in pairs)
        tracks_detail[f"comp{cid}"] = {"ok": bool(ok_c), "now_vs_stored": {k: [a, b] for k, a, b in pairs}}
        if not ok_c:
            tracks_repro_ok = False
    log(f"  tracks/triangulation reproduction vs EXP-035: passed={tracks_repro_ok}")
    res["tracks_reproduction"] = {"passed": bool(tracks_repro_ok), "detail": tracks_detail,
                                  "components": {f"comp{cid}": {"n_valid_points": comp_stats[cid]["triangulation"]["n_valid_points"],
                                                                "n_valid_multiview_len3plus": comp_stats[cid]["triangulation"]["n_valid_multiview_len3plus"],
                                                                "n_selected_tracks": comp_stats[cid]["ba_sampling"]["n_selected_tracks"],
                                                                "n_selected_observations": comp_stats[cid]["ba_sampling"]["n_selected_observations"]} for cid in sorted(comp_stats)}}
    if not tracks_repro_ok:
        raise RuntimeError("tracks reproduction failed")

    # pinhole fixedR + jointR
    pinhole = {}
    centers_joint = {nm: None for nm in names}
    rotations_joint = dict(ra["rotations"])
    centers_fixed = {nm: None for nm in names}
    for comp in comp_records:
        cid = comp["component_id"]; nodes = comp["nodes"]; root_idx = comp["root_idx"]
        C0 = np.stack([centers_base[nm] for nm in nodes], axis=0)
        R0 = np.stack([ra["rotations"][nm] for nm in nodes], axis=0)
        sel = comp_tracks[cid]
        obs = E35.build_obs_arrays(comp, sel, kps, Kinfo)
        rF = E35.run_ba_fixed_r(comp, sel, obs, C0, R0, root_idx)
        rJ = E35.run_ba_joint_r(comp, sel, obs, rF["C"], rF["X"], R0, root_idx)
        for i, nm in enumerate(nodes):
            centers_fixed[nm] = rF["C"][i].copy()
            centers_joint[nm] = rJ["C"][i].copy(); rotations_joint[nm] = rJ["R"][i].copy()
        pinhole[cid] = {"comp": comp, "sel": sel, "obs": obs, "rF": rF, "rJ": rJ,
                        "f_nodes": np.array([Kinfo[nm]["f"] for nm in nodes], dtype=np.float64),
                        "gauge_fixed": (rF["model"].gauge_node, rF["model"].gauge_axis, rF["model"].gauge_value),
                        "C_init_nodes": C0, "R_init_nodes": R0}
        iF, iJ = rF["info"], rJ["info"]
        log(f"  comp{cid} pinhole fixedR: nfev={iF['nfev']} status={iF['status']} cost {iF['cost_initial_computed']:.3f}->{iF['cost_final_computed']:.3f} | jointR: nfev={iJ['nfev']} status={iJ['status']} cost {iJ['cost_initial_computed']:.3f}->{iJ['cost_final_computed']:.3f}")
    pin_repro_ok = True; pin_detail = {}
    for cid in sorted(pinhole):
        for mkey, rkey in (("rF", "BA_fixedR"), ("rJ", "BA_jointR")):
            i_now = pinhole[cid][mkey]["info"]; i_ref = e35_res["ba"][rkey][f"comp{cid}"]
            C_now = pinhole[cid][mkey]["C"]; cref = e35_res["evaluation"][rkey]["centers_root_gauge"]
            comp_match = [c for c in comp_records if c["component_id"] == cid][0]
            cdiff = max(float(np.max(np.abs(C_now[i] - np.asarray(cref[nm], dtype=np.float64)))) for i, nm in enumerate(comp_match["nodes"]))
            rdiff = 0.0
            if mkey == "rJ":
                R_now = pinhole[cid][mkey]["R"]; rref = e35_res["evaluation"][rkey]["rotations_root_gauge"]
                rdiff = max(float(np.max(np.abs(R_now[i] - np.asarray(rref[nm], dtype=np.float64)))) for i, nm in enumerate(comp_match["nodes"]))
            cdiff_cost = abs(i_now["cost_final_computed"] - i_ref["cost_final_computed"])
            rms_diff = abs(i_now["reproj_after"]["obs"]["rms_px"] - i_ref["reproj_after"]["obs"]["rms_px"])
            ok = bool(cdiff < EXP035_REPRO_TOL and rdiff < EXP035_REPRO_TOL and cdiff_cost < EXP035_REPRO_TOL
                      and rms_diff < EXP035_REPRO_TOL and i_now["nfev"] == i_ref["nfev"] and i_now["status"] == i_ref["status"])
            pin_detail[f"{rkey}_comp{cid}"] = {"ok": ok, "center_diff": cdiff, "rot_diff": rdiff, "cost_diff": cdiff_cost, "nfev_now_vs_stored": [i_now["nfev"], i_ref["nfev"]], "status_now_vs_stored": [i_now["status"], i_ref["status"]]}
            if not ok:
                pin_repro_ok = False
    # pinhole metric / center eval reproduction
    eval_pin_fixed = E34.evaluate_centers(centers_fixed, labels, names, ths, imc_metric, scene_order)
    eval_pin_joint = E34.evaluate_centers(centers_joint, labels, names, ths, imc_metric, scene_order)
    met_pin_joint = E34.evaluate_submission_and_metric("pinhole_BA_jointR_repro", centers_joint, scene_map,
                                                       {"rotations": rotations_joint}, names, tmp_gt, tmp_th, imc_metric,
                                                       os.path.join(EXP_DIR, "EXP-037_submission_pinhole_jointR_repro.csv"))
    stored_j_met = e35_res["evaluation"]["BA_jointR"]["metric"]
    stored_j_eval = e35_res["evaluation"]["BA_jointR"]["centers_eval"]
    pin_eval_ok = bool(abs(met_pin_joint["metric_score_percent"] - float(stored_j_met["metric_score_percent"])) < EXP035_REPRO_TOL
                       and abs(met_pin_joint["breakdown"]["mAA_percent"] - float(stored_j_met["breakdown"]["mAA_percent"])) < EXP035_REPRO_TOL
                       and abs(eval_pin_joint["overall"]["rel_err_median"] - stored_j_eval["overall"]["rel_err_median"]) < 1e-8
                       and abs(eval_pin_joint["overall"]["abs_err"]["median"] - stored_j_eval["overall"]["abs_err"]["median"]) < 1e-6)
    log(f"  pinhole jointR repro: score={met_pin_joint['metric_score_percent']:.4f}% mAA={met_pin_joint['breakdown']['mAA_percent']:.4f}% cluster={met_pin_joint['breakdown']['clusterness_percent']:.2f}% absMed={eval_pin_joint['overall']['abs_err']['median']:.4f} absRMS={eval_pin_joint['overall']['abs_err_rms']:.4f} relMed={eval_pin_joint['overall']['rel_err_median']*100:.3f}% relRMS={eval_pin_joint['overall']['rel_err_rms']*100:.3f}% -> passed={pin_eval_ok}")
    res["pinhole_reproduction"] = {"passed": bool(pin_repro_ok and pin_eval_ok), "ba_detail": pin_detail,
                                   "metric_score_percent": met_pin_joint["metric_score_percent"],
                                   "metric_mAA_percent": met_pin_joint["breakdown"]["mAA_percent"],
                                   "metric_clusterness_percent": met_pin_joint["breakdown"]["clusterness_percent"],
                                   "centers_eval": eval_pin_joint, "metric": met_pin_joint}
    if not (pin_repro_ok and pin_eval_ok):
        raise RuntimeError("pinhole BA reproduction failed")

    ctx = dict(labels=labels, names=names, kps=kps, raw=raw, Kinfo=Kinfo, ra=ra, comp_records=comp_records,
               comp_tracks=comp_tracks, comp_stats=comp_stats, pinhole=pinhole, centers_joint=centers_joint,
               rotations_joint=rotations_joint, eval_pin_joint=eval_pin_joint, met_pin_joint=met_pin_joint,
               imc_metric=imc_metric, ths=ths, scene_order=scene_order, scene_map=scene_map,
               tmp_gt=tmp_gt, tmp_th=tmp_th, centers_base=centers_base, centers_fixed=centers_fixed, e35_res=e35_res)
    return ctx


def make_init_state(cfg, pc):
    n = len(pc["comp"]["nodes"])
    if cfg["init"] == "pinhole_jointR":
        return {"C": pc["rJ"]["C"].copy(), "R": pc["rJ"]["R"].copy(), "X": pc["rJ"]["X"].copy(),
                "k": np.zeros(n, dtype=np.float64), "f": pc["f_nodes"].copy()}
    if cfg["init"] == "pinhole_fixedR":
        return {"C": pc["rF"]["C"].copy(), "R": pc["R_init_nodes"].copy(), "X": pc["rF"]["X"].copy(),
                "k": np.zeros(n, dtype=np.float64), "f": pc["f_nodes"].copy()}
    raise ValueError(cfg["init"])


def compute_r0_sq(pc, nodes, Kinfo):
    pc_init = make_init_state({"init": "pinhole_jointR"}, pc)
    cfg = {"k_mode": "none", "f_mode": "fixed", "param_mode": "direct", "reg_w_k": 0.0, "reg_w_s": 0.0}
    m = build_model(cfg, pc_init, pc, pc["obs"], pc["f_nodes"], pc["comp"]["root_idx"], pc["gauge_fixed"], 0.0)
    x = m.initial_x(pc_init["X"], k_init=pc_init["k"], f_init=pc_init["f"])
    fw = m._forward(x)
    return float(np.mean(fw[13] ** 2 + fw[14] ** 2))


def criteria_for_variant(ba, ev, met, base_pin_eval, base_pin_met, base036_eval, base036_met, scene_order, sanity_all):
    conv = bool(ba["comp0"]["ok_ba_converged"] and ba["comp1"]["ok_ba_converged"])
    ov = ev["overall"]; bp = base_pin_eval["overall"]; b36 = base036_eval["overall"]
    vals = {
        "abs_median": (ov["abs_err"]["median"], bp["abs_err"]["median"], b36["abs_err"]["median"]),
        "abs_rms": (ov["abs_err_rms"], bp["abs_err_rms"], b36["abs_err_rms"]),
        "rel_median": (ov["rel_err_median"], bp["rel_err_median"], b36["rel_err_median"]),
        "rel_rms": (ov["rel_err_rms"], bp["rel_err_rms"], b36["rel_err_rms"]),
    }
    tol = 1e-9
    per_metric = {}
    for k, (v, p, b) in vals.items():
        per_metric[k] = {"method": float(v), "vs_exp035_pinhole": float(p), "vs_exp036_main": float(b),
                         "reduction_vs_exp035": float(1.0 - v / p), "reduction_vs_exp036main": float(1.0 - v / b),
                         "no_worse_than_exp035": bool(v <= p * (1 + tol) + 1e-12),
                         "no_worse_than_exp036main": bool(v <= b * (1 + tol) + 1e-12)}
    no_worse_035 = all(x["no_worse_than_exp035"] for x in per_metric.values())
    no_worse_036 = all(x["no_worse_than_exp036main"] for x in per_metric.values())
    any_10pct_vs_035 = any(x["reduction_vs_exp035"] >= 0.10 - 1e-12 for x in per_metric.values())
    # scene guard
    scene_detail = {}; scene_sig_any = False; scene_guard_all = True
    for scene in scene_order:
        ms = ev["per_scene"].get(scene, {}); bs = base_pin_eval["per_scene"].get(scene, {})
        if "umeyama_center_err_abs" not in ms or "umeyama_center_err_abs" not in bs:
            continue
        rel_ratio = float(ms["umeyama_center_err_rel_median"] / bs["umeyama_center_err_rel_median"])
        abs_ratio = float(ms["umeyama_center_err_abs"]["median"] / bs["umeyama_center_err_abs"]["median"])
        red_rel = 1.0 - rel_ratio; red_abs = 1.0 - abs_ratio
        sig = bool(red_rel >= 0.20 or red_abs >= 0.20)
        guard = bool(rel_ratio <= 1.25)
        scene_detail[scene] = {"rel_median_ratio_vs_exp035": rel_ratio, "abs_median_ratio_vs_exp035": abs_ratio,
                               "rel_median_reduction_vs_exp035": red_rel, "abs_median_reduction_vs_exp035": red_abs,
                               "significant_20pct": sig, "guard_ratio_le_1p25": guard,
                               "method_rel_median": float(ms["umeyama_center_err_rel_median"]),
                               "baseline_rel_median": float(bs["umeyama_center_err_rel_median"]),
                               "method_abs_median": float(ms["umeyama_center_err_abs"]["median"]),
                               "baseline_abs_median": float(bs["umeyama_center_err_abs"]["median"])}
        scene_sig_any = scene_sig_any or sig
        scene_guard_all = scene_guard_all and guard
    scene_guard_ok = bool(scene_guard_all and scene_sig_any)
    center_ok = bool(no_worse_035 and no_worse_036 and any_10pct_vs_035 and scene_guard_ok)
    score = float(met["metric_score_percent"]); maa = float(met["breakdown"]["mAA_percent"]); cluster = float(met["breakdown"]["clusterness_percent"])
    metric_ok = bool(cluster >= 100.0 - 1e-9 and score > COLMAP_PINHOLE_REF["score_percent"] + 1e-9 and maa > COLMAP_PINHOLE_REF["mAA_percent"] + 1e-9)
    metric_improved_vs_036 = bool(cluster >= 100.0 - 1e-9 and (score > base036_met["metric_score_percent"] + 1e-9 or maa > base036_met["breakdown"]["mAA_percent"] + 1e-9))
    positive = bool(sanity_all and conv and center_ok and metric_ok)
    some_improvement = bool(any(x["reduction_vs_exp035"] > 0 for x in per_metric.values()) or metric_improved_vs_036)
    partial = bool((not positive) and sanity_all and conv and some_improvement)
    verdict = "positive" if positive else ("partial" if partial else "negative")
    return {
        "sanity_reproduction_passed": bool(sanity_all), "ba_converged": conv,
        "ba_converged_components": {cid: {"ok": ba[cid]["ok_ba_converged"], "final_stage_success": ba[cid]["final_stage_success"],
                                          "final_stage_status": ba[cid]["final_stage_status"], "final_stage_nfev": ba[cid]["final_stage_nfev"],
                                          "final_stage_max_nfev": ba[cid]["final_stage_max_nfev"],
                                          "final_stage_iteration_cap_hit": ba[cid]["final_stage_iteration_cap_hit"],
                                          "all_stages_success": ba[cid]["all_stages_success"],
                                          "cost_initial_variant": ba[cid]["cost_initial_variant"], "cost_final_data": ba[cid]["cost_final_data"],
                                          "reproj_obs_rms_before_after_px": [ba[cid]["reproj_before"]["obs"]["rms_px"], ba[cid]["reproj_after"]["obs"]["rms_px"]],
                                          "reproj_track_rms_before_after_px": [ba[cid]["reproj_before"]["track_rms"]["rms_px"], ba[cid]["reproj_after"]["track_rms"]["rms_px"]],
                                          "all_depths_positive_after": ba[cid]["all_depths_positive_after"],
                                          "constraints_ok": ba[cid]["constraints_ok"], "gauge_ok": ba[cid]["gauge_ok"],
                                          "finite_ok": ba[cid]["finite_ok"]} for cid in ("comp0", "comp1")},
        "center_metrics": per_metric, "no_worse_than_exp035_all4": no_worse_035, "no_worse_than_exp036main_all4": no_worse_036,
        "any_overall_reduction_ge_10pct_vs_exp035": any_10pct_vs_035,
        "scene_detail": scene_detail, "scene_guard_ok": scene_guard_ok, "center_ok": center_ok,
        "metric_score_percent": score, "metric_mAA_percent": maa, "metric_clusterness_percent": cluster,
        "A_over_52": [int(met["breakdown"]["numerator_hits_beyond_to_dec"]), int(met["breakdown"]["mAA_denominator"])],
        "metric_delta_vs_exp036main_score_pp": float(score - base036_met["metric_score_percent"]),
        "metric_delta_vs_exp036main_mAA_pp": float(maa - base036_met["breakdown"]["mAA_percent"]),
        "metric_delta_vs_colmap_pinhole_score_pp": float(score - COLMAP_PINHOLE_REF["score_percent"]),
        "metric_delta_vs_colmap_pinhole_mAA_pp": float(maa - COLMAP_PINHOLE_REF["mAA_percent"]),
        "gap_to_colmap_simple_radial_score_pp": float(COLMAP_RADIAL_REF["score_percent"] - score),
        "gap_to_colmap_simple_radial_mAA_pp": float(COLMAP_RADIAL_REF["mAA_percent"] - maa),
        "metric_ok": metric_ok, "metric_improved_vs_exp036main": metric_improved_vs_036,
        "positive": positive, "partial": partial, "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def orientation_unit_test_037():
    os.makedirs(TMP_DIR, exist_ok=True)
    kp_path = os.path.join(TMP_DIR, "_unit037_keypoints.h5")
    mt_path = os.path.join(TMP_DIR, "_unit037_matches.h5")
    kp_a = np.arange(12, dtype=np.float32).reshape(6, 2)
    kp_b = (100 + np.arange(10, dtype=np.float32)).reshape(5, 2)
    arr_ba = np.array([[0, 2], [1, 4], [2, 0]], dtype=np.int64)
    arr_ab = np.array([[5, 0], [3, 1]], dtype=np.int64)
    with h5py.File(kp_path, "w") as f:
        f.create_dataset("a.png", data=kp_a); f.create_dataset("b.png", data=kp_b)
    with h5py.File(mt_path, "w") as f:
        g = f.create_group("b.png"); g.create_dataset("a.png", data=arr_ba)
        g = f.create_group("a.png"); g.create_dataset("b.png", data=arr_ab)
    raw_corr, st_corr = E33.load_matches_h5(mt_path, apply_orientation=True)
    raw_bug, _ = E33.load_matches_h5(mt_path, apply_orientation=False)
    expected = np.array([[0, 2], [2, 0], [4, 1], [5, 0], [3, 1]], dtype=np.int64)
    expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
    got = raw_corr[("a.png", "b.png")]; got_bug = raw_bug[("a.png", "b.png")]
    bounds_ok = bool(np.all((got[:, 0] >= 0) & (got[:, 0] < len(kp_a)) & (got[:, 1] >= 0) & (got[:, 1] < len(kp_b))))
    passed = bool(np.array_equal(got, expected) and st_corr["n_key1_gt_key2"] == 1 and bounds_ok and not np.array_equal(got_bug, got))
    for p in (kp_path, mt_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
    return {"passed": passed, "correct_rows_match": bool(np.array_equal(got, expected)), "stored_b_gt_a": int(st_corr["n_key1_gt_key2"]), "bounds_ok": bounds_ok}


def model_sanity_checks(ctx):
    """Equivalence of our StagedRadialBAModel with EXP-035 BAModel (pinhole) and EXP-036 RadialBAModel (direct),
    plus forward formula / FD checks for sq/sqc on real component states."""
    out = {}
    cid = 0
    pc = ctx["pinhole"][cid]
    comp = pc["comp"]; nodes = comp["nodes"]; obs = pc["obs"]; root_idx = comp["root_idx"]
    f_nodes = pc["f_nodes"]
    st = make_init_state({"init": "pinhole_jointR"}, pc)
    # 1) pinhole equivalence vs EXP-035 BAModel
    m35 = E35.BAModel(st["C"], st["R"], root_idx, obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], joint=True)
    x35 = m35.initial_x(st["X"])
    cfg_pin = {"k_mode": "none", "f_mode": "fixed", "param_mode": "direct", "reg_w_k": 0.0, "reg_w_s": 0.0}
    m37 = build_model(cfg_pin, st, pc, obs, f_nodes, root_idx, (m35.gauge_node, m35.gauge_axis, m35.gauge_value), 0.0)
    x37 = m37.initial_x(st["X"], k_init=st["k"], f_init=st["f"])
    r35 = m35.residual(x35); r37 = m37.residual(x37)
    J35 = m35.jacobian(x35); J37 = m37.jacobian(x37)
    d35 = (J35 - J37) if J35.shape == J37.shape else None
    jac_diff_35 = (float(np.max(np.abs(d35.data))) if (d35 is not None and d35.nnz > 0) else 0.0) if d35 is not None else None
    out["pinhole_equiv_vs_exp035_BAModel"] = {
        "x0_max_abs_diff": float(np.max(np.abs(x35 - x37))),
        "residual_max_abs_diff": float(np.max(np.abs(r35 - r37))),
        "jacobian_max_abs_diff": jac_diff_35,
        "gauge_equal": bool(m35.gauge_node == m37.gauge_node and m35.gauge_axis == m37.gauge_axis and abs(m35.gauge_value - m37.gauge_value) < 1e-12),
        "passed": bool(np.max(np.abs(x35 - x37)) < 1e-12 and np.max(np.abs(r35 - r37)) < 1e-10
                       and jac_diff_35 is not None and jac_diff_35 < 1e-9),
    }
    # 2) direct per-image k equivalence vs EXP-036 RadialBAModel
    m36 = M.RadialBAModel(st["C"], st["R"], root_idx, obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], f_nodes,
                          joint=True, k_mode="per_image", f_mode="fixed", gauge_fixed=pc["gauge_fixed"])
    x36 = m36.initial_x(st["X"])
    cfg_dk = {"k_mode": "per_image", "f_mode": "fixed", "param_mode": "direct", "reg_w_k": 0.0, "reg_w_s": 0.0}
    m37d = build_model(cfg_dk, st, pc, obs, f_nodes, root_idx, pc["gauge_fixed"], 0.0)
    x37d = m37d.initial_x(st["X"], k_init=st["k"], f_init=st["f"])
    r36 = m36.residual(x36); r37d = m37d.residual(x37d)
    J36 = m36.jacobian(x36); J37d = m37d.jacobian(x37d)
    d36 = (J36 - J37d) if J36.shape == J37d.shape else None
    jac_diff_36 = (float(np.max(np.abs(d36.data))) if (d36 is not None and d36.nnz > 0) else 0.0) if d36 is not None else None
    out["direct_perimage_k_equiv_vs_exp036_RadialBAModel"] = {
        "x0_max_abs_diff": float(np.max(np.abs(x36 - x37d))),
        "residual_max_abs_diff": float(np.max(np.abs(r36 - r37d))),
        "jacobian_max_abs_diff": jac_diff_36,
        "n_params_now_vs_exp036": [int(m37d.n_params), int(m36.n_params)],
        "passed": bool(np.max(np.abs(x36 - x37d)) < 1e-12 and np.max(np.abs(r36 - r37d)) < 1e-10
                       and jac_diff_36 is not None and jac_diff_36 < 1e-9),
    }
    # 3) sq/sqc forward formula equivalence vs SIMPLE_RADIAL np formula with nonzero k/f
    kichlet = np.linspace(-0.12, 0.08, len(nodes))
    fvec = f_nodes * (1.0 + np.linspace(-0.03, 0.02, len(nodes)))
    eq_rows = {}
    for pm in ("sq", "sqc"):
        cfg = {"k_mode": "per_image", "f_mode": "per_image", "param_mode": pm, "reg_w_k": 0.0, "reg_w_s": 0.0}
        r0 = compute_r0_sq(pc, nodes, ctx["Kinfo"]) if pm == "sqc" else 0.0
        mm = build_model(cfg, st, pc, obs, f_nodes, root_idx, pc["gauge_fixed"], r0)
        xx = mm.initial_x(st["X"], k_init=kichlet, f_init=fvec)
        fw = mm._forward(xx)
        u, v = fw[20], fw[21]
        # reference with current C/R/X, kichlet, fvec
        C, X, R_cur, delta, kv, fv, sv = mm.unpack(xx)
        d = X[mm.obs_point] - C[mm.obs_node]
        w = np.einsum("mij,mj->mi", R_cur[mm.obs_node], d)
        uv_ref = M.simple_radial_project_np(w, fv[mm.obs_node], mm.obs_cx, mm.obs_cy, kv[mm.obs_node])
        max_diff = float(max(np.max(np.abs(u - uv_ref[:, 0])), np.max(np.abs(v - uv_ref[:, 1]))))
        fdk = directional_jacobian_check(mm, xx, seed=SEED + 404, n_random=4)
        eq_rows[pm] = {"forward_vs_simple_radial_formula_max_px": max_diff, "fd_jacobian_on_nonzero_intrinsics": fdk,
                       "passed": bool(max_diff < 1e-9 and fdk["passed"])}
    out["sq_sqc_forward_and_fd_nonzero_intrinsics_comp0"] = eq_rows
    # 4) FD checks on both components with regularization enabled (sqc reg20 nonzero state)
    reg_rows = {}
    for cid in sorted(ctx["pinhole"]):
        pcx = ctx["pinhole"][cid]
        stx = make_init_state({"init": "pinhole_jointR"}, pcx)
        r0x = compute_r0_sq(pcx, pcx["comp"]["nodes"], ctx["Kinfo"])
        cfg = {"k_mode": "per_image", "f_mode": "per_image", "param_mode": "sqc", "reg_w_k": REG_W_K, "reg_w_s": REG_W_S}
        mx = build_model(cfg, stx, pcx, pcx["obs"], pcx["f_nodes"], pcx["comp"]["root_idx"], pcx["gauge_fixed"], r0x)
        n = len(pcx["comp"]["nodes"])
        kic = np.linspace(-0.08, 0.05, n); fic = pcx["f_nodes"] * (1.0 + np.linspace(-0.02, 0.02, n))
        xx = mx.initial_x(stx["X"], k_init=kic, f_init=fic)
        fdk = directional_jacobian_check(mx, xx, seed=SEED + 505 + cid, n_random=4)
        reg_rows[f"comp{cid}_sqc_reg20_nonzero_intrinsics"] = fdk
    out["sqc_reg_fd_checks"] = reg_rows
    all_ok = bool(out["pinhole_equiv_vs_exp035_BAModel"]["passed"] and out["direct_perimage_k_equiv_vs_exp036_RadialBAModel"]["passed"]
                  and all(eq_rows[pm]["passed"] for pm in eq_rows) and all(v["passed"] for v in reg_rows.values()))
    out["passed"] = all_ok
    return out


def jacobian_coupling_diagnostics(ctx):
    """At the pinhole jointR state (GT-free), compare Jacobian column norms/cosine coupling for direct f+k vs sq vs sqc."""
    out = {}
    for cid in sorted(ctx["pinhole"]):
        pc = ctx["pinhole"][cid]
        comp = pc["comp"]; nodes = comp["nodes"]; obs = pc["obs"]; f_nodes = pc["f_nodes"]; root_idx = comp["root_idx"]
        st = make_init_state({"init": "pinhole_jointR"}, pc)
        r0 = compute_r0_sq(pc, nodes, ctx["Kinfo"])
        row = {"r0_sq_mean_r2": r0}
        for tag, pm, km, fm, r0use in (("pinhole_k_only", "direct", "per_image", "fixed", 0.0),
                                       ("direct_fk", "direct", "per_image", "per_image", 0.0),
                                       ("sq_fk", "sq", "per_image", "per_image", 0.0),
                                       ("sqc_fk", "sqc", "per_image", "per_image", r0)):
            cfg = {"k_mode": km, "f_mode": fm, "param_mode": pm, "reg_w_k": 0.0, "reg_w_s": 0.0}
            m = build_model(cfg, st, pc, obs, f_nodes, root_idx, pc["gauge_fixed"], r0use)
            x = m.initial_x(st["X"], k_init=st["k"], f_init=st["f"])
            J = m.jacobian(x).tocsc()
            norms = np.sqrt(np.asarray(J.multiply(J).sum(axis=0)).ravel())
            def med(a, b):
                return float(np.median(norms[a:b])) if b > a else None
            d = {"col_norm_median_centers": med(0, m.n_center_free),
                 "col_norm_median_points": med(m.point_offset, m.rot_offset),
                 "col_norm_median_rotations": med(m.rot_offset, m.intr_offset)}
            if pm == "direct" and fm == "per_image":
                # columns: k_i at k_offset+i, df_i at f_offset+i
                cos = []
                for i in range(m.n):
                    jk = m.jacobian(x)[:, m.k_col_node[i]].toarray().ravel()
                    jf = m.jacobian(x)[:, m.f_col_node[i]].toarray().ravel()
                    cos.append(float(np.dot(jk, jf) / max(np.linalg.norm(jk) * np.linalg.norm(jf), 1e-15)))
                d["intr_pairs"] = {"names": ["k_i", "df_i"], "median_col_norms": [float(np.median(norms[m.k_offset:m.k_offset + m.n])), float(np.median(norms[m.f_offset:m.f_offset + m.n]))],
                                   "abs_column_cosine_median": float(np.median(np.abs(cos))), "abs_column_cosine_min": float(np.min(np.abs(cos))), "abs_column_cosine_max": float(np.max(np.abs(cos)))}
            elif pm in ("sq", "sqc"):
                cos = []
                for i in range(m.n):
                    js = m.jacobian(x)[:, m.s_col_node[i]].toarray().ravel()
                    jq = m.jacobian(x)[:, m.q_col_node[i]].toarray().ravel()
                    cos.append(float(np.dot(js, jq) / max(np.linalg.norm(js) * np.linalg.norm(jq), 1e-15)))
                d["intr_pairs"] = {"names": ["s_i(focal-scale)", "q_i(radial)"], "median_col_norms": [float(np.median(norms[m.s_col_node])), float(np.median(norms[m.q_col_node]))],
                                   "abs_column_cosine_median": float(np.median(np.abs(cos))), "abs_column_cosine_min": float(np.min(np.abs(cos))), "abs_column_cosine_max": float(np.max(np.abs(cos)))}
            else:
                kcols = np.arange(m.k_offset, m.k_offset + m.n_k_free)
                d["intr_pairs"] = {"names": ["k_i"], "median_col_norms": [float(np.median(norms[kcols]))] if kcols.size else []}
            row[tag] = d
        out[f"comp{cid}"] = row
    return out


def print_coupling_diag(diag):
    for cid, row in diag.items():
        log(f"  [{cid}] r0^2(mean r^2 at pinhole jointR)={row['r0_sq_mean_r2']:.5f}")
        for tag in ("pinhole_k_only", "direct_fk", "sq_fk", "sqc_fk"):
            d = row[tag]
            ip = d.get("intr_pairs", {})
            log(f"    {tag}: col-norm medians centers={d['col_norm_median_centers']:.1f} pts={d['col_norm_median_points']:.1f} rot={d['col_norm_median_rotations']:.1f} | intr {ip.get('names')} norms={[round(x, 2) for x in ip.get('median_col_norms', [])]} | |cos| med={ip.get('abs_column_cosine_median')} min={ip.get('abs_column_cosine_min')} max={ip.get('abs_column_cosine_max')}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_script0 = time.perf_counter()
    cpu_t0 = psutil.Process().cpu_times() if psutil is not None else None
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # pre-registration written BEFORE any real data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    e33_sha = sha256_file(E33_PATH); e34_sha = sha256_file(E34_PATH)
    e35_sha = sha256_file(E35_PATH); e36_sha = sha256_file(E36_PATH)
    exp_log_path = os.path.join(ROOT, "learning", "experiments", "EXPERIMENT_LOG.md")
    exp_log_before = {"sha256": sha256_file(exp_log_path), "mtime_ns": int(os.stat(exp_log_path).st_mtime_ns),
                      "size": int(os.stat(exp_log_path).st_size)}
    snap_targets = BASE_PROTECTED + EXTRA_READONLY
    snap_before = snapshot_targets(snap_targets)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}

    log("=" * 112)
    log("EXP-037: Staged radial BA + convergence budget + intrinsic parameterization/preconditioning + weak regularization (ETs)")
    log(f"started UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: EXP-033={e33_sha[:16]}.. EXP-034={e34_sha[:16]}.. EXP-035={e35_sha[:16]}.. EXP-036={e36_sha[:16]}..")
    log(f"pre-registration: {os.path.relpath(OUT_PREREG, ROOT)} sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-037", "script": os.path.basename(SCRIPT_PATH),
                 "script_sha256_at_start": script_sha_start,
                 "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                 "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
                                 "h5py": h5py.__version__, "pycolmap": getattr(pycolmap, "__version__", None),
                                 "psutil": getattr(psutil, "__version__", None),
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                                 "cv2_num_threads": cv2.getNumThreads(), "cpu_count": os.cpu_count()},
                 "ref_scripts_sha256": {"EXP-033": e33_sha, "EXP-034": e34_sha, "EXP-035": e35_sha, "EXP-036": e36_sha},
                 "pre_registration_file": os.path.basename(OUT_PREREG), "pre_registration_sha256": prereg_sha,
                 "pre_registration": PRE_REG, "variants_fixed_order": [v["name"] for v in VARIANTS],
                 "exp036_main_reproduction_config": EXP036_MAIN_CFG},
        "sanity": {}, "ra_ta_reproduction": {}, "tracks_reproduction": {}, "pinhole_reproduction": {},
        "exp036_main_reproduction": {}, "coupling_diagnostics": {}, "variants": {}, "criteria": {},
        "timings_s": timings, "resources": {}, "cleanup": {}, "integrity": {},
    }

    # ---------------- 1. sanity ----------------
    log("\n[1] Sanity: orientation / pycolmap SIMPLE_RADIAL / synthetic radial BA (reuse EXP-036) / pinhole equivalence")
    t0 = time.perf_counter()
    unit_or = orientation_unit_test_037()
    formula = M.pycolmap_simple_radial_validation()
    syn_rad = M.synthetic_radial_ba_sanity()
    equiv = M.pinhole_model_equivalence_check()
    res["sanity"].update({"orientation_h5_unit_test": unit_or, "simple_radial_pycolmap_validation": formula,
                          "synthetic_radial_ba_exp036_reuse": syn_rad, "radial_model_pinhole_equivalence_exp036_reuse": equiv})
    log(f"  orientation unit test: passed={unit_or['passed']} | pycolmap SIMPLE_RADIAL validation: passed={formula['passed']} max_diff_px={formula['max_abs_diff_px']:.2e} | synthetic radial BA (EXP-036 reuse): passed={syn_rad['passed']} | pinhole equiv (EXP-036 reuse): passed={equiv['passed']}")
    timings["sanity_static_s"] = time.perf_counter() - t0

    # ---------------- 2. data + reproduction ----------------
    log("\n[2] ETs data + EXP-033 RA / EXP-034 TA / EXP-035 tracks + pinhole BA reproduction (EXP-036-identical setup)")
    t0 = time.perf_counter()
    ctx = setup_and_reproduce(res)
    timings["setup_and_reproduce_s"] = time.perf_counter() - t0

    # model equivalence / FD checks on real states
    log("\n[2b] Model equivalence & analytic sparse Jacobian FD checks (real component states, sq/sq_c/reg with nonzero intrinsics)")
    t0 = time.perf_counter()
    ms = model_sanity_checks(ctx)
    res["sanity"]["model_checks_real_states"] = ms
    log(f"  pinhole model vs EXP-035 BAModel: passed={ms['pinhole_equiv_vs_exp035_BAModel']['passed']} res_diff={ms['pinhole_equiv_vs_exp035_BAModel']['residual_max_abs_diff']:.2e} jac_diff={ms['pinhole_equiv_vs_exp035_BAModel']['jacobian_max_abs_diff']:.2e}")
    log(f"  direct per-image k vs EXP-036 RadialBAModel: passed={ms['direct_perimage_k_equiv_vs_exp036_RadialBAModel']['passed']} res_diff={ms['direct_perimage_k_equiv_vs_exp036_RadialBAModel']['residual_max_abs_diff']:.2e} jac_diff={ms['direct_perimage_k_equiv_vs_exp036_RadialBAModel']['jacobian_max_abs_diff']:.2e}")
    for pm, r in ms["sq_sqc_forward_and_fd_nonzero_intrinsics_comp0"].items():
        log(f"  {pm} forward vs SIMPLE_RADIAL formula: max_diff={r['forward_vs_simple_radial_formula_max_px']:.2e}px; FD max_rel={r['fd_jacobian_on_nonzero_intrinsics']['max_rel_err']:.2e} passed={r['passed']}")
    for k, r in ms["sqc_reg_fd_checks"].items():
        log(f"  {k}: FD max_rel={r['max_rel_err']:.2e} (n_dirs={r['n_dirs']}) passed={r['passed']}")
    timings["model_sanity_real_s"] = time.perf_counter() - t0

    # coupling diagnostics at pinhole jointR state (GT-free)
    t0 = time.perf_counter()
    diag = jacobian_coupling_diagnostics(ctx)
    res["coupling_diagnostics"] = diag
    log("  Jacobian column-norm / intrinsic-coupling diagnostics at pinhole jointR state (px per param unit):")
    print_coupling_diag(diag)
    timings["coupling_diag_s"] = time.perf_counter() - t0
    sanity_static_ok = bool(unit_or["passed"] and formula["passed"] and syn_rad["passed"] and equiv["passed"] and ms["passed"])

    # ---------------- 3. EXP-036 main reproduction (V0) ----------------
    log("\n[3] EXP-036 main reproduction: per-image k, f fixed, direct, single stage all, max_nfev=50")
    t0 = time.perf_counter()
    r036 = json.load(open(E36_JSON_PATH, "r", encoding="utf-8"))
    cfg0 = EXP036_MAIN_CFG
    v0_states, v0_ba = {}, {}
    for cid in sorted(ctx["pinhole"]):
        pc = ctx["pinhole"][cid]; nodes = pc["comp"]["nodes"]
        st0 = make_init_state(cfg0, pc)
        rr = run_variant(cfg0, pc, st0, 0.0, nodes, ctx["Kinfo"])
        v0_states[cid] = rr["state"]; v0_ba[cid] = rr["info"]
    v0_ev = eval_and_write_submission(ctx, cfg0["name"], v0_states, cfg0["out_sub"])
    comp_checks = {}
    v0_ok = True
    for cid in sorted(v0_ba):
        info = v0_ba[cid]; ref = r036["ba"]["radial_per_image_k"][f"comp{cid}"]
        cost_diff = abs(info["cost_final_data"] - float(ref["cost_final_computed"]))
        k_diffs = [abs(info["k_per_node"][nm] - float(ref["k_per_node"][nm])) for nm in info["k_per_node"]]
        ok_c = bool(info["final_stage_nfev"] == ref["nfev"] and info["final_stage_status"] == ref["status"]
                    and info["final_stage_success"] == ref["success"] and cost_diff < EXP036_REPRO_TOL
                    and max(k_diffs) < 1e-7 and ref["nfev"] == 50)
        comp_checks[f"comp{cid}"] = {"ok": ok_c, "nfev_now_vs_stored": [info["final_stage_nfev"], ref["nfev"]],
                                     "status_now_vs_stored": [info["final_stage_status"], ref["status"]],
                                     "cost_now_vs_stored": [info["cost_final_data"], ref["cost_final_computed"]],
                                     "cost_abs_diff": cost_diff, "max_abs_k_diff_vs_stored": float(max(k_diffs))}
        if not ok_c:
            v0_ok = False
    ref_eval036 = r036["evaluation"]["radial_per_image_k"]["centers_eval"]["overall"]
    ref_met036 = r036["evaluation"]["radial_per_image_k"]["metric"]
    met036 = v0_ev["metric"]; ev036 = v0_ev["centers_eval"]["overall"]
    metric_diff_036 = max(abs(met036["metric_score_percent"] - float(ref_met036["metric_score_percent"])),
                          abs(met036["breakdown"]["mAA_percent"] - float(ref_met036["breakdown"]["mAA_percent"])))
    center_diffs_036 = {k: abs(float(ev036[k]) - float(ref_eval036[k])) for k in ("abs_err_rms", "rel_err_median", "rel_err_rms")}
    center_diffs_036["abs_median"] = abs(ev036["abs_err"]["median"] - ref_eval036["abs_err"]["median"])
    eval_036_ok = bool(metric_diff_036 < 1e-6 and max(center_diffs_036.values()) < 1e-6)
    v0_ok = bool(v0_ok and eval_036_ok)
    res["exp036_main_reproduction"] = {"passed": v0_ok, "components": comp_checks,
                                       "metric_now_vs_stored": [met036["metric_score_percent"], float(ref_met036["metric_score_percent"]), met036["breakdown"]["mAA_percent"], float(ref_met036["breakdown"]["mAA_percent"])],
                                       "metric_abs_diff": metric_diff_036, "center_abs_diffs_vs_stored": center_diffs_036,
                                       "centers_eval": v0_ev["centers_eval"], "metric": met036,
                                       "centers_root_gauge_rounded": {nm: (np.round(v0_ev["centers"][nm], 9).tolist() if v0_ev["centers"][nm] is not None else None) for nm in ctx["names"]},
                                       "rotations_root_gauge_rounded": {nm: (np.round(R, 9).tolist() if R is not None else None) for nm, R in v0_ev["rotations"].items()},
                                       "ba": {"comp0": v0_ba[0], "comp1": v0_ba[1]}}
    log(f"  EXP-036 main reproduction: passed={v0_ok} | " + "; ".join(f"comp{cid}: nfev={v0_ba[cid]['final_stage_nfev']}/{v0_ba[cid]['final_stage_max_nfev']} status={v0_ba[cid]['final_stage_status']} cost={v0_ba[cid]['cost_final_data']:.3f}" for cid in sorted(v0_ba)))
    log(f"    metric now {met036['metric_score_percent']:.4f}%/{met036['breakdown']['mAA_percent']:.4f}%/{met036['breakdown']['clusterness_percent']:.1f}% (stored {ref_met036['metric_score_percent']:.4f}/{ref_met036['breakdown']['mAA_percent']:.4f}); center absMed={ev036['abs_err']['median']:.4f} absRMS={ev036['abs_err_rms']:.4f} relMed={ev036['rel_err_median']*100:.3f}% relRMS={ev036['rel_err_rms']*100:.3f}%")
    timings["exp036_main_reproduction_s"] = time.perf_counter() - t0

    # ---------------- 4. variants ----------------
    log("\n[4] Radial BA variants (staged S1 intrinsics 60 / S2 pose+points 150 / S3 joint all 800; GT-free)")
    r0_by_comp = {cid: compute_r0_sq(ctx["pinhole"][cid], ctx["pinhole"][cid]["comp"]["nodes"], ctx["Kinfo"]) for cid in sorted(ctx["pinhole"])}
    log(f"  r0^2 per component (mean normalized r^2 at pinhole jointR state): {r0_by_comp}")
    res["r0_sq_by_component"] = r0_by_comp
    base_pin_eval = ctx["eval_pin_joint"]; base_pin_met = ctx["met_pin_joint"]
    base036_eval = v0_ev["centers_eval"]; base036_met = met036

    for var in VARIANTS:
        vname = var["name"]
        log(f"\n  --- {vname}: {var['label']} ---")
        t_v = time.perf_counter()
        states_v, ba_v, hist_v = {}, {}, {}
        for cid in sorted(ctx["pinhole"]):
            pc = ctx["pinhole"][cid]; nodes = pc["comp"]["nodes"]
            r0 = r0_by_comp[cid] if var["r0_mode"] == "mean_r2" else 0.0
            st0 = make_init_state(var, pc)
            rr = run_variant(var, pc, st0, r0, nodes, ctx["Kinfo"])
            states_v[cid] = rr["state"]; ba_v[f"comp{cid}"] = rr["info"]
            info = rr["info"]
            log(f"    comp{cid}: npts={info['n_points']} nobs={info['n_obs']} nparams={info['n_params']} (+intr {info['n_intr_free_params']}) | final_stage success={info['final_stage_success']} status={info['final_stage_status']} nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} cap_hit={info['final_stage_iteration_cap_hit']} all_stages_success={info['all_stages_success']} | data_cost {info['cost_initial_variant']:.3f}->{info['cost_final_data']:.3f} | ok_ba_converged={info['ok_ba_converged']}")
            for h in info["stages"]:
                log(f"      [{h['stage']}] active={h['active']} n={h['n_active']} cap={h['max_nfev']}: success={h['success']} status={h['status']} nfev={h['nfev']} cost {h['data_cost_before']:.3f}->{h['data_cost_after']:.3f} obs_med {h['obs_median_before_px']:.4f}->{h['obs_median_after_px']:.4f} obs_rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] t={h['time_s']:.2f}s jac_fd={h['jacobian_check']['max_rel_err'] if h.get('jacobian_check') else ''}")
            log(f"      final reproj obs med={info['reproj_after']['obs']['median_px']:.4f} rms={info['reproj_after']['obs']['rms_px']:.4f} p90={info['reproj_after']['obs']['p90_px']:.4f}px | track_rms med={info['reproj_after']['track_rms']['median_px']:.4f} rms={info['reproj_after']['track_rms']['rms_px']:.4f}px (before: obs rms={info['reproj_before']['obs']['rms_px']:.4f}, track rms={info['reproj_before']['track_rms']['rms_px']:.4f}) | minDepth={info['min_depth_after']:.4f} | gauge_err={info['gauge']['gauge_coord_abs_err']:.1e} root_err={info['gauge']['root_center_max_abs']:.1e} rootrot={info['gauge']['root_rotation_change_deg']:.1e}")
            ks = info["k_stats"]; frs = info["f_ratio_stats"]
            if info["shared_k_value"] is not None:
                log(f"      shared k={info['shared_k_value']:+.6f} | max|k|={info['k_max_abs']:.5f} k_bound_hits={info['k_bound_hit_count']} | f_ratio=[{frs['min']:.5f},{frs['max']:.5f}] bound_hits={info['f_bound_hit_count']} | corner_scale=[{info['corner_radial_scale_1_plus_k_r2']['min']:.4f},{info['corner_radial_scale_1_plus_k_r2']['max']:.4f}]")
            else:
                log(f"      k stats: min={ks['min']:+.5f} med={ks['median']:+.5f} max={ks['max']:+.5f} max|k|={info['k_max_abs']:.5f} bound_hits={info['k_bound_hit_count']} | f_ratio=[{frs['min']:.5f},{frs['max']:.5f}] bound_hits={info['f_bound_hit_count']} | corner_scale=[{info['corner_radial_scale_1_plus_k_r2']['min']:.4f},{info['corner_radial_scale_1_plus_k_r2']['max']:.4f}]")
                log("      k per node: " + ", ".join(f"{nm}={val:+.5f}" for nm, val in info["k_per_node"].items()))
            log("      f_ratio per node: " + ", ".join(f"{nm}={val:.5f}" for nm, val in info["f_ratio_per_node"].items()))
        ev = eval_and_write_submission(ctx, vname, states_v, var["out_sub"])
        evv = ev["centers_eval"]; met = ev["metric"]; ov = evv["overall"]; b = met["breakdown"]
        log(f"    EVAL {vname}: absMed={ov['abs_err']['median']:.4f} absRMS={ov['abs_err_rms']:.4f} relMed={ov['rel_err_median']*100:.3f}% relRMS={ov['rel_err_rms']*100:.3f}% | score={met['metric_score_percent']:.4f}% mAA={b['mAA_percent']:.4f}% cluster={b['clusterness_percent']:.1f}% (A={b['numerator_hits_beyond_to_dec']}/{b['mAA_denominator']})")
        for scene in ctx["scene_order"]:
            sc = evv["per_scene"][scene]
            log(f"      [{scene}] absMed={sc['umeyama_center_err_abs']['median']:.4f} relMed={sc['umeyama_center_err_rel_median']*100:.3f}% relRMS={sc['umeyama_center_err_rel_rms']*100:.3f}% Horn mAA={sc.get('metric_style_horn', {}).get('mAA')} hits={sc.get('metric_style_horn', {}).get('hits_by_threshold')}")
        rs = ev["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]
        log(f"      global rotation err med={rs['median']:.3f} deg | edge world-dir err med={ev['edge_direction_eval']['overall_errors_deg']['median']:.3f} deg p90={ev['edge_direction_eval']['overall_errors_deg']['p90']:.3f} deg | time={time.perf_counter()-t_v:.2f}s")
        res["variants"][vname] = {
            "label": var["label"], "role": var["role"], "config": {k: v for k, v in var.items() if k != "out_sub"},
            "r0_sq": r0_by_comp if var["r0_mode"] == "mean_r2" else 0.0,
            "ba": ba_v,
            "centers_eval": evv, "metric": met, "rotation_eval": ev["rotation_eval"], "edge_direction_eval": ev["edge_direction_eval"],
            "centers_root_gauge_rounded": {nm: (np.round(ev["centers"][nm], 9).tolist() if ev["centers"][nm] is not None else None) for nm in ctx["names"]},
            "rotations_root_gauge_rounded": {nm: (np.round(R, 9).tolist() if R is not None else None) for nm, R in ev["rotations"].items()},
            "time_s": float(time.perf_counter() - t_v), "time_opt_s": float(sum(ba_v[c]["time_opt_s"] for c in ba_v)),
            "submission_file": os.path.basename(var["out_sub"]),
        }
        timings[f"variant_{vname}_s"] = float(time.perf_counter() - t_v)

    # ---------------- 5. criteria aggregation ----------------
    log("\n[5] Pre-registered criteria check (vs reproduced EXP-035 pinhole jointR and EXP-036 main; COLMAP refs from log)")
    sanity_all = bool(sanity_static_ok and res["ra_ta_reproduction"]["ra_ok"] and res["ra_ta_reproduction"]["ta_ok"]
                      and res["tracks_reproduction"]["passed"] and res["pinhole_reproduction"]["passed"]
                      and res["exp036_main_reproduction"]["passed"] and all(
                          res["variants"][v["name"]]["ba"][f"comp{cid}"]["jacobian_check"]["passed"]
                          for v in VARIANTS for cid in (0, 1)))
    res["criteria"]["sanity_reproduction_all_passed"] = sanity_all
    res["criteria"]["sanity_detail"] = {
        "static_sanity": sanity_static_ok, "ra_reproduction": res["ra_ta_reproduction"]["ra_ok"],
        "ta_reproduction": res["ra_ta_reproduction"]["ta_ok"], "tracks_reproduction": res["tracks_reproduction"]["passed"],
        "pinhole_ba_reproduction": res["pinhole_reproduction"]["passed"],
        "exp036_main_reproduction": res["exp036_main_reproduction"]["passed"],
        "model_equivalence_and_real_state_fd": res["sanity"]["model_checks_real_states"]["passed"],
        "all_variant_initial_jacobian_fd_passed": bool(all(res["variants"][v["name"]]["ba"][f"comp{cid}"]["jacobian_check"]["passed"] for v in VARIANTS for cid in (0, 1))),
    }
    crit_by_var = {}
    for var in VARIANTS:
        vname = var["name"]; vr = res["variants"][vname]
        cr = criteria_for_variant(vr["ba"], vr["centers_eval"], vr["metric"], base_pin_eval, base_pin_met,
                                  base036_eval, base036_met, ctx["scene_order"], sanity_all)
        cr["role"] = var["role"]
        crit_by_var[vname] = cr
        res["variants"][vname]["criteria"] = cr
        log(f"  [{vname}] ({var['role']}): ba_converged={cr['ba_converged']} center_ok={cr['center_ok']} (no_worse_035={cr['no_worse_than_exp035_all4']} no_worse_036main={cr['no_worse_than_exp036main_all4']} any10%={cr['any_overall_reduction_ge_10pct_vs_exp035']} scene_guard={cr['scene_guard_ok']}) metric_ok={cr['metric_ok']} -> positive={cr['positive']} partial={cr['partial']} verdict={cr['verdict']}")
        log(f"    center vs pinhole: absMed {cr['center_metrics']['abs_median']['reduction_vs_exp035']*100:+.2f}% absRMS {cr['center_metrics']['abs_rms']['reduction_vs_exp035']*100:+.2f}% relMed {cr['center_metrics']['rel_median']['reduction_vs_exp035']*100:+.2f}% relRMS {cr['center_metrics']['rel_rms']['reduction_vs_exp035']*100:+.2f}% | vs EXP-036 main: absMed {cr['center_metrics']['abs_median']['reduction_vs_exp036main']*100:+.2f}% absRMS {cr['center_metrics']['abs_rms']['reduction_vs_exp036main']*100:+.2f}% relMed {cr['center_metrics']['rel_median']['reduction_vs_exp036main']*100:+.2f}% relRMS {cr['center_metrics']['rel_rms']['reduction_vs_exp036main']*100:+.2f}%")
        for scene in ctx["scene_order"]:
            sd = cr["scene_detail"].get(scene, {})
            log(f"    [{scene}] relMed ratio vs pinhole={sd.get('rel_median_ratio_vs_exp035'):.3f} absMed ratio={sd.get('abs_median_ratio_vs_exp035'):.3f} significant20%={sd.get('significant_20pct')}")
        log(f"    metric: score={cr['metric_score_percent']:.4f}% mAA={cr['metric_mAA_percent']:.4f}% cluster={cr['metric_clusterness_percent']:.1f}% A={cr['A_over_52']} | vs EXP-036 main {cr['metric_delta_vs_exp036main_score_pp']:+.4f}/{cr['metric_delta_vs_exp036main_mAA_pp']:+.4f} pp | vs COLMAP pinhole {cr['metric_delta_vs_colmap_pinhole_score_pp']:+.4f}/{cr['metric_delta_vs_colmap_pinhole_mAA_pp']:+.4f} pp | gap to simple-radial {cr['gap_to_colmap_simple_radial_score_pp']:.2f}/{cr['gap_to_colmap_simple_radial_mAA_pp']:.2f} pp")
    primary_name = [v["name"] for v in VARIANTS if v["role"] == "primary"][0]
    prim = crit_by_var[primary_name]
    overall_verdict = prim["verdict"]
    secondary_positive = [v["name"] for v in VARIANTS if v["name"] != primary_name and crit_by_var[v["name"]]["positive"]]
    res["criteria"].update({
        "primary_method": primary_name, "primary_criteria": prim, "primary_verdict": overall_verdict,
        "per_variant": crit_by_var, "secondary_positive_with_sanity": secondary_positive,
        "overall_verdict": overall_verdict, "overall_positive": bool(prim["positive"]),
        "baseline_reproduced": {
            "exp035_pinhole_jointR": {"score_percent": base_pin_met["metric_score_percent"], "mAA_percent": base_pin_met["breakdown"]["mAA_percent"],
                                      "clusterness_percent": base_pin_met["breakdown"]["clusterness_percent"],
                                      "abs_median": base_pin_eval["overall"]["abs_err"]["median"], "abs_rms": base_pin_eval["overall"]["abs_err_rms"],
                                      "rel_median": base_pin_eval["overall"]["rel_err_median"], "rel_rms": base_pin_eval["overall"]["rel_err_rms"]},
            "exp036_main_50": {"score_percent": met036["metric_score_percent"], "mAA_percent": met036["breakdown"]["mAA_percent"],
                               "clusterness_percent": met036["breakdown"]["clusterness_percent"],
                               "abs_median": ev036["abs_err"]["median"], "abs_rms": ev036["abs_err_rms"],
                               "rel_median": ev036["rel_err_median"], "rel_rms": ev036["rel_err_rms"]},
            "colmap_pinhole_reference": COLMAP_PINHOLE_REF, "colmap_simple_radial_reference": COLMAP_RADIAL_REF},
    })
    log(f"  overall_verdict (PRIMARY={primary_name}) = {overall_verdict}; secondary_positive_with_sanity={secondary_positive}")

    # ---------------- 6. cleanup, integrity, resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_dir": "work/experiments/EXP-037_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    timings["cleanup_s"] = time.perf_counter() - t_clean0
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
        "protected_targets": BASE_PROTECTED, "extra_readonly_targets": EXTRA_READONLY,
        "protected_snapshot_compare": integrity_prot, "all_targets_snapshot_compare": integrity_all,
        "experiment_log_untouched_by_script": bool(exp_log_before == exp_log_after_script),
        "experiment_log_before": exp_log_before, "experiment_log_after_script": exp_log_after_script,
        "note": "EXPERIMENT_LOG.md is appended by the experiment session after this script finishes (allowed change); EXP-033..036 artifacts and __pycache__ are extra read-only checks.",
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
    log(f"  resources: {json.dumps(sanitize(res_summary))}")
    log(f"  cleanup: removed_files={cleanup['removed_files']} removed_bytes={cleanup['removed_bytes']} tmp_dir_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity protected: files before={integrity_prot['n_files_before']} after={integrity_prot['n_files_after']} all_unchanged={integrity_prot['all_unchanged']} added={integrity_prot['added']} removed={integrity_prot['removed']} changed={integrity_prot['changed']}")
    log(f"  integrity all targets (incl. EXP-033..036 artifacts and __pycache__): files before={integrity_all['n_files_before']} after={integrity_all['n_files_after']} all_unchanged={integrity_all['all_unchanged']} added={integrity_all['added']} removed={integrity_all['removed']} changed={integrity_all['changed']}")
    log(f"  EXPERIMENT_LOG untouched by script: {res['integrity']['experiment_log_untouched_by_script']}")
    log("\n[7] Done. Results JSON: work/experiments/EXP-037_results.json")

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
