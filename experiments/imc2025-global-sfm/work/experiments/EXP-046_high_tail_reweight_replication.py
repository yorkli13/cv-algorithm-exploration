#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-046: Deterministic replication + multi-seed verification (seeds 101/202/303) of
EXP-045 B: high-tail camera local upper-tail soft reweighting on top of EXP-041 C1
coverage-aware radial BA (ETs).

Read-only in-memory reuse:
  - EXP-045 module (make_local_tail_weights_fn, gate/compact helpers)
  - EXP-044 module (run_s1_s3_044, solve_weighted_stage_044, finalize_info_044,
                    spread/alignment helpers, stored C1 spread table)
  - EXP-041/040/039/038/037/035/034/033 modules & helpers
  - ETs featureout keypoints/matches; EXP-041 stored C1 det + 3-seed results.

Fixed design (frozen in EXP-046_preregistration.json BEFORE any real-data BA):
  - C1 deterministic reproduction (baseline_top2000, V2 soft weights, S1 60 / S2 150 /
    S3 1500 / weighted S4 cap 4800).
  - B (deterministic + seeds 101/202/303): for each run, from its own fresh S3 residual
    compute V2 weights & per-camera retained weight fraction; high-tail cameras =
    cameras with weight loss > 1.5 * component camera mean (with pre-registered
    deterministic fallback); for observations of those cameras only use local upper-tail
    soft weights thr=6px / scale=4px / floor 0.02 with per-high-tail-camera retained-weight
    guard >= 0.98; non-high-tail cameras keep exact V2 (8px, >=0.80 guard); per-track
    >= 2 obs w>=0.5; no observation/track deletion; S4 weighted cap 4800.
  - Seeds 101/202/303: fresh selection + pinhole jointR + shared fresh S1-S3 per seed,
    verified stage-by-stage against stored EXP-041 C1 same-seed S1-S3 (and S3 V2 weight
    stats); stored EXP-041 C1 seed results (already reproduced in EXP-044/045) serve as
    same-seed C1 baseline; fresh B S4 branch + evaluation. Deterministic run executes both
    C1 and B S4 branches from the same fresh S3 state.
  - Pure CPU 4 threads, no GPU, no external weights, no Kaggle. GT only for evaluation.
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
TMP_ROOT = os.path.join(EXP_DIR, "EXP-046_tmp")
TMP_DIR = os.path.join(TMP_ROOT, "inner_tmp")
E45_PATH = os.path.join(EXP_DIR, "EXP-045_targeted_track_augmentation.py")
E44_PATH = os.path.join(EXP_DIR, "EXP-044_irls_local_ba.py")
E41_PATH = os.path.join(EXP_DIR, "EXP-041_v2_convergence.py")
E41_JSON_PATH = os.path.join(EXP_DIR, "EXP-041_results.json")
E44_JSON_PATH = os.path.join(EXP_DIR, "EXP-044_results.json")
E45_JSON_PATH = os.path.join(EXP_DIR, "EXP-045_results.json")

OUT_JSON = os.path.join(EXP_DIR, "EXP-046_results.json")
OUT_LOG = os.path.join(EXP_DIR, "EXP-046_analysis.log")
OUT_PREREG = os.path.join(EXP_DIR, "EXP-046_preregistration.json")
OUT_SUMMARY_CSV = os.path.join(EXP_DIR, "EXP-046_runs_summary.csv")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M45 = _load_module("exp045_ref_for_exp046", E45_PATH)
M41 = M45.M41
M40 = M45.M40
M39 = M45.M39
M38 = M45.M38
M37 = M45.M37
E33 = M45.E33
E34 = M45.E34
E35 = M45.E35
M44 = M45.M44
# EXP-044 only binds these module globals inside its own main(); bind them here for its
# read-only helper functions (run_s1_s3_044 / solve_weighted_stage_044 / finalize_info_044).
for _name, _obj in (("M41", M41), ("M40", M40), ("M39", M39), ("M38", M38), ("M37", M37),
                    ("E33", E33), ("E34", E34), ("E35", E35)):
    setattr(M44, _name, _obj)
for _mod in (M45, M41, M40, M39, M38, M37, getattr(M37, "M", None), M44):
    if _mod is not None and hasattr(_mod, "TMP_DIR"):
        _mod.TMP_DIR = TMP_DIR

# ---------------------------------------------------------------------------
# Fixed design constants (GT-free; frozen in preregistration)
# ---------------------------------------------------------------------------
SEED = 20261222
TRACK_CAP = 2000
OUTLIER_THR_PX = M40.OUTLIER_THR_PX            # 8.0
REWEIGHT_SCALE_PX = M40.REWEIGHT_SCALE_PX      # 4.0
REWEIGHT_W_FLOOR = M40.REWEIGHT_W_FLOOR        # 0.02
COV_KEEP_FRAC = M40.COV_KEEP_FRAC              # 0.80
COV_MIN_OBS_IMAGE = M40.COV_MIN_OBS_IMAGE      # 50
S1_CAP, S2_CAP, S3_CAP, C1_S4_CAP = 60, 150, 1500, 4800
SEEDS = [101, 202, 303]

# B fixed GT-free rules (identical to EXP-045 B)
B_TAIL_LOSS_FACTOR = 1.5
B_TAIL_THR_PX = 6.0
B_TAIL_KEEP_FRAC = 0.98

PRIMARY_CFG = dict(M41.PRIMARY_CFG)
STAGES_C1 = [dict(s) for s in M41.VARIANTS["C1_v2_budget4800"]["stages"]]
V2_RULE_STR = ("coverage-aware soft reweighting: w=1 for r<=8px, 1/(1+((r-8)/4)^2) for r>8px, floor 0.02; "
               "per-image retained weight >=80%; per-track >=2 obs weight>=0.5; row scaling sqrt(w); no obs/track deletion")
B_RULE_STR = ("high-tail cameras only: w=1 if r<=6px else 1/(1+((r-6)/4)^2), floor .02, per-high-tail-camera retained "
              "weight guard >=0.98 (loss<=2%); non-high-tail cameras exact V2 (8px, >=0.80 guard); per-track >=2 obs "
              "w>=0.5 unchanged; all tracks/obs retained; single weighted S4 cap4800")

# Stored references (exact literals frozen in prereg; stored records also loaded at runtime)
C1_DET_REF = {
    "score_percent": 57.53424657534247,
    "mAA_percent": 40.38461538461539,
    "clusterness_percent": 100.0,
    "A_over_52": [21, 52],
    "abs_median": 0.02516621637459111,
    "abs_rms": 0.03609014107330941,
    "rel_median": 0.005709586716057155,
    "rel_rms": 0.008717218715371483,
    "submission_sha256": "4087ba46ed20111c0c688c29125e2850ab4eba1cb9704d9c186bab8f7b63a49a",
    "comp0_stages_nfev": [4, 5, 94, 82],
    "comp1_stages_nfev": [4, 21, 474, 2437],
    "comp0_s4_status": 2, "comp1_s4_status": 2,
    "comp0_s4_cost": 6265.536086932116,
    "comp1_s4_cost": 6259.715868008873,
    "comp0_weight_loss_fraction": 0.0026521690728701364,
    "comp1_weight_loss_fraction": 0.006390062304693744,
    "comp0_min_retained_weight_frac_image": 0.9943828020773136,
    "comp1_min_retained_weight_frac_image": 0.9890032492401357,
}
B_DET_STORED_REF = {
    "score_percent": 57.53424657534247,
    "mAA_percent": 40.38461538461539,
    "clusterness_percent": 100.0,
    "A_over_52": [21, 52],
    "abs_median": 0.025467639270823145,
    "abs_rms": 0.03567638106529279,
    "rel_median": 0.0057779720521214,
    "rel_rms": 0.008622965240644846,
    "submission_sha256": "71dd2ec8891581952709255afb56a5f886ff08b222da151fa59c60370a2cdea1",
    "comp0_stages_nfev": [4, 5, 94, 119],
    "comp1_stages_nfev": [4, 21, 474, 1908],
    "comp0_s4_status": 2, "comp1_s4_status": 2,
    "comp0_s4_cost": 6203.461792674163,
    "comp1_s4_cost": 6120.776454358303,
    "comp0_high_tail_cameras": ["another_et_another_et002.png", "another_et_another_et006.png"],
    "comp1_high_tail_cameras": ["et_et004.png", "et_et008.png"],
    "comp0_weight_loss_fraction": 0.00281441223215273,
    "comp1_weight_loss_fraction": 0.006941631621217636,
    "comp0_min_retained_weight_frac_image": 0.9931399487348032,
    "comp1_min_retained_weight_frac_image": 0.9857004883997175,
    "high_tail_cams_gt_abs_mm": {
        "another_et_another_et002.png": 11.348343401943342,
        "another_et_another_et006.png": 57.463521606862486,
        "et_et004.png": 66.79846376418492,
        "et_et008.png": 55.39109160594181,
    },
}
C1_3SEED_REF = {
    "score_percent_mean": 54.83945785315649,
    "mAA_percent_mean": 37.820512820512825,
    "rel_rms_mean": 0.007885326255960641,
    "abs_median_mean": 0.023416933398374723,
    "abs_rms_mean": 0.032269039255216896,
    "rel_median_mean": 0.005459739973157171,
    "per_seed": {
        "101": {"score_percent": 57.53424657534247, "mAA_percent": 40.38461538461539,
                "rel_rms": 0.007495763066195386, "rel_median": 0.004987100402460697,
                "abs_median": 0.021559615944723748, "abs_rms": 0.030522649926668463,
                "rotation_global_median_deg": 0.3220192544427677},
        "202": {"score_percent": 51.42857142857142, "mAA_percent": 34.61538461538461,
                "rel_rms": 0.007916841955788487, "rel_median": 0.006229665265303574,
                "abs_median": 0.027369663713310816, "abs_rms": 0.03280561262441289,
                "rotation_global_median_deg": 0.34367458471364726},
        "303": {"score_percent": 55.55555555555556, "mAA_percent": 38.46153846153847,
                "rel_rms": 0.00824337374589805, "rel_median": 0.005162454251707244,
                "abs_median": 0.02132152053708961, "abs_rms": 0.033478855214569336,
                "rotation_global_median_deg": 0.2836555812701879},
    },
}
EXP045_B_3SEED_REF = None  # B multi-seed not previously run; placeholder for report
EXP045_A_3SEED_REF = {"score_percent_mean": 56.1058, "mAA_percent_mean": 39.1026, "rel_rms_mean": 0.008077}
EXP038_4SEED_REF = {"score_percent_mean": 52.8670, "mAA_percent_mean": 36.0577, "rel_rms_mean": 0.00828672}
EXP040_V3_3SEED_REF = {"score_percent_mean": 54.0124, "mAA_percent_mean": 37.1795, "rel_rms_mean": 0.008008}
COLMAP_PINHOLE_REF = {"score_percent": 42.42, "mAA_percent": 26.92, "clusterness_percent": 100.0}
COLMAP_RADIAL_REF = {"score_percent": 61.94, "mAA_percent": 44.87, "clusterness_percent": 100.0}

# Predictions from stored EXP-041 C1 S3 weights (GT-free); dynamic rule still recomputed per run.
EXPECTED_HIGH_TAIL = {
    "C1_det_repro": {0: ["another_et_another_et002.png", "another_et_another_et006.png"],
                     1: ["et_et004.png", "et_et008.png"]},
    "seed_101": {0: ["another_et_another_et001.png", "another_et_another_et002.png", "another_et_another_et006.png"],
                 1: ["et_et004.png", "et_et005.png"]},
    "seed_202": {0: ["another_et_another_et001.png", "another_et_another_et002.png",
                     "another_et_another_et006.png", "another_et_another_et008.png"],
                 1: ["et_et002.png", "et_et004.png", "et_et008.png"]},
    "seed_303": {0: ["another_et_another_et001.png", "another_et_another_et002.png", "another_et_another_et006.png"],
                 1: ["et_et004.png", "et_et008.png"]},
}

PRE_REG = {
    "experiment_id": "EXP-046",
    "title": ("High-tail camera local upper-tail soft reweighting B on EXP-041 C1 radial BA: deterministic replication "
              "and multi-seed stability verification (seeds 101/202/303, ETs)"),
    "date_utc": None,
    "threads": {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 4, "NUMEXPR_NUM_THREADS": 4,
                "cv2.setNumThreads": 4, "device": "CPU only"},
    "gt_usage": ("GT labels (data/train_labels.csv) and thresholds (data/train_thresholds.csv) are used ONLY for evaluation, "
                 "official metric scoring, and clearly labeled eval-only diagnostics (per-camera errors, metrics, spread "
                 "labels). GT never participates in high-tail camera selection, weight definitions/guards, BA "
                 "variables/residuals/loss/bounds/initialization/stopping, fallback decisions, early stopping, or submission "
                 "generation. High-tail selection uses only each run's own fresh S3 residual-derived V2 weights (GT-free)."),
    "development_note": ("Based on stored EXP-045 deterministic exploratory result B (S4 nfev 119/1908 status2/2, metric "
                         "57.5342/40.3846/100, relRMS 0.8623%, absRMS 35.676mm, submission sha 71dd2ec8...). No new threshold/weight "
                         "grid: all rules identical to EXP-045 B (1.5x component mean S3 V2 weight-loss rule; 6px local threshold, "
                         "scale 4px, floor 0.02, per-high-tail-camera retained weight >=98%; others exact V2 8px/>=80%; track floor "
                         ">=2 obs w>=0.5; S1 60/S2 150/S3 1500/S4 weighted cap4800). Deterministic run executes fresh C1 and B S4 "
                         "branches from the same fresh S3 state. For seeds 101/202/303, fresh selection + pinhole jointR + shared "
                         "fresh S1-S3 are run and verified stage-by-stage (nfev/status/cost and S3 V2 weight loss per camera) against "
                         "stored EXP-041 C1 same-seed S1-S3; stored EXP-041 C1 seed results (already reproduced in EXP-044/045) serve "
                         "as same-seed C1 baseline, avoiding 3 redundant C1 S4 solves to stay within the 5-8 min CPU budget. No "
                         "BA/metric computation was performed before this preregistration was written."),
    "hypotheses": {
        "H0_repro": ("Static sanity, RA/TA/tracks-pool reproduction and all Jacobian FD checks pass; deterministic C1 reproduces "
                     "EXP-041 stored exactly (S4 nfev 82/2437, status 2/2, cost 6265.5361/6259.7159, metric 57.5342/40.3846/100, "
                     "relRMS 0.8717%, submission sha 4087ba46...); deterministic B reproduces EXP-045 stored exactly (dynamic "
                     "high-tail cams comp0 another_et002/006, comp1 et004/008; S4 nfev 119/1908, status 2/2, cost 6203.4618/6120.7765, "
                     "metric 57.5342/40.3846/100, absRMS 35.676mm, relRMS 0.8623%, et_et004 66.80mm, submission sha 71dd2ec8...)."),
        "H1_multi_seed": ("Applying the same GT-free dynamic high-tail rule per seed and running the identical staged radial BA "
                          "(S4 cap 4800) gives 3/3 strict convergence status=2 non-cap, clusterness 100%, guard/coverage safe, "
                          "and either stable metric improvement (3-seed mean score >54.8395%, mAA >37.8205%, relRMS <=0.7885%) "
                          "with no seed notably lower than same-seed C1, or at least stable replication of the deterministic "
                          "metric-flat + center-relRMS improvement. High-tail camera sets may vary by seed (predicted: seed101 "
                          "comp0 001/002/006, comp1 004/005; seed202 comp0 001/002/006/008, comp1 002/004/008; seed303 comp0 "
                          "001/002/006, comp1 004/008)."),
        "H2_diagnostics": ("High-tail selection is stable only partially across seeds; weight loss increment is small (<2% per "
                           "high-tail camera, total loss increment <~0.2%/component) and zero for non-high-tail obs; benefit on "
                           "metric/center may be seed-dependent. Diagnostics are descriptive only, no threshold grid."),
    },
    "fixed_design": {
        "reuse": ("EXP-045 module read-only (local-tail weight fn, gate/compact helpers); EXP-044 run_s1_s3_044 / "
                  "solve_weighted_stage_044 / finalize_info_044 / spread helpers; EXP-041/040/039/038/037/035/034/033 modules; "
                  "ETs featureout keypoints/matches; stored EXP-041 C1 det+3seed and EXP-045 B det JSON results."),
        "primary_radial_config": PRIMARY_CFG,
        "ba_optimizer": {"method": "trf", "loss": "soft_l1", "f_scale": 4.0, "x_scale": "jac",
                         "xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7,
                         "bounds": "unchanged EXP-037 sqc (s' in [0.55,1.45], |q|<=0.4, f/f0 in [0.5,1.5], |k|<=1)"},
        "stages_C1": [{"name": s["name"], "active": s["active"], "cap": int(s["cap"]), "loss": s["loss"],
                       "f_scale": float(s["f_scale"]),
                       **({"after_action": s["after_action"]} if "after_action" in s else {}),
                       **({"weight_alpha": s["weight_alpha"]} if "weight_alpha" in s else {})} for s in STAGES_C1],
        "v2_soft_reweight_rule": {
            "thr_px": OUTLIER_THR_PX, "scale_px": REWEIGHT_SCALE_PX, "w_floor": REWEIGHT_W_FLOOR,
            "per_image_retained_weight_frac_min": COV_KEEP_FRAC, "per_track_min_active_ge_0.5": 2,
            "formula": "w=1 if r<=8px else 1/(1+((r-8)/4)^2), floor .02 at S3 residual; per-image raise toward 1 to >=80%; "
                       "per-track raise lowest-residual weights to >=0.5 until >=2; frozen for weighted S4; no obs/track deletion.",
        },
        "high_tail_B": {
            "deterministic_selection_rule": ("For each run and each component independently, from that run's own fresh S3 "
                                             "unweighted residual compute V2 weights via M40.compute_cov_weights; per-camera weight "
                                             "loss l_i = 1 - (sum of V2 weights in camera i)/n_obs_i; component mean "
                                             "mean_loss = mean_i(l_i) over cameras in that component; high_tail = "
                                             "{i: l_i > 1.5 * mean_loss}."),
            "fallback_rule_if_empty": ("If no camera satisfies l_i > 1.5*mean_loss: if max_i l_i > 0, select the single camera "
                                       "with maximum l_i (ties broken by lexicographically smallest node name); if all l_i == 0, "
                                       "select the empty set (local rule inactive, branch equals exact V2 for that component). "
                                       "Fallback usage is recorded; it is GT-free and metric-independent."),
            "local_weight_rule": ("For observations belonging to selected high-tail cameras only: thr_px=6.0, scale_px=4.0, "
                                  "w_floor=0.02, w=1 if r<=6px else 1/(1+((r-6)/4)^2); per-high-tail-camera guard retained weight "
                                  "fraction >=0.98 (raise weights toward 1 if binding); non-high-tail cameras keep exact V2 8px "
                                  "rule and >=0.80 guard; per-track >=2 obs w>=0.5 unchanged; all tracks/obs retained; weights "
                                  "frozen at S3; single weighted S4 cap 4800."),
            "expected_high_tail_cameras_from_stored_C1_S3": EXPECTED_HIGH_TAIL,
            "note": "Camera sets are computed dynamically per run from fresh S3 weights; expected sets are predictions only, never hardcoded.",
        },
        "seeds": SEEDS,
        "seed_rule": "EXP-038 random_uniform_multiview_2000: np.random.default_rng([seed,cid]).choice(valid len>=3 pool, 2000, replace=False)",
        "seed_baseline_strategy": ("Seeds 101/202/303: fresh selection + pinhole jointR + shared S1-S3 per seed; verify S1-S3 "
                                   "stage nfev/status/cost_after and S3 V2 per-camera retained weight fraction/loss against stored "
                                   "EXP-041 C1 same-seed results (within 1e-6 cost / 1e-9 weights); use stored EXP-041 C1 same-seed "
                                   "evaluation as C1 baseline; run fresh dynamic-high-tail B S4 + evaluation. Deterministic run runs "
                                   "both C1 (V2 weights) and B (local-tail weights) S4 branches from the same fresh S3 state."),
        "evaluation": "EXP-039 evaluate_states_039 (official third_party/metric.py + Umeyama center metrics + global rotation); per-image abs/rel center and rotation errors; temp filtered GT in EXP-046_tmp cleaned.",
        "cross_seed_spread": "EXP-044 align_poses_to_ref/cross_solution_spread: 4 B solutions (det + seeds 101/202/303) aligned per component to B det via Umeyama Sim(3); center spread RMS relative to det scene RMS radius; rotation spread RMS. C1 reference = stored EXP-044 diagnosis.table spread_c1_* (det + same 3 seeds, IRLS1 = exact C1).",
        "diagnostics_no_grid": "Record high-tail camera sets per run/comp, V2 vs local weight-loss total and per-camera delta, guard binding count/final retained frac, per-camera errors/rotation, worst camera per run, per-seed deltas vs same-seed C1, 3-seed mean±std, cross-seed spread (det high-tail group / all cams), and weight-change counts vs V2. No 6px/8px/other threshold grid, no new variant.",
    },
    "criteria": {
        "sanity_deterministic_repro": ("static sanity (orientation / pycolmap SIMPLE_RADIAL formula / synthetic radial BA / "
                                       "pinhole equivalence) AND RA/TA/pools reproduction AND seed 101/202/303 baseline selection "
                                       "obs/sha16 reproduction AND all stages analytic Jacobian FD passed in every run AND "
                                       "deterministic C1 reproduction passes (stages nfev/status equal, costs within 1e-6, final "
                                       "status 2/2 non-cap, weights loss/counts equal, centers/metric within 1e-9, submission sha "
                                       "4087ba46... equal) AND deterministic B reproduction passes vs stored EXP-045 B det "
                                       "(dynamic high-tail cameras equal expected, local weight stats/guard equal, S4 nfev 119/1908 "
                                       "status 2/2 non-cap, cost within 1e-6, centers/metric within 1e-9, submission sha 71dd2ec8... "
                                       "equal, high-tail camera errors equal) AND seed fresh S1-S3 reproduce stored C1 seed S1-S3 "
                                       "stages within 1e-6 and S3 V2 weight stats within 1e-9."),
        "run_gate": ("each B run (deterministic + 3/3 seeds): both components final S4 success=True, status=2 (ftol), nfev<4800 "
                     "(non-cap), ok_ba_converged=True, all_stages_success=True, no stage cap hit; clusterness=100%; depths>0, "
                     "gauge ok, k/f bounds ok, finite; FD all passed; coverage_ok: zero zero-obs cameras, all tracks/obs retained, "
                     "min_obs_image>=50, per-image retained weight frac>=0.80 for non-high-tail cameras and >=0.98 for every "
                     "high-tail camera, per-track >=2 obs w>=0.5, no zero-observation / key pair loss (pair_covered and "
                     "pair_possible equal baseline selection's pair coverage for same seed; all camera obs equal baseline)."),
        "strong_positive": ("sanity_deterministic_repro AND run_gate passes for deterministic B + 3/3 seeds AND deterministic B "
                            "score>=57.53424657534247 AND mAA>=40.38461538461539 AND relRMS<=0.008622965240644846 AND no seed is "
                            "notably lower than same-seed C1 (notably lower defined as delta_score_pp < -1.9230769231 OR "
                            "delta_mAA_pp < -1.9230769231, i.e., losing >=2 discrete beyond hits) AND 3-seed mean score > "
                            "54.83945785315649 AND mean mAA > 37.820512820512825 AND mean relRMS <= 0.007885326255960641 "
                            "AND mean absRMS <= C1 3-seed mean absRMS 0.032269039255216896."),
        "partial_positive": ("sanity_deterministic_repro AND run_gate passes for deterministic B + 3/3 seeds AND NOT "
                             "strong_positive AND NOT negative AND deterministic metric flat with relRMS improved "
                             "(score>=57.53424657534247, mAA>=40.38461538461539, relRMS<=0.008622965240644846). This covers "
                             "3-seed mean metric not improved / relRMS not improved / only partial seeds improving, or "
                             "center/worst-camera improvement while metric flat."),
        "negative": ("sanity_deterministic_repro fails OR run_gate fails for any B run (det or any seed) OR any seed metric "
                     "collapse (delta_score_pp < -3.8461538462 OR delta_mAA_pp < -3.8461538462, i.e., losing >=2 hits beyond "
                     "the 1-hit tolerance) OR joint metric+center deterioration: [(3-seed mean score < 54.83945785315649 - 1e-9 "
                     "OR mean mAA < 37.820512820512825 - 1e-9) AND (mean relRMS > 0.007885326255960641 + 1e-12 OR mean absRMS > "
                     "0.032269039255216896 + 1e-12)]."),
        "classification": ("strong_positive if all strong conditions; else negative if negative condition holds; else "
                           "partial_positive if partial condition holds; else negative. Also report convergence_coverage_success, "
                           "deterministic_repro_passed, mean_metric_improved, worst_camera diagnostics as component booleans."),
        "no_posthoc": "No threshold/weight/rule tuning, no seed deletion, no metric-based camera selection; GT used only for evaluation.",
    },
    "resource_budget": {"cpu_threads": 4, "target_total_wall_s": [300, 480], "hard_max_wall_s": 540,
                        "gpu": "none", "kaggle_submission": False, "seeds": SEEDS},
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


def copy_state(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


def _collect_files(path, out):
    if os.path.isfile(path):
        out.append(path)
    elif os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for fn in sorted(filenames):
                out.append(os.path.join(dirpath, fn))


def build_integrity_targets_046():
    base_targets = [
        "work/featureout", "data", "run_local.py", "third_party", "learning/notes",
        "learning/PROGRESS.md", "learning/experiments/INITIAL_REVIEW.md",
        "learning/experiments/EXPERIMENT_SESSION.md", "learning/experiments/EXPERIMENT_LOG.md",
    ]
    paths = [os.path.join(ROOT, t) for t in base_targets]
    extra_rel = []
    pat = re.compile(r"^EXP-0(3[3-9]|4[0-5])_")
    for fn in sorted(os.listdir(EXP_DIR)):
        if fn.startswith("EXP-046"):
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


# ---------------------------------------------------------------------------
# GT-free high-tail selection & weight diagnostics
# ---------------------------------------------------------------------------
def select_high_tail_046(wd_per_image, nodes, factor=B_TAIL_LOSS_FACTOR):
    losses = {nm: float(1.0 - float(wd_per_image[nm]["retained_weight_frac"])) for nm in nodes}
    mean_loss = float(np.mean([losses[nm] for nm in nodes]))
    thr = float(factor) * mean_loss
    ht = sorted([nm for nm in nodes if losses[nm] > thr])
    fallback = None
    if len(ht) == 0:
        mx = max(losses.values())
        if mx > 0.0:
            tied = sorted([nm for nm in nodes if losses[nm] == mx])
            ht = [tied[0]]
            fallback = "single_max_loss_camera_tie_lexicographic"
        else:
            ht = []
            fallback = "all_zero_loss_empty_set"
    return ht, {
        "rule": "per-camera V2 weight loss l_i = 1 - retained_weight_frac_i from fresh S3 residual; high_tail = {l_i > 1.5 * mean_j l_j}",
        "loss_factor": float(factor),
        "mean_camera_weight_loss_frac": mean_loss,
        "threshold_frac": thr,
        "high_tail_cameras": list(ht),
        "fallback_used": fallback,
        "weight_loss_per_camera": {nm: float(losses[nm]) for nm in sorted(nodes, key=lambda x: (-losses[x], x))},
    }


def s3_residual_per_camera_046(pc, err, nodes):
    obs_node = pc["obs"][1]
    out = {}
    for ci, nm in enumerate(nodes):
        ei = np.asarray(err[obs_node == ci], dtype=np.float64)
        out[nm] = {
            "n_obs": int(len(ei)),
            "median_px": float(np.median(ei)) if len(ei) else None,
            "rms_px": float(np.sqrt(np.mean(ei ** 2))) if len(ei) else None,
            "p90_px": float(np.percentile(ei, 90)) if len(ei) else None,
            "p95_px": float(np.percentile(ei, 95)) if len(ei) else None,
            "max_px": float(ei.max()) if len(ei) else None,
            "n_over_4px": int((ei > 4.0).sum()), "n_over_6px": int((ei > 6.0).sum()),
            "n_over_8px": int((ei > 8.0).sum()), "n_over_16px": int((ei > 16.0).sum()),
        }
    return out


def weight_change_diag_046(w_v2, w_loc, obs_node, nodes, ht):
    w_v2 = np.asarray(w_v2, dtype=np.float64)
    w_loc = np.asarray(w_loc, dtype=np.float64)
    node_idx = {nm: i for i, nm in enumerate(nodes)}
    ht_mask = np.isin(obs_node, [node_idx[nm] for nm in ht]) if ht else np.zeros(len(w_v2), dtype=bool)
    non_mask = ~ht_mask
    d = w_v2 - w_loc  # positive = locally downweighted more
    ad = np.abs(w_loc - w_v2)
    return {
        "n_obs": int(len(w_v2)),
        "n_obs_changed_gt_1e-6": int((ad > 1e-6).sum()),
        "n_obs_changed_gt_1e-4": int((ad > 1e-4).sum()),
        "n_obs_changed_gt_1e-2": int((ad > 1e-2).sum()),
        "frac_obs_changed_gt_1e-4": float((ad > 1e-4).mean()),
        "max_abs_weight_delta": float(ad.max()) if len(ad) else 0.0,
        "mean_abs_weight_delta": float(ad.mean()) if len(ad) else 0.0,
        "sum_weight_loss_increment": float(d.sum()),
        "mean_weight_loss_increment_all_obs": float(d.mean()) if len(d) else 0.0,
        "mean_weight_loss_increment_ht_obs": float(d[ht_mask].mean()) if ht_mask.any() else 0.0,
        "n_newly_below_0.5_vs_v2": int(((w_loc < 0.5) & (w_v2 >= 0.5)).sum()),
        "n_high_tail_obs_changed": int((ad[ht_mask] > 1e-12).sum()),
        "n_high_tail_obs": int(ht_mask.sum()),
        "non_high_tail_max_abs_delta": float(ad[non_mask].max()) if non_mask.any() else 0.0,
        "non_high_tail_obs_changed_gt_1e-12": int((ad[non_mask] > 1e-12).sum()),
    }


# ---------------------------------------------------------------------------
# Shared S3 preparation + weighted S4 branch (exact EXP-041/044/045 code paths)
# ---------------------------------------------------------------------------
def prepare_s3_046(sel_mode, seed, base, pipe):
    """Selection -> pinhole jointR -> fresh S1-S3 once per component -> fresh V2 weights,
    weight diag, high-tail selection per component. Returns shared objects."""
    t0 = time.perf_counter()
    t = time.perf_counter()
    selected = {}
    sel_stats = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        sel, st = M39.select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
        selected[cid] = sel
        obs_counts, _ = M45.compute_camera_obs(sel, nodes)
        sel_stats[f"comp{cid}"] = {
            "baseline": st,
            "n_selected_tracks_after_aug": int(len(sel)),
            "n_selected_observations_after_aug": int(st["n_selected_observations"]),
            "obs_base_counts": {nm: int(v) for nm, v in obs_counts.items()},
        }
    t_sel = time.perf_counter() - t

    t = time.perf_counter()
    pinhole = M39.build_pinhole_context(base, pipe, selected)
    t_pin = time.perf_counter() - t
    pin_summary = {f"comp{cid}": {"fixedR": M39.compact_pinhole_info(pinhole[cid]["rF"]["info"]),
                                  "jointR": M39.compact_pinhole_info(pinhole[cid]["rJ"]["info"])}
                   for cid in sorted(pinhole)}

    t = time.perf_counter()
    s3_by_comp = {}
    r0_info = {}
    for cid in sorted(pinhole):
        pc = pinhole[cid]
        nodes = pc["comp"]["nodes"]
        init_state = M39.make_init_state_jointR(pc)
        r0_used, mean_r2_true = M38.compute_r0_exp037_code(pc, init_state, base["Kinfo"])
        r0_info[f"comp{cid}"] = {"r0_sq_used": float(r0_used), "true_mean_r2": float(mean_r2_true),
                                 "r0_source": "pinhole_jointR via EXP-037 compute_r0_sq code path"}
        t_c = time.perf_counter()
        state_s3, stages_s3, jac_s3, err_s3, z_s3 = M44.run_s1_s3_044(
            PRIMARY_CFG, pc, copy_state(init_state), r0_used, nodes)
        t_c_s3 = time.perf_counter() - t_c
        rw_v2, w_v2 = M40.compute_cov_weights(pc, err_s3, nodes)
        rw_v2 = dict(rw_v2)
        rw_v2["after_stage"] = "S3_joint_all"
        rw_v2["rule"] = V2_RULE_STR
        wd_s3_v2 = M41.compute_extra_weight_diag(pc, err_s3, nodes, w_v2, fs=4.0, label="s3_unweighted_residual")
        ht, ht_info = select_high_tail_046(wd_s3_v2["per_image"], nodes)
        s3_by_comp[cid] = {
            "pc": pc, "nodes": nodes, "init_state": init_state, "r0_sq": float(r0_used),
            "state_s3": state_s3, "stages_s3": stages_s3, "jac_s3": jac_s3,
            "err_s3": err_s3, "z_s3": z_s3,
            "w_v2": w_v2, "rw_v2": rw_v2, "wd_s3_v2": wd_s3_v2,
            "ht": ht, "ht_info": ht_info,
            "s3_residual_diag": s3_residual_per_camera_046(pc, err_s3, nodes),
            "s3_solve_s": float(t_c_s3),
        }
    t_s3 = time.perf_counter() - t
    return {
        "selected": selected, "sel_stats": sel_stats, "pinhole": pinhole, "pin_summary": pin_summary,
        "r0_info": r0_info, "s3_by_comp": s3_by_comp,
        "timings": {"selection_s": float(t_sel), "pinhole_ba_s": float(t_pin), "s3_shared_s": float(t_s3),
                    "prepare_total_s": float(time.perf_counter() - t0)},
    }


# NOTE: finalize_info_044 signature includes Kinfo; define a clean wrapper with Kinfo passed explicitly.
def solve_branch_with_kinfo_046(shared, mode, base):
    t_branch0 = time.perf_counter()
    states = {}
    ba_infos = {}
    per_comp_s = {}
    for cid in sorted(shared["s3_by_comp"]):
        s3 = shared["s3_by_comp"][cid]
        pc = s3["pc"]
        nodes = s3["nodes"]
        tb = time.perf_counter()
        if mode == "v2":
            weights = s3["w_v2"]
            winfo = dict(s3["rw_v2"])
            wd_s3 = s3["wd_s3_v2"]
            ht_used = None
            delta_diag = None
        elif mode == "local_tail":
            ht_used = list(s3["ht"])
            local_fn = M45.make_local_tail_weights_fn(ht_used)
            winfo_l, weights = local_fn(pc, s3["err_s3"], nodes)
            winfo = dict(winfo_l)
            wd_s3 = M41.compute_extra_weight_diag(pc, s3["err_s3"], nodes, weights, fs=4.0,
                                                  label="s3_unweighted_residual")
            delta_diag = weight_change_diag_046(s3["w_v2"], weights, pc["obs"][1], nodes, ht_used)
        else:
            raise ValueError(mode)
        winfo["after_stage"] = "S3_joint_all"
        winfo["rule"] = V2_RULE_STR
        if mode == "local_tail":
            winfo["local_rule_full"] = B_RULE_STR

        rec, state4, err1, z1, stats1, statsw1, x_new = M44.solve_weighted_stage_044(
            PRIMARY_CFG, pc, copy_state(s3["state_s3"]), weights, s3["r0_sq"], C1_S4_CAP,
            "S4_joint_all_weighted_reweight", round_index=1)
        stages_all = [dict(h) for h in s3["stages_s3"]] + [rec]
        jac_all = [dict(j) for j in s3["jac_s3"]] + [
            {"stage": rec["stage"], "weighted": True, **rec["jacobian_check_this_stage"]}]
        extra = {
            "robust_mode": ("reweight_cov" if mode == "v2" else "local_tail"),
            "weight_diag_s3": wd_s3,
            "s3_v2_weight_diag": s3["wd_s3_v2"],
            "s3_v2_weight_loss_fraction": float(s3["wd_s3_v2"]["weight_loss_fraction"]),
            "s3_v2_residual_diag": s3["s3_residual_diag"],
            "v2_weights_loss_fraction": float(1.0 - s3["w_v2"].mean()),
            "local_weights_loss_fraction": float(1.0 - weights.mean()),
            "weight_change_diag_vs_v2": delta_diag,
            "high_tail_selection": s3["ht_info"],
            "high_tail_cameras_used": ht_used,
            "high_tail_rule_full": B_RULE_STR,
        }
        info = M44.finalize_info_044(
            PRIMARY_CFG, pc, s3["init_state"], state4, weights, stages_all, [winfo], [], [], None, None,
            extra, s3["r0_sq"], nodes, base["Kinfo"], t_branch0, jac_all)
        info["reweights"] = [winfo]
        info["weight_diag_s3"] = wd_s3
        info["s3_v2_weight_diag"] = s3["wd_s3_v2"]
        info["s3_v2_residual_diag"] = s3["s3_residual_diag"]
        info["high_tail_selection"] = s3["ht_info"]
        info["high_tail_cameras_used"] = ht_used
        info["weight_change_diag_vs_v2"] = delta_diag
        info["v2_weights_loss_fraction"] = float(1.0 - s3["w_v2"].mean())
        info["local_weights_loss_fraction"] = float(1.0 - weights.mean())
        states[cid] = state4
        ba_infos[f"comp{cid}"] = info
        per_comp_s[f"comp{cid}"] = float(time.perf_counter() - tb)
    return states, ba_infos, per_comp_s, float(time.perf_counter() - t_branch0)


def build_run_record_046(tag, category, label, sel_mode, seed, variant_tag, mode, shared, base, pipe,
                         eval_bundle, timings_s, submission_file, submission_sha256):
    states, ba_infos = eval_bundle
    pin_summary = shared["pin_summary"]
    selected = shared["selected"]
    sel_stats = shared["sel_stats"]
    nodes_by_comp = {cid: shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(shared["pinhole"])}
    return {
        "tag": tag, "category": category, "label": label, "sel_mode": sel_mode,
        "seed": (None if seed is None else int(seed)),
        "variant_tag": variant_tag, "robust_mode": ("reweight_cov" if mode == "v2" else "local_tail"),
        "config": PRIMARY_CFG, "stages_spec": STAGES_C1,
        "selection": sel_stats,
        "r0_sq": shared["r0_info"], "pinhole_ba_summary": pin_summary,
        "ba": ba_infos,
        "high_tail": {f"comp{cid}": shared["s3_by_comp"][cid]["ht_info"] for cid in sorted(shared["s3_by_comp"])},
        "timings_s": timings_s,
        "b_patch_note": (None if mode == "v2" else {
            "patched": True, "rule": B_RULE_STR,
            "high_tail_cameras_by_comp": {f"comp{cid}": shared["s3_by_comp"][cid]["ht"] for cid in sorted(shared["s3_by_comp"])},
            "thr_px": B_TAIL_THR_PX, "keep_frac": B_TAIL_KEEP_FRAC}),
        "_shared_ref": shared, "_nodes_by_comp": nodes_by_comp,
    }


def finalize_run_record_046(rec, base, pipe, states, ba_infos, ev, out_sub):
    shared = rec["_shared_ref"]
    nodes_by_comp = rec["_nodes_by_comp"]
    per_cam = {}
    for cid in sorted(shared["s3_by_comp"]):
        nodes = nodes_by_comp[cid]
        info = ba_infos[f"comp{cid}"]
        wd3 = (info.get("weight_diag_s3") or {}).get("per_image", {})
        wdv2 = (info.get("s3_v2_weight_diag") or {}).get("per_image", {})
        wdf = (info.get("weight_diag_final") or {}).get("per_image", {})
        ht_set = set(info.get("high_tail_cameras_used") or [])
        rot_pi = ev["rotation_eval"].get("overall_per_scene_aligned", {}).get("per_image", {})
        for nm in nodes:
            gpi = ev["centers_eval"].get("per_image", {}).get(nm) or {}
            d3 = wd3.get(nm, {})
            dv2 = wdv2.get(nm, {})
            df = wdf.get(nm, {})
            per_cam[nm] = {
                "component": int(cid),
                "is_high_tail_this_run": bool(nm in ht_set),
                "n_obs": int(d3.get("n_obs", 0)),
                "gt_abs_err_m": (float(gpi["abs"]) if gpi.get("abs") is not None else None),
                "gt_rel_err": (float(gpi["rel"]) if gpi.get("rel") is not None else None),
                "gt_rot_err_deg": (float(rot_pi[nm]) if nm in rot_pi else None),
                "s3_v2_retained_weight_frac": dv2.get("retained_weight_frac"),
                "s3_v2_weight_loss_frac": (float(1.0 - dv2["retained_weight_frac"]) if dv2.get("retained_weight_frac") is not None else None),
                "s3_local_retained_weight_frac": d3.get("retained_weight_frac"),
                "s3_local_weight_loss_frac": (float(1.0 - d3["retained_weight_frac"]) if d3.get("retained_weight_frac") is not None else None),
                "s3_n_gt_8px": int(d3.get("n_gt_8px", 0)),
                "s3_n_w_lt_1": int(d3.get("n_w_lt_1", 0)),
                "s3_n_w_lt_0p5": int(d3.get("n_w_lt_0.5", 0)),
                "s3_n_w_lt_0p1": int(d3.get("n_w_lt_0.1", 0)),
                "s3_residual_max_px": d3.get("residual_max_px"),
                "fin_n_gt_8px": int(df.get("n_gt_8px", 0)),
                "fin_retained_weight_frac": df.get("retained_weight_frac"),
                "fin_weight_loss_frac": (float(1.0 - df["retained_weight_frac"]) if df.get("retained_weight_frac") is not None else None),
                "fin_residual_max_px": df.get("residual_max_px"),
            }
    poses_final = {}
    for cid in sorted(states):
        nodes = nodes_by_comp[cid]
        for i, nm in enumerate(nodes):
            poses_final[nm] = {"c": np.asarray(states[cid]["C"][i], dtype=np.float64).copy(),
                               "R": np.asarray(states[cid]["R"][i], dtype=np.float64).copy()}
    rec["centers_summary"] = M39.center_summary_039(ev["centers_eval"])
    rec["metric_summary"] = M39.metric_summary_039(ev["metric"])
    rec["centers_eval"] = ev["centers_eval"]
    rec["metric"] = ev["metric"]
    rec["rotation_eval"] = ev["rotation_eval"]
    rec["rotation_global_median_deg"] = float(ev["rotation_eval"]["overall_per_scene_aligned"]["errors_deg"]["median"])
    rec["per_camera"] = per_cam
    rec["poses_final"] = poses_final
    rec["submission_file"] = os.path.basename(out_sub)
    rec["submission_sha256"] = ev["submission_sha256"]
    rec.pop("_shared_ref", None)
    rec.pop("_nodes_by_comp", None)
    return rec


# ---------------------------------------------------------------------------
# Seed S3 / high-tail reproduction checks
# ---------------------------------------------------------------------------
def check_s3_repro_046(shared, stored_run, expected_ht_by_comp=None):
    checks = {}
    for ck in ("comp0", "comp1"):
        cid = int(ck[-1])
        s3 = shared["s3_by_comp"][cid]
        sb = stored_run["ba"][ck]
        rs, ss = s3["stages_s3"], sb["stages"][:len(s3["stages_s3"])]
        checks[f"{ck}_n_s3_stages"] = {"now": len(rs), "stored": len(ss), "ok": bool(len(rs) == len(ss))}
        for i, (a, b) in enumerate(zip(rs, ss)):
            checks[f"{ck}_s{i}_nfev"] = {"now": int(a["nfev"]), "stored": int(b["nfev"]),
                                         "ok": bool(int(a["nfev"]) == int(b["nfev"]))}
            checks[f"{ck}_s{i}_status"] = {"now": int(a["status"]), "stored": int(b["status"]),
                                           "ok": bool(int(a["status"]) == int(b["status"]))}
            checks[f"{ck}_s{i}_cost_absdiff"] = {"absdiff": float(abs(a["data_cost_after"] - b["data_cost_after"])),
                                                 "ok": bool(abs(a["data_cost_after"] - b["data_cost_after"]) < 1e-6)}
        wd_now = s3["wd_s3_v2"]
        wd_st = sb["weight_diag_s3"]
        checks[f"{ck}_wd_loss_absdiff"] = {"absdiff": float(abs(wd_now["weight_loss_fraction"] - wd_st["weight_loss_fraction"])),
                                          "ok": bool(abs(wd_now["weight_loss_fraction"] - wd_st["weight_loss_fraction"]) < 1e-9)}
        per_img_diffs = {nm: float(abs(wd_now["per_image"][nm]["retained_weight_frac"] - wd_st["per_image"][nm]["retained_weight_frac"]))
                         for nm in wd_now["per_image"]}
        checks[f"{ck}_wd_per_image_retained_max_absdiff"] = {
            "absdiff": float(max(per_img_diffs.values())) if per_img_diffs else 0.0,
            "ok": bool(max(per_img_diffs.values()) < 1e-9 if per_img_diffs else True)}
        key_counts = ["n_obs_gt_8px", "n_downweighted_lt1", "n_at_floor", "n_w_lt_0.5", "n_w_lt_0.1",
                      "min_active_ge_0_5_per_track"]
        cnt_now = [int(wd_now.get(k, -1)) for k in key_counts]
        cnt_st = [int(wd_st.get(k, -2)) for k in key_counts]
        checks[f"{ck}_wd_counts"] = {"now": cnt_now, "stored": cnt_st, "ok": bool(cnt_now == cnt_st)}
        # per-image n_gt_8px equal
        cmp_counts = {nm: (int(wd_now["per_image"][nm].get("n_gt_8px", -1)), int(wd_st["per_image"][nm].get("n_gt_8px", -2)))
                      for nm in wd_now["per_image"]}
        checks[f"{ck}_wd_per_image_gt8_equal"] = {"ok": bool(all(a == b for a, b in cmp_counts.values())),
                                                   "detail": {nm: list(v) for nm, v in cmp_counts.items()}}
        if expected_ht_by_comp is not None:
            exp_set = sorted(expected_ht_by_comp[cid])
            checks[f"{ck}_high_tail_matches_prediction"] = {
                "now": s3["ht"], "expected": exp_set, "ok": bool(sorted(s3["ht"]) == exp_set),
                "fallback_used": s3["ht_info"].get("fallback_used")}
    ok = all(bool(v.get("ok")) for v in checks.values() if isinstance(v, dict) and "ok" in v)
    return {"passed": bool(ok), "checks": checks}


def check_b_det_repro_046(rec, stored_b, shared):
    checks = {}
    for ck in ("comp0", "comp1"):
        rb = rec["ba"][ck]
        sb = stored_b["ba"][ck]
        rs, ss = rb["stages"], sb["stages"]
        checks[f"{ck}_n_stages"] = {"now": len(rs), "stored": len(ss), "ok": bool(len(rs) == len(ss))}
        for i, (a, b) in enumerate(zip(rs, ss)):
            checks[f"{ck}_s{i}_nfev"] = {"now": int(a["nfev"]), "stored": int(b["nfev"]), "ok": bool(int(a["nfev"]) == int(b["nfev"]))}
            checks[f"{ck}_s{i}_status"] = {"now": int(a["status"]), "stored": int(b["status"]), "ok": bool(int(a["status"]) == int(b["status"]))}
            checks[f"{ck}_s{i}_cost_absdiff"] = {"absdiff": float(abs(a["data_cost_after"] - b["data_cost_after"])),
                                                 "ok": bool(abs(a["data_cost_after"] - b["data_cost_after"]) < 1e-6)}
        checks[f"{ck}_final_stage_nfev"] = {"now": int(rb["final_stage_nfev"]), "stored": int(sb["final_stage_nfev"]),
                                            "ok": bool(int(rb["final_stage_nfev"]) == int(sb["final_stage_nfev"]))}
        checks[f"{ck}_final_stage_status"] = {"now": int(rb["final_stage_status"]), "stored": int(sb["final_stage_status"]),
                                              "ok": bool(int(rb["final_stage_status"]) == int(sb["final_stage_status"]))}
        checks[f"{ck}_ok_ba"] = {"now": bool(rb["ok_ba_converged"]), "stored": bool(sb["ok_ba_converged"]),
                                 "ok": bool(bool(rb["ok_ba_converged"]) == bool(sb["ok_ba_converged"]))}
        checks[f"{ck}_cost_final_obj_absdiff"] = {
            "absdiff": float(abs(rb["cost_final_final_dataset_final_objective"] - sb["cost_final_final_dataset_final_objective"])),
            "ok": bool(abs(rb["cost_final_final_dataset_final_objective"] - sb["cost_final_final_dataset_final_objective"]) < 1e-6)}
        rw, sw = rb["reweights"][-1], sb["reweights"][-1]
        checks[f"{ck}_high_tail_cameras_equal"] = {"now": sorted(rw.get("high_tail_cameras") or []),
                                                   "stored": sorted(sw.get("high_tail_cameras") or []),
                                                   "ok": bool(sorted(rw.get("high_tail_cameras") or []) == sorted(sw.get("high_tail_cameras") or []))}
        for fld, tol in (("weight_loss_fraction", 1e-9), ("min_retained_weight_frac_image", 1e-9),
                         ("n_obs_over_thr", 0), ("n_obs_weight_lt_0p5", 0), ("n_obs_weight_lt_0p1", 0),
                         ("track_floor_applied_tracks", 0), ("min_obs_active_ge_0p5_per_track", 0)):
            a, b = rw.get(fld), sw.get(fld)
            if tol == 0:
                ok = bool(int(a) == int(b))
                checks[f"{ck}_rw_{fld}"] = {"now": a, "stored": b, "ok": ok}
            else:
                ok = bool(abs(float(a) - float(b)) < tol)
                checks[f"{ck}_rw_{fld}"] = {"now": float(a), "stored": float(b), "absdiff": float(abs(float(a) - float(b))), "ok": ok}
        checks[f"{ck}_guard_binding"] = {"now": list(rw.get("guard_binding_images", [])), "stored": list(sw.get("guard_binding_images", [])),
                                         "ok": bool(list(rw.get("guard_binding_images", [])) == list(sw.get("guard_binding_images", [])))}
        # per-image local retained weight fraction and high-tail diag
        pf_now = rw.get("per_image_retained_weight_frac", {})
        pf_st = sw.get("per_image_retained_weight_frac", {})
        diffs = {nm: float(abs(float(pf_now[nm]) - float(pf_st[nm]))) for nm in pf_now if nm in pf_st}
        checks[f"{ck}_per_image_local_retained_max_absdiff"] = {"absdiff": max(diffs.values()) if diffs else 0.0,
                                                                "ok": bool(max(diffs.values()) < 1e-9 if diffs else True)}
        hd_now = rw.get("high_tail_diag") or {}
        hd_st = sw.get("high_tail_diag") or {}
        hd_ok = True
        hd_detail = {}
        for nm in hd_st:
            a = hd_now.get(nm, {})
            b = hd_st[nm]
            item = {}
            for fld, tol in (("n_obs", 0), ("n_over_8px", 0), ("n_over_6px", 0)):
                ok = bool(int(a.get(fld, -1)) == int(b.get(fld, -2)))
                item[fld] = [a.get(fld), b.get(fld), ok]
                hd_ok = hd_ok and ok
            for fld in ("retained_weight_frac", "weight_loss_fraction", "residual_rms_px", "max_px"):
                ok = bool(abs(float(a.get(fld, -9)) - float(b.get(fld, -8))) < 1e-9)
                item[fld] = [a.get(fld), b.get(fld), ok]
                hd_ok = hd_ok and ok
            hd_detail[nm] = item
        checks[f"{ck}_high_tail_diag_equal"] = {"ok": bool(hd_ok), "detail": hd_detail}
        ci_now, ci_st = rb["coverage_integrity"], sb["coverage_integrity"]
        comp_keys = ["n_tracks_after", "n_obs_after", "n_tracks_original", "n_obs_original", "min_obs_image"]
        checks[f"{ck}_coverage_integrity_equal"] = {
            "now": [int(ci_now[k]) for k in comp_keys], "stored": [int(ci_st[k]) for k in comp_keys],
            "ok": bool([int(ci_now[k]) for k in comp_keys] == [int(ci_st[k]) for k in comp_keys]
                       and len(ci_now["zero_obs_images"]) == len(ci_st["zero_obs_images"])
                       and bool(ci_now["all_tracks_and_obs_retained"]) == bool(ci_st["all_tracks_and_obs_retained"]))}
        sel_now = rec["selection"][ck]["baseline"]
        sel_st = stored_b["selection"][ck]["baseline"]
        checks[f"{ck}_sel_obs_equal"] = {"now": int(sel_now["n_selected_observations"]), "stored": int(sel_st["n_selected_observations"]),
                                         "ok": bool(int(sel_now["n_selected_observations"]) == int(sel_st["n_selected_observations"]))}
        checks[f"{ck}_sel_sha_equal"] = {"now": sel_now["selected_track_ids_sha256_16"], "stored": sel_st["selected_track_ids_sha256_16"],
                                         "ok": bool(sel_now["selected_track_ids_sha256_16"] == sel_st["selected_track_ids_sha256_16"])}
    ov, sov = rec["centers_eval"]["overall"], stored_b["centers_eval"]["overall"]
    cd = {"abs_median": abs(ov["abs_err"]["median"] - sov["abs_err"]["median"]),
          "abs_rms": abs(ov["abs_err_rms"] - sov["abs_err_rms"]),
          "rel_median": abs(ov["rel_err_median"] - sov["rel_err_median"]),
          "rel_rms": abs(ov["rel_err_rms"] - sov["rel_err_rms"])}
    checks["center_diffs"] = {"diffs": cd, "ok": bool(all(v < 1e-9 for v in cd.values()))}
    md = {"score": abs(rec["metric"]["metric_score_percent"] - stored_b["metric"]["metric_score_percent"]),
          "mAA": abs(rec["metric"]["breakdown"]["mAA_percent"] - stored_b["metric"]["breakdown"]["mAA_percent"]),
          "cluster": abs(rec["metric"]["breakdown"]["clusterness_percent"] - stored_b["metric"]["breakdown"]["clusterness_percent"])}
    checks["metric_diffs"] = {"diffs": md, "ok": bool(all(v < 1e-9 for v in md.values()))}
    checks["submission_sha"] = {"now": rec["submission_sha256"], "stored": stored_b["submission_sha256"],
                                "ok": bool(rec["submission_sha256"] == stored_b["submission_sha256"])}
    ht_abs = {}
    ht_ok = True
    for nm, v in B_DET_STORED_REF["high_tail_cams_gt_abs_mm"].items():
        now_mm = float(rec["centers_eval"]["per_image"][nm]["abs"]) * 1000.0
        diff = abs(now_mm - v)
        ht_abs[nm] = {"now_mm": now_mm, "stored_mm": v, "absdiff_mm": diff}
        ht_ok = ht_ok and (diff < 1e-6)
    checks["high_tail_cam_gt_abs_mm_equal"] = {"ok": bool(ht_ok), "detail": ht_abs}
    ok = all(bool(v.get("ok")) for v in checks.values() if isinstance(v, dict) and "ok" in v)
    return {"passed": bool(ok), "checks": checks}


def pair_cov_check_046(rec, pipe, base, sel_mode, seed):
    out = {}
    for comp in pipe["comp_records"]:
        cid = comp["component_id"]
        nodes = comp["nodes"]
        bsel, _ = M39.select_tracks_039(pipe["pools"][cid], sel_mode, seed, cid)
        bobs = E35.build_obs_arrays(comp, bsel, base["kps"], base["Kinfo"])
        bcov = M40.coverage_stats_040(nodes, bobs[1], bobs[0], len(bsel))
        acov = rec["ba"][f"comp{cid}"]["coverage_after"]
        cnt = np.bincount(bobs[1], minlength=len(nodes))
        obs_base = {nodes[i]: int(cnt[i]) for i in range(len(nodes))}
        obs_after = acov["per_image_obs"]
        out[f"comp{cid}"] = {
            "baseline_pair_covered": int(bcov["pair_covered"]), "baseline_pair_possible": int(bcov["pair_possible"]),
            "baseline_pairs_lt5": int(bcov["pairs_lt5"]),
            "after_pair_covered": int(acov["pair_covered"]), "after_pair_possible": int(acov["pair_possible"]),
            "after_pairs_lt5": int(acov["pairs_lt5"]),
            "pair_covered_nondec": bool(acov["pair_covered"] >= bcov["pair_covered"]),
            "pair_possible_equal": bool(acov["pair_possible"] == bcov["pair_possible"]),
            "all_camera_obs_equal": bool(all(int(obs_after[nm]) == int(obs_base[nm]) for nm in nodes)),
            "baseline_min_cam_obs": int(min(obs_base.values())),
            "after_min_cam_obs": int(min(int(v) for v in obs_after.values())),
        }
    ok = all(v["pair_covered_nondec"] and v["pair_possible_equal"] and v["all_camera_obs_equal"] for v in out.values())
    return {"passed": bool(ok), "per_component": out}


def log_run_046(rec, compact, gate):
    log(f"\n--- {rec['tag']} [{rec['category']}] {rec['label']} ---")
    for ck in ("comp0", "comp1"):
        se = rec["selection"][ck]
        bs = se["baseline"]
        log(f"  [{ck}] selection: mode={bs['sampling_mode']} seed={bs['sampling_seed']} pool_ge3={bs['n_pool_multiview_len3plus']} -> {bs['n_selected_tracks']} tracks / {bs['n_selected_observations']} obs (sha16={bs['selected_track_ids_sha256_16']})")
        ht = rec["high_tail"][ck]
        log(f"  [{ck}] S3 V2 high-tail selection (GT-free): mean_loss={ht['mean_camera_weight_loss_frac']*100:.4f}% thr={ht['threshold_frac']*100:.4f}% -> {[nm.replace('.png','') for nm in ht['high_tail_cameras']]} fallback={ht['fallback_used']} | top losses={[(nm.replace('.png',''), round(v*100,4)) for nm,v in list(ht['weight_loss_per_camera'].items())[:4]]}")
        info = rec["ba"][ck]
        log(f"  [{ck}] pinhole jointR: nfev={rec['pinhole_ba_summary'][ck]['jointR']['nfev']} status={rec['pinhole_ba_summary'][ck]['jointR']['status']} cost {rec['pinhole_ba_summary'][ck]['jointR']['cost_initial']:.3f}->{rec['pinhole_ba_summary'][ck]['jointR']['cost_final']:.3f}")
        log(f"  [{ck}] radial: stages_nfev={[h['nfev'] for h in info['stages']]} stages_status={[h['status'] for h in info['stages']]} final={info['final_stage']} final_nfev={info['final_stage_nfev']}/{info['final_stage_max_nfev']} status={info['final_stage_status']} success={info['final_stage_success']} strict2_noncap={info['final_stage_strict_status2_noncap']} all_success={info['all_stages_success']} any_cap={info['any_stage_cap_hit']} ok_ba={info['ok_ba_converged']} strict_all={info['strict_converged_all_stages']} cost_final_obj={info['cost_final_final_dataset_final_objective']:.6f}")
        for h in info["stages"]:
            wtag = " weighted" if h["weighted"] else " unweighted"
            log(f"      [{h['stage']}]{wtag} cap={h['max_nfev']}: status={h['status']} nfev={h['nfev']}/{h['max_nfev']} cost {h['data_cost_before']:.4f}->{h['data_cost_after']:.4f} | obs med {h['obs_median_before_px']:.4f}->{h['obs_median_after_px']:.4f} rms {h['obs_rms_before_px']:.4f}->{h['obs_rms_after_px']:.4f} | w_obs rms {h['weighted_obs_rms_before_px']:.4f}->{h['weighted_obs_rms_after_px']:.4f} | track rms {h['track_rms_before_px']:.4f}->{h['track_rms_after_px']:.4f} | k=[{h['k_min']:+.5f},{h['k_max']:+.5f}] fr=[{h['f_ratio_min']:.5f},{h['f_ratio_max']:.5f}] jac_fd={h['jacobian_check_this_stage']['max_rel_err']:.2e} pass={h['jacobian_check_this_stage']['passed']} t={h['time_s']:.2f}s")
        rw = info["reweights"][-1]
        log(f"      [WEIGHTS after {rw.get('after_stage')}] thr={rw.get('thr_px')}px high_tail={[nm.replace('.png','') for nm in (rw.get('high_tail_cameras') or [])]} | obs={rw['n_obs']} >8px={rw['n_obs_over_thr']} ({rw['frac_obs_over_thr']*100:.3f}%) w<0.5={rw['n_obs_weight_lt_0p5']} w<0.1={rw['n_obs_weight_lt_0p1']} loss={rw['weight_loss_fraction']*100:.4f}% (V2 {info.get('s3_v2_weight_loss_fraction', 0)*100:.4f}%) minWfrac={rw['min_retained_weight_frac_image']:.5f} guard={rw['guard_binding_images']} track_floor={rw['track_floor_applied_tracks']} min_active/track={rw['min_obs_active_ge_0p5_per_track']}")
        wchg = info.get("weight_change_diag_vs_v2")
        if wchg:
            log(f"      [WEIGHT DELTA vs V2] changed>1e-4={wchg['n_obs_changed_gt_1e-4']} ({wchg['frac_obs_changed_gt_1e-4']*100:.3f}%) >1e-2={wchg['n_obs_changed_gt_1e-2']} max|dw|={wchg['max_abs_weight_delta']:.4f} sum_loss_inc={wchg['sum_weight_loss_increment']:.4f} (mean {wchg['mean_weight_loss_increment_all_obs']*100:.4f}% of obs) newly<0.5 vs V2={wchg['n_newly_below_0.5_vs_v2']} non_ht_max|dw|={wchg['non_high_tail_max_abs_delta']:.2e}")
        if rw.get("high_tail_diag"):
            log(f"      [B high-tail camera diag] " + "; ".join(f"{nm.replace('.png','')}: n_obs={d['n_obs']} >8px={d['n_over_8px']} >6px={d['n_over_6px']} max={d['max_px']:.1f}px loss={d['weight_loss_fraction']*100:.3f}% retained={d['retained_weight_frac']:.5f}" for nm, d in rw["high_tail_diag"].items()))
        rb, ra = info["reproj_before"], info["reproj_after"]
        wb, wa = info["weighted_reproj_before"], info["weighted_reproj_after"]
        log(f"      final dataset ({info['n_points']} tracks/{info['n_obs']} obs; orig {info['n_points_original']}/{info['n_obs_original']}): weighted obs rms {wb['obs']['rms_px']:.4f}->{wa['obs']['rms_px']:.4f} (unw {rb['obs']['rms_px']:.4f}->{ra['obs']['rms_px']:.4f}) | w track rms {wb['track_rms']['rms_px']:.4f}->{wa['track_rms']['rms_px']:.4f} | k [{info['k_stats']['min']:+.5f},{info['k_stats']['max']:+.5f}] fr [{info['f_ratio_stats']['min']:.5f},{info['f_ratio_stats']['max']:.5f}] minDepth={info['min_depth_after']:.4f} gauge={info['gauge']['gauge_coord_abs_err']:.1e} depths_ok={info['all_depths_positive_after']} bounds_ok={info['constraints_ok']} gauge_ok={info['gauge_ok']} | opt_time={info['time_opt_s']:.2f}s")
        ci = info["coverage_integrity"]
        ca = info["coverage_after"]
        log(f"      coverage: zero_obs={len(ci['zero_obs_images'])} min_obs={ci['min_obs_image']} min_ret_obs={ci['min_retained_obs_frac']:.4f} min_ret_w={ci['min_retained_weight_frac']} all_retained={ci['all_tracks_and_obs_retained']} pair={ca['pair_covered']}/{ca['pair_possible']} pairs_lt5={ca['pairs_lt5']} obs min/med/max={ca['min_obs_image']}/{ca['median_obs_image']:.1f}/{ca['max_obs_image']} guard={gate['coverage']['per_component'][ck]['guard_binding_images']} jac_all={gate['components'][ck]['jacobian_fd_ok']}")
    cs = rec["centers_summary"]
    ms = rec["metric_summary"]
    log(f"  EVAL {rec['tag']}: absMed={cs['abs_median']*1000:.3f}mm absRMS={cs['abs_rms']*1000:.3f}mm relMed={cs['rel_median']*100:.4f}% relRMS={cs['rel_rms']*100:.4f}% | score={ms['score_percent']:.4f}% mAA={ms['mAA_percent']:.4f}% cluster={ms['clusterness_percent']:.1f}% A={ms['A_over_52'][0]}/{ms['A_over_52'][1]} | rotMed={rec['rotation_global_median_deg']:.3f}deg | gate_ok={gate['run_gate_ok']} reasons={gate['coverage']['reasons']} | sub={rec['submission_file']} sha={rec['submission_sha256'][:16]}.. | t_s4={rec['timings_s']['s4_branch_s']:.2f}s t_total={rec['timings_s']['total_s']:.2f}s")


def write_summary_csv_046(path, records):
    cols = ["tag", "category", "sel_mode", "seed", "variant_tag", "robust_mode",
            "comp0_high_tail_cameras", "comp1_high_tail_cameras",
            "comp0_tracks", "comp0_obs", "comp1_tracks", "comp1_obs",
            "comp0_stages_nfev", "comp1_stages_nfev",
            "comp0_nfev", "comp0_cap", "comp0_status", "comp0_success", "comp0_strict_status2", "comp0_ok",
            "comp1_nfev", "comp1_cap", "comp1_status", "comp1_success", "comp1_strict_status2", "comp1_ok",
            "comp0_v2_weight_loss_pct", "comp0_local_weight_loss_pct", "comp0_min_weight_frac_image", "comp0_min_obs_image", "comp0_pair_coverage", "comp0_guard_binding", "comp0_zero_obs",
            "comp1_v2_weight_loss_pct", "comp1_local_weight_loss_pct", "comp1_min_weight_frac_image", "comp1_min_obs_image", "comp1_pair_coverage", "comp1_guard_binding", "comp1_zero_obs",
            "comp0_weighted_obs_rms_after_px", "comp1_weighted_obs_rms_after_px",
            "comp0_unweighted_obs_rms_after_px", "comp1_unweighted_obs_rms_after_px",
            "comp0_k_min", "comp0_k_max", "comp1_k_min", "comp1_k_max", "comp0_fr_min", "comp0_fr_max", "comp1_fr_min", "comp1_fr_max",
            "abs_median_mm", "abs_rms_mm", "rel_median_pct", "rel_rms_pct", "score_pct", "mAA_pct", "clusterness_pct", "A_over_52", "rotation_median_deg",
            "run_gate_ok", "pair_coverage_ok", "s3_shared_s", "s4_branch_s", "eval_s", "total_s", "submission_file", "submission_sha256"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec, gate, pair_ok in records:
            c0, c1 = rec["ba"]["comp0"], rec["ba"]["comp1"]
            cv0, cv1 = rec["coverage"]["comp0"], rec["coverage"]["comp1"]
            b0, b1 = gate["components"]["comp0"], gate["components"]["comp1"]
            ht0 = rec["high_tail"]["comp0"]["high_tail_cameras"]
            ht1 = rec["high_tail"]["comp1"]["high_tail_cameras"]
            row = {
                "tag": rec["tag"], "category": rec["category"], "sel_mode": rec["sel_mode"], "seed": rec["seed"],
                "variant_tag": rec["variant_tag"], "robust_mode": rec["robust_mode"],
                "comp0_high_tail_cameras": ";".join(nm.replace(".png", "") for nm in ht0),
                "comp1_high_tail_cameras": ";".join(nm.replace(".png", "") for nm in ht1),
                "comp0_tracks": int(b0["n_tracks"]), "comp0_obs": int(b0["n_obs"]), "comp1_tracks": int(b1["n_tracks"]), "comp1_obs": int(b1["n_obs"]),
                "comp0_stages_nfev": "/".join(str(x) for x in b0["stages_nfev"]),
                "comp1_stages_nfev": "/".join(str(x) for x in b1["stages_nfev"]),
                "comp0_nfev": b0["final_stage_nfev"], "comp0_cap": b0["final_stage_max_nfev"], "comp0_status": b0["final_stage_status"],
                "comp0_success": b0["final_stage_success"], "comp0_strict_status2": b0["strict_status2_noncap"], "comp0_ok": b0["ok_ba_converged"],
                "comp1_nfev": b1["final_stage_nfev"], "comp1_cap": b1["final_stage_max_nfev"], "comp1_status": b1["final_stage_status"],
                "comp1_success": b1["final_stage_success"], "comp1_strict_status2": b1["strict_status2_noncap"], "comp1_ok": b1["ok_ba_converged"],
                "comp0_v2_weight_loss_pct": c0.get("s3_v2_weight_loss_fraction", 0.0) * 100.0,
                "comp0_local_weight_loss_pct": c0.get("local_weights_loss_fraction", c0["reweights"][-1]["weight_loss_fraction"]) * 100.0,
                "comp0_min_weight_frac_image": cv0["min_retained_weight_frac"], "comp0_min_obs_image": cv0["min_obs_image"],
                "comp0_pair_coverage": f"{cv0['pair_covered']}/{cv0['pair_possible']}", "comp0_guard_binding": cv0["guard_binding_images"], "comp0_zero_obs": len(cv0["zero_obs_images"]),
                "comp1_v2_weight_loss_pct": c1.get("s3_v2_weight_loss_fraction", 0.0) * 100.0,
                "comp1_local_weight_loss_pct": c1.get("local_weights_loss_fraction", c1["reweights"][-1]["weight_loss_fraction"]) * 100.0,
                "comp1_min_weight_frac_image": cv1["min_retained_weight_frac"], "comp1_min_obs_image": cv1["min_obs_image"],
                "comp1_pair_coverage": f"{cv1['pair_covered']}/{cv1['pair_possible']}", "comp1_guard_binding": cv1["guard_binding_images"], "comp1_zero_obs": len(cv1["zero_obs_images"]),
                "comp0_weighted_obs_rms_after_px": b0["weighted_obs_rms_after_px"], "comp1_weighted_obs_rms_after_px": b1["weighted_obs_rms_after_px"],
                "comp0_unweighted_obs_rms_after_px": b0["unweighted_obs_rms_after_px"], "comp1_unweighted_obs_rms_after_px": b1["unweighted_obs_rms_after_px"],
                "comp0_k_min": b0["k_range"][0], "comp0_k_max": b0["k_range"][1], "comp1_k_min": b1["k_range"][0], "comp1_k_max": b1["k_range"][1],
                "comp0_fr_min": b0["f_ratio_range"][0], "comp0_fr_max": b0["f_ratio_range"][1], "comp1_fr_min": b1["f_ratio_range"][0], "comp1_fr_max": b1["f_ratio_range"][1],
                "abs_median_mm": rec["centers_summary"]["abs_median"] * 1000.0, "abs_rms_mm": rec["centers_summary"]["abs_rms"] * 1000.0,
                "rel_median_pct": rec["centers_summary"]["rel_median"] * 100.0, "rel_rms_pct": rec["centers_summary"]["rel_rms"] * 100.0,
                "score_pct": rec["metric_summary"]["score_percent"], "mAA_pct": rec["metric_summary"]["mAA_percent"],
                "clusterness_pct": rec["metric_summary"]["clusterness_percent"],
                "A_over_52": f"{rec['metric_summary']['A_over_52'][0]}/{rec['metric_summary']['A_over_52'][1]}",
                "rotation_median_deg": rec["rotation_global_median_deg"],
                "run_gate_ok": gate["run_gate_ok"], "pair_coverage_ok": pair_ok,
                "s3_shared_s": rec["timings_s"].get("s3_shared_s", 0.0), "s4_branch_s": rec["timings_s"]["s4_branch_s"],
                "eval_s": rec["timings_s"]["eval_s"], "total_s": rec["timings_s"]["total_s"],
                "submission_file": rec["submission_file"], "submission_sha256": rec["submission_sha256"],
            }
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in cols})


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

    # Pre-registration written BEFORE any real data computation
    PRE_REG["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(OUT_PREREG, PRE_REG)
    prereg_sha = sha256_file(OUT_PREREG)
    script_sha_start = sha256_file(SCRIPT_PATH)
    ref_hashes = {k: sha256_file(os.path.join(EXP_DIR, f)) for k, f in (
        ("EXP-045", "EXP-045_targeted_track_augmentation.py"),
        ("EXP-044", "EXP-044_irls_local_ba.py"),
        ("EXP-041", "EXP-041_v2_convergence.py"),
        ("EXP-040", "EXP-040_robust_ba_replication.py"),
        ("EXP-039", "EXP-039_robust_track_ba.py"),
        ("EXP-038", "EXP-038_ba_repeatability.py"),
        ("EXP-037", "EXP-037_staged_radial_ba.py"))}
    base_targets, extra_rel, integ_paths = build_integrity_targets_046()
    snap_before = snapshot_targets(integ_paths)

    sampler = E33.ResourceSampler(interval=0.1)
    sampler.start()
    timings = {}
    t_stage = time.perf_counter()

    log("=" * 112)
    log("EXP-046: High-tail camera local upper-tail soft reweighting B on EXP-041 C1 radial BA: deterministic replication + multi-seed verification (ETs)")
    log(f"started UTC: {started_utc}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()} numpy={np.__version__} cv2={cv2.__version__} scipy={scipy.__version__} h5py={h5py.__version__} pycolmap={pycolmap.__version__}")
    log(f"threads: OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} cv2.getNumThreads()={cv2.getNumThreads()} cpus={os.cpu_count()}")
    log(f"refs sha256: " + " ".join(f"{k}={v[:16]}.." for k, v in ref_hashes.items()) + f" | prereg sha256={prereg_sha}")
    log("=" * 112)

    res = {
        "meta": {"experiment_id": "EXP-046", "script": os.path.basename(SCRIPT_PATH),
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
        "sanity": {}, "flow_reproduction": {}, "selection_repro": {}, "runs": {}, "run_compact": {},
        "baseline_c1_repro": {}, "baseline_b_repro": {}, "s3_seed_repro": {}, "pair_coverage_checks": {},
        "per_camera_runs": {}, "worst_camera_per_run": {}, "high_tail_analysis": {},
        "seed_summary": {}, "spread": {}, "criteria": {}, "comparisons": {},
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

    # ---------------- 1. static data + pipeline ----------------
    log("\n[1] ETs data load + RA/TA/tracks pool reproduction (once, reused)")
    t0 = time.perf_counter()
    base = M38.prepare_static()
    pipe = M38.run_pipeline_datasets(base)
    timings["setup_and_reproduction_s"] = float(time.perf_counter() - t0)
    flow_repro_ok = bool(pipe["repro"]["ra_ok"] and pipe["repro"]["ta_ok"] and pipe["repro"]["pools_ok"])
    res["flow_reproduction"] = pipe["repro"]
    r41 = json.load(open(E41_JSON_PATH, "r", encoding="utf-8"))
    r44 = json.load(open(E44_JSON_PATH, "r", encoding="utf-8"))
    r45 = json.load(open(E45_JSON_PATH, "r", encoding="utf-8"))
    stored_c1 = r41["runs"]["C1_v2_budget4800"]
    stored_b = r45["runs"]["B_det_local_tail"]
    log(f"  data: images={len(base['names'])} keypoints={sum(len(v) for v in base['kps'].values())} raw_matches={base['mstats']['total_matches']} K_primary={base['Ksumm']['n_primary_source']} fallback={base['Ksumm']['n_fallback']}")
    log(f"  RA/TA/tracks pool reproduction: ra_ok={pipe['repro']['ra_ok']} (median {pipe['repro']['ra_median_err_deg']:.4f} deg) ta_ok={pipe['repro']['ta_ok']} pools_ok={pipe['repro']['pools_ok']} keep_edges={pipe['repro']['stage_c_keep_edges']} -> flow_repro_ok={flow_repro_ok}")
    log(f"  stored EXP-041 C1 det: score={stored_c1['metric']['metric_score_percent']:.4f} mAA={stored_c1['metric']['breakdown']['mAA_percent']:.4f} relRMS={stored_c1['centers_eval']['overall']['rel_err_rms']*100:.4f}% sha={stored_c1['submission_sha256'][:16]}..")
    log(f"  stored EXP-045 B det:  score={stored_b['metric']['metric_score_percent']:.4f} mAA={stored_b['metric']['breakdown']['mAA_percent']:.4f} relRMS={stored_b['centers_eval']['overall']['rel_err_rms']*100:.4f}% sha={stored_b['submission_sha256'][:16]}..")

    # ---------------- 2. selection reproduction (deterministic + seeds) ----------------
    log("\n[2] Baseline selection reproduction: deterministic top-2000 and seeds 101/202/303 (obs, tracks, sha16 vs stored EXP-041 C1)")
    t0 = time.perf_counter()
    sel_repro = {}
    all_sel_ok = True
    # deterministic
    for cid in (0, 1):
        comp = [c for c in pipe["comp_records"] if c["component_id"] == cid][0]
        sel, st = M39.select_tracks_039(pipe["pools"][cid], "baseline_top2000", None, cid)
        stored = stored_c1["selection"][f"comp{cid}"]
        ok = bool(st["selected_track_ids_sha256_16"] == stored["selected_track_ids_sha256_16"]
                  and int(st["n_selected_observations"]) == int(stored["n_selected_observations"])
                  and int(st["n_selected_tracks"]) == int(stored["n_selected_tracks"]))
        all_sel_ok = all_sel_ok and ok
        sel_repro[f"det_comp{cid}"] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]), "n_obs": int(st["n_selected_observations"]),
                                       "stored_n_tracks": int(stored["n_selected_tracks"]), "stored_n_obs": int(stored["n_selected_observations"]),
                                       "sha16_now": st["selected_track_ids_sha256_16"], "sha16_stored": stored["selected_track_ids_sha256_16"]}
    for sd in SEEDS:
        for cid in (0, 1):
            sel, st = M39.select_tracks_039(pipe["pools"][cid], "random_uniform_multiview_2000", sd, cid)
            stored = r41["runs"][f"seed_{sd}_C1"]["selection"][f"comp{cid}"]
            ok = bool(st["selected_track_ids_sha256_16"] == stored["selected_track_ids_sha256_16"]
                      and int(st["n_selected_observations"]) == int(stored["n_selected_observations"])
                      and int(st["n_selected_tracks"]) == int(stored["n_selected_tracks"]))
            all_sel_ok = all_sel_ok and ok
            sel_repro[f"seed{sd}_comp{cid}"] = {"ok": ok, "n_tracks": int(st["n_selected_tracks"]), "n_obs": int(st["n_selected_observations"]),
                                                "stored_n_tracks": int(stored["n_selected_tracks"]), "stored_n_obs": int(stored["n_selected_observations"]),
                                                "sha16_now": st["selected_track_ids_sha256_16"], "sha16_stored": stored["selected_track_ids_sha256_16"]}
    res["selection_repro"] = {"all_ok": bool(all_sel_ok), "detail": sel_repro}
    log(f"  selection reproduction all_ok={all_sel_ok} | " + "; ".join(f"{k}:{v['n_obs']}obs ok={v['ok']}" for k, v in sel_repro.items()))
    timings["selection_repro_s"] = float(time.perf_counter() - t0)

    # ---------------- 3. deterministic C1 + B reproduction from shared fresh S3 ----------------
    log("\n[3] Deterministic run: shared fresh selection/pinhole/S1-S3, then fresh C1 (V2 weights) and B (dynamic local-tail weights) S4 branches")
    t_det0 = time.perf_counter()
    det_shared = prepare_s3_046("baseline_top2000", None, base, pipe)
    timings["det_prepare_s3_s"] = det_shared["timings"]["prepare_total_s"]
    for ck in ("comp0", "comp1"):
        cid = int(ck[-1])
        ht = det_shared["s3_by_comp"][cid]["ht"]
        log(f"  [det {ck}] S3 V2 weights: loss={det_shared['s3_by_comp'][cid]['wd_s3_v2']['weight_loss_fraction']*100:.4f}% >8px={det_shared['s3_by_comp'][cid]['wd_s3_v2']['n_obs_gt_8px']} | dynamic high-tail={[nm.replace('.png','') for nm in ht]} | mean_loss={det_shared['s3_by_comp'][cid]['ht_info']['mean_camera_weight_loss_frac']*100:.4f}% thr={det_shared['s3_by_comp'][cid]['ht_info']['threshold_frac']*100:.4f}% fallback={det_shared['s3_by_comp'][cid]['ht_info']['fallback_used']}")
    det_recs = {}
    for br_key, tag, category, label, mode, out_sub in (
        ("C1_det_repro", "C1_det_repro", "baseline_reproduction",
         "EXP-041 C1 deterministic reproduction (baseline_top2000, V2 weights, S4 cap4800)",
         "v2", "EXP-046_submission_C1_det_repro.csv"),
        ("B_det", "B_det", "variant_B_high_tail_local_weights",
         "EXP-046 B deterministic replication: dynamic high-tail camera local 6px upper-tail weights (baseline_top2000)",
         "local_tail", "EXP-046_submission_B_det.csv"),
    ):
        t_b0 = time.perf_counter()
        states, ba_infos, per_comp_s, t_s4 = solve_branch_with_kinfo_046(det_shared, mode, base)
        te = time.perf_counter()
        out_sub_path = os.path.join(EXP_DIR, out_sub)
        ev = M39.evaluate_states_039(base, pipe["scene_map"], states,
                                     {cid: det_shared["pinhole"][cid]["comp"]["nodes"] for cid in sorted(det_shared["pinhole"])},
                                     tag, out_sub_path)
        t_eval = time.perf_counter() - te
        tot_flow = det_shared["timings"]["prepare_total_s"] + t_s4 + t_eval
        tim = {"selection_aug_s": det_shared["timings"]["selection_s"] / 2.0,
               "pinhole_ba_s": det_shared["timings"]["pinhole_ba_s"] / 2.0,
               "s3_shared_s": det_shared["timings"]["s3_shared_s"] / 2.0,
               "radial_ba_s": float(t_s4), "s4_branch_s": float(t_s4), "eval_s": float(t_eval),
               "total_s": float(det_shared["timings"]["prepare_total_s"] / 2.0 + t_s4 + t_eval),
               "det_flow_shared_s3_s": float(det_shared["timings"]["s3_shared_s"]),
               "det_flow_wall_s": float(tot_flow), "s4_per_comp_s": per_comp_s}
        rec = build_run_record_046(tag, category, label, "baseline_top2000", None, br_key, mode, det_shared,
                                   base, pipe, (states, ba_infos), tim, out_sub, ev["submission_sha256"])
        rec = finalize_run_record_046(rec, base, pipe, states, ba_infos, ev, out_sub_path)
        det_recs[br_key] = rec
    det_flow_wall = time.perf_counter() - t_det0
    log(f"  deterministic flow wall={det_flow_wall:.2f}s (shared prepare {det_shared['timings']['prepare_total_s']:.2f}s + C1 S4 {det_recs['C1_det_repro']['timings_s']['s4_branch_s']:.2f}s + B S4 {det_recs['B_det']['timings_s']['s4_branch_s']:.2f}s + evals)")
    timings["det_flow_wall_s"] = float(det_flow_wall)

    # gates / checks deterministic
    for k in ("C1_det_repro", "B_det"):
        rec = det_recs[k]
        gate = M45.check_run_gate_045(rec)
        rec["coverage"] = gate["coverage"]["per_component"]
        pcv = pair_cov_check_046(rec, pipe, base, "baseline_top2000", None)
        res["pair_coverage_checks"][k] = pcv
        log_run_046(rec, None, gate)
        res["runs"][k] = rec
        res["run_compact"][k] = M45.compact_run_045(rec, gate)
        res["run_compact"][k]["pair_coverage_ok"] = pcv["passed"]
        det_recs[k]["_gate"] = gate
        det_recs[k]["_pair_gate"] = pcv

    det_c1_check = M45.check_baseline_repro_045(det_recs["C1_det_repro"], stored_c1)
    res["baseline_c1_repro"] = det_c1_check
    bad = [k for k, v in det_c1_check["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
    log(f"  deterministic C1 reproduction passed={det_c1_check['passed']} | center_diffs={det_c1_check['checks']['center_diffs']['diffs']} | metric_diffs={det_c1_check['checks']['metric_diffs']['diffs']} | sha_equal={det_c1_check['checks']['submission_sha']['ok']} | mismatches={bad}")
    det_b_check = check_b_det_repro_046(det_recs["B_det"], stored_b, det_shared)
    res["baseline_b_repro"] = det_b_check
    badb = [k for k, v in det_b_check["checks"].items() if isinstance(v, dict) and not v.get("ok", True)]
    log(f"  deterministic B reproduction passed={det_b_check['passed']} | center_diffs={det_b_check['checks']['center_diffs']['diffs']} | metric_diffs={det_b_check['checks']['metric_diffs']['diffs']} | sha_equal={det_b_check['checks']['submission_sha']['ok']} | mismatches={badb}")
    det_s3_check = check_s3_repro_046(det_shared, stored_c1, EXPECTED_HIGH_TAIL["C1_det_repro"])
    res["s3_seed_repro"]["det"] = det_s3_check
    log(f"  deterministic S3/V2-weight/high-tail check passed={det_s3_check['passed']} (against stored C1 det & predicted high-tail sets)")

    # ---------------- 4. Multi-seed B runs (fresh S1-S3 + B S4 + eval; C1 baseline from stored verified) ----------------
    log("\n[4] Multi-seed B runs (seeds 101/202/303): fresh selection + pinhole + fresh S1-S3 verified vs stored C1 same seed, then dynamic high-tail B S4 cap4800 + eval")
    seed_B_recs = {}
    seed_s3_checks = {}
    for sd in SEEDS:
        log(f"\n===== SEED {sd} =====")
        t_sd0 = time.perf_counter()
        sh = prepare_s3_046("random_uniform_multiview_2000", sd, base, pipe)
        t_prep = sh["timings"]["prepare_total_s"]
        timings[f"seed{sd}_prepare_s3_s"] = float(t_prep)
        s3chk = check_s3_repro_046(sh, r41["runs"][f"seed_{sd}_C1"], EXPECTED_HIGH_TAIL[f"seed_{sd}"])
        seed_s3_checks[str(sd)] = s3chk
        for ck in ("comp0", "comp1"):
            cid = int(ck[-1])
            ht = sh["s3_by_comp"][cid]["ht"]
            log(f"  [seed{sd} {ck}] fresh S1-S3 nfev={[h['nfev'] for h in sh['s3_by_comp'][cid]['stages_s3']]} status={[h['status'] for h in sh['s3_by_comp'][cid]['stages_s3']]} | S3 V2 loss={sh['s3_by_comp'][cid]['wd_s3_v2']['weight_loss_fraction']*100:.4f}% | dynamic high-tail={[nm.replace('.png','') for nm in ht]} (expected {[nm.replace('.png','') for nm in EXPECTED_HIGH_TAIL[f'seed_{sd}'][cid]]}) fallback={sh['s3_by_comp'][cid]['ht_info']['fallback_used']} | S3 repro check ok={s3chk['passed']}")
        tag = f"B_seed{sd}"
        out_sub = f"EXP-046_submission_B_seed{sd}.csv"
        t_b0 = time.perf_counter()
        states, ba_infos, per_comp_s, t_s4 = solve_branch_with_kinfo_046(sh, "local_tail", base)
        te = time.perf_counter()
        out_sub_path = os.path.join(EXP_DIR, out_sub)
        ev = M39.evaluate_states_039(base, pipe["scene_map"], states,
                                     {cid: sh["pinhole"][cid]["comp"]["nodes"] for cid in sorted(sh["pinhole"])},
                                     tag, out_sub_path)
        t_eval = time.perf_counter() - te
        flow_sd = time.perf_counter() - t_sd0
        tim = {"selection_aug_s": sh["timings"]["selection_s"], "pinhole_ba_s": sh["timings"]["pinhole_ba_s"],
               "s3_shared_s": sh["timings"]["s3_shared_s"], "radial_ba_s": float(t_s4), "s4_branch_s": float(t_s4),
               "eval_s": float(t_eval), "total_s": float(flow_sd), "s4_per_comp_s": per_comp_s}
        rec = build_run_record_046(tag, "variant_B_high_tail_local_weights_multiseed",
                                   f"EXP-046 B seed={sd}: dynamic high-tail camera local 6px upper-tail weights",
                                   "random_uniform_multiview_2000", sd, f"B_seed{sd}", "local_tail", sh, base, pipe,
                                   (states, ba_infos), tim, out_sub, ev["submission_sha256"])
        rec = finalize_run_record_046(rec, base, pipe, states, ba_infos, ev, out_sub_path)
        gate = M45.check_run_gate_045(rec)
        rec["coverage"] = gate["coverage"]["per_component"]
        pcv = pair_cov_check_046(rec, pipe, base, "random_uniform_multiview_2000", sd)
        res["pair_coverage_checks"][tag] = pcv
        log_run_046(rec, None, gate)
        res["runs"][tag] = rec
        res["run_compact"][tag] = M45.compact_run_045(rec, gate)
        res["run_compact"][tag]["pair_coverage_ok"] = pcv["passed"]
        rec["_gate"] = gate
        rec["_pair_gate"] = pcv
        seed_B_recs[sd] = rec
        timings[f"run_B_seed{sd}_s"] = float(flow_sd)
        log(f"  seed{sd} flow wall={flow_sd:.2f}s (prepare {t_prep:.2f} + S4 {t_s4:.2f} + eval {t_eval:.2f})")
    res["s3_seed_repro"]["seeds"] = seed_s3_checks
    all_seed_s3_ok = bool(all(v["passed"] for v in seed_s3_checks.values()))
    log(f"\n  all seed S3/V2-weight/high-tail reproduction checks passed={all_seed_s3_ok}")

    # ---------------- 5. Per-run per-camera summaries, worst cameras, high-tail analysis ----------------
    log("\n[5] Per-run per-camera summaries, worst camera, high-tail camera errors and weight diagnostics")
    c1_tags = ["C1_v2_budget4800", "seed_101_C1", "seed_202_C1", "seed_303_C1"]
    c1_recmap = {"det": stored_c1, "101": r41["runs"]["seed_101_C1"], "202": r41["runs"]["seed_202_C1"], "303": r41["runs"]["seed_303_C1"]}
    b_recmap = {"det": res["runs"]["B_det"], "101": seed_B_recs[101], "202": seed_B_recs[202], "303": seed_B_recs[303]}
    b_keys = ["det", "101", "202", "303"]
    b_tags = ["B_det", "B_seed101", "B_seed202", "B_seed303"]

    for k in b_keys:
        rec = b_recmap[k]
        per_cam = rec["per_camera"]
        abs_items = [(nm, d["gt_abs_err_m"]) for nm, d in per_cam.items() if d["gt_abs_err_m"] is not None]
        rot_items = [(nm, d["gt_rot_err_deg"]) for nm, d in per_cam.items() if d["gt_rot_err_deg"] is not None]
        worst_abs = max(abs_items, key=lambda kv: kv[1])
        worst_rot = max(rot_items, key=lambda kv: kv[1])
        c1_rec = c1_recmap[k]
        c1_pi = c1_rec["centers_eval"]["per_image"]
        c1_abs_items = [(nm, float(v["abs"])) for nm, v in c1_pi.items() if v.get("abs") is not None]
        c1_worst_abs = max(c1_abs_items, key=lambda kv: kv[1])
        c1_rot_pi = c1_rec["rotation_eval"]["overall_per_scene_aligned"]["per_image"]
        c1_worst_rot = max([(nm, float(v)) for nm, v in c1_rot_pi.items()], key=lambda kv: kv[1])
        res["per_camera_runs"][rec["tag"]] = per_cam
        res["worst_camera_per_run"][rec["tag"]] = {
            "B_worst_abs_cam": worst_abs[0], "B_worst_abs_mm": float(worst_abs[1] * 1000.0),
            "C1_worst_abs_cam": c1_worst_abs[0], "C1_worst_abs_mm": float(c1_worst_abs[1] * 1000.0),
            "B_worst_rot_cam": worst_rot[0], "B_worst_rot_deg": float(worst_rot[1]),
            "C1_worst_rot_cam": c1_worst_rot[0], "C1_worst_rot_deg": float(c1_worst_rot[1]),
        }
        log(f"  {rec['tag']}: worst center B={worst_abs[0].replace('.png','')} {worst_abs[1]*1000:.2f}mm (C1 same seed {c1_worst_abs[0].replace('.png','')} {c1_worst_abs[1]*1000:.2f}mm) | worst rot B={worst_rot[0].replace('.png','')} {worst_rot[1]:.3f}deg (C1 {c1_worst_rot[0].replace('.png','')} {c1_worst_rot[1]:.3f}deg)")

    # High-tail analysis: deterministic group 4 cams + per-run selected sets
    det_ht_cams = sorted([nm for c in (0, 1) for nm in res["runs"]["B_det"]["high_tail"][f"comp{c}"]["high_tail_cameras"]])
    union_ht_cams = sorted(set(det_ht_cams) | set(
        nm for rr in [res["runs"]["B_det"], seed_B_recs[101], seed_B_recs[202], seed_B_recs[303]]
        for c in (0, 1) for nm in rr["high_tail"][f"comp{c}"]["high_tail_cameras"]))
    all_nodes = sorted(res["runs"]["B_det"]["per_camera"].keys())
    ht_cam_table = {}
    for nm in sorted(set(det_ht_cams) | set(union_ht_cams)):
        cid = int([c for c in (0, 1) if nm in EXPECTED_HIGH_TAIL["C1_det_repro"][c] or any(nm in EXPECTED_HIGH_TAIL[f"seed_{sd}"][c] for sd in SEEDS)][0])
        row = {"component": cid, "in_det_high_tail": bool(nm in det_ht_cams), "per_run": {}}
        for k in b_keys:
            bpc = b_recmap[k]["per_camera"][nm]
            c1_pi = c1_recmap[k]["centers_eval"]["per_image"].get(nm, {})
            c1_rot = c1_recmap[k]["rotation_eval"]["overall_per_scene_aligned"]["per_image"].get(nm)
            row["per_run"][k] = {
                "B_selected_high_tail": bool(bpc["is_high_tail_this_run"]),
                "B_v2_weight_loss_frac": bpc["s3_v2_weight_loss_frac"],
                "B_local_weight_loss_frac": bpc["s3_local_weight_loss_frac"],
                "B_gt_abs_mm": float(bpc["gt_abs_err_m"] * 1000.0) if bpc["gt_abs_err_m"] is not None else None,
                "C1_gt_abs_mm": float(c1_pi["abs"] * 1000.0) if c1_pi.get("abs") is not None else None,
                "B_gt_rel_pct": float(bpc["gt_rel_err"] * 100.0) if bpc["gt_rel_err"] is not None else None,
                "C1_gt_rel_pct": float(c1_pi["rel"] * 100.0) if c1_pi.get("rel") is not None else None,
                "B_gt_rot_deg": bpc["gt_rot_err_deg"],
                "C1_gt_rot_deg": (float(c1_rot) if c1_rot is not None else None),
                "B_minus_C1_abs_mm": (float((bpc["gt_abs_err_m"] - c1_pi["abs"]) * 1000.0)
                                      if (bpc["gt_abs_err_m"] is not None and c1_pi.get("abs") is not None) else None),
            }
        bvals = [row["per_run"][k]["B_gt_abs_mm"] for k in b_keys if row["per_run"][k]["B_gt_abs_mm"] is not None]
        cvals = [row["per_run"][k]["C1_gt_abs_mm"] for k in b_keys if row["per_run"][k]["C1_gt_abs_mm"] is not None]
        row["B_mean_gt_abs_mm_4runs"] = float(np.mean(bvals))
        row["C1_mean_gt_abs_mm_4runs"] = float(np.mean(cvals))
        row["mean_ratio_B_over_C1"] = float(np.mean(bvals) / np.mean(cvals))
        ht_cam_table[nm] = row
    res["high_tail_analysis"] = {
        "deterministic_high_tail_cameras": det_ht_cams,
        "union_predicted_high_tail_cameras": union_ht_cams,
        "per_run_high_tail_sets": {rec["tag"]: {f"comp{cid}": rec["high_tail"][f"comp{cid}"]["high_tail_cameras"] for cid in (0, 1)}
                                    for rec in [res["runs"]["B_det"], seed_B_recs[101], seed_B_recs[202], seed_B_recs[303]]},
        "per_run_fallback_used": {rec["tag"]: {f"comp{cid}": rec["high_tail"][f"comp{cid}"]["fallback_used"] for cid in (0, 1)}
                                  for rec in [res["runs"]["B_det"], seed_B_recs[101], seed_B_recs[202], seed_B_recs[303]]},
        "per_run_weight_diagnostics": {rec["tag"]: {f"comp{cid}": {
            "v2_weight_loss_fraction": rec["ba"][f"comp{cid}"].get("s3_v2_weight_loss_fraction"),
            "local_weight_loss_fraction": rec["ba"][f"comp{cid}"].get("local_weights_loss_fraction"),
            "delta_loss_fraction": (float(rec["ba"][f"comp{cid}"]["local_weights_loss_fraction"] - rec["ba"][f"comp{cid}"]["s3_v2_weight_loss_fraction"])),
            "weight_change_diag_vs_v2": rec["ba"][f"comp{cid}"].get("weight_change_diag_vs_v2"),
            "min_retained_weight_frac_image": rec["ba"][f"comp{cid}"]["reweights"][-1]["min_retained_weight_frac_image"],
            "guard_binding_images": rec["ba"][f"comp{cid}"]["reweights"][-1]["guard_binding_images"],
            "n_guard_binding_images": rec["ba"][f"comp{cid}"]["reweights"][-1]["n_guard_binding_images"],
            "track_floor_applied_tracks": rec["ba"][f"comp{cid}"]["reweights"][-1]["track_floor_applied_tracks"],
            "n_obs_over_thr": rec["ba"][f"comp{cid}"]["reweights"][-1]["n_obs_over_thr"],
            "n_obs_weight_lt_0p5": rec["ba"][f"comp{cid}"]["reweights"][-1]["n_obs_weight_lt_0p5"],
            "high_tail_diag": rec["ba"][f"comp{cid}"]["reweights"][-1].get("high_tail_diag"),
            "per_image_v2_retained_frac": {nm_: d_["retained_weight_frac"] for nm_, d_ in (rec["ba"][f"comp{cid}"].get("s3_v2_weight_diag", {}).get("per_image", {}) or {}).items()},
            "per_image_local_retained_frac": rec["ba"][f"comp{cid}"]["reweights"][-1]["per_image_retained_weight_frac"],
        } for cid in (0, 1)} for rec in [res["runs"]["B_det"], seed_B_recs[101], seed_B_recs[202], seed_B_recs[303]]},
        "high_tail_camera_table": ht_cam_table,
    }
    log("  high-tail camera table (T=selected this run; B/C1 GT abs mm):")
    for nm in sorted(ht_cam_table, key=lambda n: (ht_cam_table[n]["component"], n)):
        row = ht_cam_table[nm]
        parts = []
        for k in b_keys:
            pr = row["per_run"][k]
            parts.append(f"{k}:{'T' if pr['B_selected_high_tail'] else '-'} {pr['B_gt_abs_mm']:.2f}/{pr['C1_gt_abs_mm']:.2f} ({pr['B_minus_C1_abs_mm']:+.2f})")
        log(f"    {nm.replace('.png',''):<24} c{row['component']} | " + " | ".join(parts) + f" | 4run mean B {row['B_mean_gt_abs_mm_4runs']:.2f} vs C1 {row['C1_mean_gt_abs_mm_4runs']:.2f} (ratio {row['mean_ratio_B_over_C1']:.4f})")

    # ---------------- 6. 3-seed summary vs C1 stored 3 seeds ----------------
    log("\n[6] 3-seed summary (B seeds 101/202/303 vs C1 stored same seeds, mean±std ddof=0)")

    def _stats(vals):
        vals = [float(v) for v in vals]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "min": float(np.min(vals)),
                "max": float(np.max(vals)), "values": vals}

    B_seed_list = [seed_B_recs[sd] for sd in SEEDS]
    C1_seed_list = [r41["runs"][f"seed_{sd}_C1"] for sd in SEEDS]
    B_seed_vals = []
    C1_seed_vals = []
    for rec, c1r in zip(B_seed_list, C1_seed_list):
        ms = rec["metric_summary"]; cs = rec["centers_summary"]
        B_seed_vals.append({
            "seed": int(rec["seed"]), "tag": rec["tag"],
            "score_percent": float(ms["score_percent"]), "mAA_percent": float(ms["mAA_percent"]),
            "clusterness_percent": float(ms["clusterness_percent"]),
            "A_over_52": [int(ms["A_over_52"][0]), int(ms["A_over_52"][1])],
            "abs_median": float(cs["abs_median"]), "abs_rms": float(cs["abs_rms"]),
            "rel_median": float(cs["rel_median"]), "rel_rms": float(cs["rel_rms"]),
            "rotation_global_median_deg": float(rec["rotation_global_median_deg"]),
            "comp0_stages_nfev": [int(h["nfev"]) for h in rec["ba"]["comp0"]["stages"]],
            "comp1_stages_nfev": [int(h["nfev"]) for h in rec["ba"]["comp1"]["stages"]],
            "comp0_status": int(rec["ba"]["comp0"]["final_stage_status"]),
            "comp1_status": int(rec["ba"]["comp1"]["final_stage_status"]),
            "comp0_strict_status2_noncap": bool(rec["ba"]["comp0"]["final_stage_strict_status2_noncap"]),
            "comp1_strict_status2_noncap": bool(rec["ba"]["comp1"]["final_stage_strict_status2_noncap"]),
            "run_gate_ok": bool(rec["_gate"]["run_gate_ok"]),
        })
        o = c1r["centers_eval"]["overall"]
        C1_seed_vals.append({
            "seed": int(rec["seed"]),
            "score_percent": float(c1r["metric"]["metric_score_percent"]),
            "mAA_percent": float(c1r["metric"]["breakdown"]["mAA_percent"]),
            "clusterness_percent": float(c1r["metric"]["breakdown"]["clusterness_percent"]),
            "A_over_52": [int(c1r["metric"]["breakdown"]["numerator_hits_beyond_to_dec"]), int(c1r["metric"]["breakdown"]["mAA_denominator"])],
            "abs_median": float(o["abs_err"]["median"]), "abs_rms": float(o["abs_err_rms"]),
            "rel_median": float(o["rel_err_median"]), "rel_rms": float(o["rel_err_rms"]),
            "rotation_global_median_deg": float(c1r["rotation_global_median_deg"]),
            "comp0_stages_nfev": [int(h["nfev"]) for h in c1r["ba"]["comp0"]["stages"]],
            "comp1_stages_nfev": [int(h["nfev"]) for h in c1r["ba"]["comp1"]["stages"]],
            "comp0_status": int(c1r["ba"]["comp0"]["final_stage_status"]),
            "comp1_status": int(c1r["ba"]["comp1"]["final_stage_status"]),
        })
    keys_stats = ["score_percent", "mAA_percent", "clusterness_percent", "abs_median", "abs_rms", "rel_median",
                  "rel_rms", "rotation_global_median_deg"]
    means = {}
    for k in keys_stats:
        bv = [x[k] for x in B_seed_vals]
        cv = [x[k] for x in C1_seed_vals]
        means[k] = {"B": _stats(bv), "C1": _stats(cv), "delta_mean": float(np.mean(bv) - np.mean(cv))}
    b_hits = [x["A_over_52"][0] for x in B_seed_vals]
    c_hits = [x["A_over_52"][0] for x in C1_seed_vals]
    means["A_hits_over_52"] = {"B": _stats(b_hits), "C1": _stats(c_hits), "delta_mean": float(np.mean(b_hits) - np.mean(c_hits))}
    per_seed = {}
    for i, sd in enumerate(SEEDS):
        b = B_seed_vals[i]; c = C1_seed_vals[i]
        per_seed[str(sd)] = {
            "B": b, "C1": c,
            "delta": {"score_pp": float(b["score_percent"] - c["score_percent"]),
                      "mAA_pp": float(b["mAA_percent"] - c["mAA_percent"]),
                      "rel_rms_pp": float((b["rel_rms"] - c["rel_rms"]) * 100.0),
                      "abs_median_mm": float((b["abs_median"] - c["abs_median"]) * 1000.0),
                      "abs_rms_mm": float((b["abs_rms"] - c["abs_rms"]) * 1000.0),
                      "rel_median_pp": float((b["rel_median"] - c["rel_median"]) * 100.0),
                      "rotation_median_deg": float(b["rotation_global_median_deg"] - c["rotation_global_median_deg"])},
        }
    res["seed_summary"] = {"B_per_seed": {str(x["seed"]): x for x in B_seed_vals},
                           "C1_stored_per_seed": {str(x["seed"]): x for x in C1_seed_vals},
                           "means": means, "per_seed": per_seed}
    log("  3-seed summary (mean±std ddof=0):")
    for k in keys_stats:
        b = means[k]["B"]; c = means[k]["C1"]
        if k in ("rel_rms", "rel_median"):
            fmt = lambda v: f"{v*100:.4f}%"
        elif k in ("abs_median", "abs_rms"):
            fmt = lambda v: f"{v*1000:.4f}mm"
        else:
            fmt = lambda v: f"{v:.4f}"
        log(f"    {k:<28}: B {fmt(b['mean'])}±{fmt(b['std'])} [{fmt(b['min'])}..{fmt(b['max'])}] | C1 {fmt(c['mean'])}±{fmt(c['std'])} [{fmt(c['min'])}..{fmt(c['max'])}] | delta {means[k]['delta_mean']:+.6f}")
    for sd in SEEDS:
        d = per_seed[str(sd)]
        b = d["B"]; c = d["C1"]
        log(f"    seed{sd}: B score={b['score_percent']:.4f}% mAA={b['mAA_percent']:.4f}% relRMS={b['rel_rms']*100:.4f}% absMed={b['abs_median']*1000:.3f}mm absRMS={b['abs_rms']*1000:.3f}mm stages={b['comp0_stages_nfev']}/{b['comp1_stages_nfev']} status={b['comp0_status']}/{b['comp1_status']} gate={b['run_gate_ok']} | vs C1 same seed: dScore={d['delta']['score_pp']:+.4f}pp dmAA={d['delta']['mAA_pp']:+.4f}pp dRelRMS={d['delta']['rel_rms_pp']:+.4f}pp dAbsMed={d['delta']['abs_median_mm']:+.3f}mm")

    # ---------------- 7. Cross-seed spread (GT-free) B vs stored C1 spread ----------------
    log("\n[7] Cross-seed spread (GT-free, 4 solutions det+101/202/303 aligned per component Umeyama Sim(3) to det) B vs C1 stored")
    nodes_by_comp = {comp["component_id"]: comp["nodes"] for comp in pipe["comp_records"]}
    B_poses = [res["runs"][t]["poses_final"] for t in b_tags]
    B_ref = res["runs"]["B_det"]["poses_final"]
    B_scale = M44.scene_scales_044(B_ref, nodes_by_comp)
    spread_B, aligned_B = M44.cross_solution_spread(B_poses, B_ref, nodes_by_comp, B_scale)
    c1_tab = r44["diagnosis"]["table"]
    per_cam_spread = {}
    for nm in all_nodes:
        cid = int(spread_B[nm]["component"])
        b_sp_mm = float(spread_B[nm]["center_spread_rms_m"] * 1000.0)
        b_sp_rel = float(spread_B[nm]["center_spread_rel_rms"] * 100.0)
        b_rot = float(spread_B[nm]["rot_spread_rms_deg"])
        c_sp_mm = float(c1_tab[nm]["spread_c1_center_rms_mm"])
        c_sp_rel = float(c1_tab[nm]["spread_c1_center_rel_pct"])
        c_rot = float(c1_tab[nm]["spread_c1_rot_rms_deg"])
        b_gt = [float(b_recmap[k]["per_camera"][nm]["gt_abs_err_m"]) * 1000.0 for k in b_keys]
        c_gt = [float(c1_recmap[k]["centers_eval"]["per_image"][nm]["abs"]) * 1000.0 for k in b_keys]
        per_cam_spread[nm] = {
            "component": cid, "in_det_high_tail": bool(nm in det_ht_cams), "in_union_high_tail": bool(nm in union_ht_cams),
            "B_spread_center_rms_mm": b_sp_mm, "B_spread_center_rel_pct": b_sp_rel, "B_spread_rot_rms_deg": b_rot,
            "C1_spread_center_rms_mm": c_sp_mm, "C1_spread_center_rel_pct": c_sp_rel, "C1_spread_rot_rms_deg": c_rot,
            "spread_rel_ratio_B_over_C1": float(b_sp_rel / c_sp_rel), "spread_mm_ratio_B_over_C1": float(b_sp_mm / c_sp_mm),
            "rot_spread_ratio_B_over_C1": float(b_rot / c_rot),
            "B_mean_gt_abs_mm_4runs": float(np.mean(b_gt)), "C1_mean_gt_abs_mm_4runs": float(np.mean(c_gt)),
            "gt_abs_ratio_B_over_C1": float(np.mean(b_gt) / np.mean(c_gt)),
            "B_gt_abs_per_run_mm": {t: float(b_recmap[k]["per_camera"][nm]["gt_abs_err_m"]) * 1000.0 for k, t in zip(b_keys, b_tags)},
            "C1_gt_abs_per_run_mm": {t: float(c1_recmap[k]["centers_eval"]["per_image"][nm]["abs"]) * 1000.0 for k, t in zip(b_keys, c1_tags)},
        }

    def _agg_spread(names):
        return {
            "n_cameras": len(names), "cameras": names,
            "B_mean_spread_rel_pct": float(np.mean([per_cam_spread[nm]["B_spread_center_rel_pct"] for nm in names])),
            "C1_mean_spread_rel_pct": float(np.mean([per_cam_spread[nm]["C1_spread_center_rel_pct"] for nm in names])),
            "B_mean_spread_center_rms_mm": float(np.mean([per_cam_spread[nm]["B_spread_center_rms_mm"] for nm in names])),
            "C1_mean_spread_center_rms_mm": float(np.mean([per_cam_spread[nm]["C1_spread_center_rms_mm"] for nm in names])),
            "B_mean_spread_rot_deg": float(np.mean([per_cam_spread[nm]["B_spread_rot_rms_deg"] for nm in names])),
            "C1_mean_spread_rot_deg": float(np.mean([per_cam_spread[nm]["C1_spread_rot_rms_deg"] for nm in names])),
            "B_mean_gt_abs_mm": float(np.mean([per_cam_spread[nm]["B_mean_gt_abs_mm_4runs"] for nm in names])),
            "C1_mean_gt_abs_mm": float(np.mean([per_cam_spread[nm]["C1_mean_gt_abs_mm_4runs"] for nm in names])),
        }

    groups = {
        "all_cameras": all_nodes,
        "det_high_tail_4": det_ht_cams,
        "non_det_high_tail_15": [nm for nm in all_nodes if nm not in det_ht_cams],
        "union_high_tail_8": union_ht_cams,
    }
    agg = {}
    for gname, names in groups.items():
        a = _agg_spread(names)
        a["spread_rel_ratio_B_over_C1"] = float(a["B_mean_spread_rel_pct"] / a["C1_mean_spread_rel_pct"])
        a["spread_rel_reduction_pct"] = float(100.0 * (1.0 - a["spread_rel_ratio_B_over_C1"]))
        a["gt_abs_ratio_B_over_C1"] = float(a["B_mean_gt_abs_mm"] / a["C1_mean_gt_abs_mm"])
        a["gt_abs_reduction_pct"] = float(100.0 * (1.0 - a["gt_abs_ratio_B_over_C1"]))
        agg[gname] = a
    res["spread"] = {
        "per_camera": per_cam_spread, "groups": agg,
        "B_scene_scales": {str(k): float(v) for k, v in B_scale.items()},
        "C1_reference_source": "EXP-044_results.json diagnosis.table spread_c1_* (det_IRLS IRLS1 + seeds 101/202/303, exact C1 reproduction)",
        "note": "Spread computed by EXP-044 cross_solution_spread (GT-free): 4 B solutions (det + seeds 101/202/303) aligned per component to B det via Umeyama Sim(3); relative to det scene RMS radius. GT abs errors are eval-only labels averaged over the 4 runs.",
    }
    for gname in groups:
        a = agg[gname]
        log(f"  GROUP {gname} ({a['n_cameras']} cams): spread_rel B {a['B_mean_spread_rel_pct']:.4f}% vs C1 {a['C1_mean_spread_rel_pct']:.4f}% (ratio {a['spread_rel_ratio_B_over_C1']:.3f}, {a['spread_rel_reduction_pct']:+.2f}%) | spread_mm {a['B_mean_spread_center_rms_mm']:.3f} vs {a['C1_mean_spread_center_rms_mm']:.3f} | rot {a['B_mean_spread_rot_deg']:.4f} vs {a['C1_mean_spread_rot_deg']:.4f} deg | GT abs {a['B_mean_gt_abs_mm']:.2f} vs {a['C1_mean_gt_abs_mm']:.2f} mm (ratio {a['gt_abs_ratio_B_over_C1']:.3f}, {a['gt_abs_reduction_pct']:+.2f}%)")

    # ---------------- 8. Criteria / verdict ----------------
    log("\n[8] Pre-registered criteria / verdict")
    all_jac_ok = True
    for rec in [det_recs["C1_det_repro"], det_recs["B_det"]] + B_seed_list:
        for ck in ("comp0", "comp1"):
            jac = rec["ba"][ck].get("jacobian_checks") or []
            all_jac_ok = all_jac_ok and bool(jac and all(j.get("passed") for j in jac))
    base_c1_gate = det_recs["C1_det_repro"]["_gate"]
    base_b_gate = det_recs["B_det"]["_gate"]
    all_B_gates = [res["runs"][t]["_gate"] for t in b_tags]
    all_B_pair = [res["pair_coverage_checks"][t]["passed"] for t in b_tags]
    gate_all = bool(all(g["run_gate_ok"] for g in all_B_gates) and all(all_B_pair))
    sanity_repro_ok = bool(static_ok and flow_repro_ok and all_sel_ok and all_jac_ok
                           and det_c1_check["passed"] and base_c1_gate["run_gate_ok"]
                           and det_b_check["passed"] and base_b_gate["run_gate_ok"]
                           and det_s3_check["passed"] and all_seed_s3_ok)
    det_b = res["runs"]["B_det"]
    det_c = res["run_compact"]["B_det"]
    det_metric_flat = bool(abs(det_c["score_percent"] - C1_DET_REF["score_percent"]) <= 1e-9
                           and abs(det_c["mAA_percent"] - C1_DET_REF["mAA_percent"]) <= 1e-9)
    det_nl = bool(det_c["score_percent"] >= C1_DET_REF["score_percent"] - 1e-12
                  and det_c["mAA_percent"] >= C1_DET_REF["mAA_percent"] - 1e-12
                  and det_c["rel_rms"] <= B_DET_STORED_REF["rel_rms"] + 1e-12)
    det_rel_improved_vs_c1 = bool(det_c["rel_rms"] < C1_DET_REF["rel_rms"] - 1e-12)
    step_pp = 100.0 / 52.0  # 1 Horn beyond hit = 1.9230769230769231 pp
    ms = means
    mean_score_b = ms["score_percent"]["B"]["mean"]; mean_maa_b = ms["mAA_percent"]["B"]["mean"]
    mean_rel_b = ms["rel_rms"]["B"]["mean"]; mean_abs_b = ms["abs_rms"]["B"]["mean"]
    c1_ms = C1_3SEED_REF
    mean_score_gt = bool(mean_score_b > c1_ms["score_percent_mean"] + 1e-9)
    mean_maa_gt = bool(mean_maa_b > c1_ms["mAA_percent_mean"] + 1e-9)
    mean_rel_le = bool(mean_rel_b <= c1_ms["rel_rms_mean"] + 1e-12)
    mean_abs_le = bool(mean_abs_b <= c1_ms["abs_rms_mean"] + 1e-12)
    per_seed_notably_lower = {}
    any_notably_lower = False
    any_seed_collapse = False
    for sd in SEEDS:
        d = per_seed[str(sd)]["delta"]
        nl = bool(d["score_pp"] < -step_pp - 1e-9 or d["mAA_pp"] < -step_pp - 1e-9)
        coll = bool(d["score_pp"] < -2.0 * step_pp - 1e-9 or d["mAA_pp"] < -2.0 * step_pp - 1e-9)
        per_seed_notably_lower[str(sd)] = {"delta_score_pp": d["score_pp"], "delta_mAA_pp": d["mAA_pp"],
                                           "notably_lower_than_C1_same_seed": nl, "collapse_2hits": coll}
        any_notably_lower = any_notably_lower or nl
        any_seed_collapse = any_seed_collapse or coll
    no_seed_notably_lower = not any_notably_lower
    strong_positive = bool(sanity_repro_ok and gate_all and det_nl and no_seed_notably_lower
                           and mean_score_gt and mean_maa_gt and mean_rel_le and mean_abs_le)
    deterioration_both = bool(((mean_score_b < c1_ms["score_percent_mean"] - 1e-9) or (mean_maa_b < c1_ms["mAA_percent_mean"] - 1e-9))
                              and ((mean_rel_b > c1_ms["rel_rms_mean"] + 1e-12) or (mean_abs_b > c1_ms["abs_rms_mean"] + 1e-12)))
    negative = bool((not sanity_repro_ok) or (not gate_all) or any_seed_collapse or deterioration_both)
    partial_positive = bool(sanity_repro_ok and gate_all and det_nl and det_metric_flat and det_rel_improved_vs_c1
                             and not strong_positive and not negative)
    if strong_positive:
        verdict = "strong_positive"; classification = "strong_positive"
    elif negative:
        verdict = "negative"; classification = "negative"
    elif partial_positive:
        verdict = "partial_positive"; classification = "partial_positive"
    else:
        verdict = "negative"; classification = "negative"
    criteria = {
        "static_sanity_passed": bool(static_ok),
        "flow_reproduction_ok": bool(flow_repro_ok),
        "selection_reproduction_all_ok": bool(all_sel_ok),
        "all_runs_all_stage_jacobian_fd_passed": bool(all_jac_ok),
        "det_c1_repro_passed": bool(det_c1_check["passed"]),
        "det_c1_run_gate_ok": bool(base_c1_gate["run_gate_ok"]),
        "det_b_repro_passed": bool(det_b_check["passed"]),
        "det_b_run_gate_ok": bool(base_b_gate["run_gate_ok"]),
        "det_s3_repro_passed": bool(det_s3_check["passed"]),
        "seed_s3_repro_passed": bool(all_seed_s3_ok),
        "sanity_deterministic_repro_passed": bool(sanity_repro_ok),
        "B_run_gate_each": {t: {"run_gate_ok": bool(g["run_gate_ok"]), "pair_coverage_ok": bool(p),
                                "coverage_reasons": g["coverage"]["reasons"]}
                            for t, g, p in zip(b_tags, all_B_gates, all_B_pair)},
        "run_gate_all_ok": bool(gate_all),
        "convergence_coverage_success": bool(gate_all),
        "det_metric_flat_vs_C1": bool(det_metric_flat),
        "det_metric_noninferior_and_relRMS_le_0.8623": bool(det_nl),
        "det_relRMS_improved_vs_C1": bool(det_rel_improved_vs_c1),
        "mean_score_B": mean_score_b, "mean_score_C1": c1_ms["score_percent_mean"],
        "mean_mAA_B": mean_maa_b, "mean_mAA_C1": c1_ms["mAA_percent_mean"],
        "mean_relRMS_B": mean_rel_b, "mean_relRMS_C1": c1_ms["rel_rms_mean"],
        "mean_absRMS_B": mean_abs_b, "mean_absRMS_C1": c1_ms["abs_rms_mean"],
        "mean_score_strictly_gt_C1": bool(mean_score_gt),
        "mean_mAA_strictly_gt_C1": bool(mean_maa_gt),
        "mean_relRMS_le_C1": bool(mean_rel_le),
        "mean_absRMS_le_C1": bool(mean_abs_le),
        "per_seed_notably_lower": per_seed_notably_lower,
        "no_seed_notably_lower_than_C1_same_seed": bool(no_seed_notably_lower),
        "any_seed_collapse_2hits": bool(any_seed_collapse),
        "deterioration_both_metric_and_center": bool(deterioration_both),
        "strong_positive": bool(strong_positive),
        "partial_positive": bool(partial_positive),
        "negative": bool(negative),
        "overall_verdict": verdict, "classification": classification,
        "high_tail_sets_dynamic_matched_predictions": bool(all(v["passed"] for v in res["s3_seed_repro"]["seeds"].values()) and det_s3_check["passed"]),
        "no_posthoc_tuning": True,
    }
    res["criteria"] = criteria
    log(f"  sanity/repro: static={static_ok} flow_repro={flow_repro_ok} sel_repro={all_sel_ok} all_jac={all_jac_ok} det_C1_repro={det_c1_check['passed']} det_B_repro={det_b_check['passed']} s3_det={det_s3_check['passed']} s3_seeds={all_seed_s3_ok} -> sanity_deterministic_repro={sanity_repro_ok}")
    log(f"  B run gates: " + "; ".join(f"{t}:gate={g['run_gate_ok']},pair={p}" for t, g, p in zip(b_tags, all_B_gates, all_B_pair)) + f" -> run_gate_all={gate_all}")
    log(f"  det B: score {det_c['score_percent']:.4f}% (C1 {C1_DET_REF['score_percent']:.4f}%) mAA {det_c['mAA_percent']:.4f}% (C1 {C1_DET_REF['mAA_percent']:.4f}%) relRMS {det_c['rel_rms']*100:.4f}% (stored B 0.8623%, C1 0.8717%) -> flat={det_metric_flat} noninferior+relRMS_le={det_nl}")
    log(f"  3-seed means B: score {mean_score_b:.4f}% (C1 {c1_ms['score_percent_mean']:.4f}%, >: {mean_score_gt}) | mAA {mean_maa_b:.4f}% (C1 {c1_ms['mAA_percent_mean']:.4f}%, >: {mean_maa_gt}) | relRMS {mean_rel_b*100:.4f}% (C1 {c1_ms['rel_rms_mean']*100:.4f}%, <=: {mean_rel_le}) | absRMS {mean_abs_b*1000:.4f}mm (C1 {c1_ms['abs_rms_mean']*1000:.4f}mm, <=: {mean_abs_le})")
    log(f"  per-seed notably lower: " + "; ".join(f"seed{sd}:dScore={v['delta_score_pp']:+.4f}pp dmAA={v['delta_mAA_pp']:+.4f}pp nl={v['notably_lower_than_C1_same_seed']} collapse={v['collapse_2hits']}" for sd, v in per_seed_notably_lower.items()) + f" -> no_seed_notably_lower={no_seed_notably_lower}")
    log(f"  deterioration_both={deterioration_both} any_seed_collapse={any_seed_collapse}")
    log(f"  VERDICT: strong_positive={strong_positive} partial_positive={partial_positive} negative={negative} -> overall_verdict={verdict} classification={classification}")

    res["comparisons"] = {
        "EXP-041_C1_det_ref": C1_DET_REF, "EXP-045_B_det_stored_ref": B_DET_STORED_REF,
        "EXP-041_C1_3seed_ref": C1_3SEED_REF,
        "EXP-038_same_seed_3seed_ref": {"score_percent_mean": 54.8031, "mAA_percent_mean": 37.8205, "rel_rms_mean": 0.007969},
        "EXP-038_4seed_ref": EXP038_4SEED_REF, "EXP-040_V3_3seed_ref": EXP040_V3_3SEED_REF,
        "EXP-045_A_3seed_ref": EXP045_A_3SEED_REF,
        "COLMAP_pinhole": COLMAP_PINHOLE_REF, "COLMAP_simple_radial": COLMAP_RADIAL_REF,
        "B_det_gap_to_colmap_radial_pp": [float(COLMAP_RADIAL_REF["score_percent"] - det_c["score_percent"]),
                                          float(COLMAP_RADIAL_REF["mAA_percent"] - det_c["mAA_percent"])],
        "B_3seed_mean_gap_to_colmap_radial_pp": [float(COLMAP_RADIAL_REF["score_percent"] - mean_score_b),
                                                 float(COLMAP_RADIAL_REF["mAA_percent"] - mean_maa_b)],
    }

    # ---------------- 9. summary CSV ----------------
    csv_records = []
    for t in ["C1_det_repro", "B_det", "B_seed101", "B_seed202", "B_seed303"]:
        csv_records.append((res["runs"][t], res["runs"][t]["_gate"], res["pair_coverage_checks"][t]["passed"]))
    write_summary_csv_046(OUT_SUMMARY_CSV, csv_records)
    res["summary_csv"] = os.path.basename(OUT_SUMMARY_CSV)
    log(f"\n[9] Summary CSV written: {os.path.basename(OUT_SUMMARY_CSV)}")

    # ---------------- 10. cleanup / integrity / resources ----------------
    t_clean0 = time.perf_counter()
    cleanup = {"tmp_root": "work/experiments/EXP-046_tmp", "removed_files": [], "removed_bytes": 0, "tmp_dir_removed": False}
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
    res["integrity"] = {
        "base_targets": base_targets, "extra_readonly_targets": extra_rel,
        "snapshot_compare": integrity,
        "note": "Protected source/data/learning files (including EXPERIMENT_LOG.md, untouched by script) and EXP-033..045 artifacts are read-only checks; EXP-046 files are excluded (log appended after script by session).",
    }
    timings["total_script_s"] = float(time.perf_counter() - t_script0)
    sampler.stop()
    cpu_t1 = psutil.Process().cpu_times() if psutil is not None else cpu_t0
    res_summary = E33.resource_summary(sampler, cpu_t0, cpu_t1, timings["total_script_s"]) if cpu_t0 is not None else {"wall_s": timings["total_script_s"]}
    res["resources"] = res_summary
    res["meta"]["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res["meta"]["script_sha256_at_end"] = sha256_file(SCRIPT_PATH)
    res["ok"] = True

    log("\n[10] Resources / cleanup / integrity")
    log(f"  total wall={timings['total_script_s']:.2f}s; timings: " + ", ".join(f"{k}={v:.3f}s" for k, v in timings.items() if k != "total_script_s"))
    log(f"  resources: {json.dumps(M37.sanitize(res_summary))}")
    log(f"  cleanup: removed {len(cleanup['removed_files'])} files, {cleanup['removed_bytes']} bytes, tmp_root_removed={cleanup['tmp_dir_removed']}")
    log(f"  integrity: files before={integrity['n_files_before']} after={integrity['n_files_after']} all_unchanged={integrity['all_unchanged']} added={integrity['added'][:5]} removed={integrity['removed'][:5]} changed={integrity['changed'][:5]}")
    log("\n[11] Done. Results JSON: work/experiments/EXP-046_results.json")

    # Strip internal gate handles before serializing
    for t in ["C1_det_repro", "B_det", "B_seed101", "B_seed202", "B_seed303"]:
        res["runs"][t].pop("_gate", None)
        res["runs"][t].pop("_pair_gate", None)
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
