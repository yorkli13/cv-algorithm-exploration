# Experiment 01 — IMC2025: Self-implemented Global SfM + SIMPLE_RADIAL BA

**Status:** completed (2026-12-29)  
**Dataset:** Image Matching Challenge 2025 Ongoing — local ETs validation; Kaggle hidden-test submission for camera-model validation.

## 1. Goal

Build the full Global Structure-from-Motion chain from scratch, verify each geometric/optimization component, and study where and why it succeeds or fails relative to COLMAP. The project is a learning-oriented algorithm study, not a leaderboard-optimization project.

## 2. Final results

### Local ETs benchmark (official `third_party/metric.py`)

| Configuration | score / mAA / clusterness | absRMS | relRMS | rotMed |
|---|---:|---:|---:|---:|
| COLMAP pinhole (historical) | 42.42 / 26.92 / 100 | — | — | — |
| COLMAP simple-radial (historical fixed DB) | 61.94 / 44.87 / 100 | — | — | — |
| COLMAP simple-radial fresh 3 attempts | 60.62 ± 3.58 / 43.59 ± 3.63 / 100 | — | 0.8416% | 0.1508° |
| Self Global SfM — EXP-037 staged radial BA | 51.43 / 34.62 / 100 | 39.12 mm | 0.9416% | — |
| Self Global SfM — EXP-041 C1 baseline (deterministic) | 57.53 / 40.38 / 100 | 36.09 mm | 0.8717% | — |
| **Self Global SfM — EXP-048/049 SBW-2000 (deterministic)** | **57.53 / 40.38 / 100** | **35.67 mm** | **0.8610%** | **0.3282°** |
| **SBW-2000 — 5-seed mean ± std (101/202/303/404/505)** | **55.05 ± 3.89 / 38.08 ± 3.73 / 100** | **32.68 mm** | **0.7938 ± 0.0441%** | **0.3554°** |

Final main method: **SBW-2000** (EXP-048/049). It is the selected main candidate: 5/5 seeds improved relRMS/absRMS over the C1 baseline and no seed suffered a ≥2-hit collapse.

### Kaggle validation

Single-variable camera-model check on the proven baseline notebook:

- `yorkli13/imc25-gpu-radial` v1
- Change: `import_into_colmap` camera model `simple-pinhole` → `simple-radial`
- Public LB: **27.20059 → 30.44300 (+3.24241)**
- Submission REF: `60601433` (STATUS COMPLETE)
- Detailed record: `work/kaggle_radial_submission_result.json`

## 3. Algorithm pipeline

```text
ALIKED features + LightGlue matches (DINOv2 shortlist for larger collections)
        ↓
Essential matrix (5-point RANSAC) + recoverPose cheirality
        ↓
Rotation Averaging (SO(3), robust soft_l1 edge residuals)
        ↓
Translation Averaging (linear spectral init + nonlinear robust refinement)
        ↓
Conflict-aware multi-view feature tracks
        ↓
DLT triangulation (positive depth, parallax/RMS gates)
        ↓
Staged SIMPLE_RADIAL Bundle Adjustment
        ↓
Support-Balanced Weighting (SBW-2000)
```

### Key modelling details

- **SIMPLE_RADIAL projection**:
  `x=X/Z, y=Y/Z, r²=x²+y², d=1+k r², u=f x d+cx, v=f y d+cy`
- **Parameterization**: per-image focal scale and radial term are reparameterized with a linear radial basis and centered `r²`, reducing `f`–`k` Jacobian collinearity; analytic sparse Jacobian validated by finite differences.
- **Staged optimization**: S1 intrinsics → S2 pose/points → S3 joint → S4 weighted joint with V2 soft tail weighting (`r > 8px`) and SBW.
- **SBW-2000**:
  after S3, compute base V2 weights `w_ij`, per-camera total effective weight `W_i = Σ_j w_ij`, median `n_ref`, then
  `α_i = clip(sqrt(n_ref / W_i), 0.5, 2.0)` and S4 weight `w'_ij = α_i w_ij`; no tracks/observations removed.

## 4. Key findings and boundaries

1. **Staged `f+k` radial BA works** (EXP-037): moving from pinhole BA 34.92/21.15 to staged radial BA 51.43/34.62, centered/scaled parameterization resolves convergence and conditioning.
2. **Convergence diagnosis** (EXP-041): the remaining weighted-BA cap was a slow flat-valley tail, not divergence; extending S4 budget 2400→4800 gave strict `status=2` convergence.
3. **Support-balanced weighting is the strongest stable gain** (EXP-048/049): 5-seed mean **55.05/38.08**, relRMS **0.7938%**, 5/5 seed improvement, no ≥2-hit collapse.
4. **Discrete Horn metric is noisy at ±1 hit** (EXP-047/051): small pose changes can switch the RANSAC Horn triplet and cross discrete thresholds; continuous camera-center/rotation errors plus multi-seed paired comparisons are needed.
5. **Useful negative/partial boundaries**:
   - Coverage-only stratified sampling (EXP-042) hurt because total observations dropped.
   - 4px residual clipping improved continuous geometry and spread but caused seed collapse / rare-pair coverage loss; pair-coverage guard fixed the latter but metric gains remained unstable (EXP-053–055).
   - Expanding tracks to 3000/component dramatically lowered spread (19/19 cameras) but triggered seed101 collapse (EXP-052).
   - Consensus initialization and radial-K reinitialization revealed a rotation/center multi-basin trade-off (EXP-056–058); Radial-K reached rotMed 0.1559°, close to COLMAP 0.1508°, but lost center/metric.
6. **Mechanism closure** (EXP-059): Schur-complement analysis showed strong center–rotation–intrinsics coupling and concentrated weak modes in low-support cameras; fixed-rotation and unfreezing probes found a lower-cost solution with good rotation/continuous center (relRMS 0.8440%, rotMed 0.1682°) but lower Horn metric, clarifying the objective–metric mismatch.

## 5. Directory map

```text
experiments/imc2025-global-sfm/
├── README.md                    # this file
├── docs/competition_overview.md # original competition/task overview
├── run_local.py                 # local COLMAP pipeline with cache/camera-model options
├── run_tiling.py                # historical tiling utility
├── tools/                       # environment wrapper / Kaggle submission helpers
├── third_party/                 # metric.py, h5_to_db.py, database.py, references
├── kernels/                     # Kaggle notebook sources (radial best + baseline/history)
├── reports/                     # project progress + high-score notes
├── learning/                    # experiment log, progress, glossary, notes
└── work/
    ├── experiments/             # curated reports/code/results of EXP-012–059
    └── kaggle_radial_*          # submission record and monitor log
```

### Where to start reading

- `work/experiments/EXP-037_report.md` — staged radial BA and conditioning
- `work/experiments/EXP-041_report.md` — convergence diagnosis + C1 baseline
- `work/experiments/EXP-048_report.md` / `EXP-049_report.md` — SBW main method + holdout validation
- `work/experiments/EXP-051_report.md` — self-implemented vs COLMAP gap analysis
- `work/experiments/EXP-059_report.md` — Schur/uncertainty + rotation–center decoupling closure
- `learning/experiments/EXPERIMENT_LOG.md` — complete experiment log and negative-boundary summaries

Not every historical experiment keeps raw outputs: `EXP-042`, `EXP-050`, `EXP-052`–`EXP-055` keep only their reports; core code/results for the main chain and mechanism closure are retained.

## 6. Reproduction notes

- **Environment used locally:** Python 3.10, PyTorch, Kornia, pycolmap 3.11.1, LightGlue, h5py, OpenCV, SciPy, NumPy, Pandas, Pillow.
- **CPU-only experiment scripts** (`work/experiments/EXP-033…059`) expect the original local directory layout:
  - competition data under `data/` (not committed);
  - feature/match caches under `work/featureout/ETs/` generated by `run_local.py` (not committed).
- **COLMAP baseline runner:** `run_local.py` supports optional `--cache-dir`, `--camera-model {simple-pinhole,simple-radial}`, and `--single-camera`.
- **Kaggle notebooks:** sources are under `kernels/`; they rely on Kaggle input datasets/models declared in each `kernel-metadata.json` (no internet during runs).
- All experiment scripts were run locally with CPU 4 threads (`OMP/MKL_NUM_THREADS=4`, `cv2.setNumThreads(4)`); GPU was only used for local feature extraction/matching via existing `run_local.py` options, with pacing to keep utilization low.
- Ground-truth labels and thresholds were used **only** for evaluation and diagnostics; optimization, weighting, initialization and stopping were GT-free.

## 7. What is intentionally omitted / future work

- Raw competition images, labels/thresholds, feature caches, and COLMAP databases are omitted from Git due to size/licensing; only the code and curated results are included.
- The self-implemented SBW pipeline is not yet packaged into the Kaggle test-set inference kernel; only the validated `simple-radial` camera-model change was submitted on Kaggle.
- Optional future extensions (not required for this experiment): self-implemented Schur-complement LM BA solver, incremental PnP/local-BA SfM, and packaging SBW as a hidden-test inference pipeline.
