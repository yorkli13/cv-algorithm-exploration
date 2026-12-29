# CV Algorithm Exploration

A personal repository for reproducible computer-vision and 3D-vision algorithm studies.  
The focus is on **understanding the principles, implementing the algorithms from scratch, and recording both positive results and failure boundaries** — not on leaderboard chasing.

## Experiments

| # | Experiment | Status | Entry |
|---|---|---|---|
| 01 | **IMC2025: self-implemented Global SfM + SIMPLE_RADIAL BA** | Completed | [`experiments/imc2025-global-sfm`](experiments/imc2025-global-sfm/) |

## Experiment 01 at a glance

**Task:** reconstruct camera poses from unordered image collections (Image Matching Challenge 2025 Ongoing, ETs local validation + Kaggle hidden-test sanity check).

### Self-implemented pipeline

```text
ALIKED + LightGlue matches
→ Essential / recoverPose relative pose
→ Rotation Averaging
→ Translation Averaging
→ conflict-aware multi-view tracks + DLT triangulation
→ staged SIMPLE_RADIAL BA (f+k sqc parameterization)
→ Support-Balanced Weighting (SBW-2000)
```

### Main local result (ETs)

| Method | score / mAA / clusterness | relRMS | rotMed |
|---|---:|---:|---:|
| COLMAP pinhole reference | 42.42 / 26.92 / 100 | — | — |
| COLMAP simple-radial reference | 61.94 / 44.87 / 100 | — | — |
| Self Global SfM — C1 baseline (deterministic) | 57.53 / 40.38 / 100 | 0.8717% | — |
| **Self Global SfM — SBW-2000 (deterministic)** | **57.53 / 40.38 / 100** | **0.8610%** | 0.3282° |
| **SBW-2000, 5 seeds mean ± std** | **55.05 ± 3.89 / 38.08 ± 3.73 / 100** | **0.7938 ± 0.0441%** | 0.3554° |

- SBW-2000 improved 5/5 seed relRMS/absRMS over C1 with no ≥2-hit collapse.
- A fresh 3-attempt COLMAP simple-radial comparison averaged 60.62 / 43.59 / 100 with large branch variance (49.28–63.16); detailed continuous-geometry and Horn-boundary analysis is in `EXP-051`.
- The study also documents why later variants (4px residual clipping, larger track budgets, multi-seed consensus, radial-K reinitialization) produced useful geometric gains but did not stably improve the discrete Horn metric.

### Kaggle validation

A single-variable camera-model change on the proven baseline kernel:

- `simple-pinhole` → `simple-radial`
- Kernel: `yorkli13/imc25-gpu-radial` v1
- Submission REF `60601433`
- Public LB: **27.20059 → 30.44300 (+3.24241)**

The self-implemented SBW pipeline itself is kept as a local algorithm prototype and is **not** packaged as the Kaggle inference kernel.

## Repository layout

```text
cv-algorithm-exploration/
├── README.md
├── .gitignore
└── experiments/
    └── imc2025-global-sfm/
        ├── README.md                 # full experiment summary, results, reproduction
        ├── docs/                     # competition overview
        ├── learning/                 # notes, experiment log, learning progress
        ├── reports/                  # project progress + related-work notes
        ├── tools/                    # local runner/environment helpers
        ├── third_party/              # metric / COLMAP DB helpers and reference files
        ├── kernels/                  # Kaggle notebook sources (baseline + radial best)
        └── work/
            ├── experiments/          # curated experiment reports, core code/results
            └── kaggle_radial_*       # Kaggle submission record/log
```

## Data and generated files

Raw competition images, labels/thresholds, feature caches and COLMAP databases are **not committed** (size and data-license reasons). See the experiment README for the expected local layout and how to regenerate caches with `run_local.py` / the experiment scripts.
