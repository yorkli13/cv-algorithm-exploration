# Data

Raw Kaggle data (images, train labels, thresholds) is not committed to this repository.

Expected local layout used by the experiment scripts:

```text
data/
├── raw/train/ETs/
├── raw/train/stairs/
├── raw/train/amy_gardens/
├── train_labels.csv
└── train_thresholds.csv
```

The ETs and stairs datasets are the local validation sets used in the reports. To reproduce, obtain the data through the Kaggle page of **Image Matching Challenge 2025 Ongoing** and place it under this directory. Generated feature/matching caches belong under `work/featureout/` (also ignored by Git) and can be created with `run_local.py`.
