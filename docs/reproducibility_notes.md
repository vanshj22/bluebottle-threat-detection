# Reproducibility Notes, Methodological Audit & Roadmap

This document transparently records the exact relationship between the original UNSW DATA5925 capstone notebooks/thesis (Nov 2025) and the cleaned, modular `src/` package in this portfolio repository.

---

## 1. Exact Accounting of Data & Experiments

- **Raw environmental grids:** `5,479` daily 6-channel spatial grids per region (`2010-01-01` to `2024-12-31`, `10,958` region-days total; `15×15` Gold Coast with 183 ocean pixels, `13×13` Sydney–Newcastle with 118 ocean pixels).
- **Raw beach sting observations:** `2,618` patrolled days (`1,821` Sydney + `797` Gold Coast). Summing `5,479 + 2,618 = 8,097` raw records.
- **Date-aligned labeled samples:** `2,402` daily records (`1,658` Sydney + `744` Gold Coast), yielding `2,390–2,398` valid sequences for 5–12 day lookback windows.
- **Lookback vs. lead-time definition:** Each sample takes `N ∈ {5, 7, 10, 12}` consecutive days of environmental grids ending on the labeled sting day (`horizon = 0`). True multi-day-ahead operational forecasting (`horizon > 0` using numerical weather/ocean forecast products rather than historical reanalysis) is listed under Future Work.
- **216-configuration grid:** `2 regions × 3 seasonal subsets × 4 windows × 3 imbalance methods × 3 3D-CNN architectures = 216` runs (all enumerated in [`results/experiment_manifest.csv`](../results/experiment_manifest.csv)), evaluated alongside parallel capstone ConvLSTM and 2D CNN + Temporal Transformer benchmarks.

---

## 2. Exact Parameter Counts vs. Capstone Docstrings

| Architecture | Exact Trainable Params | Note |
| :--- | :---: | :--- |
| `Simple3DCNN` | **15,953** | Original notebook docstring estimated `~50k` |
| `Separable3DCNN` | **44,177** | Original notebook docstring estimated `~120k` |
| `C3D_Lite` | **56,737** | Original notebook docstring estimated `~150k` |
| `ConvLSTM` | **147,745** | Verified from Keras `model.summary()` log (`≤150k`) |
| `2D CNN + Temporal Transformer` | **444,801** | Computed from PyTorch layers (`d_model=128, L=2, H=4, in_ch=12`) |

---

## 3. Engineering Improvements Made During Portfolio Refactoring (`src/`)

1. **Leakage-free normalization (`src/preprocessing.py`):** The original 3D CNN notebooks normalized per-channel ocean pixels across the full dataset prior to splitting. `OceanChannelNormalizer` now fits channel means/stds **strictly on training-split ocean pixels** (`np.isfinite`) and transforms validation/test sets using training statistics.
2. **Removed per-epoch test-set callback (`src/run_experiments.py`):** The original notebooks logged test metrics after every epoch for plotting. The refactored pipeline evaluates `X_test` **once** after training finishes.
3. **Configurable L2 & Early Stopping (`configs/experiments_3dcnn.yaml`):** Early baseline notebooks (`2d_cnn.ipynb`, `3d_cnn.ipynb`) used `l2(0.005)` and `EarlyStopping(patience=30)`, whereas the final 216-config notebooks used BatchNorm + Dropout + `ReduceLROnPlateau` (`USE_EARLY_STOPPING = False`). Both are now exposed cleanly as YAML config flags.
4. **Validation F2-score threshold tuning (`src/evaluate.py`):** Added `tune_threshold_fbeta(beta=2.0)` to select decision thresholds explicitly prioritizing False Negative reduction on validation data.
5. **Removed deprecated `tensorflow-addons` dependency (`src/imbalance.py`):** Replaced `tfa.losses.SigmoidFocalCrossEntropy` with a native TensorFlow Keras focal loss implementation.
6. **Excluded early prototype draft:** An early PyTorch Transformer draft notebook had swapped Gold Coast/Sydney CSV paths and a column-casing bug; it is excluded here in favor of the verified final capstone Transformer benchmark results.

---

## 4. Metric-Averaging Footnote

- **3D CNN** and **2D CNN + Temporal Transformer** tables report **binary positive-class** Precision, Recall, and F1.
- **ConvLSTM** thesis tables (Chapter 5, Section 5.4) report **weighted-average** Precision, Recall, and F1 across both classes. All charts and tables in this repository explicitly annotate this distinction.

---

## 5. Next Steps for Operational Deployment

1. **True lead-time forecasting (`horizon = 1..3 days`)** using live BOM/CMEMS ocean-atmosphere forecast feeds rather than retrospective reanalysis.
2. **Domain adaptation / multi-region fine-tuning** (e.g., region embeddings + wave-height/swell channels) to close the cross-region recall gap (`13.9%` → operational target `>75%`).
3. **Explainability:** 3D Grad-CAM / temporal attention saliency maps to verify models focus on physically meaningful onshore wind and East Australian Current corridors.
