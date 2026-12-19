# Bluebottle Spatiotemporal Threat Detection System

[![Origin](https://img.shields.io/badge/Origin-University%20Capstone%20%E2%80%94%20UNSW%20Sydney%20(DATA5925)-0F2942?style=flat-square)](#project-scope)
[![Executive Summary](https://img.shields.io/badge/Read%20First-2--Page%20Executive%20PDF-D95D39?style=flat-square)](docs/report.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-0E7C7B?style=flat-square)](requirements.txt)
[![Data Policy](https://img.shields.io/badge/Dataset-Private%20%2F%20Excluded-5C6B73?style=flat-square)](data/README.md)

**AI-driven early warning system for marine stinger (*Physalia* / bluebottle) beaching events along Australia's east coast.** Using 15 years of daily 6-channel gridded ocean/wind reanalysis fields paired with Surf Life Saving sting logs across **Gold Coast (QLD)** and **Sydney–Newcastle (NSW)**, our team benchmarked **3 spatiotemporal deep learning families** (3D CNN, ConvLSTM, and 2D CNN + Temporal Transformer) across **216 3D CNN ablation configurations** and 5–12 day lookback windows.

> **Start Here (60-Second Read-Up):**
> - **📄 [Open / Download 2-Page Executive Summary PDF (`docs/report.pdf`)](docs/report.pdf)** — complete recruiter brief with tables & charts
> - **📓 [Open Executed Pipeline Walkthrough (`notebooks/01_3dcnn_pipeline_walkthrough.ipynb`)](notebooks/01_3dcnn_pipeline_walkthrough.ipynb)** — pre-rendered 216-config grid, smoke test & benchmark table
> - **🔍 [Methodology & Reproducibility Notes (`docs/reproducibility_notes.md`)](docs/reproducibility_notes.md)** — data-leakage fixes, parameter audit & roadmap

<details>
<summary><b>📄 Click to Preview the 2-Page Executive Summary Inline (No Download Needed)</b></summary>

| Page 1 — Overview, Dataset & Architecture Comparison | Page 2 — Ablations, Cross-Domain Proof & Roadmap |
| :---: | :---: |
| ![Executive Summary Page 1](figures/report_p1_preview.png) | ![Executive Summary Page 2](figures/report_p2_preview.png) |

</details>

---

## At-a-Glance Results

| Metric | Verified Result | Context & Nuance |
| :--- | :--- | :--- |
| **3D CNN Ablation Scale** | **216 configurations** | `2 regions × 3 seasonal subsets × 4 lookback windows (5–12d) × 3 imbalance methods × 3 3D-CNN archs` |
| **Best 3D CNN (Core Pipeline)** | **94.4% Recall / 0.723 F1** | `Separable3DCNN` (**44.2k params**), Gold Coast 12-day lookback, Random Undersampling (Full Year) |
| **Best Full-Year Discriminative Power** | **0.89 ROC-AUC / 82% Acc** | `2D CNN + Temporal Transformer`, Sydney 10-day lookback, Focal Loss (5d: **89% Recall, 0.85 AUC**) |
| **Peak Seasonal Sensitivity** | **97% Recall** *(0.44 Prec)* | `2D CNN + Temporal Transformer`, Sydney Jan–Feb peak summer, 7-day lookback (`0.60 F1, 0.59 AUC`) |
| **Lightweight Model Budget** | **16k–57k** (3D CNN) / **148k** (ConvLSTM) | Strictly `≤150k` for 3D CNN & ConvLSTM; `~445k` for 2D CNN + Temporal Transformer |
| **Cross-Domain Generalization** | **74.0% Acc / 0.70–0.72 AUC** | Unseen-region transfer (`Syd → GC`), **but recall drops to 13.9%** — proving domain shift requires regional calibration |

---

## Project Scope

Developed as part of the **UNSW Sydney Master of Data Science & Decisions Capstone (DATA5925, Nov 2025)**, supervised by **Mandana Ghanavati** and **Dr. Amandine Schaeffer** (School of Mathematics and Statistics, UNSW Sydney). I engineered the core **3D CNN modeling architecture family (`Simple3DCNN`, `Separable3DCNN`, `C3D_Lite`)**, the **216-configuration ablation pipeline**, the spatiotemporal sequence builder, baseline CNNs, and spatial EDA, benchmarked alongside collaborative capstone tracks covering ConvLSTM and 2D CNN + Temporal Transformer architectures.

---

## Problem & Spatiotemporal Pipeline

Bluebottles (*Physalia*) are passive surface drifters driven by multi-day wind and ocean-current buildup rather than single-day snapshots. Instead of collapsing offshore conditions into tabular averages, we represent each day as a **6-channel spatial image** (`U/V ocean current`, `SST`, `Salinity`, `U/V wind`) over offshore grids (`15×15` Gold Coast; `13×13` Sydney–Newcastle) and feed **5, 7, 10, or 12-day lookback tensors** to predict sting risk (`>20` daily stings = `1`).

```mermaid
flowchart LR
    A["6-Channel Daily Ocean/Wind Grids<br/>5,479 days × 2 regions (2010–2024)<br/>15×15 GC | 13×13 Sydney"] --> C["Date Alignment & Lookback Builder<br/>2,402 labeled days (27–28% sting rate)<br/>Tensors: (N, T∈{5,7,10,12}, 6, H, W)"]
    B["Beach Sting Logs (SLSA / Beachwatch)<br/>2,618 patrolled days<br/>Binary: >20 stings/day"] --> C
    C --> D["Chronological Full-Year Split<br/>70% Train / 15% Val / 15% Test<br/>Train-Only Ocean Z-Score"]
    D --> E["Class Imbalance Handling<br/>Focal Loss (α=0.25, γ=2) | SMOTE | Undersampling"]
    E --> F1["3D CNNs (16k–57k)<br/>216 Configs"]
    E --> F2["ConvLSTM (148k)"]
    E --> F3["2D CNN + Transformer (445k)"]
    F1 & F2 & F3 --> G["Safety-First Evaluation<br/>Recall, FN Count, F1, ROC-AUC<br/>& Unseen-Region Cross-Test"]
```

> **Data Availability:** Raw environmental grids and beach sting logs are **not public** and are strictly excluded via `.gitignore`. See [`data/README.md`](data/README.md) for the exact schema, spatial bounds, and synthetic smoke-test instructions.

---

## Architecture & Benchmark Comparison

![Architecture Performance and Parameter Efficiency](figures/fig01_architecture_comparison.png)

| Architecture Family | Best Variant / Config | Trainable Params | Regime & Region | Lookback | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3D CNN** | `Separable3DCNN` + Random Under. | **44,177** | Full Year (GC) | 12d | 0.667 | 0.586 | **0.944** | **0.723** | 0.717 |
| **3D CNN** | `Simple3DCNN` + Focal Loss | **15,953** | Full Year (GC) | 12d | 0.772 | 0.575 | 0.750 | 0.651 | 0.772 |
| **3D CNN** | `C3D_Lite` + SMOTE | **56,737** | Full Year (GC) | 10d | 0.641 | 0.571 | 0.889 | 0.696 | 0.672 |
| **2D CNN + Transformer** | `CNN+Transformer` + Focal Loss | 444,801 | Full Year (Syd) | 5d | 0.740 | 0.530 | **0.890** | 0.660 | 0.850 |
| **2D CNN + Transformer** | `CNN+Transformer` + Focal Loss | 444,801 | Full Year (Syd) | 10d | **0.820** | **0.690** | 0.660 | 0.650 | **0.890** |
| **2D CNN + Transformer** | `CNN+Transformer` (Balanced) | 444,801 | Early Season (Syd) | 7d | 0.500 | 0.440 | **0.970** | 0.600 | 0.590 |
| **ConvLSTM\*** | Stacked `ConvLSTM2D + Conv3D` + Focal | **147,745** | Full Year (Syd) | 7d | 0.670 | 0.650 | 0.670 | 0.660 | 0.670 |

*\*Metric footnote: 3D CNN and 2D CNN + Temporal Transformer report **binary positive-class** Precision/Recall/F1; ConvLSTM thesis tables (Section 5.4) report **weighted-average** metrics. Full machine-readable results are in [`results/thesis_reported_metrics.csv`](results/thesis_reported_metrics.csv).*

---

## Key Experimental Findings

### 1. Class Imbalance Tradeoffs (Focal Loss vs. SMOTE vs. Undersampling)
![3D CNN Imbalance Strategy Ablation](figures/fig02_imbalance_ablation.png)
- **Random Undersampling** achieved the highest 3D CNN F1 (`0.723`) and Recall (`94.4%`), reducing missed sting days at the cost of discarding majority-class context.
- **Focal Loss (`α=0.25, γ=2.0`)** preserved the **highest accuracy (`65.2%` mean) and physical grid integrity** without synthesizing artificial ocean states.
- **SMOTE** improved paper recall (`88.9%` peak) but linearly interpolates spatial grids, which can create non-physical wind/current combinations — we explicitly flag this caveat rather than over-claiming synthetic gains.

### 2. Multi-Day Lookback Sensitivity (5, 7, 10, 12 Days)
![Lookback Window Sensitivity](figures/fig03_window_sensitivity.png)
- **Longer 10–12 day windows** consistently improved 3D CNN performance (`0.723` F1 at 12d on Gold Coast; `0.607` at 12d on Sydney), confirming multi-day offshore drift accumulation.
- **Early-season peak summer (Jan–Feb)** is naturally balanced and yields **97% peak Transformer recall** on Sydney (7d), but with elevated false alarms (`0.44` precision, `0.59` AUC) — illustrating the public-safety tradeoff between missed hazards and alert fatigue.

### 3. Cross-Domain Generalization Proof (Unseen Geography)
![Cross-Domain Generalization Analysis](figures/fig04_cross_domain_generalization.png)

| Unseen-Region Transfer Scenario | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **3D CNN:** Sydney model → Gold Coast | **74.02%** | 0.714 | **0.139** | 0.233 | 0.698 | Conservative predictions under domain shift |
| **3D CNN:** Gold Coast model → Sydney | **73.22%** | 0.400 | **0.321** | 0.356 | 0.719 | Better recall balance, still degraded vs. in-region |
| **CNN+Transformer (7d, Focal):** GC → Sydney | 73.00% | 0.510 | **0.730** | 0.600 | **0.760** | Strongest cross-region discrimination |
| **ConvLSTM\* (10d, Focal):** GC → Sydney | 75.00% | 0.710 | 0.750 | 0.690 | 0.710 | Weighted-average metrics |

> **Why this matters:** A naive headline of *"74% cross-region accuracy"* hides the fact that ~72–73% of days are non-sting days and 3D CNN recall drops to **13.9%** on unseen Gold Coast waters (opposite wind–current coupling vs. Sydney). Reporting Accuracy alongside **Recall (`13.9%` / `32.1%`)** and **ROC-AUC (`0.70–0.72`)** proves **region-specific calibration** is essential for operational beach safety.

### 4. Baseline 3D CNN Confusion Matrices (Combined Chronological Split)
![Baseline 3D CNN Confusion Matrices](figures/fig05_3dcnn_confusion_matrices.png)

---

## Repository Structure

```text
bluebottle-threat-detection/
├── README.md                              # Single-scroll case study (this file)
├── docs/
│   ├── report.pdf                         # 2-page Executive Summary PDF (recruiter-ready)
│   └── reproducibility_notes.md           # Methodological audit, bug fixes & future roadmap
├── figures/                               # 5 publication-ready 300-DPI PNG charts
├── results/                               # Curated benchmark CSVs + 216-config manifest
├── configs/
│   ├── experiments_3dcnn.yaml             # Declarative 216-configuration grid
│   └── data_paths.example.yaml            # Local data path template
├── src/                                   # Refactored, leakage-free 3D CNN Python package
│   ├── data_prep.py                       # Lookback sequence builder (5, 7, 10, 12d)
│   ├── preprocessing.py                   # Full-year chronological split + train-only ocean z-score
│   ├── models_3dcnn.py                    # Simple3DCNN (16k), Separable3DCNN (44k), C3D_Lite (57k)
│   ├── imbalance.py                       # Focal Loss, SMOTE, Random Undersampling
│   ├── evaluate.py                        # Recall/FN/F1/F2/AUC/PR-AUC + validation F2 threshold tuning
│   ├── run_experiments.py                 # CLI runner (--dry-run, --synthetic)
│   └── generate_figures.py                # Reproduces figures/fig01–fig04
├── notebooks/
│   └── 01_3dcnn_pipeline_walkthrough.ipynb # Clean, zero-clutter pipeline walkthrough
├── data/README.md                         # Schema & provenance (private datasets excluded)
├── requirements.txt                       # Clean pip dependencies
└── environment.yml                        # Clean Conda environment (OS-agnostic)
```

---

## Quickstart (No Private Data Needed)

```bash
git clone https://github.com/vanshj22/bluebottle-threat-detection.git
cd bluebottle-threat-detection
pip install -r requirements.txt

# 1. Inspect all 216 3D-CNN ablation configurations
python -m src.run_experiments --dry-run

# 2. Run an end-to-end CPU smoke test on synthetic 6-channel ocean grids
python -m src.run_experiments --synthetic
```

For full methodological transparency — including how this refactored codebase eliminates pre-split normalization leakage and adds validation F2 threshold tuning compared to the original capstone notebooks — see [`docs/reproducibility_notes.md`](docs/reproducibility_notes.md).
