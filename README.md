<div align="center">

# Bluebottle Spatiotemporal Threat Detection

**AI-driven early warning system for marine stinger (*Physalia*) beaching events along Australia's east coast.**

[![UNSW Capstone](https://img.shields.io/badge/Origin-UNSW%20Capstone%20(DATA5925)-0F2942?style=for-the-badge)](#project-scope)
[![2-Page Case Study](https://img.shields.io/badge/Read%20First-2--Page%20Executive%20PDF-D95D39?style=for-the-badge)](docs/report.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](src/models_3dcnn.py)
[![Private Data](https://img.shields.io/badge/Dataset-Private%20%2F%20Excluded-5C6B73?style=for-the-badge)](data/README.md)

### 📄 [Read the 2-Page Executive Summary (`docs/report.pdf`)](docs/report.pdf) &nbsp;·&nbsp; 🧪 [Pipeline Walkthrough (`notebook`)](notebooks/01_3dcnn_pipeline_walkthrough.ipynb) &nbsp;·&nbsp; 🔍 [Methodology & Audit](docs/reproducibility_notes.md)

[![2-Page Executive Summary Preview](figures/writeup_preview.png)](docs/report.pdf)

</div>

> [!NOTE]
> **Data Privacy Notice:** Raw oceanographic grids and Surf Life Saving sting logs are **not public** and are strictly excluded via `.gitignore`. All published tables and visuals report aggregate model-evaluation results only. See [`data/README.md`](data/README.md) for schema details and a zero-data synthetic smoke test.

---

## Highlights at a Glance

| Metric | Result | Why It Matters |
| :--- | :---: | :--- |
| **3D CNN Ablation Scale** | **216 configs** | `2 regions × 3 seasonal subsets × 4 windows (5–12d) × 3 imbalance methods × 3 archs` |
| **Best 3D CNN (Core Pipeline)** | **94.4% Recall · 0.723 F1** | `Separable3DCNN` (**44.2k params**), Gold Coast 12-day lookback, Random Undersampling |
| **Best Full-Year Discrimination** | **0.890 ROC-AUC · 82% Acc** | `2D CNN + Temporal Transformer`, Sydney 10d Focal Loss (5d: **89% Recall, 0.85 AUC**) |
| **Peak Seasonal Sensitivity** | **97.0% Recall** *(0.44 Prec)* | `2D CNN + Temporal Transformer`, Sydney Jan–Feb peak summer, 7d (`0.60 F1, 0.59 AUC`) |
| **Unseen-Geography Transfer** | **74.0% Acc · 0.70–0.72 AUC** | Recall drops to **13.9%** on unseen Gold Coast — proving regional calibration is essential |

---

## Project Scope & Pipeline

Developed for the **UNSW Sydney Master of Data Science & Decisions Capstone (DATA5925, Nov 2025)**, supervised by **Mandana Ghanavati** and **Dr. Amandine Schaeffer** (School of Mathematics & Statistics). I engineered the core **3D CNN architecture family (`Simple3DCNN`, `Separable3DCNN`, `C3D_Lite`)**, the **216-configuration ablation pipeline**, spatiotemporal sequence builder, baseline CNNs, and spatial EDA, benchmarked alongside collaborative ConvLSTM and 2D CNN + Temporal Transformer tracks.

Each day is represented as a **6-channel offshore spatial image** (`U/V current`, `SST`, `Salinity`, `U/V wind`) over **Gold Coast (`15×15`)** and **Sydney–Newcastle (`13×13`)**, stacked into **5–12 day lookback tensors** to predict sting risk (`>20` daily stings = `1`).

```mermaid
flowchart LR
    A["6-Channel Daily Ocean/Wind Grids<br/>5,479 days × 2 regions (2010–24)"] --> C["Date Alignment & Lookback<br/>2,402 labeled days · T ∈ {5,7,10,12}d"]
    B["Beach Sting Logs<br/>2,618 patrolled days (>20 = sting)"] --> C
    C --> D["Chronological Full-Year Split<br/>70/15/15 · Train-Only Ocean Z-Score"]
    D --> E["Imbalance Strategies<br/>Focal Loss · SMOTE · Undersampling"]
    E --> F["3 Spatiotemporal Families<br/>3D CNN (16–57k) · ConvLSTM (148k) · Transf. (445k)"]
    F --> G["Safety-First Evaluation<br/>Recall · FN · F1 · AUC · Cross-Region"]
```

---

## Architecture & Benchmark Comparison

| Model Family | Best Setup (Region · Window) | Params | Acc | Recall | F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **3D CNN (`Separable3DCNN`)** | Random Under. · Gold Coast 12d | **44.2k** | 66.7% | **94.4%** | **0.723** | 0.717 |
| **3D CNN (`Simple3DCNN`)** | Focal Loss · Gold Coast 12d | **16.0k** | 77.2% | 75.0% | 0.651 | 0.772 |
| **3D CNN (`C3D_Lite`)** | SMOTE · Gold Coast 10d | **56.7k** | 64.1% | 88.9% | 0.696 | 0.672 |
| **2D CNN + Transformer** | Focal Loss · Sydney 5d / 10d | 444.8k | **74–82%** | 89.0% | 0.660 | **0.890** |
| **2D CNN + Transformer** | Peak Summer (Jan–Feb) · Sydney 7d | 444.8k | 50.0% | **97.0%** | 0.600 | 0.590 |
| **ConvLSTM\*** | Focal Loss · Sydney 7d | **147.7k** | 67.0% | 67.0% | 0.660 | 0.670 |

> *\*3D CNN & 2D CNN + Transformer report binary positive-class metrics; ConvLSTM thesis tables report weighted-average metrics. Full CSV: [`results/thesis_reported_metrics.csv`](results/thesis_reported_metrics.csv).*

![Architecture Performance and Parameter Efficiency](figures/fig01_architecture_comparison.png)

---

## Imbalance & Lookback Window Findings

<p align="center">
  <img src="figures/fig02_imbalance_ablation.png" width="49%" alt="Imbalance Strategy Ablation"/>
  <img src="figures/fig03_window_sensitivity.png" width="49%" alt="Lookback Window Sensitivity"/>
</p>

- **Focal Loss vs. Resampling:** Random Undersampling hit the highest 3D CNN F1 (**0.723**) and Recall (**94.4%**), while **Focal Loss (`α=0.25, γ=2`)** delivered the highest mean accuracy (**65.2%**) without synthesizing non-physical ocean grids (unlike SMOTE interpolation).
- **Multi-Day Drift Buildup:** Extending lookback windows to **10–12 days** improved 3D CNN F1 across both regions (`0.723` GC, `0.607` Sydney), confirming bluebottle strandings follow multi-day wind/current buildup rather than single-day spikes.
- **Alert-Fatigue Tradeoff:** Peak-summer (Jan–Feb) Transformer recall reaches **97%**, but at `0.44` precision / `0.59` AUC — compared to full-year Focal Loss models (`0.85–0.89` AUC, `0.66–0.68` F1).

---

## Cross-Domain Generalization: The 74% Accuracy Trap

> [!IMPORTANT]
> Deploying the best Sydney 3D CNN onto unseen Gold Coast waters reaches **74.02% accuracy** (`AUC 0.70`), **but recall drops to 13.9%** because ~72–73% of days are non-sting and wind–current couplings reverse between regions. Reporting Recall and AUC alongside Accuracy proves **region-specific calibration** is essential for operational beach safety.

| Unseen-Region Transfer | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3D CNN:** Sydney → Gold Coast | **74.02%** | 0.714 | **0.139** | 0.233 | 0.698 |
| **3D CNN:** Gold Coast → Sydney | **73.22%** | 0.400 | **0.321** | 0.356 | 0.719 |
| **CNN+Transformer (7d):** GC → Sydney | 73.00% | 0.510 | **0.730** | 0.600 | **0.760** |
| **ConvLSTM\* (10d):** GC → Sydney | 75.00% | 0.710 | 0.750 | 0.690 | 0.710 |

![Cross-Domain Generalization Analysis](figures/fig04_cross_domain_generalization.png)

---

## Quickstart & Technical Details

```bash
git clone https://github.com/vanshj22/bluebottle-threat-detection.git
cd bluebottle-threat-detection
pip install -r requirements.txt

python -m src.run_experiments --dry-run      # Enumerates all 216 3D-CNN configs
python -m src.run_experiments --synthetic    # End-to-end CPU smoke test (no private data needed)
```

<details>
<summary><b>📊 View Baseline 3D CNN Confusion Matrices (Combined Chronological Split)</b></summary>

![Baseline 3D CNN Confusion Matrices](figures/fig05_3dcnn_confusion_matrices.png)

</details>

<details>
<summary><b>📁 View Repository Structure</b></summary>

```text
bluebottle-threat-detection/
├── README.md                              # Visual case study (this page)
├── docs/
│   ├── report.pdf                         # 2-page Executive Summary PDF
│   └── reproducibility_notes.md           # Leakage fixes, parameter audit & roadmap
├── figures/                               # Write-up preview + 5 high-res 300-DPI PNGs
├── results/                               # Curated benchmark CSVs + 216-config manifest
├── configs/                               # Declarative 216-config YAML + path template
├── src/                                   # Modular, leakage-free 3D CNN Python package
├── notebooks/
│   └── 01_3dcnn_pipeline_walkthrough.ipynb # Executed walkthrough notebook
├── data/README.md                         # Schema & provenance (private data excluded)
├── requirements.txt & environment.yml     # Clean, OS-agnostic dependencies
└── LICENSE                                # MIT License (code & original write-up)
```

</details>
