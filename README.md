<div align="center">

# 🪼 Bluebottle Spatiotemporal Threat Detection

**AI-driven early warning system for marine stinger (*Physalia*) beaching events along Australia's east coast**

[![UNSW Capstone](https://img.shields.io/badge/UNSW%20Capstone-DATA5925-0F2942?style=for-the-badge)](#project-scope)
[![2-Page Case Study](https://img.shields.io/badge/2--Page%20Case%20Study-PDF-D95D39?style=for-the-badge)](docs/report.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](src/models_3dcnn.py)
[![Private Data](https://img.shields.io/badge/Dataset-Private%20%2F%20Excluded-5C6B73?style=for-the-badge)](data/README.md)

### 📄 [Read the 2-Page Executive PDF](docs/report.pdf) &nbsp;·&nbsp; 🧪 [Open Pipeline Walkthrough](notebooks/01_3dcnn_pipeline_walkthrough.ipynb) &nbsp;·&nbsp; 🔍 [Methodology & Audit Notes](docs/reproducibility_notes.md)

[![2-Page Executive Summary Preview](figures/writeup_preview.png)](docs/report.pdf)

*Click the preview above to open or download the full 2-page PDF brief.*

</div>

> [!NOTE]
> **Data Privacy Notice:** Raw oceanographic grids and Surf Life Saving sting logs are **not public** and are excluded via `.gitignore`. All tables and charts below report aggregate evaluation results only. See [`data/README.md`](data/README.md) for schema details and the synthetic smoke-test CLI.

---

## Highlights at a Glance

| Metric | Result | Why It Matters |
| :--- | :---: | :--- |
| **3D CNN Ablation Scale** | **216 Configs** | Systematic sweep across 2 regions, 3 seasonal subsets, 4 lookback windows (5–12d), 3 imbalance strategies, and 3 lightweight 3D CNNs |
| **Best 3D CNN (Core Pipeline)** | **94.4% Recall · 0.723 F1** | `Separable3DCNN` (**44.2k params**), Gold Coast 12-day lookback, Random Undersampling |
| **Best Full-Year Discrimination** | **0.890 ROC-AUC · 82% Acc** | `2D CNN + Temporal Transformer`, Sydney 10-day lookback, Focal Loss (5d: **89% Recall · 0.850 AUC**) |
| **Peak Summer Sensitivity** | **97.0% Recall** | `2D CNN + Temporal Transformer`, Sydney Jan–Feb, 7-day lookback *(at 0.44 precision — showing alert-fatigue tradeoff)* |
| **Unseen-Region Transfer** | **74.0% Acc · 0.70–0.72 AUC** | Cross-region `Syd → GC` drops to **13.9% recall**, proving regional calibration is essential |

---

## Overview & Spatiotemporal Pipeline

Bluebottles (*Physalia*) are passive surface drifters pushed onshore by multi-day wind and ocean-current buildup. Rather than collapsing offshore conditions into single-day tabular averages, we represent each day as a **6-channel spatial grid** (`U/V current`, `SST`, `Salinity`, `U/V wind`) across **Gold Coast (`15×15`)** and **Sydney–Newcastle (`13×13`)** and train spatiotemporal computer-vision models over **5–12 day lookback windows** using strict **chronological full-year splits (70/15/15)**.

```mermaid
flowchart LR
    A["6-Channel Daily Ocean/Wind Grids<br/>15 yrs (2010–2024) · 15×15 GC | 13×13 Syd"] --> B["Date Alignment & Lookback<br/>2,402 labeled days (~27–28% sting)<br/>Windows: 5, 7, 10, 12 days"]
    B --> C["Chronological Full-Year Split<br/>Train-Only Ocean Z-Score<br/>Focal Loss · SMOTE · Undersampling"]
    C --> D["3 Spatiotemporal Families<br/>3D CNN (16k–57k) · ConvLSTM (148k)<br/>2D CNN + Transformer (445k)"]
    D --> E["Safety-First Evaluation<br/>Recall · FN · F1 · ROC-AUC<br/>& Unseen-Region Transfer"]
```

### Project Scope
Developed as part of the **UNSW Sydney Master of Data Science & Decisions Capstone (DATA5925, Nov 2025)**, supervised by **Mandana Ghanavati** and **Dr. Amandine Schaeffer** (School of Mathematics and Statistics). I engineered the core **3D CNN architecture family (`Simple3DCNN`, `Separable3DCNN`, `C3D_Lite`)**, the **216-configuration ablation pipeline**, sequence builder, baseline CNNs, and spatial EDA, benchmarked alongside collaborative capstone tracks covering ConvLSTM and 2D CNN + Temporal Transformer architectures.

---

## Architecture & Benchmark Comparison

| Model Family | Best Setup (Region · Window) | Params | Acc | Recall | F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **3D CNN (`Separable3DCNN`)** | Random Undersampling · Gold Coast 12d | **44.2k** | 66.7% | **94.4%** | **0.723** | 0.717 |
| **3D CNN (`Simple3DCNN`)** | Focal Loss · Gold Coast 12d | **16.0k** | 77.2% | 75.0% | 0.651 | 0.772 |
| **3D CNN (`C3D_Lite`)** | SMOTE · Gold Coast 10d | **56.7k** | 64.1% | 88.9% | 0.696 | 0.672 |
| **2D CNN + Transformer** | Focal Loss · Sydney 5d / 10d | 444.8k | **74–82%** | 89.0% | 0.660 | **0.890** |
| **2D CNN + Transformer** | Peak Summer (Jan–Feb) · Sydney 7d | 444.8k | 50.0% | **97.0%** | 0.600 | 0.590 |
| **ConvLSTM\*** | Focal Loss · Sydney 7d | **147.7k** | 67.0% | 67.0% | 0.660 | 0.670 |

*\*3D CNN and 2D CNN + Transformer report binary positive-class Precision/Recall/F1; ConvLSTM thesis tables report weighted-average metrics. Full CSV in [`results/thesis_reported_metrics.csv`](results/thesis_reported_metrics.csv).*

![Architecture Performance and Parameter Efficiency](figures/fig01_architecture_comparison.png)

---

## Imbalance & Lookback Window Findings

<p align="center">
  <img src="figures/fig02_imbalance_ablation.png" width="49%" alt="3D CNN Imbalance Strategy Ablation"/>
  <img src="figures/fig03_window_sensitivity.png" width="49%" alt="Lookback Window Sensitivity"/>
</p>

- **Imbalance tradeoffs:** **Random Undersampling** reached peak 3D CNN F1 (**0.723**) and Recall (**94.4%**), while **Focal Loss (`α=0.25, γ=2.0`)** maintained the highest mean accuracy (**65.2%**) without synthesizing artificial ocean grids (unlike **SMOTE**).
- **Multi-day buildup:** Extending lookback to **10–12 days** consistently improved 3D CNN F1 on both Gold Coast (**0.723**) and Sydney (**0.607**), confirming multi-day offshore drift dynamics.
- **Safety vs. alert fatigue:** Peak-summer (Jan–Feb) Transformer recall reached **97.0%** (7d), but at 0.44 precision / 0.59 AUC — compared to more balanced full-year Focal Loss models (**0.85–0.89 AUC**).

---

## Cross-Domain Generalization (Unseen Geography)

> [!IMPORTANT]
> **The 74% Accuracy Trap:** Deploying the best Sydney 3D CNN onto unseen Gold Coast waters reaches **74.02% accuracy** (`AUC 0.70`), **but recall drops to 13.9%** because ~72–73% of days are non-sting and wind–current couplings reverse between regions. Evaluating Recall alongside Accuracy proves **region-specific calibration** is essential for operational beach safety.

| Unseen-Region Transfer | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3D CNN:** Sydney → Gold Coast | **74.02%** | 0.714 | **0.139** | 0.233 | 0.698 |
| **3D CNN:** Gold Coast → Sydney | **73.22%** | 0.400 | **0.321** | 0.356 | 0.719 |
| **CNN+Transformer (7d, Focal):** GC → Sydney | 73.00% | 0.510 | **0.730** | 0.600 | **0.760** |
| **ConvLSTM\* (10d, Focal):** GC → Sydney | 75.00% | 0.710 | 0.750 | 0.690 | 0.710 |

![Cross-Domain Generalization Analysis](figures/fig04_cross_domain_generalization.png)

---

## Quickstart & Technical Details

Verify the 216-configuration grid and leakage-free pipeline locally on CPU — **no private data required**:

```bash
git clone https://github.com/vanshj22/bluebottle-threat-detection.git
cd bluebottle-threat-detection
pip install -r requirements.txt

python -m src.run_experiments --dry-run      # Lists all 216 3D-CNN configs
python -m src.run_experiments --synthetic    # End-to-end CPU smoke test on synthetic ocean grids
```

<details>
<summary><b>📊 View Baseline 3D CNN Confusion Matrices (Combined Chronological Split)</b></summary>

![Baseline 3D CNN Confusion Matrices](figures/fig05_3dcnn_confusion_matrices.png)

</details>

<details>
<summary><b>📁 View Repository Structure</b></summary>

```text
bluebottle-threat-detection/
├── README.md                                # Visual case study (this file)
├── docs/
│   ├── report.pdf                           # 2-page Executive Summary PDF
│   └── reproducibility_notes.md             # Leakage fixes, parameter audit & roadmap
├── figures/                                 # Publication-ready 300-DPI PNG charts & PDF preview
├── results/                                 # Curated benchmark CSVs + 216-config manifest
├── configs/                                 # Declarative 216-config YAML & path template
├── src/                                     # Modular, leakage-free 3D CNN Python package
│   ├── data_prep.py                         # 5–12d spatiotemporal tensor builder
│   ├── preprocessing.py                     # Chronological full-year split + train-only ocean z-score
│   ├── models_3dcnn.py                      # Simple3DCNN (16k), Separable3DCNN (44k), C3D_Lite (57k)
│   ├── imbalance.py                         # Native TF Focal Loss, SMOTE, Random Undersampling
│   ├── evaluate.py                          # Recall/FN/F1/F2/AUC + validation F2 threshold tuning
│   ├── run_experiments.py                   # CLI runner (--dry-run, --synthetic)
│   └── generate_figures.py                  # Reproduces figures/fig01–fig04
├── notebooks/
│   └── 01_3dcnn_pipeline_walkthrough.ipynb  # Executed pipeline walkthrough with rendered tables
├── data/README.md                           # Schema & provenance (private data excluded)
├── requirements.txt                         # Clean pip dependencies
└── environment.yml                          # OS-agnostic Conda environment
```

</details>

---

*License: [MIT](LICENSE) (applies to original code and documentation only; no institutional/patrol datasets are distributed).*
