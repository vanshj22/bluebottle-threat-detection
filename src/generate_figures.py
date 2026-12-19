"""Generate crisp, recruiter-ready PNG charts in figures/ from verified capstone metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean editorial palette
NAVY = "#0F2942"
TEAL = "#0E7C7B"
CORAL = "#D95D39"
AMBER = "#E3A82B"
SLATE = "#5C6B73"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    }
)


def plot_architecture_comparison() -> None:
    """Fig 1: Full-Year Best Models — Recall, F1, AUC, and Parameter Efficiency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

    labels = [
        "Separable3DCNN\n(GC 12d, RU)",
        "Simple3DCNN\n(GC 12d, Focal)",
        "CNN+Transf.\n(Syd 5d, Focal)",
        "CNN+Transf.\n(Syd 7d, Focal)",
        "ConvLSTM*\n(Syd 7d, Focal)",
    ]
    recall = [0.944, 0.750, 0.890, 0.690, 0.670]
    f1 = [0.723, 0.651, 0.660, 0.680, 0.660]
    auc = [0.717, 0.772, 0.850, 0.880, 0.670]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, recall, w, label="Recall (Sensitivity)", color=CORAL, edgecolor="white")
    b2 = ax1.bar(x, f1, w, label="F1-Score", color=TEAL, edgecolor="white")
    b3 = ax1.bar(x + w, auc, w, label="ROC-AUC", color=NAVY, edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.16)
    ax1.set_ylabel("Score", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("Full-Year Test Performance by Architecture", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax1.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.3)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Parameter efficiency (log/bar comparison)
    arch_names = ["Simple3DCNN", "Separable3DCNN", "C3D_Lite", "ConvLSTM", "2D CNN +\nTransformer"]
    params_k = [15.95, 44.18, 56.74, 147.75, 444.80]
    bar_colors = [TEAL, TEAL, TEAL, AMBER, NAVY]
    y = np.arange(len(arch_names))
    bars = ax2.barh(y, params_k, color=bar_colors, height=0.58, edgecolor="white")
    ax2.axvline(150, color=CORAL, linestyle="--", linewidth=1.4, label="150k lightweight cap")

    for bar, pk in zip(bars, params_k):
        ax2.text(pk + 8, bar.get_y() + bar.get_height() / 2, f"{pk:.1f}k", va="center", ha="left", fontsize=9, fontweight="bold", color="#1E293B")

    ax2.set_yticks(y)
    ax2.set_yticklabels(arch_names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 535)
    ax2.set_xlabel("Trainable Parameters (thousands)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("Model Complexity (Parameter Budget)", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.01,
        "*Note: 3D CNN & 2D CNN+Transformer report binary positive-class metrics; ConvLSTM thesis tables report weighted-average metrics.",
        ha="center", fontsize=8, color=SLATE, style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(FIG_DIR / "fig01_architecture_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_imbalance_ablation() -> None:
    """Fig 2: 3D CNN Imbalance Strategy Ablation (216-Config Averages & Peak F1/Recall)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    methods = ["Focal Loss\n(Physically Faithful)", "SMOTE\n(Synthetic Grids)", "Random\nUndersampling"]
    avg_acc = [0.6523, 0.6164, 0.6103]
    avg_f1 = [0.4798, 0.5136, 0.5303]
    avg_rec = [0.5119, 0.5916, 0.6541]

    x = np.arange(len(methods))
    w = 0.25
    b1 = ax1.bar(x - w, avg_acc, w, label="Avg Accuracy", color=NAVY)
    b2 = ax1.bar(x, avg_f1, w, label="Avg F1-Score", color=TEAL)
    b3 = ax1.bar(x + w, avg_rec, w, label="Avg Recall", color=CORAL)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=9)
    ax1.set_ylim(0, 0.85)
    ax1.set_ylabel("Mean Test Score (Original Dataset)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("3D CNN Mean Performance by Imbalance Method", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Best single config per method (Gold Coast Original)
    best_labels = ["Focal Loss\n(C3D_Lite, 12d)", "SMOTE\n(C3D_Lite, 10d)", "Random Under.\n(Separable3D, 12d)"]
    best_rec = [0.8889, 0.8889, 0.9444]
    best_f1 = [0.6531, 0.6957, 0.7234]
    best_prec = [0.5161, 0.5714, 0.5862]

    b4 = ax2.bar(x - w, best_rec, w, label="Peak Recall", color=CORAL)
    b5 = ax2.bar(x, best_f1, w, label="Peak F1-Score", color=TEAL)
    b6 = ax2.bar(x + w, best_prec, w, label="Precision", color=AMBER)

    for bars in (b4, b5, b6):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(best_labels, fontsize=9)
    ax2.set_ylim(0, 1.16)
    ax2.set_ylabel("Best Configuration Test Score", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("Top-1 3D CNN Configuration per Strategy", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.3)
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.01,
        "Source: UNSW DATA5925 Final Thesis Tables 5.7–5.10. Focal Loss preserves physical grid realism; Random Undersampling maximized F1 & Recall.",
        ha="center", fontsize=8, color=SLATE, style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(FIG_DIR / "fig02_imbalance_ablation.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_window_sensitivity() -> None:
    """Fig 3: Lookback Window Sensitivity (5, 7, 10, 12 Days) across Regions & Regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    windows = [5, 7, 10, 12]

    # Panel 1: 3D CNN Best F1 by Lookback Window (Thesis Table 5.11)
    gc_orig = [0.6957, 0.6531, 0.6957, 0.7234]
    syd_orig = [0.5571, 0.5888, 0.6029, 0.6067]
    gc_ext = [0.5814, 0.5870, 0.6316, 0.6239]
    syd_ext = [0.5319, 0.5888, 0.6029, 0.4242]

    ax1.plot(windows, gc_orig, marker="o", linewidth=2.4, color=TEAL, label="Gold Coast (Full Year)")
    ax1.plot(windows, syd_orig, marker="s", linewidth=2.4, color=NAVY, label="Sydney (Full Year)")
    ax1.plot(windows, gc_ext, marker="^", linewidth=1.8, linestyle="--", color=CORAL, label="Gold Coast (Oct–Mar)")
    ax1.plot(windows, syd_ext, marker="d", linewidth=1.8, linestyle="--", color=AMBER, label="Sydney (Oct–Mar)")

    for x_val, y_val in zip(windows, gc_orig):
        ax1.annotate(f"{y_val:.2f}", (x_val, y_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=TEAL)

    ax1.set_xticks(windows)
    ax1.set_xticklabels([f"{w}d" for w in windows])
    ax1.set_ylim(0.32, 0.88)
    ax1.set_xlabel("Input Lookback Window (Days)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Best Test F1-Score", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("3D CNN: Best F1 Across Lookback Windows", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: 2D CNN + Temporal Transformer Recall vs Precision Tradeoff (Sydney)
    tr_full_rec = [0.89, 0.69, 0.66, 0.66]
    tr_full_auc = [0.85, 0.88, 0.89, 0.87]
    tr_early_rec = [0.83, 0.97, 0.53, 0.93]
    tr_early_prec = [0.51, 0.44, 0.55, 0.48]

    ax2.plot(windows, tr_early_rec, marker="o", linewidth=2.4, color=CORAL, label="Early Season Recall (Peak 97%)")
    ax2.plot(windows, tr_full_auc, marker="s", linewidth=2.4, color=NAVY, label="Full-Year Focal ROC-AUC")
    ax2.plot(windows, tr_full_rec, marker="^", linewidth=2.0, linestyle="--", color=TEAL, label="Full-Year Focal Recall")
    ax2.plot(windows, tr_early_prec, marker="d", linewidth=1.8, linestyle=":", color=AMBER, label="Early Season Precision")

    ax2.annotate("Peak: 97% Recall\n(Prec 0.44, AUC 0.59)", xy=(7, 0.97), xytext=(8.1, 0.95),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2), fontsize=8.2, fontweight="bold", color=CORAL)

    ax2.set_xticks(windows)
    ax2.set_xticklabels([f"{w}d" for w in windows])
    ax2.set_ylim(0.24, 1.08)
    ax2.set_xlabel("Input Lookback Window (Days)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Test Score (Sydney)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("2D CNN + Transformer: Recall vs. Precision & AUC", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(loc="lower center", ncol=2, fontsize=7.8, frameon=True)
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig03_window_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_cross_domain_generalization() -> None:
    """Fig 4: Cross-Domain Generalization Proof — Accuracy vs. Recall & AUC under Domain Shift."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))

    scenarios = [
        "3D CNN\nSyd -> GC\n(Unseen)",
        "3D CNN\nGC -> Syd\n(Unseen)",
        "CNN+Transformer\nSyd -> GC (7d)\n(Unseen)",
        "CNN+Transformer\nGC -> Syd (7d)\n(Unseen)",
        "ConvLSTM*\nGC -> Syd (10d)\n(Unseen)",
    ]
    acc = [0.7402, 0.7322, 0.7000, 0.7300, 0.7500]
    rec = [0.1389, 0.3210, 0.3300, 0.7300, 0.7500]
    auc = [0.6978, 0.7185, 0.7300, 0.7600, 0.7100]

    x = np.arange(len(scenarios))
    w = 0.25
    b1 = ax.bar(x - w, acc, w, label="Accuracy", color=NAVY)
    b2 = ax.bar(x, rec, w, label="Recall (Sensitivity)", color=CORAL)
    b3 = ax.bar(x + w, auc, w, label="ROC-AUC", color=TEAL)

    ax.axhline(0.725, color=SLATE, linestyle=":", linewidth=1.2, label="~72–73% No-Sting Majority Baseline")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Test Score on Unseen Region", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title("Cross-Region Generalization: Why Accuracy Alone Masks Domain Shift", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True)
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.01,
        "Insight: 3D CNN hits 74.0% accuracy on unseen Gold Coast data, but recall drops to 13.9% (AUC 0.70), proving regional calibration is essential. *ConvLSTM reports weighted avg.",
        ha="center", fontsize=8, color=SLATE, style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(FIG_DIR / "fig04_cross_domain_generalization.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    plot_architecture_comparison()
    plot_imbalance_ablation()
    plot_window_sensitivity()
    plot_cross_domain_generalization()
    print(f"Generated 4 charts in {FIG_DIR}")


if __name__ == "__main__":
    main()
