"""Summary bar plots generated directly from exported CSV tables (no PyTorch dependency)."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_lung_focus_summary(lung_focus_df: pd.DataFrame, save_path: str) -> None:
    """Plot mean Grad-CAM lung energy share vs. anatomical lung area baseline by class."""
    summary = lung_focus_df.groupby("label")[["lung_cam_share", "lung_area_share"]].mean()
    labels = ["NORMAL" if idx == 0 else "PNEUMONIA" for idx in summary.index]
    xs = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    b1 = ax.bar(xs - width / 2, summary["lung_cam_share"], width, label="Grad-CAM Lung Share", color="#1f77b4")
    b2 = ax.bar(xs + width / 2, summary["lung_area_share"], width, label="Lung Area Baseline (Chance)", color="#7f7f7f")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, float(summary.max().max()) + 0.08)
    ax.set_ylabel("Fraction of Attention / Image Area")
    ax.set_title(f"Quantitative Lung Focus Audit (n = {len(lung_focus_df)} External Masked Images)")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_adaptation_comparison(adapt_df: pd.DataFrame, save_path: str) -> None:
    """Plot zero-shot vs. few-shot adapted Balanced Accuracy, Specificity, and AUROC."""
    metrics_to_plot = [("bal_acc", "Balanced Accuracy"), ("spec", "Specificity"), ("auroc", "AUROC")]
    fracs = sorted(adapt_df["frac"].unique())
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))

    for ax, (col, title) in zip(axs, metrics_to_plot):
        xs = np.arange(len(fracs))
        width = 0.34
        zs_vals = [float(adapt_df[(adapt_df["frac"] == f) & (adapt_df["setting"] == "zero-shot")][col].iloc[0]) for f in fracs]
        ad_vals = [float(adapt_df[(adapt_df["frac"] == f) & (adapt_df["setting"] == "adapted")][col].iloc[0]) for f in fracs]

        b1 = ax.bar(xs - width / 2, zs_vals, width, label="Zero-Shot", color="#d62728", alpha=0.85)
        b2 = ax.bar(xs + width / 2, ad_vals, width, label="Few-Shot Adapted", color="#2ca02c", alpha=0.9)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(f * 100)}% External Data" for f in fracs])
        ax.set_ylim(0.5, 1.07)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Few-Shot Domain Adaptation (DenseNet-121, External Cohort)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
