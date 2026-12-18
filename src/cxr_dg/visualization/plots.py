"""Publication-ready matplotlib figure rendering for evaluation and Grad-CAM."""

from __future__ import annotations

import os
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from cxr_dg.data.dataset import XrayDataset, build_transforms
from cxr_dg.evaluation.metrics import build_eval_subsets, ece_score
from cxr_dg.explainability.gradcam import GradCAM, denormalize_image
from cxr_dg.models.backbones import get_cam_target_layer

MODEL_COLORS = {
    "resnet50": "tab:blue",
    "densenet121": "tab:orange",
    "efficientnet_b0": "tab:green",
}


def plot_domain_samples(
    internal_df: pd.DataFrame,
    external_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Save a 2x4 grid comparing internal pediatric and external adult CXR samples."""
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
    domains = [
        ("Internal (Kermany)", internal_df),
        ("External (COVID-19 Radiography)", external_df),
    ]
    for row_idx, (domain_name, df) in enumerate(domains):
        for col_idx, label in enumerate((0, 0, 1, 1)):
            sample = df[df.label == label].sample(1, random_state=col_idx + 7).iloc[0]
            with Image.open(sample.path) as img:
                axs[row_idx, col_idx].imshow(img.convert("L"), cmap="gray")
            axs[row_idx, col_idx].axis("off")
            cls_label = "NORMAL" if label == 0 else "PNEUMONIA"
            axs[row_idx, col_idx].set_title(f"{domain_name}\n{cls_label}", fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_roc_curves(
    models: list[str],
    ensembles: dict[str, dict],
    internal_labels: np.ndarray,
    external_labels: np.ndarray,
    viral_only_mask: np.ndarray,
    save_path: str,
) -> None:
    """Plot ROC curves across internal, viral-matched internal, and external cohorts."""
    subsets_keys = ["internal_test", "internal_test_viral_only", "external_viral"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key in zip(axs, subsets_keys):
        for model_name in models:
            subsets = build_eval_subsets(
                internal_labels, external_labels, viral_only_mask, ensembles[model_name]
            )
            y_true, y_prob = subsets[key]
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = roc_auc_score(y_true, y_prob)
            ax.plot(
                fpr,
                tpr,
                color=MODEL_COLORS.get(model_name, None),
                label=f"{model_name} (AUC {auc:.3f})",
            )
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(key)
        ax.set_xlabel("1 - Specificity")
        ax.set_ylabel("Sensitivity")
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_training_curves(
    models: list[str],
    histories: dict[tuple[str, int], pd.DataFrame],
    seed: int,
    save_path: str,
) -> None:
    """Plot epoch-wise training loss and validation AUROC curves for the first seed."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for model_name in models:
        hist = histories[(model_name, seed)]
        color = MODEL_COLORS.get(model_name, None)
        axs[0].plot(hist.epoch, hist.train_loss, label=model_name, color=color)
        axs[1].plot(hist.epoch, hist.val_auroc, label=model_name, color=color)
    axs[0].set_title("Train loss")
    axs[1].set_title("Validation AUROC")
    axs[0].legend()
    axs[0].set_xlabel("epoch")
    axs[1].set_xlabel("epoch")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_generalization_gap(
    models: list[str],
    ensemble_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Plot bar comparison of internal, matched-internal, and external AUROC."""
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    xs = np.arange(len(models))
    for idx, key in enumerate(["internal_test", "internal_test_viral_only", "external_viral"]):
        vals = [
            ensemble_df[
                (ensemble_df.model == f"{name}_ensemble") & (ensemble_df.dataset == key)
            ].auroc.values[0]
            for name in models
        ]
        ax.bar(xs + idx * width, vals, width, label=key)
    ax.set_xticks(xs + width)
    ax.set_xticklabels(models)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_calibration_and_confusion(
    best_model_name: str,
    ensemble_preds: dict,
    internal_labels: np.ndarray,
    external_labels: np.ndarray,
    viral_only_mask: np.ndarray,
    save_path: str,
) -> None:
    """Plot reliability diagram and internal/external confusion matrices for the best model."""
    subsets = build_eval_subsets(internal_labels, external_labels, viral_only_mask, ensemble_preds)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))

    for key, color in (("internal_test", "tab:blue"), ("external_viral", "tab:red")):
        y_true, y_prob = subsets[key]
        bin_ids = np.digitize(y_prob, np.linspace(0, 1, 11)[1:-1])
        mean_pred = [y_prob[bin_ids == b].mean() for b in range(10) if (bin_ids == b).sum() > 5]
        obs_pos = [y_true[bin_ids == b].mean() for b in range(10) if (bin_ids == b).sum() > 5]
        axs[0].plot(
            mean_pred,
            obs_pos,
            "o-",
            color=color,
            label=f"{key} (ECE {ece_score(y_true, y_prob):.3f})",
        )
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set_xlabel("Mean predicted probability")
    axs[0].set_ylabel("Observed fraction positive")
    axs[0].set_title(f"Reliability ({best_model_name})")
    axs[0].legend(fontsize=8)

    for ax, key in zip(axs[1:], ("internal_test", "external_viral")):
        y_true, y_prob = subsets[key]
        cm = confusion_matrix(
            y_true, (y_prob >= ensemble_preds["thr"]).astype(int), labels=[0, 1]
        )
        ax.imshow(cm, cmap="Blues")
        for (row, col), val in np.ndenumerate(cm):
            ax.text(
                col,
                row,
                val,
                ha="center",
                va="center",
                color="white" if val > cm.max() / 2 else "black",
            )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["NORMAL", "PNEU"])
        ax.set_yticklabels(["NORMAL", "PNEU"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix: {key}")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_gradcam_grid(
    model: torch.nn.Module,
    model_name: str,
    df: pd.DataFrame,
    cache: dict[str, np.ndarray],
    image_size: int,
    device: torch.device,
    title: str,
    save_path: str,
    n_per_class: int = 3,
    seed: int = 0,
) -> None:
    """Render a 2-row Grad-CAM grid (original X-rays + heatmap overlays)."""
    cam = GradCAM(model, get_cam_target_layer(model, model_name))
    _, eval_tf = build_transforms(image_size)
    dataset = XrayDataset(df, cache=cache, transform=eval_tf)
    rng = np.random.RandomState(seed)

    indices: list[int] = []
    for label in (0, 1):
        candidates = np.where(df.label.values == label)[0]
        indices.extend(list(rng.choice(candidates, n_per_class, replace=False)))

    fig, axs = plt.subplots(2, len(indices), figsize=(2.6 * len(indices), 5.6))
    try:
        for col, idx in enumerate(indices):
            x, y, _ = dataset[idx]
            heatmap, prob = cam(x.unsqueeze(0).to(device))
            img = denormalize_image(x)
            axs[0, col].imshow(img)
            axs[0, col].set_title(f"true {'PNEU' if y == 1 else 'NORM'} | p={prob[0]:.2f}", fontsize=8)
            axs[1, col].imshow(img)
            axs[1, col].imshow(heatmap[0], cmap="jet", alpha=0.4)
            axs[0, col].axis("off")
            axs[1, col].axis("off")
    finally:
        cam.remove()

    fig.suptitle(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=250)
    plt.close(fig)
