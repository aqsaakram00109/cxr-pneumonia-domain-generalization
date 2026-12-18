"""Publication-grade diagrams for the end-to-end pipeline and CNN architecture."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0F172A",
    body_color: str = "#334155",
    fontsize_title: float = 10.5,
    fontsize_body: float = 8.4,
) -> None:
    """Draw a rounded card with header and body text."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.032,
        title,
        ha="center",
        va="top",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + (h - 0.052) / 2,
        body,
        ha="center",
        va="center",
        fontsize=fontsize_body,
        color=body_color,
        linespacing=1.35,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#475569",
    rad: float = 0.0,
) -> None:
    """Draw a clean directional connector arrow."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.7,
    )
    ax.add_patch(arrow)


def generate_pipeline_diagram(save_path: str) -> None:
    """Render the end-to-end cross-dataset domain generalization pipeline diagram."""
    fig, ax = plt.subplots(figsize=(16, 8.8), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    ax.text(
        0.5,
        0.965,
        "End-to-End Cross-Dataset External Validation & Domain Generalization Pipeline",
        ha="center",
        va="top",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.928,
        "Kermany Pediatric CXR (Internal) -> Multi-Seed Pretrained CNNs -> Frozen Threshold -> COVID-19 Radiography Adult CXR (External)",
        ha="center",
        va="top",
        fontsize=10.2,
        color="#475569",
    )

    # Row 1: Data -> Split -> Preprocess -> Training
    _draw_box(
        ax,
        0.03,
        0.56,
        0.21,
        0.31,
        "1. Multi-Domain Cohorts",
        "Internal (Kermany Pediatric):\n"
        "• Train: 4,489 imgs (2,252 pts)\n"
        "• Val: 743 imgs (398 pts)\n"
        "• Test: 624 imgs (62.5% pos)\n"
        "• Matched Viral Test: 382 imgs\n\n"
        "External (COVID-19 Rad. Adult):\n"
        "• 11,537 imgs (11.7% pos)\n"
        "• Held out from all tuning",
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
    )
    _draw_box(
        ax,
        0.28,
        0.56,
        0.21,
        0.31,
        "2. Leakage Control & Cache",
        "Patient-Level Split:\n"
        "• Parse personNNN / IM-NNNN\n"
        "• GroupShuffleSplit (85/15)\n"
        "• Assert zero patient overlap\n\n"
        "Preprocessing & Cache:\n"
        "• 224x224 RGB uint8 RAM cache\n"
        "• Crop, Rot(10°), ColorJitter\n"
        "• No Horizontal Flip (laterality)",
        facecolor="#ECFEFF",
        edgecolor="#0891B2",
    )
    _draw_box(
        ax,
        0.53,
        0.56,
        0.21,
        0.31,
        "3. Multi-Seed Fine-Tuning",
        "3 ImageNet Backbones:\n"
        "• ResNet-50 (23.5M)\n"
        "• DenseNet-121 (7.0M)\n"
        "• EfficientNet-B0 (4.0M)\n\n"
        "Optimization (Seeds 42, 43, 44):\n"
        "• Weighted BCEWithLogitsLoss\n"
        "• AdamW (3e-4) + OneCycleLR\n"
        "• AMP FP16, Val AUROC stop",
        facecolor="#F0FDF4",
        edgecolor="#16A34A",
    )
    _draw_box(
        ax,
        0.78,
        0.56,
        0.19,
        0.31,
        "4. Frozen Thresholding",
        "Seed Ensembling:\n"
        "• Average probabilities across\n"
        "  3 seeds per architecture\n\n"
        "Threshold Protocol:\n"
        "• Maximize Youden's J on\n"
        "  Internal Val set ONLY\n"
        "• Freeze threshold for Internal\n"
        "  Test & External Cohort",
        facecolor="#FEFCE8",
        edgecolor="#CA8A04",
    )

    _draw_arrow(ax, (0.24, 0.715), (0.28, 0.715))
    _draw_arrow(ax, (0.49, 0.715), (0.53, 0.715))
    _draw_arrow(ax, (0.74, 0.715), (0.78, 0.715))

    # Row 2: Evaluation -> Explainability -> Adaptation -> Outputs
    _draw_box(
        ax,
        0.78,
        0.12,
        0.19,
        0.33,
        "5. Domain Evaluation",
        "Metrics (with 300x Boot CIs):\n"
        "• AUROC, AUPRC, Bal. Acc\n"
        "• Sensitivity, Specificity, F1, MCC\n\n"
        "Generalization & Calibration:\n"
        "• Matched Viral AUROC Gap\n"
        "• Reliability Diagrams, ECE, Brier\n"
        "• Mean ± SD across 3 seeds",
        facecolor="#FFF7ED",
        edgecolor="#EA580C",
    )
    _draw_box(
        ax,
        0.53,
        0.12,
        0.21,
        0.33,
        "6. Explainability Audit",
        "Grad-CAM Saliency:\n"
        "• Final conv block attribution\n"
        "• Internal & External grids\n\n"
        "Quantitative Lung Focus:\n"
        "• Intersect CAM with external\n"
        "  lung segmentation masks\n"
        "• Check shortcut reliance\n"
        "  (n=149 masked samples)",
        facecolor="#FDF2F8",
        edgecolor="#DB2777",
    )
    _draw_box(
        ax,
        0.28,
        0.12,
        0.21,
        0.33,
        "7. Few-Shot Adaptation",
        "Target Domain Recovery:\n"
        "• Stratified 5% & 10% external\n"
        "  splits (80/20 train/val)\n"
        "• 3 epochs @ LR 1e-4\n"
        "• Re-tune Youden threshold\n\n"
        "Outcome (DenseNet-121):\n"
        "• AUROC: 0.952 -> 0.999\n"
        "• Spec:  0.761 -> 0.982",
        facecolor="#F5F3FF",
        edgecolor="#7C3AED",
    )
    _draw_box(
        ax,
        0.03,
        0.12,
        0.21,
        0.33,
        "8. Modular Artifacts",
        "outputs/tables/:\n"
        "• results_per_run.csv\n"
        "• results_mean_sd.csv\n"
        "• results_ensemble.csv\n"
        "• generalization_gap.csv\n"
        "• lung_focus.csv\n\n"
        "outputs/figures/:\n"
        "• ROC, Gap, Calibration, CAM",
        facecolor="#F1F5F9",
        edgecolor="#475569",
    )

    _draw_arrow(ax, (0.875, 0.56), (0.875, 0.45))
    _draw_arrow(ax, (0.78, 0.285), (0.74, 0.285))
    _draw_arrow(ax, (0.53, 0.285), (0.49, 0.285))
    _draw_arrow(ax, (0.28, 0.285), (0.24, 0.285))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_architecture_diagram(save_path: str) -> None:
    """Render the multi-backbone CNN + Grad-CAM classification architecture diagram."""
    fig, ax = plt.subplots(figsize=(16, 8.6), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    ax.text(
        0.5,
        0.965,
        "Model Architecture: Transfer-Learned CNN Backbones, Unified Head & Grad-CAM Branch",
        ha="center",
        va="top",
        fontsize=15.0,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.927,
        "Modular backbone family with shared binary classification head, class-weighted optimization, and spatial attribution hooks",
        ha="center",
        va="top",
        fontsize=10.0,
        color="#475569",
    )

    # Input tensor block
    _draw_box(
        ax,
        0.03,
        0.34,
        0.16,
        0.30,
        "Input Chest X-Ray",
        "Tensor: [B, 3, 224, 224]\n\n"
        "• RGB 3-channel cast\n"
        "• Bilinear 224x224 resize\n"
        "• ImageNet Mean/Std norm\n"
        "• No Horizontal Flip\n"
        "  (preserves thoracic\n"
        "   left/right anatomy)",
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
    )

    # Three backbone branches
    _draw_box(
        ax,
        0.24,
        0.65,
        0.28,
        0.22,
        "Backbone A: ResNet-50",
        "Weights: IMAGENET1K_V2  |  Params: 23.5M\n"
        "• Residual bottleneck stages 1–4\n"
        "• Grad-CAM Hook: model.layer4[-1]\n"
        "• Pooled Feature Dim: 2048-d\n"
        "• Best OOD Generalizer (Ext AUROC 0.981)",
        facecolor="#DBEAFE",
        edgecolor="#1D4ED8",
    )
    _draw_box(
        ax,
        0.24,
        0.38,
        0.28,
        0.22,
        "Backbone B: DenseNet-121",
        "Weights: IMAGENET1K_V1  |  Params: 7.0M\n"
        "• Dense feature reuse blocks 1–4\n"
        "• Grad-CAM Hook: features.denseblock4\n"
        "• Pooled Feature Dim: 1024-d\n"
        "• Best Internal Val AUROC (Int 0.986)",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
    )
    _draw_box(
        ax,
        0.24,
        0.11,
        0.28,
        0.22,
        "Backbone C: EfficientNet-B0",
        "Weights: IMAGENET1K_V1  |  Params: 4.0M\n"
        "• Compound-scaled MBConv + SE blocks\n"
        "• Grad-CAM Hook: model.features[-1]\n"
        "• Pooled Feature Dim: 1280-d\n"
        "• Lightweight Baseline (Ext AUROC 0.954)",
        facecolor="#DCFCE7",
        edgecolor="#15803D",
    )

    _draw_arrow(ax, (0.19, 0.52), (0.24, 0.76), color="#1D4ED8")
    _draw_arrow(ax, (0.19, 0.49), (0.24, 0.49), color="#EA580C")
    _draw_arrow(ax, (0.19, 0.46), (0.24, 0.22), color="#15803D")

    # Shared Classification Head
    _draw_box(
        ax,
        0.57,
        0.46,
        0.19,
        0.36,
        "Shared Binary Head",
        "1. Global Avg Pooling\n"
        "   [B, D, H', W'] -> [B, D]\n\n"
        "2. Dropout (p = 0.30)\n\n"
        "3. Linear(D -> 1) Logit\n\n"
        "4. Sigmoid(z) -> P(Pneumonia)\n\n"
        "Loss: BCEWithLogitsLoss\n"
        "with pos_weight = N_neg / N_pos",
        facecolor="#F0FDF4",
        edgecolor="#16A34A",
    )

    _draw_arrow(ax, (0.52, 0.76), (0.57, 0.68), color="#475569")
    _draw_arrow(ax, (0.52, 0.49), (0.57, 0.64), color="#475569")
    _draw_arrow(ax, (0.52, 0.22), (0.57, 0.60), color="#475569")

    # Grad-CAM Branch
    _draw_box(
        ax,
        0.57,
        0.11,
        0.19,
        0.29,
        "Grad-CAM & Lung Focus",
        "Spatial Hook (inplace=False):\n"
        "• Activations A_k & Grads ∂z/∂A_k\n"
        "• Weights w_k = GAP(∂z/∂A_k)\n"
        "• Map = ReLU(Σ_k w_k A_k)\n"
        "• Bilinear upsample -> 224x224\n"
        "• Lung Focus = Σ(CAM·Mask)/Σ(CAM)",
        facecolor="#FDF2F8",
        edgecolor="#DB2777",
    )
    _draw_arrow(ax, (0.52, 0.44), (0.57, 0.27), color="#DB2777", rad=0.12)

    # Inference & Decision Outputs
    _draw_box(
        ax,
        0.80,
        0.46,
        0.17,
        0.36,
        "Ensemble & Decision",
        "Multi-Seed Averaging:\n"
        "• p_ens = mean(p_s42, p_s43, p_s44)\n\n"
        "Frozen Threshold Rule:\n"
        "• τ* = argmax_τ (TPR - FPR)\n"
        "  on Internal Val set\n\n"
        "Binary Diagnosis:\n"
        "• PNEUMONIA if p_ens >= τ*\n"
        "• NORMAL otherwise",
        facecolor="#FEFCE8",
        edgecolor="#CA8A04",
    )
    _draw_box(
        ax,
        0.80,
        0.11,
        0.17,
        0.29,
        "Clinical Audit Signals",
        "• Reliability & ECE Score\n"
        "• Confusion Matrices\n"
        "• Bootstrap 95% CIs\n"
        "• Anatomical Saliency\n"
        "  vs. Shortcut Risk Check",
        facecolor="#F1F5F9",
        edgecolor="#475569",
    )

    _draw_arrow(ax, (0.76, 0.64), (0.80, 0.64))
    _draw_arrow(ax, (0.76, 0.255), (0.80, 0.255))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
