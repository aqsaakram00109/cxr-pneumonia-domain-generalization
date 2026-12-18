"""Grad-CAM saliency generation and quantitative lung-mask focus evaluation."""

from cxr_dg.explainability.gradcam import GradCAM, compute_lung_focus, denormalize_image

__all__ = ["GradCAM", "denormalize_image", "compute_lung_focus"]
