"""Grad-CAM attribution and anatomical lung-focus verification."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from cxr_dg.data.dataset import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from cxr_dg.models.backbones import get_cam_target_layer


class GradCAM:
    """Gradient-weighted Class Activation Mapping for binary logit classifiers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self.activations = output
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(self, "gradients", grad))

    def remove(self) -> None:
        """Detach registered forward hook."""
        self._handle.remove()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Compute normalized Grad-CAM heatmaps and predicted probabilities."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze(1)
        logit.sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]

        cam_min = cam.amin(dim=(1, 2), keepdim=True)
        cam_max = cam.amax(dim=(1, 2), keepdim=True)
        norm_cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return norm_cam.detach().cpu().numpy(), torch.sigmoid(logit.detach()).cpu().numpy()


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Invert ImageNet normalization for RGB visualization."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def compute_lung_focus(
    model: nn.Module,
    model_name: str,
    external_df: pd.DataFrame,
    cache: dict[str, np.ndarray],
    image_size: int,
    device: torch.device,
    max_samples: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Measure fraction of Grad-CAM energy inside anatomical lung segmentation masks."""
    cam = GradCAM(model, get_cam_target_layer(model, model_name))
    _, eval_tf = build_transforms(image_size)
    subset = external_df.sample(min(max_samples, len(external_df)), random_state=seed)
    rows: list[dict[str, float | int]] = []

    try:
        for _, row in subset.iterrows():
            mask_path = row.path.replace("/images/", "/masks/").replace("\\images\\", "\\masks\\")
            if not os.path.exists(mask_path):
                continue
            with Image.open(mask_path) as mask_img:
                mask = (
                    np.array(mask_img.convert("L").resize((image_size, image_size), Image.NEAREST))
                    > 127
                )
            x = eval_tf(Image.fromarray(cache[row.path])).unsqueeze(0).to(device)
            heatmap, _ = cam(x)
            cam_map = heatmap[0]
            if cam_map.sum() <= 0 or mask.sum() == 0:
                continue
            rows.append(
                {
                    "label": int(row.label),
                    "lung_cam_share": float((cam_map * mask).sum() / cam_map.sum()),
                    "lung_area_share": float(mask.mean()),
                }
            )
    finally:
        cam.remove()

    return pd.DataFrame(rows)
