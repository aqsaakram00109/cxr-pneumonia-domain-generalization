"""Pretrained CNN backbone construction for binary pneumonia classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("resnet50", "densenet121", "efficientnet_b0")


def _disable_inplace_activations(module: nn.Module) -> None:
    """Disable inplace ReLU/SiLU so backward hooks for Grad-CAM never fail."""
    for sub in module.modules():
        if isinstance(sub, (nn.ReLU, nn.SiLU)):
            sub.inplace = False


def build_model(name: str, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """Construct an ImageNet-pretrained backbone with a Dropout + linear binary head."""
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, 1))
    elif name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.classifier.in_features, 1)
        )
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    else:
        raise ValueError(
            f"Unsupported backbone '{name}'. Expected one of {SUPPORTED_BACKBONES}."
        )

    _disable_inplace_activations(model)
    return model


def get_cam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Return the final convolutional block used for Grad-CAM extraction."""
    if name == "resnet50":
        return model.layer4[-1]
    if name == "densenet121":
        return model.features.denseblock4
    if name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unknown model name for Grad-CAM: {name}")


def count_parameters(model: nn.Module) -> int:
    """Count total parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters())


def load_checkpoint(
    name: str,
    checkpoint_path: str,
    device: torch.device,
    dropout: float = 0.3,
) -> nn.Module:
    """Load saved weights into an architecture and switch to eval mode."""
    model = build_model(name, pretrained=False, dropout=dropout)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    return model.to(device).eval()
