"""Deterministic seeding and compute device selection."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(allow_cpu: bool = False):
    """Select CUDA if available, or CPU when explicitly allowed."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
    elif not allow_cpu:
        raise RuntimeError(
            "No GPU detected. Attach a CUDA GPU or pass `--allow-cpu` / use `configs/cpu.yaml`."
        )
    return device, use_amp
