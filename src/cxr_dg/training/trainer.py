"""Mixed-precision model training, early stopping on validation AUROC, and inference."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from cxr_dg.config import ExperimentConfig
from cxr_dg.data.dataset import build_transforms, make_dataloader
from cxr_dg.models.backbones import build_model
from cxr_dg.utils.reproducibility import set_seed


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    df: pd.DataFrame,
    cache: dict[str, np.ndarray],
    cfg: ExperimentConfig,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    """Run batched inference and return sigmoid pneumonia probabilities."""
    _, eval_tf = build_transforms(cfg.data.image_size)
    loader = make_dataloader(
        df=df,
        cache=cache,
        transform=eval_tf,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    probs: list[np.ndarray] = []
    for x, _, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float().squeeze(1)).cpu().numpy())
    return np.concatenate(probs)


def train_model(
    name: str,
    seed: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cache: dict[str, np.ndarray],
    cfg: ExperimentConfig,
    device: torch.device,
    use_amp: bool,
    init_state: dict[str, Any] | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    patience: int | None = None,
    save_as: str | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, pd.DataFrame]:
    """Fine-tune a backbone with class-weighted BCE, OneCycleLR, and AUROC early stopping."""
    set_seed(seed)
    n_epochs = epochs or cfg.training.epochs
    learning_rate = lr or cfg.training.learning_rate
    patience_limit = patience or cfg.training.patience

    model = build_model(
        name, pretrained=(init_state is None), dropout=cfg.training.dropout
    ).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)

    pos_count = max(int((train_df.label == 1).sum()), 1)
    neg_count = int((train_df.label == 0).sum())
    pos_weight = torch.tensor(neg_count / pos_count, dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=cfg.training.weight_decay
    )
    train_tf, _ = build_transforms(cfg.data.image_size)
    train_loader = make_dataloader(
        df=train_df,
        cache=cache,
        transform=train_tf,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=seed,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        total_steps=n_epochs * len(train_loader),
        pct_start=cfg.training.onecycle_pct_start,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        t_start = time.time()

        for x, y, _ in tqdm(train_loader, leave=False, desc=f"{name} s{seed} ep{epoch + 1}/{n_epochs}"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x).squeeze(1).float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item()) * len(y)
            total_samples += len(y)

        val_probs = predict_probabilities(model, val_df, cache, cfg, device, use_amp)
        val_auc = float(roc_auc_score(val_df.label.values, val_probs))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(total_samples, 1),
                "val_auroc": val_auc,
            }
        )
        if verbose:
            print(
                f"[{name} seed {seed}] epoch {epoch + 1:02d} | "
                f"train loss {total_loss / max(total_samples, 1):.4f} | "
                f"val AUROC {val_auc:.4f} | {time.time() - t_start:.0f}s"
            )

        if val_auc > best_auc:
            best_auc = val_auc
            stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= patience_limit:
                if verbose:
                    print("Early stopping triggered.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        if save_as:
            torch.save(best_state, save_as)

    return model, pd.DataFrame(history)
