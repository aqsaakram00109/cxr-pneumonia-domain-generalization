"""Few-shot stratified external domain adaptation experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from cxr_dg.config import ExperimentConfig
from cxr_dg.evaluation.metrics import compute_metrics, youden_threshold
from cxr_dg.models.backbones import build_model
from cxr_dg.training.trainer import predict_probabilities, train_model


def run_few_shot_adaptation(
    best_model_name: str,
    seed: int,
    checkpoint_path: str,
    external_df: pd.DataFrame,
    val_df: pd.DataFrame,
    val_preds: np.ndarray,
    cache: dict[str, np.ndarray],
    cfg: ExperimentConfig,
    device: torch.device,
    use_amp: bool,
) -> pd.DataFrame:
    """Compare zero-shot vs few-shot adapted performance on held-out external samples."""
    init_state = torch.load(checkpoint_path, map_location="cpu")
    zs_model = build_model(best_model_name, pretrained=False, dropout=cfg.training.dropout).to(device)
    zs_model.load_state_dict(init_state)
    zs_threshold = youden_threshold(val_df.label.values, val_preds)

    rows: list[dict] = []
    for frac in cfg.adaptation.fractions:
        heldout_df, adapt_df = train_test_split(
            external_df,
            test_size=frac,
            stratify=external_df.label,
            random_state=0,
        )
        adapt_train, adapt_val = train_test_split(
            adapt_df,
            test_size=cfg.adaptation.val_fraction,
            stratify=adapt_df.label,
            random_state=0,
        )
        heldout_df = heldout_df.reset_index(drop=True)
        adapt_train = adapt_train.reset_index(drop=True)
        adapt_val = adapt_val.reset_index(drop=True)

        zs_probs = predict_probabilities(zs_model, heldout_df, cache, cfg, device, use_amp)
        zs_metrics = compute_metrics(
            heldout_df.label.values, zs_probs, zs_threshold, ece_bins=cfg.evaluation.ece_bins
        )
        zs_metrics.update(setting="zero-shot", frac=frac)
        rows.append(zs_metrics)

        adapted_model, _ = train_model(
            name=best_model_name,
            seed=seed,
            train_df=adapt_train,
            val_df=adapt_val,
            cache=cache,
            cfg=cfg,
            device=device,
            use_amp=use_amp,
            init_state=init_state,
            epochs=cfg.adaptation.epochs,
            lr=cfg.adaptation.learning_rate,
            patience=cfg.adaptation.patience,
            verbose=False,
        )
        adapt_val_probs = predict_probabilities(
            adapted_model, adapt_val, cache, cfg, device, use_amp
        )
        adapt_thr = youden_threshold(adapt_val.label.values, adapt_val_probs)
        adapt_probs = predict_probabilities(
            adapted_model, heldout_df, cache, cfg, device, use_amp
        )
        adapt_metrics = compute_metrics(
            heldout_df.label.values, adapt_probs, adapt_thr, ece_bins=cfg.evaluation.ece_bins
        )
        adapt_metrics.update(setting="adapted", frac=frac)
        rows.append(adapt_metrics)

        del adapted_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cols = ["frac", "setting", "n", "acc", "bal_acc", "sens", "spec", "f1", "auroc", "auprc"]
    return pd.DataFrame(rows)[cols].round(4)
