"""Multi-seed aggregation, probability ensembling, and generalization gap tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr_dg.evaluation.metrics import evaluate_run, youden_threshold

SUMMARY_METRICS = ["acc", "bal_acc", "sens", "spec", "f1", "mcc", "auroc", "auprc", "ece"]


def compute_mean_sd_table(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into formatted 'mean +/- sd' strings."""
    grouped = per_run_df.groupby(["model", "dataset"])[SUMMARY_METRICS].agg(["mean", "std"])
    out = pd.DataFrame(index=grouped.index)
    for metric in SUMMARY_METRICS:
        means = grouped[metric]["mean"]
        stds = grouped[metric]["std"]
        out[metric] = [
            f"{mean:.3f} ± {0.0 if np.isnan(std) else std:.3f}"
            for mean, std in zip(means, stds)
        ]
    return out


def compute_seed_ensembles(
    models: list[str],
    seeds: list[int],
    all_preds: dict[tuple[str, int], dict],
    val_labels: np.ndarray,
    internal_labels: np.ndarray,
    external_labels: np.ndarray,
    viral_only_mask: np.ndarray,
    ece_bins: int = 10,
    bootstrap_samples: int = 300,
    bootstrap_seed: int = 0,
) -> tuple[dict[str, dict], pd.DataFrame]:
    """Average predicted probabilities across seeds per backbone and evaluate."""
    ensembles: dict[str, dict] = {}
    rows: list[dict] = []

    for model_name in models:
        seed_preds = [all_preds[(model_name, seed)] for seed in seeds]
        averaged = {
            split: np.mean([pred[split] for pred in seed_preds], axis=0)
            for split in ("val", "internal_test", "external")
        }
        thr = youden_threshold(val_labels, averaged["val"])
        averaged["thr"] = thr
        ensembles[model_name] = averaged
        rows.extend(
            evaluate_run(
                model_name=f"{model_name}_ensemble",
                seed="ens",
                preds=averaged,
                thr=thr,
                internal_labels=internal_labels,
                external_labels=external_labels,
                viral_only_mask=viral_only_mask,
                ece_bins=ece_bins,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            )
        )

    return ensembles, pd.DataFrame(rows)


def compute_generalization_gap(models: list[str], ensemble_df: pd.DataFrame) -> pd.DataFrame:
    """Quantify matched viral AUROC and balanced accuracy drops from internal to external."""
    gap_rows = []
    for model_name in models:
        sub = ensemble_df[ensemble_df.model == f"{model_name}_ensemble"].set_index("dataset")
        gap_rows.append(
            {
                "model": model_name,
                "auroc_internal": sub.loc["internal_test", "auroc"],
                "auroc_internal_viral": sub.loc["internal_test_viral_only", "auroc"],
                "auroc_external": sub.loc["external_viral", "auroc"],
                "gap_auroc_matched": (
                    sub.loc["internal_test_viral_only", "auroc"]
                    - sub.loc["external_viral", "auroc"]
                ),
                "balacc_internal": sub.loc["internal_test", "bal_acc"],
                "balacc_external": sub.loc["external_viral", "bal_acc"],
                "gap_balacc": (
                    sub.loc["internal_test", "bal_acc"] - sub.loc["external_viral", "bal_acc"]
                ),
                "sens_external": sub.loc["external_viral", "sens"],
                "spec_external": sub.loc["external_viral", "spec"],
            }
        )
    return pd.DataFrame(gap_rows).round(4)
