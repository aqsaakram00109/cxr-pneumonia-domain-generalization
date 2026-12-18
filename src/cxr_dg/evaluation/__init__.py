"""Evaluation metrics, calibration, bootstrap CIs, and cross-seed aggregation."""

from cxr_dg.evaluation.aggregation import (
    compute_generalization_gap,
    compute_mean_sd_table,
    compute_seed_ensembles,
)
from cxr_dg.evaluation.metrics import (
    bootstrap_ci,
    build_eval_subsets,
    compute_metrics,
    ece_score,
    evaluate_run,
    youden_threshold,
)

__all__ = [
    "ece_score",
    "youden_threshold",
    "compute_metrics",
    "bootstrap_ci",
    "build_eval_subsets",
    "evaluate_run",
    "compute_mean_sd_table",
    "compute_seed_ensembles",
    "compute_generalization_gap",
]
