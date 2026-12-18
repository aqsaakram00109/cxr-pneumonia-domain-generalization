"""Discrimination, thresholded classification, calibration, and bootstrap CI metrics."""

from __future__ import annotations

import numpy as np


def _roc_curve_np(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve (FPR, TPR, thresholds) in pure NumPy."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    desc_idx = np.argsort(-p, kind="mergesort")
    p_sorted = p[desc_idx]
    y_sorted = y[desc_idx]

    distinct_indices = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct_indices, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[np.inf, p_sorted[threshold_idxs]]

    total_pos = max(int(tps[-1]), 1)
    total_neg = max(int(fps[-1]), 1)
    return fps / total_neg, tps / total_pos, thresholds


def _auroc_score(y: np.ndarray, p: np.ndarray) -> float:
    """Compute Area Under the ROC Curve."""
    fpr, tpr, _ = _roc_curve_np(y, p)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(tpr, fpr))


def _auprc_score(y: np.ndarray, p: np.ndarray) -> float:
    """Compute step-wise Average Precision (AUPRC)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    desc_idx = np.argsort(-p, kind="mergesort")
    p_sorted = p[desc_idx]
    y_sorted = y[desc_idx]

    distinct_indices = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct_indices, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    total_pos = max(int(tps[-1]), 1)

    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / total_pos

    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def ece_score(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    bin_ids = np.digitize(p, bin_edges)
    ece = 0.0
    for b in range(bins):
        mask = bin_ids == b
        if mask.any():
            ece += float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
    return float(ece)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Find optimal binary decision threshold maximizing Youden's J (TPR - FPR)."""
    fpr, tpr, thresholds = _roc_curve_np(np.asarray(y, dtype=int), np.asarray(p, dtype=float))
    best_thr = thresholds[int(np.argmax(tpr - fpr))]
    return float(np.clip(best_thr, 0.0, 1.0))


def compute_metrics(
    y: np.ndarray,
    p: np.ndarray,
    thr: float,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Compute discrimination, thresholded performance, and calibration metrics."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    pred = (p_arr >= thr).astype(int)

    tp = int(np.sum((y_arr == 1) & (pred == 1)))
    tn = int(np.sum((y_arr == 0) & (pred == 0)))
    fp = int(np.sum((y_arr == 0) & (pred == 1)))
    fn = int(np.sum((y_arr == 1) & (pred == 0)))

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0

    mcc_denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float(((tp * tn) - (fp * fn)) / mcc_denom) if mcc_denom > 0 else 0.0
    brier = float(np.mean((p_arr - y_arr) ** 2))

    return {
        "n": int(len(y_arr)),
        "prevalence": float(y_arr.mean()),
        "acc": float((tp + tn) / len(y_arr)),
        "bal_acc": float((sens + spec) / 2.0),
        "sens": float(sens),
        "spec": float(spec),
        "precision": float(prec),
        "f1": float(f1),
        "mcc": float(mcc),
        "auroc": _auroc_score(y_arr, p_arr),
        "auprc": _auprc_score(y_arr, p_arr),
        "brier": brier,
        "ece": ece_score(y_arr, p_arr, bins=ece_bins),
    }


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    thr: float,
    n_samples: int = 300,
    seed: int = 0,
) -> dict[str, float]:
    """Compute non-parametric 95% bootstrap confidence intervals for AUROC and balanced accuracy."""
    rng = np.random.RandomState(seed)
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    aurocs: list[float] = []
    bal_accs: list[float] = []

    for _ in range(n_samples):
        idx = rng.randint(0, len(y_arr), len(y_arr))
        yy, pp = y_arr[idx], p_arr[idx]
        if yy.min() == yy.max():
            continue
        aurocs.append(_auroc_score(yy, pp))
        pred = (pp >= thr).astype(int)
        tp = np.sum((yy == 1) & (pred == 1))
        fn = np.sum((yy == 1) & (pred == 0))
        tn = np.sum((yy == 0) & (pred == 0))
        fp = np.sum((yy == 0) & (pred == 1))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        bal_accs.append(float((sens + spec) / 2.0))

    return {
        "auroc_lo": float(np.percentile(aurocs, 2.5)),
        "auroc_hi": float(np.percentile(aurocs, 97.5)),
        "bal_acc_lo": float(np.percentile(bal_accs, 2.5)),
        "bal_acc_hi": float(np.percentile(bal_accs, 97.5)),
    }


def build_eval_subsets(
    internal_labels: np.ndarray,
    external_labels: np.ndarray,
    viral_only_mask: np.ndarray,
    preds: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Package internal, viral-matched internal, and external evaluation cohorts."""
    return {
        "internal_test": (internal_labels, preds["internal_test"]),
        "internal_test_viral_only": (
            internal_labels[viral_only_mask],
            preds["internal_test"][viral_only_mask],
        ),
        "external_viral": (external_labels, preds["external"]),
    }


def evaluate_run(
    model_name: str,
    seed: int | str,
    preds: dict[str, np.ndarray],
    thr: float,
    internal_labels: np.ndarray,
    external_labels: np.ndarray,
    viral_only_mask: np.ndarray,
    ece_bins: int = 10,
    bootstrap_samples: int = 300,
    bootstrap_seed: int = 0,
) -> list[dict]:
    """Evaluate a single run or ensemble across all three test cohorts."""
    rows = []
    subsets = build_eval_subsets(internal_labels, external_labels, viral_only_mask, preds)
    for dataset_name, (y_true, y_prob) in subsets.items():
        metrics_row = compute_metrics(y_true, y_prob, thr, ece_bins=ece_bins)
        metrics_row.update(
            bootstrap_ci(
                y_true,
                y_prob,
                thr,
                n_samples=bootstrap_samples,
                seed=bootstrap_seed,
            )
        )
        metrics_row.update(model=model_name, seed=seed, dataset=dataset_name, thr=float(thr))
        rows.append(metrics_row)
    return rows
