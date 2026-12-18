"""Unit tests for discrimination, calibration, threshold, and CI metrics."""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.evaluation.metrics import (
    bootstrap_ci,
    compute_metrics,
    ece_score,
    evaluate_run,
    youden_threshold,
)


class TestMetrics(unittest.TestCase):
    def test_perfect_separation_metrics(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
        thr = youden_threshold(y, p)
        self.assertGreater(thr, 0.2)
        self.assertLessEqual(thr, 0.8)

        m = compute_metrics(y, p, thr)
        self.assertAlmostEqual(m["auroc"], 1.0, places=6)
        self.assertAlmostEqual(m["auprc"], 1.0, places=6)
        self.assertAlmostEqual(m["bal_acc"], 1.0, places=6)
        self.assertAlmostEqual(m["sens"], 1.0, places=6)
        self.assertAlmostEqual(m["spec"], 1.0, places=6)
        self.assertAlmostEqual(m["mcc"], 1.0, places=6)

    def test_ece_zero_when_bin_means_match(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(ece_score(y, p, bins=10), 0.0, places=6)

    def test_bootstrap_and_evaluate_run(self) -> None:
        rng = np.random.RandomState(42)
        y_int = np.array([0] * 30 + [1] * 30)
        p_int = np.concatenate([rng.uniform(0.05, 0.35, 30), rng.uniform(0.65, 0.95, 30)])
        y_ext = np.array([0] * 40 + [1] * 20)
        p_ext = np.concatenate([rng.uniform(0.1, 0.5, 40), rng.uniform(0.6, 0.95, 20)])
        mask = np.array([True] * 20 + [False] * 10 + [True] * 20 + [False] * 10)

        ci = bootstrap_ci(y_int, p_int, thr=0.5, n_samples=50, seed=0)
        self.assertLessEqual(ci["auroc_lo"], ci["auroc_hi"])
        self.assertLessEqual(ci["bal_acc_lo"], ci["bal_acc_hi"])

        rows = evaluate_run(
            model_name="resnet50",
            seed=42,
            preds={"internal_test": p_int, "external": p_ext},
            thr=0.5,
            internal_labels=y_int,
            external_labels=y_ext,
            viral_only_mask=mask,
            bootstrap_samples=30,
        )
        self.assertEqual([r["dataset"] for r in rows], [
            "internal_test",
            "internal_test_viral_only",
            "external_viral",
        ])


if __name__ == "__main__":
    unittest.main()
