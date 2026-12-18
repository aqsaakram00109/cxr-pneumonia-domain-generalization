"""Integration tests verifying aggregation functions against saved result tables."""

import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.evaluation.aggregation import compute_generalization_gap, compute_mean_sd_table


class TestAggregation(unittest.TestCase):
    def test_recomputed_tables_match_saved_outputs(self) -> None:
        tables_dir = REPO_ROOT / "outputs" / "tables"
        per_run = pd.read_csv(tables_dir / "results_per_run.csv")
        saved_mean_sd = pd.read_csv(tables_dir / "results_mean_sd.csv").set_index(["model", "dataset"])
        recomputed_mean_sd = compute_mean_sd_table(per_run)

        for idx in saved_mean_sd.index:
            self.assertEqual(
                saved_mean_sd.loc[idx, "auroc"],
                recomputed_mean_sd.loc[idx, "auroc"],
            )

        ens = pd.read_csv(tables_dir / "results_ensemble.csv")
        saved_gap = pd.read_csv(tables_dir / "generalization_gap.csv")
        recomputed_gap = compute_generalization_gap(
            ["resnet50", "densenet121", "efficientnet_b0"], ens
        )
        pd.testing.assert_frame_equal(saved_gap, recomputed_gap)


if __name__ == "__main__":
    unittest.main()
