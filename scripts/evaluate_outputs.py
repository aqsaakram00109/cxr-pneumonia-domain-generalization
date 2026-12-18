"""Recompute summary statistics from saved per-run and ensemble CSV outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.evaluation.aggregation import compute_generalization_gap, compute_mean_sd_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and summarize saved experiment CSVs without retraining."
    )
    parser.add_argument(
        "--tables-dir",
        type=str,
        default=str(REPO_ROOT / "outputs" / "tables"),
        help="Directory containing results_per_run.csv and results_ensemble.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tables_dir = Path(args.tables_dir)

    per_run_path = tables_dir / "results_per_run.csv"
    ensemble_path = tables_dir / "results_ensemble.csv"
    lung_focus_path = tables_dir / "lung_focus.csv"

    if per_run_path.exists():
        per_run_df = pd.read_csv(per_run_path)
        mean_sd = compute_mean_sd_table(per_run_df)
        print("=== Recomputed Mean ± SD Table ===")
        print(mean_sd.to_string())

    if ensemble_path.exists():
        ens_df = pd.read_csv(ensemble_path)
        models = [m.replace("_ensemble", "") for m in ens_df["model"].unique()]
        gap_df = compute_generalization_gap(models, ens_df)
        print("\n=== Recomputed Generalization Gap ===")
        print(gap_df.to_string(index=False))

    if lung_focus_path.exists():
        lf_df = pd.read_csv(lung_focus_path)
        summary = (
            lf_df.groupby("label")[["lung_cam_share", "lung_area_share"]]
            .agg(["count", "mean", "std"])
            .rename(index={0: "NORMAL", 1: "PNEUMONIA"})
        )
        print("\n=== Lung Focus Summary ===")
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
