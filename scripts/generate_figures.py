"""Generate summary figures directly from exported CSV tables."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.visualization.summary_plots import (
    plot_adaptation_comparison,
    plot_lung_focus_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render CSV-based summary figures.")
    parser.add_argument("--tables-dir", type=str, default=str(REPO_ROOT / "outputs" / "tables"))
    parser.add_argument("--figures-dir", type=str, default=str(REPO_ROOT / "outputs" / "figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.figures_dir, exist_ok=True)

    lf_path = os.path.join(args.tables_dir, "lung_focus.csv")
    if os.path.exists(lf_path):
        plot_lung_focus_summary(pd.read_csv(lf_path), os.path.join(args.figures_dir, "fig_lung_focus.png"))

    adapt_path = os.path.join(args.tables_dir, "adaptation.csv")
    if os.path.exists(adapt_path):
        plot_adaptation_comparison(pd.read_csv(adapt_path), os.path.join(args.figures_dir, "fig_adaptation.png"))

    print("Generated summary figures in:", args.figures_dir)


if __name__ == "__main__":
    main()
