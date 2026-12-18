"""Generate End-to-End Pipeline and Model Architecture PNG diagrams."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.visualization.diagrams import generate_architecture_diagram, generate_pipeline_diagram


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render pipeline and architecture diagrams.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "outputs" / "figures"),
        help="Destination directory for fig_pipeline.png and fig_architecture.png.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    pipeline_path = out_dir / "fig_pipeline.png"
    arch_path = out_dir / "fig_architecture.png"

    generate_pipeline_diagram(str(pipeline_path))
    generate_architecture_diagram(str(arch_path))
    print(f"Saved diagrams:\n  - {pipeline_path}\n  - {arch_path}")


if __name__ == "__main__":
    main()
