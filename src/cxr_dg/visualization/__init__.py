"""Publication figures and pipeline/architecture diagram generators."""

from cxr_dg.visualization.diagrams import generate_architecture_diagram, generate_pipeline_diagram

__all__ = [
    "generate_pipeline_diagram",
    "generate_architecture_diagram",
    "plot_domain_samples",
    "plot_roc_curves",
    "plot_training_curves",
    "plot_generalization_gap",
    "plot_calibration_and_confusion",
    "plot_gradcam_grid",
]


def __getattr__(name: str):
    if name in {
        "plot_domain_samples",
        "plot_roc_curves",
        "plot_training_curves",
        "plot_generalization_gap",
        "plot_calibration_and_confusion",
        "plot_gradcam_grid",
    }:
        from cxr_dg.visualization import plots

        return getattr(plots, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
