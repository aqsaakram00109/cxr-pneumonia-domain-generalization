"""Structured configuration dataclasses and YAML/profile loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DataConfig:
    """Dataset handles, splitting parameters, and caching settings."""

    kermany_handle: str = "paultimothymooney/chest-xray-pneumonia"
    external_handle: str = "tawsifurrahman/covid19-radiography-database"
    val_size: float = 0.15
    split_seed: int = 0
    image_size: int = 224
    num_workers: int = 0
    cache_threads: int = 8


@dataclass
class TrainingConfig:
    """Backbone selection, optimization, and early-stopping settings."""

    models: list[str] = field(
        default_factory=lambda: ["resnet50", "densenet121", "efficientnet_b0"]
    )
    seeds: list[int] = field(default_factory=lambda: [42, 43, 44])
    batch_size: int = 32
    epochs: int = 12
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 4
    dropout: float = 0.3
    onecycle_pct_start: float = 0.15


@dataclass
class EvaluationConfig:
    """Calibration and bootstrap confidence interval settings."""

    ece_bins: int = 10
    bootstrap_samples: int = 300
    bootstrap_seed: int = 0


@dataclass
class ExplainabilityConfig:
    """Grad-CAM and anatomical lung-focus analysis settings."""

    gradcam_samples_per_class: int = 3
    lung_focus_samples: int = 200
    lung_focus_seed: int = 0


@dataclass
class AdaptationConfig:
    """Few-shot external domain adaptation settings."""

    fractions: list[float] = field(default_factory=lambda: [0.05, 0.10])
    val_fraction: float = 0.20
    epochs: int = 3
    learning_rate: float = 1e-4
    patience: int = 3


@dataclass
class ExperimentConfig:
    """Top-level configuration for the external validation pipeline."""

    profile: str = "full"
    quick: bool = False
    allow_cpu: bool = False
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    adaptation: AdaptationConfig = field(default_factory=AdaptationConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a plain nested dictionary."""
        return asdict(self)


PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "full": {},
    "fast": {
        "profile": "fast",
        "output_dir": "outputs_fast",
        "training": {
            "models": ["resnet50", "efficientnet_b0"],
            "seeds": [42],
            "epochs": 8,
            "patience": 3,
        },
    },
    "cpu": {
        "profile": "cpu",
        "allow_cpu": True,
        "output_dir": "outputs_cpu",
        "data": {"image_size": 128},
        "training": {
            "models": ["efficientnet_b0"],
            "seeds": [42],
            "epochs": 6,
            "patience": 3,
        },
    },
    "quick": {
        "profile": "quick",
        "quick": True,
        "allow_cpu": True,
        "output_dir": "outputs_quick",
        "training": {
            "models": ["resnet50"],
            "seeds": [42],
            "epochs": 1,
            "patience": 1,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested configuration dictionaries."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file using PyYAML."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load YAML config files. Install with `pip install PyYAML`."
        ) from exc
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(loaded).__name__}")
    return loaded


def load_config(
    config_path: str | Path | None = None,
    profile: str | None = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from defaults, optional YAML file, and optional profile."""
    merged = ExperimentConfig().to_dict()

    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")
        merged = _deep_merge(merged, _read_yaml(cfg_file))

    active_profile = profile or merged.get("profile", "full")
    if active_profile not in PROFILE_PRESETS:
        raise ValueError(
            f"Unknown profile '{active_profile}'. Choose from {sorted(PROFILE_PRESETS)}."
        )
    if config_path is None and active_profile in PROFILE_PRESETS:
        merged = _deep_merge(merged, PROFILE_PRESETS[active_profile])
    elif profile is not None:
        merged = _deep_merge(merged, PROFILE_PRESETS[profile])

    return ExperimentConfig(
        profile=merged["profile"],
        quick=merged["quick"],
        allow_cpu=merged["allow_cpu"],
        output_dir=merged["output_dir"],
        data=DataConfig(**merged["data"]),
        training=TrainingConfig(**merged["training"]),
        evaluation=EvaluationConfig(**merged["evaluation"]),
        explainability=ExplainabilityConfig(**merged["explainability"]),
        adaptation=AdaptationConfig(**merged["adaptation"]),
    )
