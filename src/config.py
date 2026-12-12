"""Load and validate config.yaml."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")

# Backbones supported by src.model.build_model (kept here so configs are validated
# without importing TensorFlow).
BACKBONES = ("inceptionv3", "resnet50", "inceptionresnetv2")
DEFAULT_BACKBONE = "inceptionv3"


@dataclass(frozen=True)
class PathsConfig:
    dataset_dir: Path
    train_dir: Path
    val_dir: Path
    test_dir: Path
    results_dir: Path
    # Optional: read the model from another run (e.g. evaluating a trained model on
    # an external test set without copying it). Defaults to <results_dir>/models.
    model_dir: Path | None = None
    # Backbone name, used in the model file names (<backbone>_best.keras). Filled from
    # training.backbone by load_config.
    backbone: str = DEFAULT_BACKBONE

    @property
    def models_dir(self) -> Path:
        return self.model_dir if self.model_dir is not None else self.results_dir / "models"

    @property
    def metrics_dir(self) -> Path:
        return self.results_dir / "metrics"

    @property
    def predictions_dir(self) -> Path:
        return self.results_dir / "predictions"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def model_path(self) -> Path:
        return self.models_dir / f"{self.backbone}_best.keras"

    @property
    def classes_path(self) -> Path:
        return self.models_dir / f"{self.backbone}_classes.json"


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch: int
    img_size: int
    head_epochs: int
    finetune_epochs: int
    head_lr: float
    finetune_lr: float
    finetune_freeze_fraction: float
    # Oversample the training split so every class has as many images as the largest
    # one; the random augmentation makes the repeats differ. Off by default.
    balance_classes: bool = False
    # Pretrained backbone (see BACKBONES). Configs without this key use InceptionV3.
    backbone: str = DEFAULT_BACKBONE


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig
    training: TrainingConfig


def _resolve_vars(value: str, context: dict[str, str]) -> str:
    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in context:
            raise ValueError(f"Unknown config variable: ${{{key}}}")
        return context[key]

    prev = None
    current = value
    while prev != current:
        prev = current
        current = _VAR_PATTERN.sub(replacer, current)
    return current


def _resolve_dict(raw: dict, base_dir: Path) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            raise ValueError(f"Expected string value for paths.{key}, got {type(value)}")
        resolved[key] = _resolve_vars(value, resolved)

    for key, value in resolved.items():
        path = Path(value)
        if not path.is_absolute():
            resolved[key] = str((base_dir / path).resolve())
        else:
            resolved[key] = str(path.resolve())

    return resolved


def load_config(config_path: str | Path) -> AppConfig:
    config_path = Path(config_path).resolve()
    base_dir = config_path.parent

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    paths_raw = _resolve_dict(raw["paths"], base_dir)
    training_raw = raw["training"]

    backbone = str(training_raw.get("backbone", DEFAULT_BACKBONE)).lower()
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown training.backbone {backbone!r}. Expected one of {BACKBONES}.")

    paths = PathsConfig(
        dataset_dir=Path(paths_raw["dataset_dir"]),
        train_dir=Path(paths_raw["train_dir"]),
        val_dir=Path(paths_raw["val_dir"]),
        test_dir=Path(paths_raw["test_dir"]),
        results_dir=Path(paths_raw["results_dir"]),
        model_dir=Path(paths_raw["model_dir"]) if "model_dir" in paths_raw else None,
        backbone=backbone,
    )

    for name, path in [
        ("train_dir", paths.train_dir),
        ("val_dir", paths.val_dir),
        ("test_dir", paths.test_dir),
    ]:
        if not path.is_dir():
            raise FileNotFoundError(f"Configured {name} does not exist: {path}")

    training = TrainingConfig(
        seed=int(training_raw["seed"]),
        batch=int(training_raw["batch"]),
        img_size=int(training_raw["img_size"]),
        head_epochs=int(training_raw["head_epochs"]),
        finetune_epochs=int(training_raw["finetune_epochs"]),
        head_lr=float(training_raw["head_lr"]),
        finetune_lr=float(training_raw["finetune_lr"]),
        finetune_freeze_fraction=float(training_raw["finetune_freeze_fraction"]),
        balance_classes=bool(training_raw.get("balance_classes", False)),
        backbone=backbone,
    )

    return AppConfig(paths=paths, training=training)
