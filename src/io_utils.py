"""Seeding, results directories, and save helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.classes import classes_from_indices


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_results_dirs(results_dir: Path) -> None:
    for sub in ("models", "metrics", "predictions", "figures"):
        (results_dir / sub).mkdir(parents=True, exist_ok=True)


def assert_results_dir_writable(
    results_dir: Path,
    *,
    mode: str = "train",
    force: bool = False,
) -> None:
    """Refuse accidental overwrites of prior runs and never write into archives/.

    mode:
      - "train": block if a checkpoint or training/eval artifacts already exist
      - "evaluate": block if eval artifacts exist (model may already be present)
    """
    resolved = results_dir.resolve()
    parts = {p.lower() for p in resolved.parts}
    if "archives" in parts:
        raise RuntimeError(
            f"Refusing to write into archives/: {resolved}\n"
            "Archives are frozen. Point paths.results_dir at a new folder "
            "(e.g. ./results_unified_centralized)."
        )

    if mode == "train":
        candidates = (
            *sorted((resolved / "models").glob("*_best.keras")),
            resolved / "metrics" / "metrics.json",
            resolved / "metrics" / "training_history.json",
            resolved / "predictions" / "test_predictions.csv",
        )
    elif mode == "evaluate":
        candidates = (
            resolved / "metrics" / "metrics.json",
            resolved / "predictions" / "test_predictions.csv",
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    existing = [p for p in candidates if p.is_file()]
    if existing and not force:
        listed = "\n".join(f"  - {p}" for p in existing)
        raise FileExistsError(
            f"results_dir already contains experiment outputs:\n{listed}\n"
            "Choose a new paths.results_dir in config, or pass --force to overwrite."
        )


def save_classes(class_indices: dict[str, int], path: Path) -> list[str]:
    classes = classes_from_indices(class_indices)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "class_indices": class_indices}, f, indent=2)
    return classes


def load_classes(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["classes"]


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
