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
