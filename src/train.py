"""Two-phase transfer-learning training (backbone from the config) and artifact persistence."""

from __future__ import annotations

from typing import Any

import pandas as pd
from tensorflow import keras

from src.config import AppConfig
from src.data import balance_by_oversampling, make_df, make_generators
from src.evaluate import evaluate_on_test, save_evaluation_artifacts
from src.io_utils import ensure_results_dirs, save_classes, save_json, set_seed
from src.model import build_model, compile_model, freeze_base_for_finetune


def _make_callbacks(model_path: str) -> list[keras.callbacks.Callback]:
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]


def _merge_histories(
    phase1: dict[str, list[float]],
    phase2: dict[str, list[float]],
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key in phase1:
        merged[f"phase1_{key}"] = phase1[key]
    for key in phase2:
        merged[f"phase2_{key}"] = phase2[key]
    merged["phase2_start_epoch"] = len(phase1.get("loss", []))
    return merged


def train_model(config: AppConfig) -> keras.Model:
    set_seed(config.training.seed)
    ensure_results_dirs(config.paths.results_dir)

    train_df = make_df(config.paths.train_dir)
    val_df = make_df(config.paths.val_dir)
    test_df = make_df(config.paths.test_dir)

    classes = sorted(train_df["label"].unique())
    if config.training.balance_classes:
        before = train_df["label"].value_counts().sort_index().to_dict()
        train_df = balance_by_oversampling(train_df, seed=config.training.seed)
        print(f"Balanced training split by oversampling: {before} -> "
              f"{train_df['label'].value_counts().sort_index().to_dict()}")
    assert len(classes) == 6, f"Expected 6 classes, got {len(classes)}: {classes}"

    train_gen, val_gen, test_gen = make_generators(
        train_df,
        val_df,
        test_df,
        classes=classes,
        img_size=config.training.img_size,
        batch=config.training.batch,
        seed=config.training.seed,
    )

    print(f"Backbone: {config.training.backbone} | input size: {config.training.img_size}")
    model, base = build_model(
        config.training.img_size,
        num_classes=len(classes),
        backbone=config.training.backbone,
    )
    model_path = str(config.paths.model_path)
    callbacks = _make_callbacks(model_path)

    compile_model(model, lr=config.training.head_lr)
    phase1_history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.training.head_epochs,
        callbacks=callbacks,
    ).history

    freeze_base_for_finetune(base, config.training.finetune_freeze_fraction)
    compile_model(model, lr=config.training.finetune_lr)
    phase2_history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.training.finetune_epochs,
        callbacks=callbacks,
    ).history

    save_classes(train_gen.class_indices, config.paths.classes_path)
    save_json(
        _merge_histories(phase1_history, phase2_history),
        config.paths.metrics_dir / "training_history.json",
    )

    model = keras.models.load_model(model_path)

    results = evaluate_on_test(model, test_gen, test_df, classes)
    save_evaluation_artifacts(results, config.paths, classes)

    return model
