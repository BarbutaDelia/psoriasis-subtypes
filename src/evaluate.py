"""Test-set prediction, metrics, and artifact export."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras

from src.io_utils import save_json, save_text


@dataclass
class EvaluationResults:
    y_true: np.ndarray
    y_pred: np.ndarray
    probs: np.ndarray
    pred_df: pd.DataFrame
    cm: np.ndarray
    report: str
    metrics: dict[str, float]


def predict(model: keras.Model, test_gen) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = model.predict(test_gen, verbose=1)
    y_pred = probs.argmax(axis=1)
    y_true = test_gen.classes
    return probs, y_pred, y_true


def build_pred_df(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> pd.DataFrame:
    idx_to_class = {i: classes[i] for i in range(len(classes))}
    true_labels = [idx_to_class[i] for i in y_true]
    pred_labels = [idx_to_class[i] for i in y_pred]
    conf = probs[np.arange(len(probs)), y_pred]

    return pd.DataFrame(
        {
            "filepath": test_df["filepath"].values,
            "true": true_labels,
            "pred": pred_labels,
            "confidence": conf,
        }
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def evaluate_on_test(
    model: keras.Model,
    test_gen,
    test_df: pd.DataFrame,
    classes: list[str],
) -> EvaluationResults:
    probs, y_pred, y_true = predict(model, test_gen)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=classes, digits=4
    )
    pred_df = build_pred_df(test_df, y_true, y_pred, probs, classes)
    metrics = compute_metrics(y_true, y_pred)

    return EvaluationResults(
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        pred_df=pred_df,
        cm=cm,
        report=report,
        metrics=metrics,
    )


def save_evaluation_artifacts(
    results: EvaluationResults,
    paths,
    classes: list[str],
) -> None:
    save_text(results.report, paths.metrics_dir / "classification_report.txt")
    save_json(results.metrics, paths.metrics_dir / "metrics.json")

    cm_df = pd.DataFrame(results.cm, index=classes, columns=classes)
    cm_df.to_csv(paths.metrics_dir / "confusion_matrix.csv")

    paths.predictions_dir.mkdir(parents=True, exist_ok=True)
    results.pred_df.to_csv(paths.predictions_dir / "test_predictions.csv", index=False)
