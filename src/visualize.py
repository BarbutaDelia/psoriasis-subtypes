"""Confusion-matrix figure and per-class sample visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.classes import PRETTY
from src.evaluate import EvaluationResults, compute_metrics


def plot_confusion_matrix_figure(
    results: EvaluationResults,
    classes: list[str],
    backbone: str = "inceptionv3",
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    cm = results.cm
    metrics = compute_metrics(results.y_true, results.y_pred)
    pretty_names = [PRETTY[c] for c in classes]

    fig = plt.figure(figsize=(7.2, 7.8), dpi=150)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.15], hspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(cm, interpolation="nearest")
    ax1.set_title(f"{backbone} - Confusion Matrix (TEST)", pad=10)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")

    ax1.set_xticks(np.arange(len(pretty_names)))
    ax1.set_yticks(np.arange(len(pretty_names)))
    ax1.set_xticklabels(pretty_names, rotation=45, ha="right")
    ax1.set_yticklabels(pretty_names)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis("off")

    table_data = [
        ["Accuracy", f"{metrics['accuracy']:.2f}"],
        ["Precision (macro)", f"{metrics['precision_macro']:.2f}"],
        ["Recall (macro)", f"{metrics['recall_macro']:.2f}"],
        ["F1 (macro)", f"{metrics['f1_macro']:.2f}"],
    ]

    tbl = ax2.table(
        cellText=table_data,
        colLabels=["Metric", "Value"],
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.45)

    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_samples_per_predicted_class(
    pred_df: pd.DataFrame,
    classes: list[str],
    figures_dir: Path,
    n: int = 5,
    cols: int = 5,
    figsize_per_img: float = 3.0,
    random_state: int = 42,
    show: bool = False,
) -> list[Path]:
    saved_paths: list[Path] = []
    figures_dir.mkdir(parents=True, exist_ok=True)

    for cls in classes:
        df_cls = pred_df[pred_df["pred"] == cls].copy()

        if len(df_cls) == 0:
            print(f"\n[!] No predictions for class: {cls}")
            continue

        sample_df = df_cls.sample(n=min(n, len(df_cls)), random_state=random_state)
        pretty_map = PRETTY

        title = (
            f"PREDICTED: {pretty_map.get(cls, cls)}  "
            f"(showing {len(sample_df)} samples)"
        )
        print("\n" + title)

        rows = int(np.ceil(len(sample_df) / cols))
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(cols * figsize_per_img, rows * figsize_per_img),
        )
        axes = np.array(axes).reshape(-1)

        for ax, (_, row) in zip(axes, sample_df.iterrows()):
            img = Image.open(row["filepath"]).convert("RGB")
            ax.imshow(img)
            ax.axis("off")

            true_name = pretty_map.get(row["true"], row["true"])
            pred_name = pretty_map.get(row["pred"], row["pred"])
            color = "green" if row["true"] == row["pred"] else "red"

            ax.set_title(
                f"True: {true_name}\nPred: {pred_name}\nConf: {row['confidence']:.2f}",
                fontsize=9,
                color=color,
            )

        for ax in axes[len(sample_df) :]:
            ax.axis("off")

        fig.suptitle(title, fontsize=11)
        plt.tight_layout()

        save_path = figures_dir / f"samples_{cls}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        saved_paths.append(save_path)

        if show:
            plt.show()
        else:
            plt.close(fig)

    return saved_paths


def run_visualization(
    results: EvaluationResults,
    classes: list[str],
    figures_dir: Path,
    show: bool = False,
    backbone: str = "inceptionv3",
) -> None:
    plot_confusion_matrix_figure(
        results,
        classes,
        backbone=backbone,
        save_path=figures_dir / "confusion_matrix.png",
        show=show,
    )
    plot_samples_per_predicted_class(
        results.pred_df,
        classes,
        figures_dir,
        show=show,
    )
