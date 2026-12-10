"""Grad-CAM heat maps for a trained experiment.

Works for any experiment config used with ``scripts.run_visualize``: it reads the model
from the config (``model_dir`` or ``<results_dir>/models``), the images from ``test_dir``
and the predictions from ``<results_dir>/predictions/test_predictions.csv`` (run
``run_visualize`` first). Images are picked by an explicit, reproducible rule, so the
figures are not hand-picked.

Each image is loaded exactly as in evaluation (resized to the model input size with
the Keras default, nearest-neighbour, and scaled by 1/255). The heat map explains the
predicted class by default (``--target true`` explains the true class instead).

Outputs go to ``<results_dir>/gradcam/<name>/``:
  - ``grid.png`` / ``grid.pdf``: all selected images with their heat maps,
  - ``images/``: one image per file (input | overlay),
  - ``gradcam.csv``: per image the labels, confidence and two summary numbers:
    ``center_share`` (share of the heat inside the central half of the image, i.e. the
    middle 50% of width and height) and ``peak_row`` / ``peak_col`` (position of the
    hottest cell, as a fraction of height and width).

Examples::

    # 4 random images per true class
    python -m scripts.run_gradcam --config configs/exp05_psoriasis_c_balanced_seed42.yaml --select random --per-class 4

    # every misclassified image with true class plaque and prediction nail
    python -m scripts.run_gradcam --config configs/exp05_psoriasis_c_balanced_seed42_doctor.yaml \\
        --select errors --true plaque --pred nail --per-class 1000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.io_utils import load_classes  # noqa: E402


def last_conv_layer(model: keras.Model) -> str:
    """Name of the last layer with a 4-D output (batch, height, width, channels)."""
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        shape = getattr(shape, "shape", None)
        if shape is not None and len(shape) == 4:
            return layer.name
    raise ValueError("No layer with a 4-D output found; pass --layer explicitly.")


def load_input(path: str, size: int) -> np.ndarray:
    img = keras.utils.load_img(path, target_size=(size, size))  # same default as evaluation
    return keras.utils.img_to_array(img) / 255.0


def gradcam(grad_model: keras.Model, x: np.ndarray, class_index: int) -> np.ndarray:
    """Grad-CAM map (values in [0, 1]) at the resolution of the chosen layer."""
    with tf.GradientTape() as tape:
        fmap, probs = grad_model(x[None, ...], training=False)
        score = probs[:, class_index]
    grads = tape.gradient(score, fmap)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights, axis=-1)).numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def upsample(cam: np.ndarray, size: int) -> np.ndarray:
    return tf.image.resize(cam[..., None], (size, size), method="bilinear").numpy()[..., 0]


def summarize(cam_full: np.ndarray) -> dict[str, float]:
    h, w = cam_full.shape
    total = cam_full.sum()
    center = cam_full[h // 4: h - h // 4, w // 4: w - w // 4].sum()
    r, c = np.unravel_index(cam_full.argmax(), cam_full.shape)
    return {"center_share": float(center / total) if total > 0 else float("nan"),
            "peak_row": float(r / h), "peak_col": float(c / w)}


def select(pred: pd.DataFrame, args) -> pd.DataFrame:
    df = pred.copy()
    if args.select == "errors":
        df = df[df["true"] != df["pred"]]
    elif args.select == "correct":
        df = df[df["true"] == df["pred"]]
    if args.true:
        df = df[df["true"].isin(args.true)]
    if args.pred:
        df = df[df["pred"].isin(args.pred)]
    rng = np.random.default_rng(args.seed)
    parts = []
    for _, g in df.groupby("true", sort=True):
        k = min(args.per_class, len(g))
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))])
    return pd.concat(parts).reset_index(drop=True) if parts else df.iloc[:0]


def overlay(ax, img: np.ndarray, cam_full: np.ndarray | None, title: str) -> None:
    ax.imshow(img)
    if cam_full is not None:
        ax.imshow(cam_full, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment config (as for run_visualize)")
    ap.add_argument("--select", choices=["random", "errors", "correct"], default="random",
                    help="which predictions to draw from (default: all, at random)")
    ap.add_argument("--true", nargs="*", help="only these true classes")
    ap.add_argument("--pred", nargs="*", help="only these predicted classes")
    ap.add_argument("--per-class", type=int, default=4, help="images per true class (default 4)")
    ap.add_argument("--target", choices=["pred", "true"], default="pred", help="class to explain")
    ap.add_argument("--layer", help="layer to use (default: last layer with a 4-D output)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", help="output folder name (default: built from the selection)")
    ap.add_argument("--cols", type=int, default=4, help="images per row in grid.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pred_path = cfg.paths.predictions_dir / "test_predictions.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(f"{pred_path} not found. Run scripts.run_visualize with this config first.")
    classes = load_classes(cfg.paths.classes_path)
    model = keras.models.load_model(str(cfg.paths.model_path))
    size = int(model.input_shape[1])
    layer = args.layer or last_conv_layer(model)
    grad_model = keras.Model(model.inputs, [model.get_layer(layer).output, model.output])

    chosen = select(pd.read_csv(pred_path), args)
    if chosen.empty:
        raise SystemExit("No image matches the selection.")
    name = args.name or "_".join(
        [args.select] + (["true-" + "-".join(args.true)] if args.true else [])
        + (["pred-" + "-".join(args.pred)] if args.pred else []) + [f"n{args.per_class}", f"target-{args.target}"])
    out = cfg.paths.results_dir / "gradcam" / name
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows, cams, imgs = [], [], []
    for r in chosen.itertuples():
        x = load_input(r.filepath, size)
        target = getattr(r, args.target)
        cam = gradcam(grad_model, x, classes.index(target))
        cam_full = upsample(cam, size)
        rows.append({"filepath": r.filepath, "true": r.true, "pred": r.pred,
                     "confidence": r.confidence, "explained_class": target, **summarize(cam_full)})
        imgs.append(x)
        cams.append(cam_full)
        fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.3))
        overlay(axes[0], x, None, f"true: {r.true}")
        overlay(axes[1], x, cam_full, f"pred: {r.pred} ({r.confidence:.2f})")
        fig.tight_layout(pad=0.2)
        fig.savefig(out / "images" / f"{Path(r.filepath).stem}.png", dpi=150)
        plt.close(fig)

    n, cols = len(rows), max(1, args.cols)
    nrows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(2.1 * cols, 2.25 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, x, cam_full, row in zip(axes.ravel(), imgs, cams, rows):
        overlay(ax, x, cam_full, f"true {row['true']}\npred {row['pred']} ({row['confidence']:.2f})")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "grid.png", dpi=150)
    fig.savefig(out / "grid.pdf")
    plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(out / "gradcam.csv", index=False)
    (out / "settings.json").write_text(json.dumps(
        {**{k: v for k, v in vars(args).items()}, "layer": layer, "input_size": size, "images": n}, indent=2))
    print(f"Layer: {layer} | images: {n} | mean center_share: {table['center_share'].mean():.3f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
