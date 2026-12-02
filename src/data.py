"""Dataset discovery and Keras ImageDataGenerator pipelines."""

from __future__ import annotations

import glob
import os
from typing import Tuple

import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.classes import IMG_EXTS, normalize_label


def list_images(root: str | os.PathLike) -> list[str]:
    files: list[str] = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    return files


def make_df(split_dir: str | os.PathLike) -> pd.DataFrame:
    paths = list_images(split_dir)
    labels_raw = [os.path.basename(os.path.dirname(p)) for p in paths]
    labels = [normalize_label(label) for label in labels_raw]
    return pd.DataFrame({"filepath": paths, "label": labels})


def balance_by_oversampling(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Repeat rows of smaller classes (sampled with replacement) up to the largest class.

    Only for the training split: with random augmentation applied each time an image
    is loaded, the repeated images are not identical copies.
    """
    target = int(df["label"].value_counts().max())
    parts = []
    for i, (_, g) in enumerate(df.groupby("label", sort=True)):
        extra = g.sample(n=target - len(g), replace=True, random_state=seed + i) if len(g) < target else g.iloc[:0]
        parts.append(pd.concat([g, extra]))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def make_generators(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    classes: list[str],
    img_size: int,
    batch: int,
    seed: int,
) -> Tuple:
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    eval_aug = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_aug.flow_from_dataframe(
        train_df,
        x_col="filepath",
        y_col="label",
        target_size=(img_size, img_size),
        batch_size=batch,
        class_mode="categorical",
        classes=classes,
        shuffle=True,
        seed=seed,
    )

    val_gen = eval_aug.flow_from_dataframe(
        val_df,
        x_col="filepath",
        y_col="label",
        target_size=(img_size, img_size),
        batch_size=batch,
        class_mode="categorical",
        classes=classes,
        shuffle=False,
    )

    test_gen = eval_aug.flow_from_dataframe(
        test_df,
        x_col="filepath",
        y_col="label",
        target_size=(img_size, img_size),
        batch_size=batch,
        class_mode="categorical",
        classes=classes,
        shuffle=False,
    )

    return train_gen, val_gen, test_gen


def make_test_generator(
    test_df: pd.DataFrame,
    classes: list[str],
    img_size: int,
    batch: int,
):
    eval_aug = ImageDataGenerator(rescale=1.0 / 255)
    return eval_aug.flow_from_dataframe(
        test_df,
        x_col="filepath",
        y_col="label",
        target_size=(img_size, img_size),
        batch_size=batch,
        class_mode="categorical",
        classes=classes,
        shuffle=False,
    )
