"""Model construction (InceptionV3, ResNet50, InceptionResNetV2) and compilation.

The three backbones and their heads follow Lakshmi et al. (Sci Rep 16:7007, 2026):
ImageNet weights, global average pooling, batch normalization, dropout, dense layers
of 1024 and 512 units, and a softmax output. Dropout and activation differ per backbone.
"""

from __future__ import annotations

from typing import Callable, Tuple

from tensorflow import keras
from tensorflow.keras import layers

# name -> (keras.applications constructor, dropout rate, activation layer factory)
BACKBONES: dict[str, tuple[Callable[..., keras.Model], float, Callable[[], layers.Layer]]] = {
    "inceptionv3": (keras.applications.InceptionV3, 0.3, layers.LeakyReLU),
    "resnet50": (keras.applications.ResNet50, 0.4, layers.ReLU),
    "inceptionresnetv2": (keras.applications.InceptionResNetV2, 0.3, layers.LeakyReLU),
}


def build_model(
    img_size: int,
    num_classes: int,
    backbone: str = "inceptionv3",
) -> Tuple[keras.Model, keras.Model]:
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}. Expected one of {tuple(BACKBONES)}.")
    constructor, dropout, activation = BACKBONES[backbone]

    inputs = keras.Input(shape=(img_size, img_size, 3))

    base = constructor(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs,
    )
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(1024)(x)
    x = activation()(x)
    x = layers.Dense(512)(x)
    x = activation()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    return model, base


def compile_model(model: keras.Model, lr: float) -> None:
    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )


def freeze_base_for_finetune(base: keras.Model, freeze_fraction: float) -> None:
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    cutoff = int(freeze_fraction * len(base.layers))
    for layer in base.layers[:cutoff]:
        layer.trainable = False
