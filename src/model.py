"""InceptionV3 model construction and compilation."""

from __future__ import annotations

from typing import Tuple

from tensorflow import keras
from tensorflow.keras import layers


def build_model(img_size: int, num_classes: int) -> Tuple[keras.Model, keras.Model]:
    inputs = keras.Input(shape=(img_size, img_size, 3))

    base = keras.applications.InceptionV3(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs,
    )
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(1024)(x)
    x = layers.LeakyReLU()(x)
    x = layers.Dense(512)(x)
    x = layers.LeakyReLU()(x)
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
