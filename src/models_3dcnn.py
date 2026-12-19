"""Parameter-efficient 3D CNN architectures (16k–57k params) for spatiotemporal grids.

Input tensor shape (channels-last): (T, H, W, C) where
    T ∈ {5, 7, 10, 12} days, H×W ∈ {13×13, 15×15}, C = 6 environmental channels.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from tensorflow.keras import layers, models, regularizers


def _reg(l2_reg: float):
    return regularizers.l2(l2_reg) if l2_reg and l2_reg > 0 else None


def build_simple_3dcnn(
    input_shape: Tuple[int, int, int, int],
    l2_reg: float = 0.0,
    name: str = "Simple3DCNN",
) -> models.Model:
    """Baseline 2-block 3D CNN (~15,953 trainable parameters)."""
    reg = _reg(l2_reg)
    model = models.Sequential(name=name)
    model.add(
        layers.Conv3D(
            16, kernel_size=(2, 3, 3), activation="relu", padding="same",
            kernel_regularizer=reg, input_shape=input_shape,
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling3D(pool_size=(1, 2, 2)))
    model.add(layers.Dropout(0.2))

    model.add(
        layers.Conv3D(32, kernel_size=(2, 3, 3), activation="relu", padding="same", kernel_regularizer=reg)
    )
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling3D(pool_size=(1, 2, 2)))
    model.add(layers.Dropout(0.3))

    model.add(layers.GlobalAveragePooling3D())
    model.add(layers.Dense(64, activation="relu", kernel_regularizer=reg))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def build_c3d_lite(
    input_shape: Tuple[int, int, int, int],
    l2_reg: float = 0.0,
    name: str = "C3D_Lite",
) -> models.Model:
    """3-block isotropic 3×3×3 C3D-inspired network (~56,737 trainable parameters)."""
    reg = _reg(l2_reg)
    model = models.Sequential(name=name)
    model.add(
        layers.Conv3D(
            16, kernel_size=(3, 3, 3), activation="relu", padding="same",
            kernel_regularizer=reg, input_shape=input_shape,
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling3D(pool_size=(1, 2, 2)))

    model.add(
        layers.Conv3D(32, kernel_size=(3, 3, 3), activation="relu", padding="same", kernel_regularizer=reg)
    )
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.25))

    model.add(
        layers.Conv3D(32, kernel_size=(3, 3, 3), activation="relu", padding="same", kernel_regularizer=reg)
    )
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling3D(pool_size=(2, 2, 2)))
    model.add(layers.Dropout(0.3))

    model.add(layers.GlobalAveragePooling3D())
    model.add(layers.Dense(128, activation="relu", kernel_regularizer=reg))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(32, activation="relu", kernel_regularizer=reg))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def build_separable_3dcnn(
    input_shape: Tuple[int, int, int, int],
    l2_reg: float = 0.0,
    name: str = "Separable3DCNN",
) -> models.Model:
    """Factorized (1×3×3 spatial + k×1×1 temporal) 3D CNN (~44,177 trainable parameters)."""
    reg = _reg(l2_reg)
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv3D(16, kernel_size=(1, 3, 3), activation="relu", padding="same", kernel_regularizer=reg)(inputs)
    x = layers.Conv3D(16, kernel_size=(3, 1, 1), activation="relu", padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(pool_size=(1, 2, 2))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv3D(32, kernel_size=(1, 3, 3), activation="relu", padding="same", kernel_regularizer=reg)(x)
    x = layers.Conv3D(32, kernel_size=(3, 1, 1), activation="relu", padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(pool_size=(1, 2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv3D(64, kernel_size=(1, 3, 3), activation="relu", padding="same", kernel_regularizer=reg)(x)
    x = layers.Conv3D(64, kernel_size=(2, 1, 1), activation="relu", padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling3D()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inputs=inputs, outputs=outputs, name=name)


MODEL_BUILDERS: Dict[str, Callable[..., models.Model]] = {
    "Simple3DCNN": build_simple_3dcnn,
    "C3D_Lite": build_c3d_lite,
    "Separable3DCNN": build_separable_3dcnn,
}
