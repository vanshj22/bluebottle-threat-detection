"""Class imbalance handling: Focal Loss, SMOTE, Random Undersampling, and class weights."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def compute_balanced_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    """Inverse-frequency class weights w_c = N / (2 * n_c)."""
    counts = np.bincount(y_train.astype(int), minlength=2)
    total = float(len(y_train))
    return {
        0: total / (2.0 * counts[0]) if counts[0] > 0 else 1.0,
        1: total / (2.0 * counts[1]) if counts[1] > 0 else 1.0,
    }


def make_binary_focal_loss(alpha: float = 0.25, gamma: float = 2.0):
    """Keras-native binary focal loss (no deprecated tensorflow-addons dependency)."""
    import tensorflow as tf

    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0 - 1e-7)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return tf.reduce_mean(-alpha_t * tf.pow(1.0 - pt, gamma) * tf.math.log(pt))

    return focal_loss


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten spatiotemporal training tensors, apply SMOTE, and reshape back.

    Note: Interpolating gridded environmental fields may synthesize non-physical
    states; Focal Loss is recommended when preserving physical realism.
    """
    from imblearn.over_sampling import SMOTE

    orig_shape = X_train.shape[1:]
    X_flat = X_train.reshape(len(X_train), -1)
    pos_count = int(np.sum(y_train == 1))
    k_neighbors = max(1, min(5, pos_count - 1))
    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    X_res, y_res = smote.fit_resample(X_flat, y_train)
    return X_res.reshape(-1, *orig_shape), y_res


def apply_random_undersampling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly undersample majority (no-sting) training sequences."""
    from imblearn.under_sampling import RandomUnderSampler

    orig_shape = X_train.shape[1:]
    X_flat = X_train.reshape(len(X_train), -1)
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X_flat, y_train)
    return X_res.reshape(-1, *orig_shape), y_res
