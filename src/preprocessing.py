"""Chronological splitting and leakage-free, ocean-masked channel normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


@dataclass
class TemporalSplit:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    dates_train: np.ndarray
    dates_val: np.ndarray
    dates_test: np.ndarray


def filter_seasonal_variant(
    X: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    months: Iterable[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subset samples to specified calendar months (e.g., [1, 2] for Jan-Feb)."""
    dates_pd = pd.Series(pd.to_datetime(dates))
    mask = dates_pd.dt.month.isin(list(months)).to_numpy()
    return X[mask], y[mask], dates[mask]


def temporal_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> TemporalSplit:
    """Chronological full-year split with zero shuffling across years."""
    dates_series = pd.Series(pd.to_datetime(dates))
    years = sorted(dates_series.dt.year.unique())
    n_years = len(years)
    if n_years < 3:
        raise ValueError(f"Need at least 3 distinct calendar years for split; got {n_years}.")

    train_n = max(1, round(n_years * train_ratio))
    val_n = max(1, round(n_years * val_ratio))
    test_n = n_years - train_n - val_n
    if test_n < 1:
        test_n = 1
        val_n = max(1, n_years - train_n - test_n)
        train_n = n_years - val_n - test_n

    train_years = years[:train_n]
    val_years = years[train_n : train_n + val_n]
    test_years = years[train_n + val_n :]

    tr_idx = np.where(dates_series.dt.year.isin(train_years))[0]
    va_idx = np.where(dates_series.dt.year.isin(val_years))[0]
    te_idx = np.where(dates_series.dt.year.isin(test_years))[0]

    return TemporalSplit(
        X_train=X[tr_idx],
        X_val=X[va_idx],
        X_test=X[te_idx],
        y_train=y[tr_idx],
        y_val=y[va_idx],
        y_test=y[te_idx],
        dates_train=dates[tr_idx],
        dates_val=dates[va_idx],
        dates_test=dates[te_idx],
    )


class OceanChannelNormalizer:
    """Per-channel Z-score normalizer fit strictly on training-set ocean pixels.

    Land pixels (NaN in raw grids) are masked out during fitting and mapped to 0.0,
    preventing both land-value distortion and train/test leakage.
    """

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "OceanChannelNormalizer":
        """Fit channel means/stds on X_train of shape (N, T, C, H, W)."""
        n_channels = X_train.shape[2]
        means = np.zeros(n_channels, dtype=np.float64)
        stds = np.ones(n_channels, dtype=np.float64)
        for ch in range(n_channels):
            vals = X_train[:, :, ch, :, :]
            valid = np.isfinite(vals)
            if valid.any():
                means[ch] = float(vals[valid].mean())
                std = float(vals[valid].std())
                stds[ch] = std if std > 1e-8 else 1.0
        self.means_ = means
        self.stds_ = stds
        return self

    def transform(self, X: np.ndarray, channels_last: bool = True) -> np.ndarray:
        """Normalize X (N, T, C, H, W) using training stats; optionally transpose to (N, T, H, W, C)."""
        if self.means_ is None or self.stds_ is None:
            raise RuntimeError("Normalizer must be fit on training data before calling transform().")

        out = np.zeros_like(X, dtype=np.float32)
        for ch in range(X.shape[2]):
            vals = X[:, :, ch, :, :]
            valid = np.isfinite(vals)
            out[:, :, ch, :, :] = np.where(valid, (vals - self.means_[ch]) / self.stds_[ch], 0.0)

        if channels_last:
            out = np.transpose(out, (0, 1, 3, 4, 2))
        return out

    def fit_transform(self, X_train: np.ndarray, channels_last: bool = True) -> np.ndarray:
        return self.fit(X_train).transform(X_train, channels_last=channels_last)

    def summary(self) -> Dict[str, Dict[str, float]]:
        names = ["U_current", "V_current", "SST", "Salinity", "U_wind", "V_wind"]
        return {
            names[i] if i < len(names) else f"ch_{i}": {
                "mean": float(self.means_[i]),
                "std": float(self.stds_[i]),
            }
            for i in range(len(self.means_))
        }
