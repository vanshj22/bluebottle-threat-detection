"""Sequence construction from gridded environmental (.npz) and beach sting (.csv) files."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def load_stings_csv(stings_csv_path: str | Path) -> pd.DataFrame:
    """Load sting records with case-insensitive column resolution."""
    df = pd.read_csv(stings_csv_path)
    col_map = {c.lower(): c for c in df.columns}
    time_col = col_map.get("time")
    sum_col = col_map.get("stings_sum")
    binary_col = col_map.get("stings_binary")

    if not all([time_col, sum_col, binary_col]):
        raise KeyError(
            f"Expected columns 'time', 'stings_sum', 'stings_binary' (case-insensitive). "
            f"Found: {list(df.columns)}"
        )

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[time_col], dayfirst=True).dt.normalize(),
            "stings_sum": pd.to_numeric(df[sum_col], errors="coerce"),
            "stings_binary": pd.to_numeric(df[binary_col], errors="coerce").astype("Int64"),
        }
    )
    return out.dropna(subset=["date", "stings_binary"]).sort_values("date").reset_index(drop=True)


def create_sequential_dataset(
    stings_csv_path: str | Path,
    env_npz_path: str | Path,
    n_days: int,
    output_path: str | Path,
    env_start_date: datetime = datetime(2010, 1, 1),
) -> Dict[str, object]:
    """Build lookback spatiotemporal tensors of shape (N, n_days, C, H, W).

    Each sample contains `n_days` consecutive days of 6-channel oceanographic/wind
    grids ending on `sting_date` (lookback window, horizon=0).
    """
    stings_df = load_stings_csv(stings_csv_path)
    env_data = np.load(env_npz_path)
    grids = env_data["UVTempSalt_UVTs"]  # (T, C, H, W)
    total_days = grids.shape[0]

    sequences: List[np.ndarray] = []
    targets_sum: List[float] = []
    targets_binary: List[int] = []
    valid_dates: List[str] = []
    skipped = 0

    for _, row in stings_df.iterrows():
        sting_date = row["date"].to_pydatetime()
        start_date = sting_date - timedelta(days=n_days - 1)
        start_idx = (start_date - env_start_date).days
        end_idx = (sting_date - env_start_date).days

        if start_idx < 0 or end_idx >= total_days or (end_idx - start_idx + 1) != n_days:
            skipped += 1
            continue

        sequences.append(grids[start_idx : end_idx + 1])
        targets_sum.append(float(row["stings_sum"]))
        targets_binary.append(int(row["stings_binary"]))
        valid_dates.append(sting_date.strftime("%Y-%m-%d"))

    seq_arr = np.asarray(sequences, dtype=np.float32)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        sequences=seq_arr,
        targets_sum=np.asarray(targets_sum, dtype=np.float32),
        targets_binary=np.asarray(targets_binary, dtype=np.int32),
        dates=np.asarray(valid_dates),
        n_days=n_days,
        crop_lon_min=env_data["crop_lon_min"],
        crop_lon_max=env_data["crop_lon_max"],
        crop_lat_min=env_data["crop_lat_min"],
        crop_lat_max=env_data["crop_lat_max"],
    )

    return {
        "total_records": len(stings_df),
        "skipped": skipped,
        "valid_samples": len(seq_arr),
        "sequence_shape": tuple(seq_arr.shape),
        "output_path": str(output_path),
    }


def build_region_windows(
    stings_csv_path: str | Path,
    env_npz_path: str | Path,
    output_dir: str | Path,
    region_prefix: str,
    windows: Iterable[int] = (5, 7, 10, 12),
) -> List[Dict[str, object]]:
    """Generate sequential .npz datasets for all configured lookback windows."""
    summaries = []
    for n_days in windows:
        out_file = Path(output_dir) / f"{region_prefix}_{n_days}_days.npz"
        summaries.append(
            create_sequential_dataset(stings_csv_path, env_npz_path, n_days, out_file)
        )
    return summaries
