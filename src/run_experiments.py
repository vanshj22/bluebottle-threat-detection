"""CLI runner for the 216-configuration 3D CNN ablation grid (plus dry-run & synthetic smoke test)."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.evaluate import evaluate_predictions, tune_threshold_fbeta
from src.preprocessing import (
    OceanChannelNormalizer,
    filter_seasonal_variant,
    temporal_train_val_test_split,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments_3dcnn.yaml"


def load_yaml(path: Path) -> Dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def enumerate_experiment_grid(cfg: Dict) -> List[Dict[str, object]]:
    """Return all 216 unique 3D CNN configurations from configs/experiments_3dcnn.yaml."""
    regions = [r["name"] for r in cfg["regions"]]
    variants = list(cfg["seasonal_variants"].keys())
    windows = list(cfg["lookback_windows_days"])
    methods = list(cfg["imbalance_methods"])
    archs = list(cfg["architectures"])

    grid = []
    for idx, (region, variant, window, method, arch) in enumerate(
        itertools.product(regions, variants, windows, methods, archs), start=1
    ):
        grid.append(
            {
                "config_id": f"EXP_{idx:03d}",
                "region": region,
                "variant": variant,
                "window_days": window,
                "imbalance_method": method,
                "architecture": arch,
            }
        )
    return grid


def run_synthetic_smoke_test() -> Dict[str, object]:
    """Verify data split, train-only normalization, and evaluation without private data."""
    rng = np.random.default_rng(42)
    n_samples, t_steps, channels, h, w = 60, 5, 6, 13, 13
    X = rng.normal(size=(n_samples, t_steps, channels, h, w)).astype(np.float32)
    X[:, :, :, 0, 0] = np.nan  # Simulated land pixel
    y = rng.binomial(1, 0.28, size=n_samples).astype(np.int32)
    dates = pd.date_range("2018-01-01", periods=n_samples, freq="35D").strftime("%Y-%m-%d").to_numpy()

    split = temporal_train_val_test_split(X, y, dates, train_ratio=0.70, val_ratio=0.15)
    norm = OceanChannelNormalizer()
    X_tr = norm.fit_transform(split.X_train, channels_last=True)
    X_va = norm.transform(split.X_val, channels_last=True)
    X_te = norm.transform(split.X_test, channels_last=True)

    assert not np.isnan(X_tr).any() and not np.isnan(X_te).any(), "NaNs remained after normalization"
    assert float(np.abs(X_tr[:, :, 0, 0, :]).max()) == 0.0, "Land mask pixel was not preserved as 0.0"

    # Optional TensorFlow forward pass if installed; otherwise evaluate synthetic probabilities
    tf_checked = False
    try:
        from src.models_3dcnn import build_simple_3dcnn

        model = build_simple_3dcnn(X_tr.shape[1:])
        val_prob = model.predict(X_va, verbose=0).ravel()
        test_prob = model.predict(X_te, verbose=0).ravel()
        tf_checked = True
    except ImportError:
        val_prob = rng.uniform(0.1, 0.9, size=len(split.y_val))
        test_prob = rng.uniform(0.1, 0.9, size=len(split.y_test))

    best_thr, best_f2 = tune_threshold_fbeta(split.y_val, val_prob, beta=2.0)
    metrics = evaluate_predictions(split.y_test, test_prob, threshold=best_thr)

    return {
        "status": "ok",
        "tf_forward_pass": tf_checked,
        "train_shape": list(X_tr.shape),
        "val_shape": list(X_va.shape),
        "test_shape": list(X_te.shape),
        "val_f2_threshold": round(best_thr, 3),
        "val_f2": round(best_f2, 3),
        "test_metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bluebottle 3D CNN Experiment Runner")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML grid config")
    parser.add_argument("--dry-run", action="store_true", help="Print all 216 experiment configs and exit")
    parser.add_argument("--synthetic", action="store_true", help="Run CPU smoke test on synthetic grids")
    parser.add_argument("--export-manifest", type=Path, default=None, help="Save 216-config manifest CSV")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    grid = enumerate_experiment_grid(cfg)

    if args.export_manifest:
        args.export_manifest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(grid).to_csv(args.export_manifest, index=False)
        print(f"Exported {len(grid)} configurations to {args.export_manifest}")

    if args.dry_run:
        print(f"Total 3D CNN configurations: {len(grid)}")
        print(pd.DataFrame(grid).head(10).to_string(index=False))
        print("...")
        print(pd.DataFrame(grid).tail(5).to_string(index=False))
        return

    if args.synthetic:
        report = run_synthetic_smoke_test()
        print(json.dumps(report, indent=2))
        return

    print(
        "To train on local datasets, configure configs/data_paths.yaml (see data/README.md) "
        "and run with --dry-run or --synthetic to verify your environment first."
    )


if __name__ == "__main__":
    main()
