from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from src.data.ingest import load_parquet
from src.data.windowing import WindowConfig
from src.features.extract import extract_window_features
from src.models.evaluate import classification_metrics
from src.models.train import (
    TrainConfig,
    train_cardiac_anomaly_model,
    train_fall_model,
    train_immobility_model,
)


def _has_label(y: pd.DataFrame, label: str) -> bool:
    return label in y.columns and y[label].notna().any()


def _save_metrics(path: Path, metrics: Dict[str, Dict[str, float]]) -> None:
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline models from Parquet data.")
    parser.add_argument("--data", required=True, help="Path to parquet file or folder")
    parser.add_argument("--output", default="models_saved", help="Output directory")
    parser.add_argument("--sample-rate", type=int, default=50)
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--stride-seconds", type=float, default=1.0)
    args = parser.parse_args()

    df = load_parquet(args.data)

    config = WindowConfig(
        sample_rate_hz=args.sample_rate,
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
    )
    X, y = extract_window_features(df, config)

    if X.empty:
        raise SystemExit("No windows produced. Check sample rate and window size.")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "feature_columns.json").write_text(
        json.dumps(list(X.columns), indent=2), encoding="utf-8"
    )

    metrics: Dict[str, Dict[str, float]] = {}
    train_cfg = TrainConfig()

    if _has_label(y, "label_fall"):
        fall_model = train_fall_model(X, y["label_fall"].fillna(0), train_cfg)
        joblib.dump(fall_model, output_dir / "fall_model.joblib")
        preds = fall_model.predict(X)
        metrics["fall"] = classification_metrics(y["label_fall"].fillna(0).to_numpy(), preds)

    if _has_label(y, "label_immobile"):
        immobile_model = train_immobility_model(X, y["label_immobile"].fillna(0), train_cfg)
        joblib.dump(immobile_model, output_dir / "immobility_model.joblib")
        preds = immobile_model.predict(X)
        metrics["immobility"] = classification_metrics(
            y["label_immobile"].fillna(0).to_numpy(), preds
        )

    cardiac_model = train_cardiac_anomaly_model(X, train_cfg)
    joblib.dump(cardiac_model, output_dir / "cardiac_iforest.joblib")

    if _has_label(y, "label_cardiac"):
        preds = cardiac_model.predict(X)
        preds = np.where(preds == -1, 1, 0)
        metrics["cardiac"] = classification_metrics(y["label_cardiac"].fillna(0).to_numpy(), preds)

    if metrics:
        _save_metrics(output_dir / "metrics.json", metrics)

    print(f"Saved models to {output_dir}")


if __name__ == "__main__":
    main()
