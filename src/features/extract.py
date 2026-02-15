from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from src.data.windowing import WindowConfig, accel_magnitude, gyro_magnitude, window_by_device


def _stat_features(prefix: str, series: pd.Series) -> dict:
    return {
        f"{prefix}_mean": float(series.mean()),
        f"{prefix}_std": float(series.std(ddof=0)),
        f"{prefix}_min": float(series.min()),
        f"{prefix}_max": float(series.max()),
    }


def extract_window_features(
    df: pd.DataFrame,
    config: WindowConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract window-level features and labels.

    Returns (X, y) where X is features and y contains label columns if present.
    """
    windows = window_by_device(df, config)
    if not windows:
        return pd.DataFrame(), pd.DataFrame()

    feature_rows = []
    label_rows = []

    for window in windows:
        acc_mag = accel_magnitude(window)
        gyro_mag = gyro_magnitude(window)

        features = {}
        features.update(_stat_features("accel_mag", acc_mag))
        features.update(_stat_features("gyro_mag", gyro_mag))
        features.update(_stat_features("hr", window["heart_rate_bpm"]))
        features.update(_stat_features("temp", window["skin_temp_c"]))
        features["battery_mean"] = float(window["battery_pct"].mean())

        for axis in ("x", "y", "z"):
            features.update(_stat_features(f"accel_{axis}", window[f"accel_{axis}"]))
            features.update(_stat_features(f"gyro_{axis}", window[f"gyro_{axis}"]))

        if "spo2_pct" in window.columns:
            features["spo2_mean"] = float(window["spo2_pct"].mean())

        feature_rows.append(features)

        labels = {}
        for label in ("label_fall", "label_immobile", "label_cardiac"):
            if label in window.columns:
                labels[label] = int(window[label].fillna(0).max())
        label_rows.append(labels)

    X = pd.DataFrame(feature_rows)
    y = pd.DataFrame(label_rows)
    return X, y
