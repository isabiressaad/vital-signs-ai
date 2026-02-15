from __future__ import annotations

import pandas as pd


def compute_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute basic rolling features from raw signals.

    This is a placeholder for HRV/acceleration feature engineering.
    """
    features = pd.DataFrame(index=df.index)
    features["hr_mean_5"] = df["heart_rate"].rolling(5, min_periods=1).mean()
    features["accel_mean_5"] = df["accel_magnitude"].rolling(5, min_periods=1).mean()
    return features
