from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowConfig:
    sample_rate_hz: int = 50
    window_seconds: float = 2.0
    stride_seconds: float = 1.0

    @property
    def window_size(self) -> int:
        return int(round(self.sample_rate_hz * self.window_seconds))

    @property
    def stride_size(self) -> int:
        return int(round(self.sample_rate_hz * self.stride_seconds))


def iter_windows(
    df: pd.DataFrame,
    config: WindowConfig,
) -> Iterator[pd.DataFrame]:
    if df.empty:
        return
    window_size = config.window_size
    stride = config.stride_size
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")

    total = len(df)
    for start in range(0, total - window_size + 1, stride):
        end = start + window_size
        yield df.iloc[start:end]


def window_by_device(
    df: pd.DataFrame,
    config: WindowConfig,
    device_id: Optional[str] = None,
) -> Iterable[pd.DataFrame]:
    if "device_id" not in df.columns:
        raise ValueError("device_id column is missing")

    if device_id is not None:
        group = df[df["device_id"] == device_id].sort_values("timestamp")
        return list(iter_windows(group, config))

    windows: list[pd.DataFrame] = []
    for _, group in df.groupby("device_id"):
        group = group.sort_values("timestamp")
        windows.extend(list(iter_windows(group, config)))
    return windows


def accel_magnitude(df: pd.DataFrame) -> pd.Series:
    return np.sqrt(df["accel_x"] ** 2 + df["accel_y"] ** 2 + df["accel_z"] ** 2)


def gyro_magnitude(df: pd.DataFrame) -> pd.Series:
    return np.sqrt(df["gyro_x"] ** 2 + df["gyro_y"] ** 2 + df["gyro_z"] ** 2)
