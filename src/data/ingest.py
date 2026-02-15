from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd

from .schema import COLUMN_DTYPES, LABEL_COLUMNS, OPTIONAL_COLUMNS, REQUIRED_COLUMNS


class SchemaError(ValueError):
    pass


def _coerce_timestamp(df: pd.DataFrame, column: str = "timestamp", unit: str = "auto") -> pd.DataFrame:
    if column not in df.columns:
        return df

    series = df[column]
    if pd.api.types.is_datetime64_any_dtype(series):
        df[column] = (series.astype("int64") // 1_000_000).astype("int64")
        return df

    series = pd.to_numeric(series, errors="coerce")
    if unit == "s":
        df[column] = (series * 1000).astype("int64")
        return df
    if unit == "ms":
        df[column] = series.astype("int64")
        return df

    max_val = series.max(skipna=True)
    if pd.isna(max_val):
        raise SchemaError("timestamp column contains only NaN values.")

    if max_val < 1e11:
        df[column] = (series * 1000).astype("int64")
    else:
        df[column] = series.astype("int64")
    return df


def validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")


def add_missing_optional_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in OPTIONAL_COLUMNS + LABEL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col, dtype in COLUMN_DTYPES.items():
        if col in df.columns:
            try:
                df[col] = df[col].astype(dtype)
            except (ValueError, TypeError) as exc:
                raise SchemaError(f"Failed to cast column '{col}' to {dtype}: {exc}") from exc
    return df


def load_parquet(path: str | Path, timestamp_unit: str = "auto") -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files found in {path}")
        frames = [pd.read_parquet(file) for file in files]
        df = pd.concat(frames, ignore_index=True)
    elif path.is_file():
        df = pd.read_parquet(path)
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    validate_required_columns(df)
    df = _coerce_timestamp(df, unit=timestamp_unit)
    df = add_missing_optional_columns(df)
    df = coerce_dtypes(df)
    return df


def split_by_device(df: pd.DataFrame) -> Iterable[pd.DataFrame]:
    if "device_id" not in df.columns:
        raise SchemaError("device_id column is missing.")
    for _, group in df.groupby("device_id"):
        yield group.sort_values("timestamp")
