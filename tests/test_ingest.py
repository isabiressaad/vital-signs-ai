import tempfile

import pandas as pd

from src.data.ingest import load_parquet
from src.data.schema import OPTIONAL_COLUMNS


def test_load_parquet_adds_optional_columns_and_normalizes_timestamp():
    df = pd.DataFrame(
        {
            "timestamp": [1_700_000_000, 1_700_000_001],
            "device_id": ["dev-1", "dev-1"],
            "accel_x": [0.1, 0.2],
            "accel_y": [0.0, 0.1],
            "accel_z": [1.0, 0.9],
            "gyro_x": [0.01, 0.02],
            "gyro_y": [0.0, 0.01],
            "gyro_z": [0.02, 0.01],
            "heart_rate_bpm": [72, 73],
            "skin_temp_c": [36.5, 36.6],
            "battery_pct": [95, 94],
        }
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = f"{tmp_dir}/sample.parquet"
        df.to_parquet(path, index=False)
        loaded = load_parquet(path)

    assert loaded["timestamp"].iloc[0] == 1_700_000_000_000
    for col in OPTIONAL_COLUMNS:
        assert col in loaded.columns
