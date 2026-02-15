import pandas as pd

from src.data.windowing import WindowConfig
from src.features.extract import extract_window_features


def test_extract_window_features_returns_rows():
    df = pd.DataFrame(
        {
            "timestamp": list(range(0, 2000, 20)),
            "device_id": ["dev-1"] * 100,
            "accel_x": [0.1] * 100,
            "accel_y": [0.0] * 100,
            "accel_z": [1.0] * 100,
            "gyro_x": [0.01] * 100,
            "gyro_y": [0.0] * 100,
            "gyro_z": [0.02] * 100,
            "heart_rate_bpm": [72] * 100,
            "skin_temp_c": [36.5] * 100,
            "battery_pct": [90] * 100,
            "label_fall": [0] * 100,
        }
    )

    config = WindowConfig(sample_rate_hz=50, window_seconds=2, stride_seconds=1)
    X, y = extract_window_features(df, config)

    assert not X.empty
    assert "label_fall" in y.columns
