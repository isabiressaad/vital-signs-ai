from __future__ import annotations

from typing import Dict, List

REQUIRED_COLUMNS: List[str] = [
    "timestamp",
    "device_id",
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "heart_rate_bpm",
    "skin_temp_c",
    "battery_pct",
]

OPTIONAL_COLUMNS: List[str] = [
    "spo2_pct",
    "gps_lat",
    "gps_lon",
    "hrv_ms",
]

LABEL_COLUMNS: List[str] = [
    "label_fall",
    "label_immobile",
    "label_cardiac",
]

COLUMN_DTYPES: Dict[str, str] = {
    "timestamp": "int64",
    "device_id": "string",
    "accel_x": "float32",
    "accel_y": "float32",
    "accel_z": "float32",
    "gyro_x": "float32",
    "gyro_y": "float32",
    "gyro_z": "float32",
    "heart_rate_bpm": "float32",
    "skin_temp_c": "float32",
    "battery_pct": "float32",
    "spo2_pct": "Float32",
    "gps_lat": "Float64",
    "gps_lon": "Float64",
    "hrv_ms": "Float32",
    "label_fall": "Int8",
    "label_immobile": "Int8",
    "label_cardiac": "Int8",
}
