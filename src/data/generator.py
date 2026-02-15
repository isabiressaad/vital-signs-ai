from __future__ import annotations

import numpy as np
import pandas as pd


def generate_heart_rate_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate simple synthetic vital sign data.

    Returns a DataFrame with columns:
    - timestamp (seconds)
    - heart_rate (bpm)
    - accel_magnitude (g)
    """
    rng = np.random.default_rng(seed)
    timestamps = np.arange(n_samples)

    baseline_hr = rng.normal(72, 5, size=n_samples)
    accel = rng.normal(0.02, 0.01, size=n_samples)

    # Inject a few synthetic anomalies
    if n_samples > 50:
        anomaly_idx = rng.choice(n_samples, size=max(1, n_samples // 200), replace=False)
        baseline_hr[anomaly_idx] += rng.normal(40, 10, size=anomaly_idx.size)
        accel[anomaly_idx] += rng.normal(1.5, 0.2, size=anomaly_idx.size)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "heart_rate": baseline_hr.clip(35, 200),
            "accel_magnitude": accel.clip(0, None),
        }
    )
    return df
