from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass
class AnomalyDetector:
    """Simple anomaly detector wrapper using Isolation Forest."""

    contamination: float = 0.01
    random_state: int = 42
    _model: Optional[IsolationForest] = None

    def train(self, df: pd.DataFrame) -> None:
        X = df[["heart_rate", "accel_magnitude"]]
        self._model = IsolationForest(
            contamination=self.contamination, random_state=self.random_state
        )
        self._model.fit(X)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if self._model is None:
            raise ValueError("Model not trained. Call train() first.")
        X = df[["heart_rate", "accel_magnitude"]]
        preds = self._model.predict(X)
        # IsolationForest: -1 = anomaly, 1 = normal
        return pd.Series(preds, index=df.index, name="anomaly")
