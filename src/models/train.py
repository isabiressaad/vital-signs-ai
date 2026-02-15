from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier


@dataclass
class TrainConfig:
    random_state: int = 42
    n_estimators: int = 200


def train_fall_model(X: pd.DataFrame, y: pd.Series, config: TrainConfig) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=config.n_estimators, random_state=config.random_state, class_weight="balanced"
    )
    model.fit(X, y)
    return model


def train_immobility_model(
    X: pd.DataFrame, y: pd.Series, config: TrainConfig
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=config.n_estimators, random_state=config.random_state, class_weight="balanced"
    )
    model.fit(X, y)
    return model


def train_cardiac_anomaly_model(
    X: pd.DataFrame, config: TrainConfig, contamination: float = 0.02
) -> IsolationForest:
    model = IsolationForest(
        n_estimators=config.n_estimators, random_state=config.random_state, contamination=contamination
    )
    model.fit(X)
    return model
