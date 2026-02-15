from src.data.generator import generate_heart_rate_data
from src.models.anomaly_detector import AnomalyDetector


def test_smoke_pipeline():
    df = generate_heart_rate_data(n_samples=200)
    detector = AnomalyDetector()
    detector.train(df)
    preds = detector.predict(df)
    assert len(preds) == len(df)
