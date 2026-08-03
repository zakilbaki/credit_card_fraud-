import numpy as np
import pytest

from fraud_detection.predictor import FraudPredictor


class DummyModel:
    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.columns: list[str] = []

    def predict_proba(self, frame):
        self.columns = frame.columns.tolist()
        return np.array([[1 - self.probability, self.probability]])


def metadata() -> dict:
    return {
        "features": ["V16", "Amount_log1p", "hour_sin", "hour_cos"],
        "operating_points": {
            "p90": {"threshold": 0.9, "precision": 0.9, "recall": 0.75},
            "p95": {"threshold": 0.97, "precision": 0.95, "recall": 0.7},
        },
    }


def transaction() -> dict:
    return {"V16": -0.2, "Amount": 99.0, "Time": 21_600}


def test_predictor_applies_operating_point_and_feature_order() -> None:
    model = DummyModel(0.91)
    predictor = FraudPredictor(model=model, metadata=metadata(), operating_point="p90")

    result = predictor.predict(transaction())

    assert result.fraud_probability == pytest.approx(0.91)
    assert result.is_fraud is True
    assert result.threshold == pytest.approx(0.9)
    assert result.operating_point == "p90"
    assert model.columns == ["V16", "Amount_log1p", "hour_sin", "hour_cos"]


def test_predictor_supports_custom_threshold() -> None:
    predictor = FraudPredictor(model=DummyModel(0.91), metadata=metadata())

    result = predictor.predict(transaction(), threshold=0.95)

    assert result.is_fraud is False
    assert result.operating_point == "custom"
    assert result.threshold == pytest.approx(0.95)


def test_predictor_rejects_unknown_operating_point() -> None:
    predictor = FraudPredictor(model=DummyModel(0.5), metadata=metadata())

    with pytest.raises(ValueError, match="Unknown operating point"):
        predictor.predict(transaction(), operating_point="p99")


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_predictor_rejects_invalid_custom_threshold(threshold) -> None:
    predictor = FraudPredictor(model=DummyModel(0.5), metadata=metadata())

    with pytest.raises(ValueError, match="threshold"):
        predictor.predict(transaction(), threshold=threshold)


def test_predictor_rejects_invalid_model_probability() -> None:
    predictor = FraudPredictor(model=DummyModel(1.2), metadata=metadata())

    with pytest.raises(RuntimeError, match="invalid fraud probability"):
        predictor.predict(transaction())
