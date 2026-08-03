"""Validated model loading and single-transaction prediction."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from fraud_detection.features import transaction_to_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"


@dataclass(frozen=True)
class FraudPrediction:
    """Serializable result returned by :class:`FraudPredictor`."""

    fraud_probability: float
    is_fraud: bool
    threshold: float
    operating_point: str

    def as_dict(self) -> dict[str, float | bool | str]:
        return asdict(self)


class FraudPredictor:
    """Load the versioned model lazily and score validated transactions."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
        operating_point: str = "p90",
        *,
        model: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.metadata = (
            dict(metadata) if metadata is not None else _load_metadata(self.metadata_path)
        )
        self.features, self.operating_points = _validate_metadata(self.metadata)
        if operating_point not in self.operating_points:
            available = ", ".join(sorted(self.operating_points))
            raise ValueError(
                f"Unknown operating point {operating_point!r}. Available values: {available}"
            )
        self.operating_point = operating_point
        self._model = model

    @property
    def model(self) -> Any:
        """Load the trusted joblib artifact only when the first prediction is requested."""
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
            self._model = joblib.load(self.model_path)
        return self._model

    def predict(
        self,
        transaction: Mapping[str, object],
        *,
        operating_point: str | None = None,
        threshold: float | None = None,
    ) -> FraudPrediction:
        """Score one transaction and apply a stored or custom decision threshold."""
        selected_point = operating_point or self.operating_point
        if selected_point not in self.operating_points:
            available = ", ".join(sorted(self.operating_points))
            raise ValueError(
                f"Unknown operating point {selected_point!r}. Available values: {available}"
            )

        if threshold is None:
            decision_threshold = float(self.operating_points[selected_point]["threshold"])
            result_point = selected_point
        else:
            decision_threshold = _validate_threshold(threshold)
            result_point = "custom"

        frame = transaction_to_frame(transaction, self.features)
        probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)
        if probabilities.shape != (1, 2):
            raise RuntimeError(
                "Model predict_proba must return a two-column probability row for one transaction"
            )

        probability = float(probabilities[0, 1])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("Model returned an invalid fraud probability")

        return FraudPrediction(
            fraud_probability=probability,
            is_fraud=probability >= decision_threshold,
            threshold=decision_threshold,
            operating_point=result_point,
        )


def predict_one(
    transaction_dict: Mapping[str, object],
    threshold: float | None = None,
) -> tuple[float, int]:
    """Backward-compatible helper returning ``(probability, prediction)``."""
    result = FraudPredictor().predict(transaction_dict, threshold=threshold)
    return result.fraud_probability, int(result.is_fraud)


def _load_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {path}")
    with path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object")
    return metadata


def _validate_metadata(
    metadata: Mapping[str, Any],
) -> tuple[tuple[str, ...], dict[str, Mapping[str, Any]]]:
    features = metadata.get("features")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(name, str) and name for name in features)
    ):
        raise ValueError("Model metadata must contain a non-empty string list named 'features'")
    if len(features) != len(set(features)):
        raise ValueError("Model metadata contains duplicate feature names")

    points = metadata.get("operating_points")
    if not isinstance(points, dict) or not points:
        raise ValueError("Model metadata must contain operating points")
    for name, point in points.items():
        if not isinstance(name, str) or not isinstance(point, Mapping) or "threshold" not in point:
            raise ValueError("Every operating point must have a name and threshold")
        _validate_threshold(point["threshold"])

    return tuple(features), points


def _validate_threshold(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("threshold must be a finite number between 0 and 1")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a finite number between 0 and 1") from exc
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number between 0 and 1")
    return threshold
