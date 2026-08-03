"""Shared feature engineering for model training and inference."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3_600

MODEL_FEATURES = (
    "V16",
    "V25",
    "V15",
    "V27",
    "V10",
    "V11",
    "V12",
    "V14",
    "V17",
    "V28",
    "Amount_log1p",
    "hour_sin",
    "hour_cos",
)


def add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the deterministic amount and hour features used by the model."""
    missing = sorted({"Amount", "Time"} - set(frame.columns))
    if missing:
        raise ValueError(f"Missing raw columns required for feature engineering: {missing}")

    result = frame.copy()
    amount = pd.to_numeric(result["Amount"], errors="raise")
    time_seconds = pd.to_numeric(result["Time"], errors="raise")

    if amount.isna().any() or time_seconds.isna().any():
        raise ValueError("Amount and Time must not contain missing values")
    if not np.isfinite(amount.to_numpy(dtype=float)).all():
        raise ValueError("Amount must contain only finite values")
    if not np.isfinite(time_seconds.to_numpy(dtype=float)).all():
        raise ValueError("Time must contain only finite values")
    if (amount < 0).any():
        raise ValueError("Amount must be non-negative")
    if (time_seconds < 0).any():
        raise ValueError("Time must be non-negative")

    hour = ((time_seconds % SECONDS_PER_DAY) // SECONDS_PER_HOUR).astype(int)
    result["Amount_log1p"] = np.log1p(amount)
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return result


def transaction_to_frame(
    transaction: Mapping[str, object],
    features: Sequence[str] = MODEL_FEATURES,
) -> pd.DataFrame:
    """Validate one transaction and return a one-row frame in the model feature order."""
    if not isinstance(transaction, Mapping):
        raise TypeError("transaction must be a mapping of feature names to values")

    values = dict(transaction)
    needs_amount = "Amount_log1p" in features and "Amount_log1p" not in values
    needs_hour = any(name not in values for name in ("hour_sin", "hour_cos")) and any(
        name in features for name in ("hour_sin", "hour_cos")
    )

    if needs_amount:
        amount = _finite_float(values.get("Amount"), "Amount")
        if amount < 0:
            raise ValueError("Amount must be non-negative")
        values["Amount_log1p"] = math.log1p(amount)

    if needs_hour:
        time_seconds = _finite_float(values.get("Time"), "Time")
        if time_seconds < 0:
            raise ValueError("Time must be non-negative")
        hour = int((time_seconds % SECONDS_PER_DAY) // SECONDS_PER_HOUR)
        values["hour_sin"] = math.sin(2 * math.pi * hour / 24)
        values["hour_cos"] = math.cos(2 * math.pi * hour / 24)

    missing = [name for name in features if name not in values]
    if missing:
        raise ValueError(f"Missing model features: {missing}")

    ordered = {name: _finite_float(values[name], name) for name in features}
    return pd.DataFrame([ordered], columns=list(features))


def _finite_float(value: object, field_name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be a finite number")
    return converted
