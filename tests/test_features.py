import math

import pandas as pd
import pytest

from fraud_detection.features import add_derived_features, transaction_to_frame


def test_add_derived_features_uses_integer_hour() -> None:
    frame = pd.DataFrame({"Time": [0, 21_600, 86_400], "Amount": [0.0, 99.0, 9.0]})

    result = add_derived_features(frame)

    assert result["Amount_log1p"].tolist() == pytest.approx([0.0, math.log1p(99), math.log1p(9)])
    assert result["hour_sin"].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert result["hour_cos"].tolist() == pytest.approx([1.0, 0.0, 1.0], abs=1e-12)


def test_transaction_to_frame_derives_values_and_preserves_order() -> None:
    transaction = {"V16": -0.2, "Amount": 99.0, "Time": 21_600}

    result = transaction_to_frame(
        transaction,
        features=("V16", "Amount_log1p", "hour_sin", "hour_cos"),
    )

    assert result.columns.tolist() == ["V16", "Amount_log1p", "hour_sin", "hour_cos"]
    assert result.iloc[0].tolist() == pytest.approx([-0.2, math.log1p(99), 1.0, 0.0], abs=1e-12)


@pytest.mark.parametrize(
    ("transaction", "message"),
    [
        ({"Amount": -1, "Time": 0}, "Amount must be non-negative"),
        ({"Amount": 1, "Time": -1}, "Time must be non-negative"),
        ({"Amount": 1, "Time": 0, "V16": float("nan")}, "V16 must be a finite number"),
    ],
)
def test_transaction_to_frame_rejects_invalid_values(
    transaction: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        transaction_to_frame(
            transaction,
            features=("V16", "Amount_log1p", "hour_sin", "hour_cos"),
        )
