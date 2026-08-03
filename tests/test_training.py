import numpy as np
import pandas as pd
import pytest

from fraud_detection.training import find_operating_points, temporal_split, train_model


def test_temporal_split_orders_rows_before_partitioning() -> None:
    frame = pd.DataFrame({"Time": [4, 1, 3, 2, 5], "Class": [0, 0, 1, 0, 1]})

    train, test = temporal_split(frame, test_fraction=0.4)

    assert train["Time"].tolist() == [1, 2, 3]
    assert test["Time"].tolist() == [4, 5]
    assert train["Time"].max() <= test["Time"].min()


def test_temporal_split_rejects_invalid_fraction() -> None:
    frame = pd.DataFrame({"Time": [1, 2], "Class": [0, 1]})

    with pytest.raises(ValueError, match="test_fraction"):
        temporal_split(frame, test_fraction=1.0)


def test_find_operating_points_maximizes_recall_at_target_precision() -> None:
    target = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.35, 0.8])

    points = find_operating_points(target, probabilities, targets=(0.5, 1.0))

    assert points["p50"]["recall"] == pytest.approx(1.0)
    assert points["p100"]["precision"] == pytest.approx(1.0)


def test_train_model_rejects_non_binary_target() -> None:
    frame = pd.DataFrame({"Time": [0, 1], "Amount": [10, 20], "Class": [0, 0.5]})

    with pytest.raises(ValueError, match="only 0 and 1"):
        train_model(frame)
