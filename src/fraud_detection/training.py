"""Reproducible chronological training and evaluation pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fraud_detection.features import MODEL_FEATURES, add_derived_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"

MODEL_PARAMETERS: dict[str, Any] = {
    "objective": "binary",
    "class_weight": "balanced",
    "random_state": 42,
    "num_leaves": 20,
    "n_estimators": 95,
    "reg_lambda": 1,
    "max_bin": 299,
    "verbosity": -1,
}


@dataclass(frozen=True)
class TrainingResult:
    model: lgb.LGBMClassifier
    metadata: dict[str, Any]


def temporal_split(
    frame: pd.DataFrame,
    *,
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort by time and return non-overlapping past and future partitions."""
    if "Time" not in frame.columns:
        raise ValueError("Dataset must contain a Time column")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if len(frame) < 2:
        raise ValueError("Dataset must contain at least two rows")

    ordered = frame.sort_values("Time", kind="stable").reset_index(drop=True)
    split_index = int(len(ordered) * (1 - test_fraction))
    split_index = min(max(split_index, 1), len(ordered) - 1)
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def find_operating_points(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    targets: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95),
) -> dict[str, dict[str, float]]:
    """Choose maximum recall among thresholds meeting each precision target."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probabilities)
    operating_points: dict[str, dict[str, float]] = {}

    for target in targets:
        if not 0 < target <= 1:
            raise ValueError("Precision targets must be between 0 and 1")
        candidates = np.flatnonzero(precisions[:-1] >= target)
        if not len(candidates):
            continue
        index = int(candidates[np.argmax(recalls[candidates])])
        operating_points[f"p{round(target * 100)}"] = {
            "threshold": round(float(thresholds[index]), 6),
            "precision": round(float(precisions[index]), 6),
            "recall": round(float(recalls[index]), 6),
        }

    return operating_points


def train_model(frame: pd.DataFrame, *, test_fraction: float = 0.2) -> TrainingResult:
    """Train LightGBM and build metadata from a chronological holdout."""
    if "Class" not in frame.columns:
        raise ValueError("Dataset must contain a Class target column")

    prepared = add_derived_features(frame)
    target = pd.to_numeric(prepared["Class"], errors="raise")
    if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("Class must contain only finite binary values")
    if not set(target.unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 and 1")
    prepared["Class"] = target.astype(int)

    missing_features = sorted(set(MODEL_FEATURES) - set(prepared.columns))
    if missing_features:
        raise ValueError(f"Dataset is missing model features: {missing_features}")

    train_frame, test_frame = temporal_split(prepared, test_fraction=test_fraction)
    x_train = train_frame.loc[:, MODEL_FEATURES]
    y_train = train_frame["Class"].astype(int)
    x_test = test_frame.loc[:, MODEL_FEATURES]
    y_test = test_frame["Class"].astype(int)

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both temporal partitions must contain fraud and legitimate transactions")

    model = lgb.LGBMClassifier(**MODEL_PARAMETERS)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]

    metadata = {
        "schema_version": 1,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "type": type(model).__name__,
            "parameters": MODEL_PARAMETERS,
            "library_versions": {
                "lightgbm": lgb.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
        "features": list(MODEL_FEATURES),
        "evaluation": {
            "strategy": "chronological_80_20_holdout",
            "train_rows": len(train_frame),
            "test_rows": len(test_frame),
            "train_fraud_cases": int(y_train.sum()),
            "test_fraud_cases": int(y_test.sum()),
        },
        "metrics": {
            "pr_auc": round(float(average_precision_score(y_test, probabilities)), 6),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 6),
        },
        "operating_points": find_operating_points(y_test, probabilities),
    }
    return TrainingResult(model=model, metadata=metadata)


def save_result(
    result: TrainingResult,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> None:
    """Write the trained model and its metadata to explicit paths."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model, model_path)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(result.metadata, handle, indent=2)
        handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the credit card fraud classifier")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata-output", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.data.is_file():
        raise SystemExit(f"Dataset not found: {args.data}")

    frame = pd.read_csv(args.data)
    result = train_model(frame, test_fraction=args.test_fraction)
    save_result(result, model_path=args.model_output, metadata_path=args.metadata_output)
    print(json.dumps(result.metadata["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
