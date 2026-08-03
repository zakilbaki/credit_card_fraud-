"""Command-line interface for single-transaction inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fraud_detection.predictor import FraudPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score one credit card transaction for fraud")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Path to a transaction JSON file")
    source.add_argument("--transaction", help="Inline transaction JSON object")
    parser.add_argument("--model", type=Path, help="Override the model artifact path")
    parser.add_argument("--metadata", type=Path, help="Override the metadata JSON path")
    parser.add_argument("--operating-point", default="p90", help="Stored operating point to use")
    parser.add_argument("--threshold", type=float, help="Custom threshold between 0 and 1")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print the JSON result")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        transaction = _read_transaction(args.input, args.transaction)
        predictor_kwargs: dict[str, Any] = {"operating_point": args.operating_point}
        if args.model is not None:
            predictor_kwargs["model_path"] = args.model
        if args.metadata is not None:
            predictor_kwargs["metadata_path"] = args.metadata
        predictor = FraudPredictor(**predictor_kwargs)
        result = predictor.predict(transaction, threshold=args.threshold)
    except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    indent = 2 if args.pretty else None
    print(json.dumps(result.as_dict(), indent=indent, sort_keys=True))
    return 0


def _read_transaction(path: Path | None, inline: str | None) -> dict[str, object]:
    if path is not None:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = json.loads(inline or "")
    if not isinstance(payload, dict):
        raise TypeError("Transaction JSON must be an object")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
