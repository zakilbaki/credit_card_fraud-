# Credit Card Fraud Detection

[![CI](https://github.com/zakilbaki/credit_card_fraud-/actions/workflows/ci.yml/badge.svg)](https://github.com/zakilbaki/credit_card_fraud-/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-315f8a.svg)](https://www.python.org/)

LightGBM classifier for identifying rare fraudulent transactions in the
[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
The project uses a chronological split, reports precision-recall metrics for the imbalanced
target, and exposes a validated command-line inference interface.

## Results

The versioned model metadata reports evaluation on the final 20% of transactions as a temporal
holdout.

| Metric | Temporal holdout |
| --- | ---: |
| PR-AUC | **0.7941** |
| ROC-AUC | **0.9555** |

| Precision target | Threshold | Precision | Recall |
| --- | ---: | ---: | ---: |
| 80% | 0.9620 | 0.806 | 0.773 |
| 85% | 0.9842 | 0.851 | 0.760 |
| 90% | 0.9907 | 0.905 | 0.760 |
| 95% | 0.9961 | 0.964 | 0.707 |

At the 90% precision operating point, the model recovers 76% of the fraud cases in the
holdout while roughly one alert in ten is a false alert. PR-AUC is the primary ranking metric
because only 492 of the 284,807 transactions are fraudulent.

## Validation design

- Transactions are sorted by `Time` before splitting.
- The first 80% form the training set and the last 20% form the temporal holdout.
- `Amount` is transformed with `log1p`.
- Hour-of-day is represented with cyclical sine and cosine features.
- A class-weighted LightGBM model uses 13 selected features.
- Operating thresholds are derived from the precision-recall curve.

The split is more realistic than a random split, but it is not a complete production
validation. Feature iteration observed the same holdout, so a future experiment should reserve
a second untouched time period or use nested temporal validation.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For tests and linting:

```bash
python -m pip install -r requirements-dev.txt
```

For the exploratory notebook:

```bash
python -m pip install -r requirements-analysis.txt
```

LightGBM also requires OpenMP. On macOS with Homebrew, install it once with
`brew install libomp`.

## Dataset

Download `creditcard.csv` from Kaggle and place it at `data/creditcard.csv`. The dataset is not
committed because it is distributed separately by its publisher.

## Train and evaluate

```bash
python -m fraud_detection.training --data data/creditcard.csv
```

The command:

1. engineers the same features used by inference;
2. performs the chronological split;
3. trains the LightGBM classifier;
4. evaluates PR-AUC, ROC-AUC, and precision operating points;
5. writes `models/lgbm_model.joblib` and `models/metadata.json`.

The exploratory workflow remains available in
[`notebooks/credit_card_fraud_detection.ipynb`](notebooks/credit_card_fraud_detection.ipynb).

## Run inference

The CLI accepts either a JSON file or an inline JSON object. Raw `Amount` and `Time` fields are
converted into the derived features expected by the model.

```bash
fraud-detect --input examples/transaction.json --operating-point p90 --pretty
```

Example output:

```json
{
  "fraud_probability": 0.0015187297111879097,
  "is_fraud": false,
  "operating_point": "p90",
  "threshold": 0.9907
}
```

Python API:

```python
from fraud_detection import FraudPredictor

predictor = FraudPredictor(operating_point="p90")
result = predictor.predict(transaction)
print(result.as_dict())
```

Only load the bundled `joblib` artifact if you trust this repository. Pickle-compatible model
formats can execute code during deserialization.

## Quality checks

```bash
ruff check .
ruff format --check .
pytest -q
```

GitHub Actions runs the same checks on Python 3.10 and 3.12.

## Project structure

```text
.
├── data/                  # Dataset instructions; raw CSV is ignored
├── examples/              # Example inference payloads
├── models/                # Versioned model and metadata
├── notebooks/             # Exploratory analysis and experiments
├── reports/               # Detailed methodology and figures
├── src/fraud_detection/   # Features, training, prediction, and CLI
└── tests/                 # Unit tests for preprocessing and inference
```

## Limitations

- PCA-anonymized features reduce business interpretability.
- The model is not calibrated against a real investigation cost matrix.
- Concept drift and delayed fraud labels are not modeled.
- The recorded holdout was observed during feature iteration and should not be treated as a final
  unbiased estimate.
- This project is an educational model, not a payment authorization system.
