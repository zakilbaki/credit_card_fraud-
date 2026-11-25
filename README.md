# Credit Card Fraud Detection

LightGBM classification for rare fraudulent payments, with chronological evaluation, explicit alert thresholds, and a shared feature pipeline for training and inference.

The dataset contains **284,807 transactions**, including **492 frauds**. Evaluation therefore uses average precision and threshold-specific precision/recall rather than accuracy alone.

## Recorded model evaluation

The versioned metadata describes a chronological 80/20 split: 227,845 training transactions and 56,962 holdout transactions, including 75 frauds.

| Metric | Recorded holdout result |
| --- | ---: |
| Average precision, stored as PR-AUC | 0.7941 |
| ROC-AUC | 0.9555 |

| Operating point | Threshold | Precision | Recall |
| --- | ---: | ---: | ---: |
| P80 | 0.9620 | 80.6% | 77.3% |
| P85 | 0.9842 | 85.1% | 76.0% |
| P90 | 0.9907 | 90.5% | 76.0% |
| P95 | 0.9961 | 96.4% | 70.7% |

Thresholds are selected from the evaluated holdout's precision-recall curve. Feature iteration also used this period. These operating points describe that dataset, not an independently evaluated alert policy.

[Model metadata](models/metadata.json) · [Experimental notebook](notebooks/credit_card_fraud_detection.ipynb)

![Choose an operating point explicitly](docs/assets/operating-points.png)

## Training and inference

![Technical architecture](docs/assets/architecture.svg)

[Diagram source](docs/visuals/visual_spec.json)

Thirteen features combine ten anonymized variables with log-transformed amount and cyclical hour encodings. The feature list and model parameters are recorded with the serialized model.

## Install and predict

Requires Python 3.10+. LightGBM requires an OpenMP runtime; macOS users can install it with `brew install libomp`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
fraud-detect --input examples/transaction.json --operating-point p90 --pretty
```

The response includes `fraud_probability`, `is_fraud`, the operating point, and its threshold. The score is not presented as a calibrated probability estimate.

Python interface:

```python
import json
from pathlib import Path
from fraud_detection import FraudPredictor

transaction = json.loads(Path("examples/transaction.json").read_text())
result = FraudPredictor(operating_point="p90").predict(transaction)
print(result.as_dict())
```

Only deserialize trusted model artifacts.

## Reproduce training

Download `creditcard.csv` following [data/README.md](data/README.md), then run:

```bash
python -m fraud_detection.training --data data/creditcard.csv
```

The command rebuilds the chronological split, fits LightGBM, calculates ranking metrics and operating points, and writes the model and metadata. Reproduction replaces the default artifact paths; use the command's output-path options to retain an existing run.

## Verify

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest -q
```

[Feature contract](src/fraud_detection/features.py) · [Predictor](src/fraud_detection/predictor.py) · [Training](src/fraud_detection/training.py) · [Detailed report](reports/Report.md)
