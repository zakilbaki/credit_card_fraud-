# Credit Card Fraud Detection Report

## 1. Objective

The project ranks credit card transactions by fraud risk while accounting for an extreme class
imbalance. The dataset contains 284,807 anonymized transactions and 492 fraud cases, a positive
rate below 0.2%.

Accuracy is therefore not a useful primary metric. The analysis focuses on PR-AUC and on explicit
precision-recall operating points that describe the alert trade-off.

## 2. Data preparation

The source data contains `Time`, `Amount`, PCA-transformed fields `V1` through `V28`, and the
binary target `Class`.

Feature engineering adds:

- `Amount_log1p` to reduce the skew of transaction amount;
- integer hour of day derived from elapsed seconds;
- `hour_sin` and `hour_cos` to preserve cyclical hour proximity.

Transactions are sorted by `Time`. The first 80% are used for training, and the final 20% are
retained as a temporal holdout.

| Split | Rows | Fraud cases |
| --- | ---: | ---: |
| Train | 227,845 | 417 |
| Temporal holdout | 56,962 | 75 |

## 3. Model

Logistic regression provides an exploratory baseline. The versioned model is a class-weighted
LightGBM classifier with 95 estimators and 20 leaves. It uses 13 selected fields:

```text
V16, V25, V15, V27, V10, V11, V12, V14, V17, V28,
Amount_log1p, hour_sin, hour_cos
```

The training implementation is available in `src/fraud_detection/training.py`. It regenerates the
model artifact and metadata from the source CSV.

## 4. Versioned results

| Metric | Temporal holdout |
| --- | ---: |
| PR-AUC | 0.7941 |
| ROC-AUC | 0.9555 |

| Precision target | Threshold | Precision | Recall |
| --- | ---: | ---: | ---: |
| 80% | 0.9620 | 0.806 | 0.773 |
| 85% | 0.9842 | 0.851 | 0.760 |
| 90% | 0.9907 | 0.905 | 0.760 |
| 95% | 0.9961 | 0.964 | 0.707 |

At the 90% precision operating point, 76% of fraud cases are recovered. Increasing the precision
target to 95% reduces recall to 70.7%, illustrating the cost of suppressing false alerts.

## 5. Inference contract

Inference accepts the ten PCA fields used by the model plus raw `Amount` and `Time`. The package
derives `Amount_log1p`, `hour_sin`, and `hour_cos`, enforces the stored feature order, rejects
missing or non-finite values, and applies the requested operating threshold.

The output contains the fraud probability, binary decision, selected threshold, and operating
point. This contract is exercised by unit tests and the command-line interface.

## 6. Limitations

- The PCA features are anonymized and cannot support detailed business explanations.
- Class-weighted training scores are not probability-calibrated for a live transaction stream.
- Concept drift and delayed fraud labels are outside the current pipeline.
- Feature iteration observed the same temporal holdout. A second untouched time window is needed
  for a final unbiased estimate.
- Alert thresholds are not yet optimized against investigation capacity or financial loss.

The model is an educational risk-ranking artifact, not a production payment authorization system.
