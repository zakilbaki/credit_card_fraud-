# Dataset

Download the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and save the CSV as:

```text
data/creditcard.csv
```

Expected columns:

- `Time`: seconds elapsed since the first recorded transaction.
- `V1` to `V28`: PCA-transformed numeric features.
- `Amount`: transaction amount.
- `Class`: target, where `1` indicates fraud and `0` indicates a legitimate transaction.

Raw datasets are ignored by Git and must not be committed.
