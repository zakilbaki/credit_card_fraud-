import json
import joblib
import pandas as pd

# Load model + metadata
MODEL_PATH = "models/lgbm_model.joblib"
META_PATH = "models/metadata.json"

MODEL = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    META = json.load(f)

FEATURES = META["features"]
DEFAULT_THRESHOLD = META["operating_points"]["p90"]["threshold"]

def predict_one(transaction_dict, threshold=None):
    """
    transaction_dict: dict with keys matching feature names
    threshold: decision cutoff (if None, uses DEFAULT_THRESHOLD)
    Returns: (probability, prediction) -> (float, int)
    """
    if threshold is None:
        threshold = DEFAULT_THRESHOLD

    x = pd.DataFrame([transaction_dict])[FEATURES]  # ensure same feature order
    prob = float(MODEL.predict_proba(x)[:, 1][0])
    pred = int(prob >= threshold)
    return prob, pred

if __name__ == "__main__":
    # Example transaction (fake values — replace with real feature values)
    example_tx = {
        "TransactionAmt": 200.0,
        "hr_sin": 0.707,
        "hr_cos": -0.707,
        # ... fill in all features
    }
    prob, pred = predict_one(example_tx)
    print(f"Fraud probability: {prob:.4f}, Prediction: {pred}")
