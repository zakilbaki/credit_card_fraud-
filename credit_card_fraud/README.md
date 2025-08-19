# 🕵️‍♂️ Credit Card Fraud Detection (LightGBM)

Machine learning project using the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud).  
Goal: detect **rare fraudulent transactions (<0.2%)** while keeping false alarms low.  
Evaluated with a **temporal train/test split** to simulate real-world deployment.

---

## 📊 Results (Test Set)

- **PR-AUC:** 0.7941  
- **ROC-AUC:** 0.9555  

| Precision Target | Threshold | Precision | Recall |
|------------------|-----------|-----------|--------|
| ≥80%             | 0.9620    | 0.806     | 0.773 |
| ≥85%             | 0.9842    | 0.851     | 0.760 |
| ≥90%             | 0.9907    | 0.905     | 0.760 |
| ≥95%             | 0.9961    | 0.964     | 0.707 |

➡️ At **90% precision**, the model catches **76% of frauds** while only 1 in 10 alerts is false.

---

## ⚙️ Methodology

- **Preprocessing:** scaling, log-transform of `Amount`, time-based features.  
- **Models:** Logistic Regression (baseline), LightGBM (final).  
- **Validation:** temporal split (train on past → test on future).  
- **Tuning:** rule-of-thumb hyperparameter tuning (`max_depth`, `num_leaves`) + iterative feature selection.

---

## 📂 Repo Structure
