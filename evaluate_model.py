import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from feature_engineering import build_features, FEATURES

MODEL_PATH = "model/mortgage_risk_model.joblib"
DATA_PATH = "data/synthetic_mortgage_loans.csv"


def main():
    model = joblib.load(MODEL_PATH)
    df = build_features(pd.read_csv(DATA_PATH))

    X = df[FEATURES]
    y = df["delinquent"]

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y, preds), 4),
        "precision": round(precision_score(y, preds), 4),
        "recall": round(recall_score(y, preds), 4),
        "f1_score": round(f1_score(y, preds), 4),
        "roc_auc": round(roc_auc_score(y, probs), 4),
    }

    print("Mortgage Risk Model Evaluation")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
