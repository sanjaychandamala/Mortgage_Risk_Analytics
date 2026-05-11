import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from feature_engineering import build_features, FEATURES

DATA_PATH = "data/synthetic_mortgage_loans.csv"
MODEL_PATH = "model/mortgage_risk_model.joblib"


def main():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X = df[FEATURES]
    y = df["delinquent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_split=10,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("ROC AUC:", round(roc_auc_score(y_test, probs), 4))
    print(classification_report(y_test, preds))

    Path("model").mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
