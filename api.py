from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .feature_engineering import build_features, FEATURES

app = FastAPI(
    title="Mortgage Risk Scoring API",
    description="Synthetic portfolio demo for real-time mortgage delinquency risk prediction.",
    version="1.0.0"
)

MODEL_PATH = Path("model/mortgage_risk_model.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class LoanApplication(BaseModel):
    credit_score: int = Field(..., ge=300, le=850)
    debt_to_income: float = Field(..., ge=0, le=1)
    loan_to_value: float = Field(..., ge=0, le=1.5)
    annual_income: float = Field(..., gt=0)
    loan_amount: float = Field(..., gt=0)
    interest_rate: float = Field(..., ge=0, le=20)
    missed_payments_12m: int = Field(..., ge=0, le=12)
    months_on_book: int = Field(..., ge=0)


@app.get("/")
def root():
    return {
        "message": "Mortgage Risk Analytics API is running",
        "docs": "/docs",
        "model_loaded": model is not None
    }


@app.post("/predict-risk")
def predict_risk(application: LoanApplication):
    if model is None:
        return {"error": "Model not found. Run python src/train_model.py first."}

    df = pd.DataFrame([application.model_dump()])
    df = build_features(df)
    probability = float(model.predict_proba(df[FEATURES])[:, 1][0])

    if probability >= 0.70:
        risk_band = "High Risk"
    elif probability >= 0.40:
        risk_band = "Medium Risk"
    else:
        risk_band = "Low Risk"

    return {
        "delinquency_probability": round(probability, 4),
        "risk_band": risk_band,
        "recommended_action": "Prioritize proactive outreach" if probability >= 0.40 else "Standard monitoring"
    }
