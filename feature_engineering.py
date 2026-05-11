import pandas as pd

FEATURES = [
    "credit_score",
    "debt_to_income",
    "loan_to_value",
    "annual_income",
    "loan_amount",
    "interest_rate",
    "missed_payments_12m",
    "months_on_book",
    "income_to_loan_ratio",
    "payment_stress_index"
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["income_to_loan_ratio"] = df["annual_income"] / df["loan_amount"]
    df["payment_stress_index"] = (
        df["debt_to_income"] * 0.45
        + df["loan_to_value"] * 0.30
        + df["interest_rate"] / 20
        + df["missed_payments_12m"] * 0.08
    )
    return df
