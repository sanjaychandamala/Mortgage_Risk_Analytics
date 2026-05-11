import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 2500
credit_score = np.random.normal(700, 60, N).clip(520, 840)
dti = np.random.beta(2.2, 4.5, N).clip(0.05, 0.75)
ltv = np.random.normal(0.78, 0.12, N).clip(0.35, 1.15)
annual_income = np.random.lognormal(11.1, 0.45, N).clip(35000, 260000)
loan_amount = np.random.normal(310000, 95000, N).clip(80000, 850000)
interest_rate = np.random.normal(6.4, 1.0, N).clip(2.5, 10.5)
missed_payments = np.random.poisson(0.45, N).clip(0, 6)
months_on_book = np.random.randint(1, 96, N)

risk_score = (
    -0.012 * (credit_score - 680)
    + 2.8 * (dti - 0.35)
    + 2.1 * (ltv - 0.80)
    + 0.22 * missed_payments
    + 0.18 * (interest_rate - 6)
    - 0.000003 * (annual_income - 85000)
    - 0.004 * months_on_book
)
prob = 1 / (1 + np.exp(-risk_score))
delinquent = (np.random.rand(N) < prob).astype(int)

loans = pd.DataFrame({
    "loan_id": [f"LN-{i:06d}" for i in range(1, N + 1)],
    "credit_score": credit_score.round(0).astype(int),
    "debt_to_income": dti.round(3),
    "loan_to_value": ltv.round(3),
    "annual_income": annual_income.round(0).astype(int),
    "loan_amount": loan_amount.round(0).astype(int),
    "interest_rate": interest_rate.round(2),
    "missed_payments_12m": missed_payments.astype(int),
    "months_on_book": months_on_book.astype(int),
    "delinquent": delinquent
})

Path("data").mkdir(exist_ok=True)
loans.to_csv("data/synthetic_mortgage_loans.csv", index=False)
print("Synthetic mortgage dataset generated: data/synthetic_mortgage_loans.csv")
