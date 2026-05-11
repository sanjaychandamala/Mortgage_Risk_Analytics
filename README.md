# Mortgage Risk Analytics Platform Demo

A production-style sample project showcasing **Machine Learning, Data Engineering, Risk Analytics, FastAPI, and interactive dashboards** for a mortgage / financial services client.

> This project uses fully synthetic data. It does not include real borrower data, client data, financial records, or proprietary information.

---

## Project Overview

This demo predicts mortgage delinquency risk using borrower, loan, payment, and macro-economic style features. It is designed to showcase how an enterprise ML platform can support credit risk teams, servicing teams, and portfolio managers.

### Key Features

- Synthetic mortgage loan dataset
- Feature engineering pipeline
- Machine learning risk scoring model
- FastAPI endpoint for real-time prediction
- Portfolio-level risk dashboard
- Model evaluation report
- Clean repo structure for client-facing GitHub portfolio

---

## Architecture

```text
Synthetic Loan Data
        |
        v
Feature Engineering Pipeline
        |
        v
ML Risk Model Training
        |
        v
Model Evaluation + Metrics
        |
        v
FastAPI Risk Scoring Service
        |
        v
Frontend Portfolio Dashboard
```

---

## Tech Stack

| Area | Tools |
|---|---|
| Programming | Python, JavaScript, HTML, CSS |
| ML | Scikit-learn, Pandas, NumPy |
| API | FastAPI, Uvicorn |
| Visualization | HTML/CSS/JS Dashboard |
| Data | Synthetic CSV Dataset |
| MLOps Concepts | Model versioning, evaluation, API deployment |

---

## Folder Structure

```text
mortgage-risk-analytics-demo/
│
├── data/
│   └── synthetic_mortgage_loans.csv
│
├── src/
│   ├── generate_data.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── api.py
│
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── script.js
│
├── docs/
│   └── architecture.md
│
├── requirements.txt
└── README.md
```

---

## Run Locally

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python src/generate_data.py
```

### 3. Train model

```bash
python src/train_model.py
```

### 4. Evaluate model

```bash
python src/evaluate_model.py
```

### 5. Run API

```bash
uvicorn src.api:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

## Sample API Request

```json
{
  "credit_score": 690,
  "debt_to_income": 0.38,
  "loan_to_value": 0.82,
  "annual_income": 92000,
  "loan_amount": 315000,
  "interest_rate": 6.7,
  "missed_payments_12m": 1,
  "months_on_book": 28
}
```

---

## Business Value

This project demonstrates how ML can help financial services teams:

- Identify high-risk mortgage accounts earlier
- Support proactive servicing strategies
- Improve portfolio risk visibility
- Automate borrower risk scoring
- Power executive dashboards and decision workflows

---

## Disclaimer

This is a portfolio demo project created with synthetic data for educational and professional showcase purposes only.
