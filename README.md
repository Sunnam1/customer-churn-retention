# Customer Churn Prediction and Retention

A portfolio-grade decision-support system that estimates customer churn risk, explains each prediction, and suggests ethical retention actions.

## Current architecture

```mermaid
flowchart LR
    CSV["CSV or demo generator"] --> V["Schema validation"]
    V --> S["Stratified train/test split"]
    S --> P["Leakage-safe preprocessing"]
    P --> LR["Logistic regression"]
    P --> RF["Random forest"]
    LR --> E["PR-AUC model selection"]
    RF --> E
    E --> A["Persisted model artifact"]
    A --> API["FastAPI prediction API"]
    API --> X["Risk, explanation, actions"]
```

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m app.train
uvicorn app.main:app --reload
```

Open `http://localhost:8000/docs` for the interactive API. Run tests with `pytest`.

## Training data contract

Supply `python -m app.train --data path/to/data.csv`, or omit `--data` to use deterministic synthetic demo data. Required columns:

- Numeric: `tenure_months`, `monthly_charges`, `total_charges`, `support_calls`
- Categorical/boolean: `contract_type`, `internet_service`, `payment_method`, `paperless_billing`, `senior_citizen`, `has_partner`
- Binary target: `churned`

The demo data is useful only for verifying the application. Published evaluation results must use a documented, openly licensed real-world dataset.

## Evaluation

The training command compares class-weighted logistic regression and random forest on one untouched stratified holdout, reporting precision, recall, F1, and PR-AUC. The winner by PR-AUC is saved under `artifacts/`, together with metrics. Cross-validation, tuned thresholds, XGBoost/LightGBM and MLflow tracking are scheduled for Milestone 3.

## Responsible use

Predictions assist trained staff and must not automatically determine customer treatment. Before production use, evaluate performance by relevant customer segments, review retention offers for fairness, protect personal data, and provide a human appeal path.

