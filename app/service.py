from functools import lru_cache

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.config import MODEL_PATH
from app.modeling import explain_prediction
from app.schemas import CustomerFeatures, PredictionResponse

DISCLAIMER = (
    "This prediction supports human decision-making and must not automatically determine "
    "customer treatment."
)


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise RuntimeError("Model artifact is missing. Run `python -m app.train` first.")
    return joblib.load(MODEL_PATH)


def risk_level(probability: float) -> str:
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


def recommend(customer: CustomerFeatures, probability: float) -> list[str]:
    actions: list[str] = []
    if customer.support_calls >= 3:
        actions.append("Arrange proactive support follow-up to resolve recurring issues.")
    if customer.contract_type == "month-to-month":
        actions.append("Offer an optional longer-term plan with a transparent loyalty benefit.")
    if customer.payment_method == "electronic-check":
        actions.append("Offer help switching to a more convenient payment method.")
    if probability >= 0.4 and not actions:
        actions.append("Invite the customer to a satisfaction check-in and record their feedback.")
    return actions[:3]


def predict(customer: CustomerFeatures) -> PredictionResponse:
    pipeline = load_model()
    frame = pd.DataFrame([customer.model_dump()])
    probability = float(pipeline.predict_proba(frame)[0, 1])
    return PredictionResponse(
        churn_probability=round(probability, 4),
        risk_level=risk_level(probability),
        top_factors=explain_prediction(pipeline, frame),
        retention_actions=recommend(customer, probability),
        disclaimer=DISCLAIMER,
    )

