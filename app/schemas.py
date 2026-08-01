from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0, le=1000)
    total_charges: float = Field(ge=0, le=100_000)
    support_calls: int = Field(ge=0, le=100)
    contract_type: Literal["month-to-month", "one-year", "two-year"]
    internet_service: Literal["dsl", "fiber", "none"]
    payment_method: Literal["electronic-check", "mailed-check", "bank-transfer", "credit-card"]
    paperless_billing: bool
    senior_citizen: bool
    has_partner: bool


class FeatureContribution(BaseModel):
    feature: str
    contribution: float
    direction: Literal["increases risk", "decreases risk"]


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_level: Literal["low", "medium", "high"]
    top_factors: list[FeatureContribution]
    retention_actions: list[str]
    disclaimer: str

