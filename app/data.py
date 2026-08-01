import numpy as np
import pandas as pd

from app.config import RANDOM_STATE

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "contract_type",
    "internet_service",
    "payment_method",
    "paperless_billing",
    "senior_citizen",
    "has_partner",
]
TARGET = "churned"


def generate_demo_data(rows: int = 4000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate realistic demo data so the repository runs without redistributing a dataset."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, rows)
    monthly = np.clip(rng.normal(72, 28, rows), 18, 160).round(2)
    support = np.clip(rng.poisson(1.4, rows), 0, 10)
    contract = rng.choice(
        ["month-to-month", "one-year", "two-year"], rows, p=[0.56, 0.25, 0.19]
    )
    internet = rng.choice(["dsl", "fiber", "none"], rows, p=[0.36, 0.50, 0.14])
    payment = rng.choice(
        ["electronic-check", "mailed-check", "bank-transfer", "credit-card"], rows
    )
    paperless = rng.random(rows) < 0.62
    senior = rng.random(rows) < 0.17
    partner = rng.random(rows) < 0.48
    total = np.maximum(0, tenure * monthly + rng.normal(0, 100, rows)).round(2)

    logit = (
        -1.9
        + 1.15 * (contract == "month-to-month")
        + 0.55 * (internet == "fiber")
        + 0.55 * (payment == "electronic-check")
        + 0.28 * support
        + 0.35 * senior
        + 0.22 * paperless
        - 0.035 * tenure
        - 0.35 * partner
    )
    probability = 1 / (1 + np.exp(-logit))
    churned = rng.random(rows) < probability

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "support_calls": support,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "paperless_billing": paperless,
            "senior_citizen": senior,
            "has_partner": partner,
            TARGET: churned.astype(int),
        }
    )


def validate_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = set(FEATURES + [TARGET])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    clean = frame[FEATURES + [TARGET]].copy().dropna()
    if clean.empty or clean[TARGET].nunique() != 2:
        raise ValueError("Training data must contain both target classes after cleaning")
    return clean

