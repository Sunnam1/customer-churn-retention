from fastapi.testclient import TestClient

from app.config import MODEL_PATH
from app.data import generate_demo_data
from app.main import app
from app.modeling import train_and_save
from app.service import load_model


def test_prediction_contract() -> None:
    train_and_save(generate_demo_data(800))
    assert MODEL_PATH.exists()
    load_model.cache_clear()
    response = TestClient(app).post(
        "/v1/predictions",
        json={
            "tenure_months": 3,
            "monthly_charges": 110,
            "total_charges": 330,
            "support_calls": 4,
            "contract_type": "month-to-month",
            "internet_service": "fiber",
            "payment_method": "electronic-check",
            "paperless_billing": True,
            "senior_citizen": False,
            "has_partner": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["top_factors"]
    assert "must not automatically" in body["disclaimer"]

