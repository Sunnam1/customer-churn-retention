from fastapi import FastAPI, HTTPException

from app.schemas import CustomerFeatures, PredictionResponse
from app.service import predict

app = FastAPI(
    title="Churn Retention API",
    version="0.1.0",
    description="Decision-support predictions for customer retention teams.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/predictions", response_model=PredictionResponse)
def create_prediction(customer: CustomerFeatures) -> PredictionResponse:
    try:
        return predict(customer)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

