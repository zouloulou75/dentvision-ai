"""Research API. No diagnostic model is bundled or silently simulated."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="DentVision AI", version="0.1.0")


class TabularRequest(BaseModel):
    features: dict[str, float | int | str] = Field(min_length=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_status": "not_trained"}


@app.post("/predict")
def predict(payload: TabularRequest) -> None:
    # Explicitly fail rather than inventing a clinical prediction.
    raise HTTPException(
        status_code=503,
        detail="No validated model is registered. Train and register a model first.",
    )
