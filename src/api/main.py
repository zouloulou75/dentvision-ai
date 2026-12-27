"""Research API. No diagnostic model is bundled or silently simulated.

``/predict`` serves the tabular model saved by ``src.models.tabular_baseline``
(second opinion on an anomaly already located on a tooth). Without a model file
it answers 503. ``DENTVISION_TABULAR_MODEL`` overrides the path, which must be
trusted: loading a joblib file can execute code. Restart to load a new model.
"""

import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DEFAULT_MODEL = "models/tabular/model.joblib"
DISCLAIMER = (
    "Research output, not a medical device: candidate model without clinical "
    "validation. It cannot answer that a tooth is healthy."
)
EXAMPLE = {
    "image_width": 2744,
    "image_height": 1316,
    "img_mean_intensity": 116.4,
    "img_std_intensity": 61.1,
    "img_entropy": 7.82,
    "img_contrast": 0.86,
    "img_sharpness": 28.9,
    "roi_mean_intensity": 128.7,
    "roi_entropy": 7.03,
    "roi_contrast": 0.43,
    "roi_sharpness": 35.0,
    "box_width_rel": 0.08,
    "box_height_rel": 0.206,
    "box_cx_rel": 0.238,
    "box_cy_rel": 0.633,
    "quadrant": "4",
    "tooth_number": "8",
}


def load_model() -> dict[str, Any] | None:
    """Load the saved model, or None when there is no file."""
    path = Path(os.environ.get("DENTVISION_TABULAR_MODEL") or DEFAULT_MODEL)
    return joblib.load(path) if path.is_file() else None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = load_model()
    yield


app = FastAPI(title="DentVision AI", version="0.1.0", lifespan=lifespan)
app.state.model = None


class TabularRequest(BaseModel):
    features: dict[str, float | int | str] = Field(min_length=1, examples=[EXAMPLE])


class Prediction(BaseModel):
    prediction: str
    probabilities: dict[str, float]
    status: str
    disclaimer: str = DISCLAIMER


def feature_errors(
    model: dict[str, Any], features: dict[str, float | int | str]
) -> list[str]:
    """Explain every difference between a request and the model's input schema."""
    errors = [f"missing: {n}" for n in model["features"] if n not in features]
    errors += [f"unknown: {n}" for n in features if n not in model["features"]]
    for name in model["numeric"]:
        value = features.get(name, 0)
        if isinstance(value, str) or not math.isfinite(value):
            errors.append(f"{name}: must be a finite number")
    for name, allowed in model["categories"].items():
        if name in features and str(features[name]) not in allowed:
            errors.append(f"{name}: must be one of {allowed}")
    return errors


@app.get("/health")
def health() -> dict[str, str]:
    model = app.state.model
    return {
        "status": "ok",
        "model_status": model["status"] if model else "not_trained",
    }


@app.post("/predict")
def predict(payload: TabularRequest) -> Prediction:
    model = app.state.model
    if model is None:
        # Explicitly fail rather than inventing a clinical prediction.
        raise HTTPException(
            status_code=503, detail="No model is available. Train a model first."
        )
    errors = feature_errors(model, payload.features)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    row = {
        name: str(value) if name in model["categories"] else float(value)
        for name, value in payload.features.items()
    }
    pipeline = model["pipeline"]
    scores = pipeline.predict_proba(pd.DataFrame([row])[model["features"]])[0]
    probabilities = {
        str(label): float(score) for label, score in zip(pipeline.classes_, scores)
    }
    return Prediction(
        prediction=max(probabilities, key=probabilities.__getitem__),
        probabilities=probabilities,
        status=model["status"],
    )
