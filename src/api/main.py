"""Research API. No diagnostic model is bundled or silently simulated.

``/predict`` serves the tabular model saved by ``src.models.tabular_baseline``
(second opinion on an anomaly already located on a tooth). Without a model file
it answers 503. ``/predict/batch`` does the same for up to ``MAX_BATCH`` teeth.
``DENTVISION_TABULAR_MODEL`` overrides the path, which must be
trusted: loading a joblib file can execute code. Restart to load a new model.

``/detect`` runs the YOLO detector on an uploaded radiograph (src/api/detector.py)
and also answers 503 without weights.

``/metrics`` exposes counters for Prometheus (src/monitoring/metrics.py).
"""

import hashlib
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from src.api.detector import MAX_BYTES, load_detector, read_radiograph
from src.monitoring import metrics

DEFAULT_MODEL = "models/tabular/model.joblib"
MAX_BATCH = 1000
DISCLAIMER = (
    "Research output, not a medical device: candidate model without clinical "
    "validation. It cannot answer that a tooth is healthy."
)
DETECT_DISCLAIMER = (
    "Research output, not a medical device: candidate model without clinical "
    "validation. An empty result does not mean that the teeth are healthy."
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
    if not path.is_file():
        return None
    # The id lets a release check that this exact file is the one being served
    model_id = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return {**joblib.load(path), "model_id": model_id}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = load_model()
    app.state.detector = load_detector()
    model, detector = app.state.model, app.state.detector
    metrics.record_models(
        model["pipeline"].classes_ if model else None,
        detector.class_names if detector else None,
    )
    yield


app = FastAPI(title="DentVision AI", version="0.1.0", lifespan=lifespan)
app.middleware("http")(metrics.measure_request)
app.state.model = None
app.state.detector = None


class TabularRequest(BaseModel):
    features: dict[str, float | int | str] = Field(min_length=1, examples=[EXAMPLE])


class Prediction(BaseModel):
    prediction: str
    probabilities: dict[str, float]
    status: str
    disclaimer: str = DISCLAIMER


class BatchRequest(BaseModel):
    items: list[TabularRequest] = Field(min_length=1, max_length=MAX_BATCH)


class BatchPrediction(BaseModel):
    """Predictions in the order of the request."""

    predictions: list[Prediction]


class Box(BaseModel):
    """Top-left corner and size, in pixels of the uploaded image."""

    x: float
    y: float
    width: float
    height: float


class Detection(BaseModel):
    diagnosis: str
    confidence: float
    box: Box


class DetectionResponse(BaseModel):
    image_width: int
    image_height: int
    detections: list[Detection]
    status: str = "candidate"
    disclaimer: str = DETECT_DISCLAIMER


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
        "model_name": model.get("classifier", "unnamed") if model else "none",
        "model_id": model["model_id"] if model else "none",
        "detector_status": "candidate" if app.state.detector else "not_available",
    }


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def predict_rows(
    model: dict[str, Any], rows: list[dict[str, float | int | str]]
) -> list[Prediction]:
    """Predict rows already checked by ``feature_errors``, in the same order."""
    table = [
        {
            name: str(value) if name in model["categories"] else float(value)
            for name, value in row.items()
        }
        for row in rows
    ]
    pipeline = model["pipeline"]
    predictions = []
    for scores in pipeline.predict_proba(pd.DataFrame(table)[model["features"]]):
        probabilities = {
            str(label): float(score) for label, score in zip(pipeline.classes_, scores)
        }
        prediction = max(probabilities, key=probabilities.__getitem__)
        metrics.PREDICTIONS.labels(prediction).inc()
        predictions.append(
            Prediction(
                prediction=prediction,
                probabilities=probabilities,
                status=model["status"],
            )
        )
    return predictions


def loaded_model() -> dict[str, Any]:
    if app.state.model is None:
        # Explicitly fail rather than inventing a clinical prediction.
        raise HTTPException(
            status_code=503, detail="No model is available. Train a model first."
        )
    return app.state.model


@app.post("/predict")
def predict(payload: TabularRequest) -> Prediction:
    model = loaded_model()
    errors = feature_errors(model, payload.features)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    return predict_rows(model, [payload.features])[0]


@app.post("/predict/batch")
def predict_batch(payload: BatchRequest) -> BatchPrediction:
    """Several teeth at once; one invalid item refuses the whole batch."""
    model = loaded_model()
    errors = [
        {"item": index, "errors": found}
        for index, item in enumerate(payload.items)
        if (found := feature_errors(model, item.features))
    ]
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    rows = [item.features for item in payload.items]
    return BatchPrediction(predictions=predict_rows(model, rows))


@app.post("/detect")
def detect(
    file: Annotated[UploadFile, File(description="Panoramic radiograph, PNG or JPEG")],
    min_confidence: Annotated[float, Query(ge=0.01, le=1)] = 0.25,
) -> DetectionResponse:
    detector = app.state.detector
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="No detector is available: weights or Ultralytics are missing.",
        )
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"File over {MAX_BYTES} bytes")
    try:
        image = read_radiograph(data)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    detections = detector.detect(image, min_confidence)
    metrics.record_detections(detections)
    return DetectionResponse(
        image_width=image.width,
        image_height=image.height,
        detections=detections,
    )
