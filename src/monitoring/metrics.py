"""Prometheus metrics of the API: traffic, latency, errors and model outputs.

Only counts, durations and scores are exposed: never a radiograph, a file name or
a feature value.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from fastapi import Request, Response
from prometheus_client import Counter, Gauge, Histogram

ENDPOINTS = ("/predict", "/predict/batch", "/detect", "/second-opinion")
# Created at zero, otherwise Prometheus misses the first occurrence of each
STATUSES = ("200", "413", "422", "500", "503")

REQUESTS = Counter(
    "dentvision_requests", "Requests to the models", ["endpoint", "status"]
)
LATENCY = Histogram(
    "dentvision_request_duration_seconds",
    "Duration of the successful requests",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
)
MODEL_LOADED = Gauge(
    "dentvision_model_loaded", "1 when the model is loaded, else 0", ["model"]
)
PREDICTIONS = Counter(
    "dentvision_predictions",
    "Classes answered by the tabular model",
    ["diagnosis"],
)
DETECTIONS = Counter(
    "dentvision_detections", "Anomalies found by /detect", ["diagnosis"]
)
CONFIDENCE = Histogram(
    "dentvision_detection_confidence",
    "Confidence of the anomalies found by /detect",
    buckets=[i / 10 for i in range(1, 11)],
)
UNUSUAL = Counter(
    "dentvision_unusual_images",
    "Radiographs unlike the training ones, by reason",
    ["reason"],
)

for _reason in ("proportions", "content", "exposure"):
    UNUSUAL.labels(_reason)
for _endpoint in ENDPOINTS:
    LATENCY.labels(_endpoint)
    for _status in STATUSES:
        REQUESTS.labels(_endpoint, _status)


def record_models(tabular: Iterable[str] | None, yolo: Iterable[str] | None) -> None:
    """Publish which models are loaded, from their classes (None: not loaded)."""
    for name, classes, counter in (
        ("tabular", tabular, PREDICTIONS),
        ("yolo", yolo, DETECTIONS),
    ):
        MODEL_LOADED.labels(name).set(classes is not None)
        for diagnosis in () if classes is None else classes:
            counter.labels(str(diagnosis))


def record_detections(detections: list[dict[str, Any]]) -> None:
    for detection in detections:
        DETECTIONS.labels(detection["diagnosis"]).inc()
        CONFIDENCE.observe(detection["confidence"])


def record_unusual(reasons: list[str]) -> None:
    for reason in reasons:
        UNUSUAL.labels(reason).inc()


async def measure_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Middleware: count and time the model endpoints, ignore everything else."""
    endpoint = request.url.path
    if endpoint not in ENDPOINTS or request.method != "POST":
        return await call_next(request)
    start = time.perf_counter()
    status = 500  # kept when the endpoint raises an unexpected error
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(endpoint, str(status)).inc()
        if status == 200:
            LATENCY.labels(endpoint).observe(time.perf_counter() - start)
