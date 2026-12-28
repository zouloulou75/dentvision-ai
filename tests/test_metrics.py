"""/metrics tests: counters are global, so only their increases are checked."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client import REGISTRY

from src.api import main
from src.monitoring import metrics


def value(name, **labels):
    return REGISTRY.get_sample_value(f"dentvision_{name}", labels) or 0


class FakeDetector:
    def detect(self, image, min_confidence):
        return [
            {
                "diagnosis": "Caries",
                "confidence": 0.4,
                "box": {"x": 0, "y": 0, "width": 1, "height": 1},
            }
        ] * 2


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DENTVISION_TABULAR_MODEL", str(tmp_path / "absent.joblib"))
    monkeypatch.setenv("DENTVISION_YOLO_WEIGHTS", str(tmp_path / "absent.pt"))
    monkeypatch.setenv("DENTVISION_TEETH_WEIGHTS", str(tmp_path / "absent.pt"))
    with TestClient(main.app, raise_server_exceptions=False) as test_client:
        yield test_client


def png():
    buffer = io.BytesIO()
    Image.new("L", (4, 4)).save(buffer, format="PNG")
    return {"file": ("patient-name.png", buffer.getvalue())}


def test_series_start_at_zero_and_missing_models_are_visible(client):
    text = client.get("/metrics").text
    assert 'dentvision_model_loaded{model="yolo"} 0.0' in text
    assert 'dentvision_model_loaded{model="tabular"} 0.0' in text
    assert 'dentvision_requests_total{endpoint="/predict",status="500"}' in text


def test_loaded_models_publish_their_classes():
    metrics.record_models(np.array(["Only tabular", "Other"]), ["Only yolo"])
    assert value("model_loaded", model="yolo") == 1
    samples = {"diagnosis": "Only yolo"}
    assert REGISTRY.get_sample_value("dentvision_detections_total", samples) == 0


def test_detections_are_counted_without_any_file_name(client):
    main.app.state.detector = FakeDetector()
    ok = {"endpoint": "/detect", "status": "200"}
    before = value("requests_total", **ok)
    found = value("detections_total", diagnosis="Caries")
    timed = value("request_duration_seconds_count", endpoint="/detect")
    assert client.post("/detect", files=png()).status_code == 200
    assert value("requests_total", **ok) == before + 1
    assert value("detections_total", diagnosis="Caries") == found + 2
    assert value("request_duration_seconds_count", endpoint="/detect") == timed + 1
    assert "patient-name" not in client.get("/metrics").text


def test_refusals_and_crashes_are_counted_but_not_timed(client):
    refused = {"endpoint": "/predict", "status": "503"}
    crashed = {"endpoint": "/detect", "status": "500"}
    before = value("requests_total", **refused), value("requests_total", **crashed)
    timed = value("request_duration_seconds_count", endpoint="/detect")
    client.post("/predict", json={"features": {"area": 1}})
    main.app.state.detector = object()  # no detect(): unexpected error
    assert client.post("/detect", files=png()).status_code == 500
    after = value("requests_total", **refused), value("requests_total", **crashed)
    assert after == (before[0] + 1, before[1] + 1)
    assert value("request_duration_seconds_count", endpoint="/detect") == timed


def test_unknown_paths_do_not_create_series(client):
    client.get("/secret-path")
    client.get("/predict")
    text = client.get("/metrics").text
    assert "secret-path" not in text and 'status="405"' not in text
