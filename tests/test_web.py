"""Web page and /second-opinion, with a model fitted on synthetic rows."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import main
from src.data.tabular_features import image_rows
from src.models import compare_tabular
from src.models.retrain import train_challenger

PIXELS = np.random.default_rng(0).integers(0, 255, (60, 100), dtype=np.uint8)
REGION = {"x": 10.4, "y": 5, "width": 30, "height": 40, "tooth": 11}


@pytest.fixture()
def client(dentex_like_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(compare_tabular, "CANDIDATES", ("logistic-regression",))
    model = tmp_path / "model.joblib"
    train_challenger(dentex_like_csv, model, tmp_path / "report.json")
    monkeypatch.setenv("DENTVISION_TABULAR_MODEL", str(model))
    monkeypatch.setenv("DENTVISION_YOLO_WEIGHTS", str(tmp_path / "absent.pt"))
    monkeypatch.setenv("DENTVISION_TEETH_WEIGHTS", str(tmp_path / "absent.pt"))
    with TestClient(main.app) as test_client:
        yield test_client


def ask(client, **changes):
    buffer = io.BytesIO()
    Image.fromarray(PIXELS).save(buffer, format="PNG")
    files = {"file": ("x.png", buffer.getvalue())}
    return client.post("/second-opinion", files=files, data={**REGION, **changes})


def test_home_leads_to_the_page(client):
    page = client.get("/")
    assert page.url.path == "/app/"
    assert "pas un dispositif médical" in page.text
    for name in ("app.js", "style.css", "dentition.js", "mark.png"):
        file = client.get(f"/app/{name}")
        assert file.status_code == 200
        assert file.headers["cache-control"] == "no-cache"


def test_opinion_uses_the_training_measurements(client):
    answer = ask(client)
    assert answer.status_code == 200
    box = {"bbox": [10.4, 5, 30, 40], "quadrant": "1", "tooth_number": "1"}
    row = image_rows({"m": [box]}, "m", Image.fromarray(PIXELS))[0]
    features = {name: row[name] for name in main.app.state.model["features"]}
    expected = client.post("/predict", json={"features": features}).json()
    assert answer.json()["probabilities"] == pytest.approx(expected["probabilities"])


@pytest.mark.parametrize(
    "changes",
    [
        {"tooth": 19},
        {"tooth": 51},
        {"x": -1},
        {"x": "nan"},
        {"width": 95},
        {"height": 2},
        {"tooth": 18},  # valid tooth, unknown to this model
    ],
)
def test_unusable_requests_are_refused(client, changes):
    assert ask(client, **changes).status_code == 422


def test_no_opinion_without_a_model(client):
    main.app.state.model = None
    assert ask(client).status_code == 503
