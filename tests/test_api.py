"""API tests; the served model is fitted on synthetic, explicitly fake rows."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import EXAMPLE, app
from src.models.tabular_baseline import DENTEX_OPTIONS, build_pipeline, save_model

VALID = {"area": 1.5, "tooth_number": "8"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """API without a model, whatever is saved on this computer."""
    monkeypatch.setenv("DENTVISION_TABULAR_MODEL", str(tmp_path / "absent.joblib"))
    monkeypatch.setenv("DENTVISION_YOLO_WEIGHTS", str(tmp_path / "absent.pt"))
    monkeypatch.setenv("DENTVISION_TEETH_WEIGHTS", str(tmp_path / "absent.pt"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def model_client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"area": rng.normal(size=60), "tooth_number": rng.choice(["7", "8"], size=60)}
    )
    y = pd.Series(np.where(X["area"] > 0, "A", "B"))
    path = tmp_path / "model.joblib"
    save_model(build_pipeline(X).fit(X, y), X, path, {})
    monkeypatch.setenv("DENTVISION_TABULAR_MODEL", str(path))
    monkeypatch.setenv("DENTVISION_YOLO_WEIGHTS", str(tmp_path / "absent.pt"))
    monkeypatch.setenv("DENTVISION_TEETH_WEIGHTS", str(tmp_path / "absent.pt"))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_status"] == "not_trained"
    assert response.json()["version"] == "local"  # the commit, in a released image


def test_prediction_is_not_fabricated(client):
    response = client.post("/predict", json={"features": {"area": 1.5}})
    assert response.status_code == 503


def test_invalid_request(client):
    response = client.post("/predict", json={"features": {}})
    assert response.status_code == 422


def test_documented_example_has_the_model_features():
    assert set(EXAMPLE) == set(DENTEX_OPTIONS["features"])


def test_model_is_served_as_a_candidate(model_client):
    assert model_client.get("/health").json()["model_status"] == "candidate"
    response = model_client.post("/predict", json={"features": VALID})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "A"
    assert sum(body["probabilities"].values()) == pytest.approx(1)
    assert body["status"] == "candidate"
    assert "not a medical device" in body["disclaimer"]


def test_category_may_be_sent_as_a_number(model_client):
    features = {**VALID, "tooth_number": 8}
    assert model_client.post("/predict", json={"features": features}).status_code == 200


@pytest.mark.parametrize(
    "features,message",
    [
        ({"area": 1.5}, "missing: tooth_number"),
        ({**VALID, "extra": 1}, "unknown: extra"),
        ({**VALID, "area": "big"}, "area: must be a finite number"),
        ({**VALID, "tooth_number": "9"}, "tooth_number: must be one of"),
    ],
)
def test_features_must_match_the_model(model_client, features, message):
    response = model_client.post("/predict", json={"features": features})
    assert response.status_code == 422
    assert any(message in error for error in response.json()["detail"])


def batch(*rows):
    return {"items": [{"features": row} for row in rows]}


def test_batch_gives_the_same_answers_as_single_requests(model_client):
    rows = [VALID, {"area": -1.5, "tooth_number": "7"}, {"area": 0, "tooth_number": 8}]
    response = model_client.post("/predict/batch", json=batch(*rows))
    assert response.status_code == 200
    single = [
        model_client.post("/predict", json={"features": row}).json() for row in rows
    ]
    for one, many in zip(single, response.json()["predictions"], strict=True):
        assert many["prediction"] == one["prediction"]
        assert many["probabilities"] == pytest.approx(one["probabilities"])
        assert many["disclaimer"] == one["disclaimer"]


def test_batch_reports_every_invalid_item(model_client):
    rows = [VALID, {"area": 1}, {**VALID, "extra": 1}]
    response = model_client.post("/predict/batch", json=batch(*rows))
    assert response.status_code == 422
    assert response.json()["detail"] == [
        {"item": 1, "errors": ["missing: tooth_number"]},
        {"item": 2, "errors": ["unknown: extra"]},
    ]


def test_batch_size_is_limited(model_client):
    assert model_client.post("/predict/batch", json=batch()).status_code == 422
    too_many = batch(*[VALID] * 1001)
    assert model_client.post("/predict/batch", json=too_many).status_code == 422


def test_batch_without_a_model_is_unavailable(client):
    assert client.post("/predict/batch", json=batch(VALID)).status_code == 503
