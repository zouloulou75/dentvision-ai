from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_status"] == "not_trained"


def test_prediction_is_not_fabricated():
    response = client.post("/predict", json={"features": {"area": 1.5}})
    assert response.status_code == 503


def test_invalid_request():
    response = client.post("/predict", json={"features": {}})
    assert response.status_code == 422
