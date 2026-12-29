"""/detect tests with a fake detector and blank images: no real radiograph."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import detector, main

NAMES = {0: "Impacted", 1: "Caries"}


class FakeYOLO:
    """Mimics the few Ultralytics attributes that the API reads."""

    calls: list[dict] = []

    def __init__(self, weights):
        self.overrides = {"imgsz": 1024}
        self.names = NAMES

    def predict(self, image, **options):
        FakeYOLO.calls.append({"size": image.size, "mode": image.mode, **options})
        found = [([1, 2, 11, 22], 0.3, 1), ([5, 5, 25, 15], 0.9, 0)]
        kept = [f for f in found if f[1] >= options["conf"]]
        boxes = SimpleNamespace(
            xyxy=np.array([f[0] for f in kept], dtype=float).reshape(-1, 4),
            conf=np.array([f[1] for f in kept]),
            cls=np.array([f[2] for f in kept], dtype=float),
        )
        return [SimpleNamespace(boxes=boxes, names=NAMES)]


def encoded(image_format="PNG", mode="L", size=(40, 30)):
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, format=image_format)
    return buffer.getvalue()


def post(client, data, **params):
    return client.post("/detect", files={"file": ("x.png", data)}, params=params)


@pytest.fixture()
def weights(tmp_path, monkeypatch):
    path = tmp_path / "best.pt"
    path.write_bytes(b"fake")
    monkeypatch.setenv("DENTVISION_YOLO_WEIGHTS", str(path))
    monkeypatch.setenv("DENTVISION_TABULAR_MODEL", str(tmp_path / "absent.joblib"))
    monkeypatch.setenv("DENTVISION_TEETH_WEIGHTS", str(tmp_path / "teeth.pt"))
    monkeypatch.setenv("DENTVISION_VAE_WEIGHTS", str(tmp_path / "vae.pt"))
    return path


@pytest.fixture()
def client(weights, monkeypatch):
    FakeYOLO.calls = []
    monkeypatch.setattr(detector, "load_yolo_class", lambda: FakeYOLO)
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_detections_are_sorted_and_in_pixels(client, image_format):
    assert client.get("/health").json()["detector_status"] == "candidate"
    response = post(client, encoded(image_format))
    assert response.status_code == 200
    body = response.json()
    assert (body["image_width"], body["image_height"]) == (40, 30)
    assert [d["diagnosis"] for d in body["detections"]] == ["Impacted", "Caries"]
    assert body["detections"][1]["box"] == {"x": 1, "y": 2, "width": 10, "height": 20}
    assert body["status"] == "candidate"
    assert "does not mean that the teeth are healthy" in body["disclaimer"]
    call = FakeYOLO.calls[0]
    assert (call["mode"], call["imgsz"], call["conf"]) == ("RGB", 1024, 0.25)


@pytest.mark.parametrize(
    "size, unusual", [((40, 20), False), ((40, 30), True), ((100, 40), True)]
)
def test_proportions_never_seen_in_training_are_reported(client, size, unusual):
    body = post(client, encoded(size=size)).json()
    assert body["unusual_image"] is unusual


def test_the_vae_is_optional_and_adds_its_reasons(client, monkeypatch):
    # release.sh refuses a version whose /health says "not_available" for a model
    # that the server must have: the VAE is not one of them
    assert client.get("/health").json()["unusual_check"] == "proportions_only"
    monkeypatch.setattr(main.app.state, "unusual", {"fake": True})
    monkeypatch.setattr(main, "unusual_reasons", lambda d, image: ["content"])
    assert client.get("/health").json()["unusual_check"] == "vae"
    body = post(client, encoded(size=(40, 20))).json()
    assert (body["unusual_image"], body["unusual_reasons"]) == (True, ["content"])
    body = post(client, encoded(size=(40, 30))).json()
    assert body["unusual_reasons"] == ["proportions", "content"]
    assert len(body["detections"]) == 2  # a warning never hides a detection


def test_the_vae_file_is_loaded(tmp_path, monkeypatch):
    path = tmp_path / "vae.pt"
    monkeypatch.setenv("DENTVISION_VAE_WEIGHTS", str(path))
    assert detector.load_unusual_detector() is None
    path.write_bytes(b"fake")
    monkeypatch.setattr(detector.vae, "load_detector", lambda found: {"path": found})
    assert detector.load_unusual_detector() == {"path": path}

    def missing(found):
        raise ModuleNotFoundError("torch")

    monkeypatch.setattr(detector.vae, "load_detector", missing)
    assert detector.load_unusual_detector() is None


def test_confidence_threshold(client):
    detections = post(client, encoded(), min_confidence=0.5).json()["detections"]
    assert [d["diagnosis"] for d in detections] == ["Impacted"]
    assert post(client, encoded(), min_confidence=0.95).json()["detections"] == []
    assert post(client, encoded(), min_confidence=2).status_code == 422


@pytest.mark.parametrize(
    "data,message",
    [
        (b"not an image", "not a readable"),
        (encoded()[:50], "not a readable"),
        (encoded("GIF"), "not a readable"),
        (encoded(mode="I;16"), "unsupported pixel mode"),
    ],
)
def test_bad_files_are_refused(client, data, message):
    response = post(client, data)
    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert FakeYOLO.calls == []


def test_bad_files_do_not_reach_the_ultralytics_image_opener(client, monkeypatch):
    def patched_open(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'pi_heif'")

    monkeypatch.setattr(Image, "open", patched_open)
    assert post(client, b"not an image").status_code == 422
    assert post(client, encoded()).status_code == 200


def test_oversized_uploads_are_refused(client, monkeypatch):
    monkeypatch.setattr(detector, "MAX_PIXELS", 100)
    assert "larger than" in post(client, encoded()).json()["detail"]
    monkeypatch.setattr(main, "MAX_BYTES", 10)
    assert post(client, encoded()).status_code == 413


def test_without_ultralytics_detect_is_unavailable(weights, monkeypatch):
    def missing():
        raise ModuleNotFoundError("ultralytics is not installed")

    monkeypatch.setattr(detector, "load_yolo_class", missing)
    with TestClient(main.app) as client:
        assert client.get("/health").json()["detector_status"] == "not_available"
        assert post(client, encoded()).status_code == 503


def test_without_weights_detect_is_unavailable(weights):
    weights.unlink()
    with TestClient(main.app) as client:
        assert post(client, encoded()).status_code == 503


def tooth(number, x):
    box = {"x": x, "y": 0, "width": 10, "height": 20}
    return {"diagnosis": number, "confidence": 0.9, "box": box}


def test_each_anomaly_gets_the_tooth_it_overlaps_most():
    found = [tooth("Caries", 2), tooth("Caries", 9), tooth("Caries", 60)]
    numbered = detector.number_teeth(found, [tooth("18", 0), tooth("17", 10)])
    assert [d["tooth"] for d in numbered] == [18, 17, None]
    assert detector.number_teeth(found[:1], [])[0]["tooth"] is None


def test_tooth_numbers_are_optional(client, weights, monkeypatch):
    assert client.get("/health").json()["teeth_status"] == "not_available"
    assert post(client, encoded()).json()["detections"][0]["tooth"] is None
    boxes = [{**tooth("48", 5), "box": {"x": 5, "y": 5, "width": 20, "height": 10}}]
    fake = SimpleNamespace(detect=lambda image, confidence: boxes)
    monkeypatch.setattr(main.app.state, "teeth", fake)
    teeth = [d["tooth"] for d in post(client, encoded()).json()["detections"]]
    assert teeth == [48, None]


def test_anomalies_away_from_every_tooth_are_hidden(client, monkeypatch):
    boxes = [{**tooth("48", 0), "box": {"x": 12, "y": 6, "width": 9, "height": 9}}]
    fake = SimpleNamespace(detect=lambda image, confidence: boxes)
    monkeypatch.setattr(main.app.state, "teeth", fake)
    body = post(client, encoded()).json()  # the caries box ends at x = 11
    assert [d["diagnosis"] for d in body["detections"]] == ["Impacted"]
    assert body["hidden_outside_teeth"] == 1
    fake.detect = lambda image, confidence: []  # no tooth recognised: nothing hidden
    assert len(post(client, encoded()).json()["detections"]) == 2
