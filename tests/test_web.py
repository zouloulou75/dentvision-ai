"""Web page and /second-opinion, with a model fitted on synthetic rows."""

import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import numpy as np
import pytest
from fastapi import HTTPException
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


@pytest.mark.parametrize("path", ["/", "/projet", "/deep-learning", "/app/"])
def test_each_page_and_its_links_answer(client, path):
    page = client.get(path)
    assert "pas un dispositif médical" in page.text
    links = set(re.findall(r'(?:href|src)="([^":]+)"', page.text))
    assert {"/", "/projet", "/deep-learning", "/presentation", "/app/"} <= links
    for link in links:
        file = client.get(urljoin(path, link))
        assert file.status_code == 200, link
        assert file.headers["cache-control"] == "no-cache"


def test_the_presentation_and_its_files_answer(client):
    page = client.get("/presentation")
    assert str(page.url).endswith("/app/presentation/")  # its links are relative
    assert "pas un dispositif médical" in page.text
    files = set(re.findall(r'(?:href|src)="([^":]+)"', page.text))
    assert "/" in files
    for script in ("decor.js", "scenes.js", "stations.js", "style.css"):
        text = client.get(f"/app/presentation/{script}").text
        files |= set(re.findall(r"captures/[\w-]+\.\w+|\.\./\w+/[\w-]+\.\w+", text))
    assert len(files) > 19
    for name in files:
        assert client.get(urljoin(str(page.url), name)).status_code == 200, name


def test_radiographs_are_analysed_one_at_a_time(client, monkeypatch):
    running, together = [], []

    def slow(file):
        running.append(file)
        time.sleep(0.05)
        together.append(len(running))
        running.pop()
        raise HTTPException(status_code=422)

    monkeypatch.setattr(main, "uploaded_radiograph", slow)
    main.app.state.detector = "ready"
    detect = {"url": "/detect", "files": {"file": b"x"}}
    with ThreadPoolExecutor() as pool:
        answers = [pool.submit(ask, client) for _ in range(3)]
        answers += [pool.submit(client.post, **detect) for _ in range(3)]
    assert [answer.result().status_code for answer in answers] == [422] * 6
    assert together == [1] * 6


def test_a_full_queue_refuses_new_radiographs(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_WAITING", 0)
    assert ask(client).status_code == 429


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
