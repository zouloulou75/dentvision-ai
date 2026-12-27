"""Retraining flow on generated data; skipped when Prefect is not installed."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("prefect")

from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from flows import retraining  # noqa: E402

QUIET = {"macro_f1": 0.5, "recall": {"Caries": 0.7}, "data_sha256": "old"}
BETTER = {"macro_f1": 0.6, "recall": {"Caries": 0.8}, "data_sha256": "new"}


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """Run the flow on 60 noise images, with the training step replaced."""
    rng = np.random.default_rng(0)
    images = tmp_path / "images"
    images.mkdir()
    for i in range(60):
        pixels = rng.normal(130 + rng.normal(0, 10), 30, (24, 40)).clip(0, 255)
        Image.fromarray(pixels.astype(np.uint8)).save(images / f"{i}.png")
    table = retraining.image_table(images).assign(partition="train")
    table.to_csv(tmp_path / "table.csv", index=False)
    (tmp_path / "model.joblib").write_bytes(b"served")

    def execute(new=BETTER, **options):
        def fake_training(csv_path, challenger, report, tracker):
            challenger.write_bytes(b"new")
            return new

        monkeypatch.setattr(retraining, "train_challenger", fake_training)
        monkeypatch.setattr(retraining, "dev_scores", lambda model, table: QUIET)
        options = {"images": images, **options}
        decision = retraining.retraining_flow(
            table=tmp_path / "table.csv",
            model=tmp_path / "model.joblib",
            challenger=tmp_path / "challenger.joblib",
            output=tmp_path / "out",
            mlflow=False,
            **options,
        )
        saved = (tmp_path / "out" / "decision.json").read_text(encoding="utf-8")
        assert json.loads(saved) == decision
        assert (tmp_path / "model.joblib").read_bytes() == b"served"
        assert not (tmp_path / "challenger.trial").exists()
        return decision

    return execute


def test_missing_folder_is_not_an_error(run, tmp_path):
    decision = run(images=tmp_path / "absent")
    assert (decision["outcome"], decision["radiographs"]) == ("not_enough_data", 0)


def test_without_drift_nothing_is_trained(run, tmp_path):
    assert run()["outcome"] == "no_drift"
    assert not (tmp_path / "challenger.joblib").exists()


def test_drift_produces_a_challenger_without_replacing_the_model(run, tmp_path):
    decision = run(simulate="dark")
    assert decision["outcome"] == "challenger_ready"
    assert (tmp_path / "challenger.joblib").read_bytes() == b"new"
    assert (tmp_path / "out" / "drift.html").is_file()


def test_refused_challenger_leaves_no_file(run, tmp_path):
    decision = run(new=QUIET, simulate="dark")
    assert decision["outcome"] == "challenger_rejected"
    assert decision["reasons"]
    assert not (tmp_path / "challenger.joblib").exists()


def test_failed_training_fails_the_flow_and_cleans_up(run, tmp_path, monkeypatch):
    broken = pd.DataFrame({"partition": ["train"]})
    broken.to_csv(tmp_path / "table.csv", index=False)
    with pytest.raises(Exception):
        run(simulate="dark")
    assert not (tmp_path / "challenger.trial").exists()
