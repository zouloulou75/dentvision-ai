"""Comparison of repeated YOLO trainings, and the notebook that launches them."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models import compare_yolo, train_yolo, yolo_common

REPO = Path(__file__).resolve().parents[1]
RARE = compare_yolo.RARE


def group(*pairs):
    return {i: {"mAP50": m, RARE: r} for i, (m, r) in enumerate(pairs, 1)}


@pytest.mark.parametrize(
    "challenger,expected",
    [
        (group((0.50, 0.30), (0.52, 0.32)), True),
        (group((0.47, 0.40), (0.48, 0.40)), False),  # gain too small
        (group((0.55, 0.20), (0.55, 0.20)), False),  # misses the rare lesions
        (group((0.55, 0.40)), None),  # a run is missing
    ],
)
def test_decision(challenger, expected):
    base = group((0.46, 0.28), (0.47, 0.30))
    assert compare_yolo.decide(base, challenger)[0] is expected


def test_report_reads_the_latest_finished_runs():
    def run(name, value):
        metrics = {} if value is None else {"mAP50": value, RARE: 0.3}
        return SimpleNamespace(
            info=SimpleNamespace(run_name=name), data=SimpleNamespace(metrics=metrics)
        )

    class Page(list):
        token = None

    first = Page([run("a-seed1", 0.46), run("a-seed1", 0.1), run("a-seed2", None)])
    first.token = "next"
    second = Page([run("a-seed2", 0.47), run("b-seed1", 0.5), run("b-seed2", 0.51)])
    client = SimpleNamespace(
        get_experiment_by_name=lambda name: SimpleNamespace(experiment_id="1"),
        search_runs=lambda *a, page_token, **k: second if page_token else first,
    )
    runs = compare_yolo.finished_runs(client)
    assert runs["a-seed1"]["mAP50"] == 0.46
    text = compare_yolo.report("a", "b", runs, (1, 2))
    assert "**À garder**" in text and "0.465 ± 0.007" in text
    empty = SimpleNamespace(get_experiment_by_name=lambda name: None)
    assert compare_yolo.finished_runs(empty) == {}
    assert "En attente" in compare_yolo.report("a", "b", {}, (1, 2))


def test_the_two_experiments_differ_only_by_their_starting_weights(monkeypatch):
    monkeypatch.chdir(REPO)
    base, challenger = (
        yolo_common.load_config(
            Path("configs/yolo_baseline.yaml"),
            Path("configs/yolo_experiments.yaml"),
            name,
        )
        for name in ("yolo11s-1024", "yolo11s-1024-teeth-init")
    )
    different = {key for key in base if base[key] != challenger[key]}
    assert different == {"run_name", "weights_dir", "model"}


def test_seed_and_no_register(monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    seen = []

    class FakeTracker:
        def __init__(self, *args):
            """Same constructor as the real tracker."""

    monkeypatch.setattr(train_yolo, "MlflowTracker", FakeTracker)
    monkeypatch.setattr(
        train_yolo, "train", lambda config, *a, **k: seen.append(config) or {}
    )
    monkeypatch.setattr(
        train_yolo, "register_candidate", lambda *a: pytest.fail("registered")
    )
    arguments = ["--experiment", "yolo11s-1024", "--seed", "2", "--no-register"]
    assert train_yolo.main(arguments) == 0
    assert seen[0]["run_name"] == "yolo11s-1024-seed2"
    assert seen[0]["train"]["seed"] == 2


def test_notebook_calls_the_project_and_holds_no_secret():
    path = REPO / "notebooks/02_kaggle_yolo_depuis_dents.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    compile(code, "notebook", "exec")
    for required in ("--no-register", "--seed", "compare_yolo", "UserSecretsClient"):
        assert required in code
    # DVC skips a model pulled together with a pipeline stage, without any error
    assert '"--force", "models/yolo_teeth/best.pt"]' in code
    assert "benchmark" not in code  # the official validation was used once, for good
    assert all(not c.get("outputs") for c in notebook["cells"])
