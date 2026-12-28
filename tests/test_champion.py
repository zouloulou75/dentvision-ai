"""Champion rules with a fake MLflow and synthetic rows."""

import contextlib
import json

import pytest
import yaml

from src.models import champion, compare_tabular
from src.models.retrain import train_challenger


class FakeClient:
    def __init__(self):
        self.aliases, self.tags = {}, {}

    def get_registered_model(self, name):
        return name

    def create_model_version(self, name, source, run_id):
        self.source = source
        return type("Version", (), {"version": "7"})()

    def search_model_versions(self, filter_string):
        version = type("Version", (), {"version": "5", "run_id": "yolo-run"})
        other = type("Version", (), {"version": "6", "run_id": "other"})
        return [other, version]

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def set_model_version_tag(self, name, version, key, value):
        self.tags[key] = value


class FakeTracker:
    def __init__(self, *arguments):
        self.client = FakeClient()
        self.runs = []
        self.mlflow = type("Mlflow", (), {"MlflowClient": lambda _: self.client})()

    @contextlib.contextmanager
    def run(self, name, tags=None):
        self.runs.append(name)
        yield "run-1"

    def log_metrics(self, metrics):
        self.metrics = metrics

    def log_dict(self, data, file_name):
        self.report = data

    def log_artifact(self, path, artifact_path=None):
        return path.is_file()


@pytest.fixture()
def project(dentex_like_csv, tmp_path, monkeypatch):
    """A trained model, a fake MLflow and a function that runs the CLI."""
    monkeypatch.setattr(compare_tabular, "CANDIDATES", ("logistic-regression",))
    model = tmp_path / "model.joblib"
    train_challenger(dentex_like_csv, model, tmp_path / "report.json")
    tracker = FakeTracker()
    monkeypatch.setattr(champion, "MlflowTracker", lambda *arguments: tracker)

    def run(command, *options, **targets):
        config = tmp_path / "config.yaml"
        content = {"registered_model": "tabular", "targets": targets}
        config.write_text(yaml.safe_dump(content), encoding="utf-8")
        paths = ["--model", model, "--csv", dentex_like_csv, "--config", config]
        return champion.main([*map(str, paths), command, *options])

    return run, tracker


def test_check_writes_nothing(project):
    run, tracker = project
    assert run("check", macro_f1=0.0) == 0
    assert tracker.runs == []


def test_model_below_a_target_is_never_registered(project, capsys):
    run, tracker = project
    assert run("promote", "--approved-by", "Molka", macro_f1=1.01) == 1
    assert "REFUSED: targets not met: macro_f1" in capsys.readouterr().out
    assert tracker.runs == [] and tracker.client.aliases == {}


def test_approved_model_becomes_champion(project):
    run, tracker = project
    assert run("promote", "--approved-by", "Molka", macro_f1=0.0) == 0
    client = tracker.client
    assert client.aliases["champion"] == "7"
    assert client.source == "runs:/run-1/model"
    assert client.tags["approved_by"] == "Molka"
    assert client.tags["status"] == "champion"
    assert client.tags["model_id"] == tracker.report["model_id"]


def test_promotion_needs_a_named_approver(project):
    run, tracker = project
    with pytest.raises(PermissionError):
        run("promote", "--approved-by", " ", macro_f1=0.0)
    assert tracker.runs == []


def test_unknown_target_is_an_error(project):
    run, _ = project
    with pytest.raises(ValueError, match="unknown targets"):
        run("check", accuracy_typo=0.5)


def test_project_targets_are_valid():
    config = yaml.safe_load(champion.CONFIG.read_text(encoding="utf-8"))
    assert config["registered_model"] == "dentvision-tabular"
    assert all(0 < target <= 1 for target in config["targets"].values())


@pytest.fixture()
def yolo(tmp_path, monkeypatch):
    """A recorded YOLO evaluation, a fake MLflow and a function that runs the CLI."""
    metrics = tmp_path / "dev_metrics.json"
    entry = {"model": "yolo", "run_id": "yolo-run", "metrics": {"mAP50": 0.47}}
    metrics.write_text(json.dumps({"yolo": entry}), encoding="utf-8")
    tracker = FakeTracker()
    monkeypatch.setattr(champion, "DEV_METRICS", metrics)
    monkeypatch.setattr(champion, "MlflowTracker", lambda *arguments: tracker)

    def run(*command, target=0.45, run_id="yolo-run"):
        config = tmp_path / "yolo.yaml"
        content = {"registered_model": "yolo", "run_id": run_id}
        content["targets"] = {"mAP50": target}
        config.write_text(yaml.safe_dump(content), encoding="utf-8")
        return champion.main(["--config", str(config), *command])

    return run, tracker


def test_yolo_promotes_the_version_of_its_run(yolo):
    run, tracker = yolo
    assert run("promote", "--approved-by", "Ada Lovelace") == 0
    assert tracker.client.aliases == {"champion": "5"}
    assert tracker.client.tags["approved_by"] == "Ada Lovelace"
    assert tracker.runs == []  # nothing is trained or registered again


def test_yolo_below_target_is_refused(yolo):
    run, tracker = yolo
    assert run("promote", "--approved-by", "Ada Lovelace", target=0.8) == 1
    assert tracker.client.aliases == {}


def test_yolo_metrics_of_another_run_are_refused(yolo):
    run, _ = yolo
    with pytest.raises(ValueError, match="another run"):
        run("check", run_id="other")


def test_yolo_run_missing_from_registry_is_refused(yolo):
    run, tracker = yolo
    tracker.client.search_model_versions = lambda name: []
    with pytest.raises(ValueError, match="expected one version"):
        run("promote", "--approved-by", "Ada Lovelace")
