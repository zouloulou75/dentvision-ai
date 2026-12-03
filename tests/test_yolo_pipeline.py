"""YOLO pipeline tests with a fake YOLO class: nothing downloaded, nothing trained."""

import contextlib
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.models import evaluate_yolo, train_yolo, yolo_common
from src.models.tracking import NullTracker, flatten

REPO = Path(__file__).resolve().parents[1]
NO_GPU = {"cuda_available": False, "devices": []}
ENV = {"gpu": NO_GPU, "git_commit": "unavailable (no git repository)", "python": "3.x"}


class FakeBox:
    mp, mr, map50, map = 0.8, 0.7, 0.75, 0.45
    ap_class_index = [0, 1, 3]  # Periapical Lesion (2) absent from the partition
    p, r, ap50, ap = [0.9, 0.8, 0.7], [0.6, 0.7, 0.8], [0.8, 0.7, 0.6], [0.5, 0.4, 0.3]


def fake_results(save_dir=None):
    return SimpleNamespace(
        box=FakeBox(),
        speed={"inference": 12.0},
        confusion_matrix=SimpleNamespace(matrix=[[3, 1], [0, 2]]),
        save_dir=save_dir,
    )


class FakeYOLO:
    """Records calls; writes the files Ultralytics would write."""

    instances = []

    def __init__(self, weights):
        self.weights, self.calls = weights, []
        FakeYOLO.instances.append(self)

    def train(self, **kwargs):
        self.calls.append(("train", kwargs))
        if kwargs.get("resume"):
            save_dir = Path(self.weights).parent.parent
        else:
            save_dir = Path(kwargs["project"]) / kwargs["name"]
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "last.pt"):
            (save_dir / "weights" / name).write_bytes(b"fake")
        (save_dir / "results.csv").write_text(
            "   epoch,  train/box_loss,  val/box_loss,  metrics/mAP50(B)\n"
            "1, 1.5, 1.6, 0.2\n2, 1.2, 1.4, 0.3\n",
            encoding="utf-8",
        )
        (save_dir / "results.png").write_bytes(b"png")
        self.trainer = SimpleNamespace(save_dir=save_dir)
        return fake_results()

    def val(self, **kwargs):
        self.calls.append(("val", kwargs))
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "confusion_matrix.png").write_bytes(b"png")
        return fake_results(save_dir)

    def predict(self, source, **kwargs):
        self.calls.append(("predict", source))
        return []


class RecordingTracker(NullTracker):
    def __init__(self):
        self.params, self.metrics, self.artifacts, self.dicts = {}, [], [], {}

    @contextlib.contextmanager
    def run(self, name, tags=None):
        self.name, self.tags = name, tags
        yield "run-123"

    def log_params(self, params):
        self.params.update(flatten(params))

    def log_metrics(self, metrics, step=None):
        self.metrics.append((step, dict(metrics)))

    def log_artifact(self, path, artifact_path=None):
        self.artifacts.append((Path(path).name, artifact_path))
        return True

    def log_dict(self, data, file_name):
        self.dicts[file_name] = data


@pytest.fixture()
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    loaded = yolo_common.load_config(REPO / "configs/yolo_baseline.yaml")
    loaded.update(
        dataset_config=str(REPO / "configs/dataset.yaml"),
        dataset_dir=str(tmp_path / "dataset"),
        project=str(tmp_path / "runs"),
        weights_dir=str(tmp_path / "weights"),
    )
    loaded["smoke"]["dataset_dir"] = str(tmp_path / "smoke")
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "yolo11n.pt").write_bytes(b"weights")
    for partition in ("train", "dev", "benchmark"):
        images = tmp_path / "dataset" / "images" / partition
        images.mkdir(parents=True)
        (images / "a.png").write_bytes(b"png")
    return loaded


# ---------------------------------------------------------------- configuration


def test_real_configs_load_with_experiments(monkeypatch):
    monkeypatch.chdir(REPO)
    base = yolo_common.load_config(REPO / "configs/yolo_baseline.yaml")
    assert base["classes"] == ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]
    experiments = REPO / "configs/yolo_experiments.yaml"
    small = yolo_common.load_config(
        base_path := REPO / "configs/yolo_baseline.yaml",
        experiments,
        "yolo11s-comparison",
    )
    assert (small["model"], small["run_name"]) == ("yolo11s.pt", "yolo11s-comparison")
    medium = yolo_common.load_config(base_path, experiments, "yolo11m-conditional")
    assert medium["train"]["batch"] == 8 and medium["train"]["epochs"] == 50
    assert medium["requires"]["min_gpu_memory_gb"] == 15
    with pytest.raises(KeyError, match="unknown experiment"):
        yolo_common.load_config(base_path, experiments, "yolo99")


@pytest.mark.parametrize(
    "section,key,value,message",
    [
        ("train", "imgsz", 650, "multiple of 32"),
        ("smoke", "imgsz", 100, "multiple of 32"),
        ("train", "epochs", 0, "epochs"),
        ("smoke", "epochs", 3, "smoke.epochs"),
        ("train", "patience", -1, "patience"),
        ("train", "seed", "42", "seed"),
        ("train", "batch", 0, "batch"),
        ("train", "workers", -1, "workers"),
        ("augment", "hsv_v", 1.5, "between 0 and 1"),
        ("augment", "degrees", 45, "degrees"),
        ("augment", "mosaic", 1.0, "anatomically unsafe"),
        ("augment", "flipud", 0.5, "anatomically unsafe"),
        ("augment", "mixup", 0.1, "anatomically unsafe"),
        ("augment", "copy_paste", 0.1, "anatomically unsafe"),
    ],
)
def test_invalid_configuration_is_rejected(config, section, key, value, message):
    broken = copy.deepcopy(config)
    broken[section][key] = value
    with pytest.raises(ValueError, match=message):
        yolo_common.validate_config(broken)


def test_missing_configuration_key_is_rejected(config):
    del config["mlflow"]
    with pytest.raises(ValueError, match="missing"):
        yolo_common.validate_config(config)


def test_device_resolution_simulates_cpu_and_gpu():
    assert yolo_common.resolve_device("auto", cuda_available=True) == "0"
    assert yolo_common.resolve_device("auto", cuda_available=False) == "cpu"
    assert yolo_common.resolve_device("cpu", cuda_available=True) == "cpu"
    assert yolo_common.resolve_device(0, cuda_available=True) == "0"
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        yolo_common.resolve_device("0", cuda_available=False)


def test_weights_are_never_downloaded_unless_allowed(config, tmp_path):
    assert yolo_common.resolve_weights(config).endswith("yolo11n.pt")
    config["model"] = "yolo11s.pt"
    with pytest.raises(FileNotFoundError, match="allow_weights_download is false"):
        yolo_common.resolve_weights(config)
    config["allow_weights_download"] = True
    assert yolo_common.resolve_weights(config) == "yolo11s.pt"


def test_data_yaml_uses_absolute_paths(tmp_path):
    path = yolo_common.write_data_yaml(tmp_path, ["A", "B"], "benchmark")
    data = yaml.safe_load(path.read_text())
    assert data == {
        "path": str(tmp_path.resolve()),
        "train": "images/train",
        "val": "images/benchmark",
        "names": {0: "A", 1: "B"},
    }


def test_missing_ultralytics_gives_install_hint(monkeypatch):
    def refuse(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(yolo_common.importlib, "import_module", refuse)
    with pytest.raises(ModuleNotFoundError, match="remote"):
        yolo_common.load_yolo_class()


# ---------------------------------------------------------------- training


def test_smoke_arguments_override_full_training(config, tmp_path):
    args = train_yolo.training_arguments(
        config, "smoke", tmp_path / "d.yaml", "cpu", REPO
    )
    assert (args["epochs"], args["imgsz"], args["batch"], args["workers"]) == (
        1,
        320,
        4,
        0,
    )
    assert args["name"] == "yolo11n-baseline-smoke" and args["mosaic"] == 0.0
    full = train_yolo.training_arguments(config, "full", tmp_path / "d.yaml", "0", REPO)
    assert (full["epochs"], full["patience"], full["seed"], full["save_period"]) == (
        50,
        10,
        42,
        5,
    )


def test_dry_run_needs_neither_dataset_nor_ultralytics(config, tmp_path):
    config["dataset_dir"] = str(tmp_path / "absent")
    plan = train_yolo.train(config, dry_run=True, environment=ENV)
    assert plan["dataset_ready"] is False and plan["device"] == "cpu"
    assert plan["arguments"]["epochs"] == 50


def test_full_run_is_tracked(config):
    tracker = RecordingTracker()
    summary = train_yolo.train(
        config, yolo_class=FakeYOLO, tracker=tracker, environment=ENV
    )
    assert summary["run_id"] == "run-123" and summary["device"] == "cpu"
    assert tracker.params["train.epochs"] == 50 and tracker.params["seed"] == 42
    assert tracker.params["dataset_version"]
    assert {"environment.json", "config.yaml", "dataset_fingerprint.json"} <= set(
        tracker.dicts
    )
    steps = [step for step, _ in tracker.metrics if step is not None]
    assert steps == [1, 2]
    finals = {k: v for _, m in tracker.metrics for k, v in m.items()}
    assert finals["mAP50"] == 0.75 and "training_seconds" in finals
    assert finals["Periapical Lesion/AP50"] is None
    logged = {name for name, _ in tracker.artifacts}
    assert {"best.pt", "last.pt", "results.csv", "results.png"} <= logged


def test_existing_checkpoint_needs_explicit_resume(config, monkeypatch):
    train_yolo.train(config, yolo_class=FakeYOLO, environment=ENV)
    with pytest.raises(FileExistsError, match="--resume"):
        train_yolo.train(config, yolo_class=FakeYOLO, environment=ENV)
    monkeypatch.setattr(train_yolo, "resumable", lambda path: True)
    summary = train_yolo.train(
        config, resume=True, yolo_class=FakeYOLO, environment=ENV
    )
    assert summary["resume_from"].endswith("last.pt")
    assert FakeYOLO.instances[-1].calls[0] == ("train", {"resume": True})


def test_finished_checkpoint_is_never_resumed(config, monkeypatch):
    """Ultralytics would otherwise retrain on its default dataset (coco8)."""
    train_yolo.train(config, yolo_class=FakeYOLO, environment=ENV)
    monkeypatch.setattr(train_yolo, "resumable", lambda path: False)
    calls = len(FakeYOLO.instances)
    with pytest.raises(RuntimeError, match="finished training"):
        train_yolo.train(config, resume=True, yolo_class=FakeYOLO, environment=ENV)
    assert len(FakeYOLO.instances) == calls  # refused before loading any model


def test_ultralytics_own_mlflow_callback_is_disabled(monkeypatch):
    settings = {}
    fake = type("FakeUltralytics", (), {"YOLO": "YOLO", "settings": settings})
    monkeypatch.setattr(yolo_common.importlib, "import_module", lambda name: fake)
    assert yolo_common.load_yolo_class() == "YOLO"
    assert settings == {"mlflow": False}


def test_missing_dataset_and_unknown_mode_are_errors(config, tmp_path):
    with pytest.raises(FileNotFoundError, match="--smoke"):
        train_yolo.train(config, mode="smoke", yolo_class=FakeYOLO, environment=ENV)
    with pytest.raises(ValueError, match="unknown mode"):
        train_yolo.train(config, mode="huge", environment=ENV)


def test_resource_conditional_experiment(config):
    config["requires"] = {"min_gpu_memory_gb": 15}
    with pytest.raises(RuntimeError, match="needs a GPU"):
        train_yolo.check_resources(config, NO_GPU, "cpu")
    big = {"cuda_available": True, "devices": [{"name": "A100", "memory_gb": 40.0}]}
    train_yolo.check_resources(config, big, "0")


def test_training_cli_dry_run(monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    assert (
        train_yolo.main(["--dry-run", "--mode", "smoke", "--allow-weights-download"])
        == 0
    )
    assert '"mode": "smoke"' in capsys.readouterr().out


# ---------------------------------------------------------------- evaluation


def test_f1_and_metric_summary():
    assert evaluate_yolo.f1_score(0, 0) == 0
    assert evaluate_yolo.f1_score(0.5, 1.0) == pytest.approx(2 / 3)
    classes = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]
    summary = evaluate_yolo.summarize_metrics(fake_results(), classes)
    assert summary["overall"]["mAP50-95"] == 0.45
    assert summary["overall"]["f1"] == pytest.approx(2 * 0.8 * 0.7 / 1.5)
    assert summary["per_class"]["Deep Caries"]["AP50"] == 0.6
    assert summary["per_class"]["Periapical Lesion"]["AP50"] is None
    assert summary["confusion_matrix"] == [[3, 1], [0, 2]]
    assert summary["speed_ms"] == {"inference": 12.0}


def test_latency_statistics_and_measurement():
    stats = evaluate_yolo.latency_stats([10, 20, 30, 40, 100])
    assert stats["n"] == 5 and stats["mean"] == 40 and stats["p50"] == 30
    assert stats["p95"] == pytest.approx(88)
    assert evaluate_yolo.latency_stats([]) == {"n": 0}
    calls = []
    measured = evaluate_yolo.measure_latency(calls.append, ["a", "b", "c"], warmup=2)
    assert calls == ["a", "b", "a", "b", "c"] and measured["n"] == 3


def test_learning_curves_and_targets(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(" epoch , loss , note\n1, 0.5, x\n2, 0.4, y\n", encoding="utf-8")
    assert evaluate_yolo.learning_curves(path) == [
        (1, {"loss": 0.5}),
        (2, {"loss": 0.4}),
    ]
    assert evaluate_yolo.learning_curves(tmp_path / "missing.csv") == []
    targets = evaluate_yolo.compare_to_targets(
        {"mAP50": 0.85, "recall": 0.5}, {"mAP50": 0.8, "recall": 0.85, "precision": 0.8}
    )
    assert targets["mAP50"]["met"] and not targets["recall"]["met"]
    assert targets["precision"] == {"target": 0.8, "value": None, "met": False}


def test_evaluation_refuses_test_set_and_missing_images(config, tmp_path):
    with pytest.raises(ValueError, match="official test set"):
        evaluate_yolo.evaluate(config, tmp_path / "best.pt", "test")
    config["dataset_dir"] = str(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        evaluate_yolo.evaluate(config, tmp_path / "best.pt", "dev")


def test_evaluation_report_and_tracking(config, tmp_path):
    tracker = RecordingTracker()
    report = evaluate_yolo.evaluate(
        config, tmp_path / "best.pt", "benchmark", yolo_class=FakeYOLO, tracker=tracker
    )
    assert report["partition"] == "benchmark" and report["latency_ms"]["n"] == 1
    assert report["targets"]["mAP50"] == {"target": 0.8, "value": 0.75, "met": False}
    assert "not results" in report["note"]
    data = yaml.safe_load(
        (Path(config["dataset_dir"]) / "data_benchmark.yaml").read_text()
    )
    assert data["val"] == "images/benchmark"
    logged = {k for _, m in tracker.metrics for k in m}
    assert "benchmark/mAP50" in logged and "benchmark/latency_ms_p95" in logged
    assert ("confusion_matrix.png", "evaluation_benchmark") in tracker.artifacts


def test_evaluation_cli_writes_report(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(
        evaluate_yolo, "evaluate", lambda *a, **k: {"overall": {"mAP50": 0.1}}
    )
    output = tmp_path / "eval.json"
    args = ["--weights", "best.pt", "--no-mlflow", "--output", str(output)]
    assert evaluate_yolo.main(args) == 0
    assert '"mAP50": 0.1' in output.read_text()


def test_class_order_is_the_same_everywhere():
    from src.data.convert_to_yolo import VERIFIED_DIAGNOSES

    dataset = yaml.safe_load((REPO / "configs/dataset.yaml").read_text())
    assert dataset["classes"] == [VERIFIED_DIAGNOSES[i] for i in range(4)]
    assert dataset["storage"]["min_free_gb"] >= 1


@pytest.mark.parametrize(
    "name, model", [("yolo11n-1024", "yolo11n.pt"), ("yolo11s-1024", "yolo11s.pt")]
)
def test_resolution_experiment_overrides_size_and_batch(name, model):
    base = REPO / "configs/yolo_baseline.yaml"
    config = yolo_common.load_config(base, REPO / "configs/yolo_experiments.yaml", name)
    assert (config["run_name"], config["model"]) == (name, model)
    assert (config["train"]["imgsz"], config["train"]["batch"]) == (1024, 8)
    assert config["train"]["epochs"] == 50  # the rest of the baseline is kept


def test_full_training_cli_registers_a_candidate(monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    client = object()

    class FakeTracker:
        def __init__(self, *args):
            self.mlflow = type("FakeMlflow", (), {"MlflowClient": lambda: client})

    calls = []
    monkeypatch.setattr(train_yolo, "MlflowTracker", FakeTracker)
    monkeypatch.setattr(train_yolo, "train", lambda *a, **k: {"run_id": "run-9"})
    monkeypatch.setattr(
        train_yolo, "register_candidate", lambda *a: calls.append(a) or "4"
    )
    assert train_yolo.main(["--mode", "full"]) == 0
    assert calls == [(client, "dentvision-yolo-detector", "run-9")]
    assert '"candidate_version": "4"' in capsys.readouterr().out
    assert train_yolo.main(["--mode", "smoke"]) == 0 and len(calls) == 1
