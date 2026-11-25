"""MLflow integration (fake mlflow module and client) and environment checks."""

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models import tracking
from src.utils import environment

REPO = Path(__file__).resolve().parents[1]


class FakeMlflow:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


class FakeRun:
    def __init__(self):
        self.info = SimpleNamespace(run_id="abc")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_flatten_and_metric_names():
    assert tracking.flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {
        "a.b": 1,
        "a.c.d": 2,
        "e": 3,
    }
    assert tracking.metric_name("metrics/mAP50(B)") == "metrics/mAP50_B"
    assert (
        tracking.metric_name("Periapical Lesion/AP50-95") == "Periapical Lesion/AP50-95"
    )


def test_mlflow_tracker_records_through_fake_module(monkeypatch, tmp_path):
    fake = FakeMlflow()
    fake.start_run = lambda run_name=None, tags=None: FakeRun()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///override.db")
    tracker = tracking.MlflowTracker("exp", "sqlite:///mlflow.db", mlflow_module=fake)
    assert ("set_tracking_uri", ("sqlite:///override.db",), {}) in fake.calls
    assert ("set_experiment", ("exp",), {}) in fake.calls
    with tracker.run("run") as run_id:
        assert run_id == "abc"
    tracker.log_params({"train": {"note": "x" * 900}})
    name, (params,), _ = fake.calls[-1]
    assert name == "log_params" and len(params["train.note"]) == 500
    tracker.log_metrics({"metrics/mAP50(B)": 0.5, "skipped": None}, step=3)
    assert fake.calls[-1] == ("log_metrics", ({"metrics/mAP50_B": 0.5},), {"step": 3})
    tracker.log_metrics({"only": None})
    assert fake.calls[-1][0] == "log_metrics"  # nothing new logged
    assert tracker.log_artifact(tmp_path / "missing.pt") is False
    (tmp_path / "best.pt").write_bytes(b"w")
    assert tracker.log_artifact(tmp_path / "best.pt", "weights") is True
    tracker.log_dict({"a": 1}, "config.yaml")
    assert fake.calls[-1][0] == "log_dict"


def test_null_tracker_ignores_everything():
    null = tracking.NullTracker()
    with null.run("x") as run_id:
        assert run_id == "mlflow-disabled"
    null.log_params({"a": 1})
    null.log_metrics({"a": 1})
    null.log_dict({}, "x.json")
    assert null.log_artifact(Path("x")) is False


class FakeClient:
    def __init__(self, known=False):
        self.known, self.calls = known, []

    def get_registered_model(self, name):
        if not self.known:
            raise RuntimeError("RESOURCE_DOES_NOT_EXIST")

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return SimpleNamespace(version="3")

        return record


def test_registration_gives_only_the_candidate_alias():
    client = FakeClient(known=False)
    version = tracking.register_candidate(client, "dentvision", "run-1")
    names = [c[0] for c in client.calls]
    assert version == "3" and names[0] == "create_registered_model"
    assert (
        "set_registered_model_alias",
        ("dentvision", "candidate", "3"),
        {},
    ) in client.calls
    assert not any("champion" in str(c) or "Production" in str(c) for c in client.calls)
    known = FakeClient(known=True)
    tracking.register_candidate(known, "dentvision", "run-1")
    assert "create_registered_model" not in [c[0] for c in known.calls]


def test_promotion_requires_approver_and_met_targets():
    targets = {"mAP50": 0.8, "recall": 0.85}
    client = FakeClient()
    with pytest.raises(PermissionError):
        tracking.promote(client, "m", "3", {"mAP50": 0.9, "recall": 0.9}, targets, " ")
    with pytest.raises(ValueError, match="targets not met"):
        tracking.promote(client, "m", "3", {"mAP50": 0.9}, targets, "Alaa")
    assert client.calls == []
    tracking.promote(client, "m", "3", {"mAP50": 0.9, "recall": 0.9}, targets, "Alaa")
    assert ("set_registered_model_alias", ("m", "champion", "3"), {}) in client.calls
    assert (
        "set_model_version_tag",
        ("m", "3", "approved_by", "Alaa"),
        {},
    ) in client.calls


def test_memory_packages_and_git(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\nHugePages:\n")
    assert environment.memory_gb(meminfo) == {"total": 8.0, "available": 4.0}
    assert environment.memory_gb(tmp_path / "absent") == {
        "total": None,
        "available": None,
    }
    versions = environment.package_versions(("pyyaml", "surely-not-installed-pkg"))
    assert versions["pyyaml"] and versions["surely-not-installed-pkg"] is None
    assert environment.git_commit(tmp_path).startswith("unavailable")

    def no_git(*args, **kwargs):
        raise OSError("git")

    monkeypatch.setattr(environment.subprocess, "run", no_git)
    assert environment.git_commit(tmp_path) == "unavailable (git not found)"


def test_gpu_detection_without_torch(monkeypatch):
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(environment.shutil, "which", lambda name: None)
    assert environment.gpu_info()["devices"] == []
    monkeypatch.setattr(environment.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    output = SimpleNamespace(stdout="Tesla T4, 15360\n")
    monkeypatch.setattr(environment.subprocess, "run", lambda *a, **k: output)
    info = environment.gpu_info()
    assert info["devices"] == [{"name": "Tesla T4", "memory_gb": 15.0}]
    assert "not verified" in info["note"]


def test_requirement_problems():
    info = {
        "gpu": {"cuda_available": False, "devices": []},
        "disk_free_gb": 3.0,
        "ram_gb": {"available": 2.0},
    }
    found = environment.problems(info, require_gpu=True, min_disk_gb=6, min_ram_gb=8)
    assert len(found) == 3 and "no NVIDIA GPU" in found[0]
    info["gpu"] = {
        "cuda_available": False,
        "devices": [{"name": "T4", "memory_gb": 15}],
    }
    assert "CUDA not usable" in environment.problems(info, True, 1, 1)[0]
    ok = {
        "gpu": {"cuda_available": True, "devices": [{}]},
        "disk_free_gb": 50,
        "ram_gb": {"available": None},
    }
    assert environment.problems(ok, True, 6, 8) == []


def test_describe_has_every_section():
    info = environment.describe(REPO)
    assert set(info) == {
        "python",
        "platform",
        "cpu_count",
        "ram_gb",
        "disk_free_gb",
        "gpu",
        "packages",
        "git_commit",
    }


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_environment_script(monkeypatch, tmp_path, capsys):
    script = load_script("check_environment")
    fake = {
        "python": "3.12.3",
        "platform": "Linux",
        "cpu_count": 4,
        "ram_gb": {"total": 16.0, "available": 12.0},
        "disk_free_gb": 20.0,
        "gpu": {"cuda_available": False, "devices": []},
        "packages": {"pyyaml": "6.0"},
        "git_commit": "unavailable",
    }
    monkeypatch.setattr(script, "describe", lambda path: fake)
    report = tmp_path / "env.json"
    assert script.main(["--json", str(report)]) == 0
    assert json.loads(report.read_text())["problems"] == []
    assert script.main(["--require-gpu"]) == 1
    assert "PROBLEM: no NVIDIA GPU detected" in capsys.readouterr().out


def test_real_git_absence_is_reported(tmp_path):
    result = subprocess.run(["git", "--version"], capture_output=True)
    if result.returncode != 0:
        pytest.skip("git not installed")
    assert environment.git_commit(tmp_path) == "unavailable (no git repository)"
