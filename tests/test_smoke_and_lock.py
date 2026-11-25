"""Smoke-test dry run and dependency locking, without network or installation."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ENV = {
    "python": "3.12.3",
    "cpu_count": 12,
    "ram_gb": {"total": 38.0, "available": 24.0},
    "gpu": {"cuda_available": False, "devices": []},
    "git_commit": "unavailable",
}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def smoke_root(prepared):
    root, _ = prepared
    shutil.copy(
        REPO / "configs/yolo_baseline.yaml", root / "configs/yolo_baseline.yaml"
    )
    return root


def fake_packages(monkeypatch, script, versions):
    monkeypatch.setattr(
        script.importlib.util,
        "find_spec",
        lambda name: object() if versions.get(name) else None,
    )
    monkeypatch.setattr(
        script.importlib.metadata, "version", lambda name: versions[name]
    )


def test_dry_run_blocks_on_missing_stack_and_creates_nothing(smoke_root, monkeypatch):
    script = load_script("run_smoke_test")
    fake_packages(monkeypatch, script, {})
    report = script.run(
        smoke_root, execute=False, allow_download=False, environment=ENV
    )
    status = {s["step"]: s["status"] for s in report["steps"]}
    assert report["mode"] == "dry-run" and report["status"] == "BLOCKED"
    assert status["dependencies"] == "blocked" and status["weights"] == "blocked"
    assert status["training"] == "planned" and status["smoke_dataset"] == "planned"
    assert not (smoke_root / "data/processed/yolo_smoke").exists()
    assert not (smoke_root / "models").exists() and not (smoke_root / "runs").exists()


def test_dry_run_is_ready_with_matching_stack_and_weights(smoke_root, monkeypatch):
    script = load_script("run_smoke_test")
    fake_packages(
        monkeypatch,
        script,
        {
            "torch": "2.14.1+cpu",
            "torchvision": "0.29.1+cpu",
            "ultralytics": "8.4.218",
            "mlflow": "3.18.0",
        },
    )
    weights = smoke_root / "models/pretrained/yolo11n.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"w")
    monkeypatch.setattr(script, "disk_check", lambda *a: (True, "enough"))
    report = script.run(
        smoke_root, execute=False, allow_download=False, environment=ENV
    )
    assert report["status"] == "READY", report["blocked_steps"]
    data = next(s for s in report["steps"] if s["step"] == "smoke_dataset")["detail"]
    assert data["radiographs"] == {
        "train": 16,
        "dev": 6,
    }  # real config, 6 synthetic dev


def test_mismatched_torchvision_and_download_permission(smoke_root, monkeypatch):
    script = load_script("run_smoke_test")
    fake_packages(
        monkeypatch,
        script,
        {
            "torch": "2.15.0",
            "torchvision": "0.29.1",
            "ultralytics": "8.4.218",
            "mlflow": "3.18.0",
        },
    )
    report = script.run(smoke_root, execute=False, allow_download=True, environment=ENV)
    status = {s["step"]: s for s in report["steps"]}
    assert status["dependencies"]["detail"]["mismatch"] is True
    assert status["weights"]["status"] == "planned"


def test_execute_stops_before_any_work_when_blocked(smoke_root, monkeypatch):
    script = load_script("run_smoke_test")
    fake_packages(monkeypatch, script, {})
    report = script.run(smoke_root, execute=True, allow_download=False, environment=ENV)
    assert report["status"] == "BLOCKED"
    assert not (smoke_root / "data/processed/yolo_smoke").exists()


def test_cli_writes_json_and_markdown(smoke_root, monkeypatch):
    script = load_script("run_smoke_test")
    fake_packages(monkeypatch, script, {})
    monkeypatch.setattr(script, "describe", lambda root: ENV)
    assert script.main([], root=smoke_root) == 1
    report = json.loads((smoke_root / "reports/smoke_test_report.json").read_text())
    assert report["status"] == "BLOCKED"
    assert (
        "| dependencies | blocked |"
        in (smoke_root / "reports/smoke_test_report.md").read_text()
    )


def test_lock_requirements_and_lines(tmp_path):
    script = load_script("lock_dependencies")
    requirements = script.requirements(REPO / "pyproject.toml", ["smoke-cpu"])
    assert "torch==2.14.1+cpu" in requirements and "pyyaml>=6" in requirements
    with pytest.raises(KeyError, match="unknown extras"):
        script.requirements(REPO / "pyproject.toml", ["nope"])
    report = {
        "install": [
            {
                "metadata": {"name": "B", "version": "2"},
                "download_info": {"archive_info": {"hashes": {"sha256": "bb"}}},
            },
            {
                "metadata": {"name": "a", "version": "1"},
                "download_info": {"archive_info": {"hashes": {"sha256": "aa"}}},
            },
        ]
    }
    assert script.lock_lines(report) == [
        "a==1 --hash=sha256:aa",
        "B==2 --hash=sha256:bb",
    ]
    report["install"][0]["download_info"] = {}
    with pytest.raises(ValueError, match="no sha256"):
        script.lock_lines(report)


def test_lock_main_with_simulated_pip(tmp_path, monkeypatch):
    script = load_script("lock_dependencies")
    calls = []

    def fake_run(command, check):
        calls.append(command)
        if "--report" in command:
            path = Path(command[command.index("--report") + 1])
            path.write_text(
                json.dumps(
                    {
                        "environment": {
                            "python_version": "3.12",
                            "sys_platform": "linux",
                            "platform_machine": "x86_64",
                        },
                        "install": [
                            {
                                "metadata": {"name": "torch", "version": "2.14.1+cpu"},
                                "download_info": {
                                    "archive_info": {"hashes": {"sha256": "t"}}
                                },
                            }
                        ],
                    }
                )
            )

    monkeypatch.setattr(script.subprocess, "run", fake_run)
    output = tmp_path / "lock.txt"
    args = [
        "--extras",
        "smoke-cpu",
        "--pyproject",
        str(REPO / "pyproject.toml"),
        "--output",
        str(output),
    ]
    assert script.main(args) == 0
    text = output.read_text()
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in text
    assert "torch==2.14.1+cpu --hash=sha256:t" in text and "--dry-run" in calls[1]
