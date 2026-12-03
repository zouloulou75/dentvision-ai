"""Consistency of dvc.yaml with the code and configs (DVC itself is not required)."""

import importlib.util
import shlex
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ORDER = [
    "audit",
    "convert_train",
    "convert_benchmark",
    "split",
    "tabular_features",
    "materialize",
    "materialize_smoke",
    "train",
    "evaluate",
]


def stages():
    return yaml.safe_load((REPO / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


def test_stages_follow_the_planned_order():
    assert list(stages()) == ORDER


def test_every_command_targets_an_existing_module_and_flags():
    for name, stage in stages().items():
        words = shlex.split(stage["cmd"])
        assert words[:2] == ["python", "-m"], name
        assert importlib.util.find_spec(words[2]) is not None, name
        module = (REPO / (words[2].replace(".", "/") + ".py")).read_text(
            encoding="utf-8"
        )
        for flag in (w for w in words[3:] if w.startswith("--")):
            assert f'"{flag}"' in module, f"{name}: {flag} unknown to {words[2]}"


def test_code_dependencies_and_params_exist():
    for name, stage in stages().items():
        for dep in stage["deps"]:
            if dep.startswith(("src/", "configs/")):
                assert (REPO / dep).is_file(), f"{name}: {dep}"
        for entry in stage.get("params", []):
            for path, keys in entry.items():
                config = yaml.safe_load((REPO / path).read_text(encoding="utf-8"))
                assert set(keys) <= set(config), f"{name}: {keys} not in {path}"


def test_raw_archives_are_never_stage_outputs():
    for stage in stages().values():
        for out in stage.get("outs", []):
            path = out if isinstance(out, str) else next(iter(out))
            assert not path.startswith("data/raw"), path


def test_committed_dvc_config_holds_no_credentials():
    """Remote credentials live in .dvc/config.local, which Git ignores."""
    config = REPO / ".dvc" / "config"
    if config.exists():
        text = config.read_text(encoding="utf-8").lower()
        for secret in ("password", "token", "secret", "access_key"):
            assert secret not in text, f".dvc/config must not contain {secret}"
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".dvc/config.local" in ignored
