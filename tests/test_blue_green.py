"""Blue/Green releases with simulated containers: Docker is not needed."""

import hashlib
import json

import pytest

from src.deployment import blue_green as bg


class FakeStack:
    """Two versions and a proxy, driven by the files that the script writes."""

    def __init__(self, root):
        self.root = root
        self.models = {"blue": "old", "green": "old"}
        self.proxy = "blue"
        self.down = set()
        self.proxy_stuck = False
        self.total = 1.0

    def compose(self, *arguments):
        if arguments[0] == "up":
            color = arguments[-1]
            data = (self.root / "deployment" / color / "model.joblib").read_bytes()
            self.models[color] = hashlib.sha256(data).hexdigest()[:12]
            if data == b"broken":
                self.down.add(color)
        elif arguments[-1] == "reload" and not self.proxy_stuck:
            self.proxy = bg.active_color()

    def call(self, address, payload=None):
        ports = {"8000": self.proxy, "8001": "blue", "8002": "green"}
        port, path = address.removeprefix("http://127.0.0.1:").split("/")
        color = ports[port]
        if color in self.down:
            raise ConnectionRefusedError
        if path == "predict":
            return {"probabilities": {"a": self.total}}, None
        state = {
            "model_status": "candidate",
            "model_name": "fake",
            "model_id": self.models[color],
            "detector_status": "candidate",
        }
        return state, color if port == "8000" else None


@pytest.fixture()
def stack(tmp_path, monkeypatch):
    monkeypatch.setenv("DENTVISION_MODELS", str(tmp_path))
    for target in ("PROXY", "BLUE", "GREEN"):
        monkeypatch.delenv(f"DENTVISION_{target}_PORT", raising=False)
    fake = FakeStack(tmp_path)
    monkeypatch.setattr(bg, "compose", fake.compose)
    monkeypatch.setattr(bg, "call", fake.call)
    monkeypatch.setattr(bg, "START_TIMEOUT", 0)
    monkeypatch.setattr(bg, "SWITCH_TIMEOUT", 0)
    return fake


@pytest.fixture()
def model(tmp_path):
    path = tmp_path / "challenger.joblib"
    path.write_bytes(b"new model")
    return path


def test_release_then_rollback(stack, model, tmp_path, capsys):
    assert bg.main(["deploy", "--model", str(model)]) == 0
    assert stack.proxy == "blue"  # users see nothing before the switch
    assert bg.main(["switch", "--approved-by", "Molka"]) == 0
    assert stack.proxy == bg.active_color() == "green"
    assert "green ACTIVE" in capsys.readouterr().out
    assert bg.main(["rollback"]) == 0
    assert stack.proxy == bg.active_color() == "blue"
    lines = (tmp_path / "deployment" / "history.jsonl").read_text().splitlines()
    history = [json.loads(line) for line in lines]
    assert [h["action"] for h in history] == ["deploy", "switch", "rollback"]
    assert history[1]["approved_by"] == "Molka"


def test_the_next_release_uses_the_other_color(stack, model):
    bg.deploy(model)
    bg.switch("switch", "Molka")
    assert bg.deploy(model) == "blue"


def test_switch_needs_a_named_approver(stack):
    assert bg.main(["switch", "--approved-by", " "]) == 1
    assert stack.proxy == "blue"


def test_broken_model_never_reaches_the_users(stack, model, capsys):
    model.write_bytes(b"broken")
    assert bg.main(["deploy", "--model", str(model)]) == 1
    assert bg.main(["switch", "--approved-by", "Molka"]) == 1
    assert stack.proxy == bg.active_color() == "blue"
    assert "green does not answer" in capsys.readouterr().out
    assert "no answer" in bg.status()


def test_failed_switch_is_undone(stack, model):
    bg.deploy(model)
    stack.proxy_stuck = True
    with pytest.raises(bg.DeploymentError, match="does not reach green"):
        bg.switch("switch", "Molka")
    assert bg.active_color() == "blue"


def test_invalid_versions_are_refused(stack, model, tmp_path):
    with pytest.raises(bg.DeploymentError, match="not found"):
        bg.deploy(tmp_path / "absent.joblib")
    with pytest.raises(bg.DeploymentError, match="serves old, not other"):
        bg.check_version("green", "other")
    stack.total = 0.5
    with pytest.raises(bg.DeploymentError, match="invalid probabilities"):
        bg.check_version("green")


def test_corrupted_state_is_reported(stack):
    bg.active_file().parent.mkdir(parents=True)
    bg.active_file().write_text("set $active red;")
    with pytest.raises(bg.DeploymentError, match="invalid"):
        bg.active_color()
