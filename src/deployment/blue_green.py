"""Blue/Green releases of the tabular model behind the nginx proxy.

Two identical API containers run; the proxy sends the users to the active one.

- ``deploy``: put a model in the inactive version and test it, users see nothing;
- ``switch``: send the users to it, only with the name of a human approver;
- ``rollback``: send them back to the other version, which is still running;
- ``status``: show both versions and the active one.

Example::

    python -m src.deployment.blue_green deploy --model models/tabular/challenger.joblib
    python -m src.deployment.blue_green switch --approved-by "First Last"
    python -m src.deployment.blue_green rollback

Switching is a deployment decision, not a promotion: the model stays a candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.api.main import EXAMPLE

COLORS = ("blue", "green")
CHALLENGER = Path("models/tabular/challenger.joblib")
START_TIMEOUT = 90.0
SWITCH_TIMEOUT = 15.0


class DeploymentError(RuntimeError):
    """The release was stopped; the users keep the version they had."""


def models_dir() -> Path:
    return Path(os.environ.get("DENTVISION_MODELS") or "models")


def url(target: str) -> str:
    """Local address of ``proxy``, ``blue`` or ``green`` (see compose.yaml)."""
    default = {"proxy": "8000", "blue": "8001", "green": "8002"}[target]
    port = os.environ.get(f"DENTVISION_{target.upper()}_PORT") or default
    return f"http://127.0.0.1:{port}"


def compose(*arguments: str) -> None:
    result = subprocess.run(
        ["docker", "compose", *arguments], capture_output=True, text=True
    )
    if result.returncode:
        raise DeploymentError(f"docker compose failed: {result.stderr.strip()}")


def call(address: str, payload: dict | None = None) -> tuple[dict, str | None]:
    """JSON answer and the color announced by the proxy."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        address, data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response), response.headers.get("X-DentVision-Color")


def health(target: str) -> tuple[dict, str | None] | None:
    """Health of a version or of the proxy; None when it does not answer."""
    try:
        return call(url(target) + "/health")
    except (OSError, ValueError):  # refused, reset, HTTP error, not JSON
        return None


def active_file() -> Path:
    return models_dir() / "deployment" / "proxy" / "active.conf"


def active_color() -> str:
    path = active_file()
    if not path.is_file():
        return "blue"
    color = path.read_text(encoding="utf-8").split()[-1].rstrip(";")
    if color not in COLORS:
        raise DeploymentError(f"{path} is invalid")
    return color


def other(color: str) -> str:
    return COLORS[1 - COLORS.index(color)]


def record(action: str, **details: Any) -> None:
    """Append one line to the deployment history."""
    path = models_dir() / "deployment" / "history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = json.dumps({"time": now, "action": action, **details}, ensure_ascii=False)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def check_version(color: str, model_id: str | None = None) -> str:
    """Test a version directly, without the proxy; returns its model id."""
    answer = health(color)
    if answer is None:
        raise DeploymentError(f"{color} does not answer")
    state = answer[0]
    if state["model_status"] == "not_trained":
        raise DeploymentError(f"{color} has no tabular model")
    if model_id and state["model_id"] != model_id:
        raise DeploymentError(f"{color} serves {state['model_id']}, not {model_id}")
    current = health(other(color))
    if current and current[0]["detector_status"] != state["detector_status"]:
        raise DeploymentError(f"{color} differs from {other(color)} for /detect")
    try:
        prediction, _ = call(url(color) + "/predict", {"features": EXAMPLE})
    except (OSError, ValueError) as error:
        raise DeploymentError(f"{color} fails on /predict: {error}") from error
    if abs(sum(prediction["probabilities"].values()) - 1) > 1e-6:
        raise DeploymentError(f"{color} returns invalid probabilities")
    return state["model_id"]


def deploy(model: Path) -> str:
    """Install ``model`` in the inactive version and test it."""
    color = other(active_color())
    if not model.is_file():
        raise DeploymentError(f"{model} not found")
    target = models_dir() / "deployment" / color / "model.joblib"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, target)
    model_id = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
    compose("up", "-d", "--no-build", "--no-deps", "--force-recreate", color)
    deadline = time.monotonic() + START_TIMEOUT
    while health(color) is None:
        if time.monotonic() > deadline:
            raise DeploymentError(f"{color} did not start: docker compose logs {color}")
        time.sleep(1)
    check_version(color, model_id)
    record("deploy", color=color, model_id=model_id, model=str(model))
    return color


def point_proxy_to(color: str) -> None:
    path = active_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"set $active {color};\n", encoding="utf-8", newline="\n")
    compose("exec", "-T", "proxy", "nginx", "-t")
    compose("exec", "-T", "proxy", "nginx", "-s", "reload")


def switch(action: str, approved_by: str | None = None) -> str:
    """Send the users to the other version, or put everything back on failure."""
    if action == "switch" and not (approved_by or "").strip():
        raise PermissionError("switching requires the name of a human approver")
    before = active_color()
    after = other(before)
    model_id = check_version(after)
    try:
        point_proxy_to(after)
        deadline = time.monotonic() + SWITCH_TIMEOUT
        while (answer := health("proxy")) is None or answer[1] != after:
            if time.monotonic() > deadline:
                raise DeploymentError(f"the proxy does not reach {after}")
            time.sleep(0.5)
    except DeploymentError:
        point_proxy_to(before)
        raise
    record(action, color=after, model_id=model_id, approved_by=approved_by)
    return after


def status() -> str:
    lines = []
    active = active_color()
    for color in COLORS:
        answer = health(color)
        state = answer[0] if answer else {"model_id": "-", "model_name": "no answer"}
        mark = "ACTIVE" if color == active else "waiting"
        lines.append(f"{color:6}{mark:8} {state['model_name']} ({state['model_id']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Blue/Green releases.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("deploy").add_argument("--model", type=Path, default=CHALLENGER)
    commands.add_parser("switch").add_argument("--approved-by", required=True)
    commands.add_parser("rollback")
    args = parser.parse_args(argv)
    try:
        if args.command == "deploy":
            color = deploy(args.model)
            print(f"{color} is ready and tested; users still use {other(color)}")
        elif args.command != "status":
            approver = getattr(args, "approved_by", None)
            print(f"users now use {switch(args.command, approver)}")
        print(status())
    except (DeploymentError, PermissionError) as error:
        print(f"STOPPED: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
