"""Public server: no access without the password, no untested version online."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent


def services(name):
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]


def test_only_the_proxy_is_public_and_it_asks_for_the_password():
    base, server = services("compose.yaml"), services("compose.server.yaml")
    ports = [port for service in base.values() for port in service.get("ports", [])]
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)
    assert not any("ports" in service for service in server.values())
    assert [n for n, s in server.items() if "VIRTUAL_HOST" in str(s)] == ["proxy"]
    mounted = " ".join(server["proxy"]["volumes"])
    assert "auth.conf:/etc/nginx/server.d/" in mounted and "htpasswd" in mounted
    proxy = (ROOT / "infra/proxy/default.conf").read_text(encoding="utf-8")
    assert "include /etc/nginx/server.d/*.conf;" in proxy


RELEASE = f"release {'a' * 40}"


@pytest.mark.skipif(os.name == "nt", reason="the server runs Linux")
@pytest.mark.parametrize(
    ("order", "detect", "online"),
    [
        (RELEASE, "works", "green"),
        (RELEASE, "fails", "blue"),
        ("rollback", "works", "green"),
        (f"{RELEASE}; reboot", "works", "blue"),
        ("reboot", "works", "blue"),
    ],
)
def test_release_goes_online_only_after_its_tests(tmp_path, order, detect, online):
    script = tmp_path / "infra/server/release.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(ROOT / "infra/server/release.sh", script)
    (tmp_path / ".env").touch()
    models = tmp_path / "models/deployment"
    for color, model in (("blue", "in use"), ("green", "not approved")):
        (models / color).mkdir(parents=True)
        (models / color / "model.joblib").write_text(model)
    (models / "proxy").mkdir()
    answer = f"case $* in */detect*) [ {detect} = works ];; *) echo '{{}}'; "
    answer += "echo 'X-DentVision-Color: green';; esac"
    for command, body in (("docker", "exit 0"), ("curl", answer)):
        (tmp_path / command).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / command).chmod(0o755)

    path = f"{tmp_path}{os.pathsep}{os.environ['PATH']}"
    result = subprocess.run(
        ["bash", script, order], env={"PATH": path}, input="token", text=True
    )

    active = models / "proxy/active.conf"  # absent: blue is active
    assert (active.read_text() if active.exists() else "blue").count(online) == 1
    assert (result.returncode == 0) == (online == "green")
    if order == RELEASE:  # new code never brings a model that nobody approved
        assert (models / "green/model.joblib").read_text() == "in use"
