"""Files used on a public server: nothing is open without the password."""

from pathlib import Path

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
