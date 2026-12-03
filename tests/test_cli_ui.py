"""`azar ui`: the MLflow command it runs, locally and on the Tailscale address."""

from __future__ import annotations

import json
import os
import stat

import pytest

from azar_run_flow import cli

STATUS = {
    "BackendState": "Running",
    "Self": {"DNSName": "gpubox.tail1234.ts.net.", "TailscaleIPs": ["100.64.0.7", "fd7a:115c:a1e0::7"]},
}


@pytest.fixture
def fake_tailscale(tmp_path, monkeypatch):
    """Put a `tailscale` on PATH that prints the given `status --json`."""
    def install(status: dict | None) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        script = bin_dir / "tailscale"
        if status is None:  # installed, but the daemon is unreachable
            script.write_text("#!/bin/sh\necho 'failed to connect to local tailscaled' >&2\nexit 1\n")
        else:
            (bin_dir / "status.json").write_text(json.dumps(status))
            script.write_text(f"#!/bin/sh\ncat '{bin_dir / 'status.json'}'\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return install


@pytest.fixture
def execv(tmp_path, monkeypatch):
    """Capture the command `azar ui` would replace itself with."""
    (tmp_path / "mlflow.db").touch()  # an existing tracking store
    calls = []
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: calls.append(argv))
    for name in ("MLFLOW_SERVER_ALLOWED_HOSTS", "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS"):
        monkeypatch.setenv(name, "")  # recorded, so what `azar ui` sets is undone after the test
        monkeypatch.delenv(name)
    return calls


def option(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_tailscale_names(fake_tailscale):
    fake_tailscale(STATUS)
    assert cli.tailscale_names() == ("100.64.0.7", ["gpubox", "gpubox.tail1234.ts.net", "100.64.0.7"])


@pytest.mark.parametrize("status", [None, {**STATUS, "BackendState": "Stopped"}])
def test_tailscale_names_without_a_running_tailscale(fake_tailscale, status):
    fake_tailscale(status)
    assert cli.tailscale_names() is None


def test_ui_defaults_to_localhost_on_port_5050(execv, capsys):
    cli.main(["ui"])
    (argv,) = execv
    assert option(argv, "--host") == "127.0.0.1" and option(argv, "--port") == "5050"
    assert "MLFLOW_SERVER_ALLOWED_HOSTS" not in os.environ
    assert "http://127.0.0.1:5050" in capsys.readouterr().out


def test_ui_on_tailscale_allows_exactly_this_machines_names(execv, fake_tailscale, capsys):
    fake_tailscale(STATUS)
    cli.main(["ui", "--tailscale"])
    (argv,) = execv
    assert option(argv, "--host") == "100.64.0.7" and option(argv, "--port") == "5050"
    assert os.environ["MLFLOW_SERVER_ALLOWED_HOSTS"] == "gpubox:5050,gpubox.tail1234.ts.net:5050,100.64.0.7:5050"
    assert os.environ["MLFLOW_SERVER_CORS_ALLOWED_ORIGINS"] == (
        "http://gpubox:5050,http://gpubox.tail1234.ts.net:5050,http://100.64.0.7:5050")
    assert "http://gpubox:5050" in capsys.readouterr().out


def test_ui_on_tailscale_without_tailscale_is_an_error(execv, fake_tailscale):
    fake_tailscale(None)
    with pytest.raises(SystemExit, match="needs Tailscale"):
        cli.main(["ui", "--tailscale"])
    assert execv == []
