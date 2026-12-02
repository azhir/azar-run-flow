"""Tracking through a real MLflow server over HTTP."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

pytestmark = pytest.mark.slow


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def mlflow_server(tmp_path):
    port = free_port()
    log = open(tmp_path / "server.log", "w")
    proc = subprocess.Popen(
        [str(Path(sys.executable).with_name("mlflow")), "server",
         "--backend-store-uri", f"sqlite:///{tmp_path / 'server.db'}",
         "--artifacts-destination", str(tmp_path / "artifacts"),
         "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 90
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except OSError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail("mlflow server did not start:\n" + (tmp_path / "server.log").read_text()[-3000:])
        time.sleep(0.5)
    yield url, tmp_path
    proc.terminate()
    assert proc.wait(timeout=30) is not None


def test_runs_tracked_through_a_server(mlflow_server, monkeypatch):
    """The same code logs to a tracking server (for remote monitoring) instead of a file."""
    from azar_run_flow import run_experiment

    url, tmp = mlflow_server
    monkeypatch.setenv("MLFLOW_TRACKING_URI", url)

    def experiment(run, config):
        for step, v in enumerate([3.0, 2.0, 1.5]):
            run.metric("val_mse", v, step=step)
        run.text("result.txt", "evidence")

    run_experiment(experiment, config={"alpha": 0.1}, experiment_name="served", log_system_metrics=False)

    client = MlflowClient(tracking_uri=url)
    (got,) = client.search_runs([client.get_experiment_by_name("served").experiment_id])
    assert got.info.status == "FINISHED" and got.data.tags["azar.status"] == "completed"
    assert got.data.params == {"alpha": "0.1"}
    assert [m.value for m in client.get_metric_history(got.info.run_id, "val_mse")] == [3.0, 2.0, 1.5]
    # artifacts go through the server's proxy into --artifacts-destination, not the client's cwd
    assert got.info.artifact_uri.startswith("mlflow-artifacts:")
    assert list((tmp / "artifacts").rglob("result.txt")) and list((tmp / "artifacts").rglob("resolved.yaml"))
    assert not (tmp / "mlruns").exists()
