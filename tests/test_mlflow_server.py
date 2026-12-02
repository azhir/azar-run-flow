"""M3: MLflow validated on its own — a real tracking server over HTTP."""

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


def test_tracking_server_round_trip(mlflow_server):
    url, tmp = mlflow_server
    client = MlflowClient(tracking_uri=url)
    exp_id = client.create_experiment("m3-validation")
    run = client.create_run(exp_id, run_name="r", tags={"azar.study_id": "s1"})
    rid = run.info.run_id
    client.log_param(rid, "alpha", "0.1")
    for step, v in enumerate([3.0, 2.0, 1.5]):
        client.log_metric(rid, "val_mse", v, step=step)
    payload = tmp / "result.txt"
    payload.write_text("evidence\n")
    client.log_artifact(rid, str(payload), artifact_path="out")
    client.set_terminated(rid)

    got = MlflowClient(tracking_uri=url).get_run(rid)
    assert got.info.status == "FINISHED"
    assert got.data.params == {"alpha": "0.1"}
    assert got.data.metrics == {"val_mse": 1.5}
    assert [m.value for m in client.get_metric_history(rid, "val_mse")] == [3.0, 2.0, 1.5]
    found = client.search_runs([exp_id], filter_string="tags.`azar.study_id` = 's1'")
    assert [r.info.run_id for r in found] == [rid]
    # artifacts go through the server's proxy into --artifacts-destination
    assert got.info.artifact_uri.startswith("mlflow-artifacts:")
    local = client.download_artifacts(rid, "out/result.txt", str(tmp / "dl"))
    assert Path(local).read_text() == "evidence\n"
    assert list((tmp / "artifacts").rglob("result.txt"))
