"""M4: Prefect validated on its own — a real server, retries, timeouts, failures."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import httpx
import pytest

from test_mlflow_server import free_port

pytestmark = pytest.mark.slow

FLOW = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    from prefect import flow, task

    counter = Path(sys.argv[1])

    @task(retries=1, retry_delay_seconds=0)
    def flaky():
        n = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(n + 1))
        if n == 0:
            raise RuntimeError("transient")
        return "ok"

    @task(timeout_seconds=1)
    def slow():
        time.sleep(10)

    @task
    def broken():
        raise ValueError("permanent")

    @flow(name="m4-validation")
    def validation():
        out = {}
        for name, t in (("flaky", flaky), ("slow", slow), ("broken", broken)):
            out[name] = t(return_state=True).type.value
        return out

    print("RESULT " + json.dumps(validation()))
""")


@pytest.fixture
def prefect_server(tmp_path):
    port = free_port()
    env = {**os.environ, "PREFECT_HOME": str(tmp_path / "prefect"),
           "PREFECT_SERVER_ANALYTICS_ENABLED": "false", "PREFECT_SERVER_UI_ENABLED": "false"}
    env.pop("PREFECT_API_URL", None)
    log = open(tmp_path / "server.log", "w")
    proc = subprocess.Popen([str(Path(sys.executable).with_name("prefect")), "server", "start",
                             "--host", "127.0.0.1", "--port", str(port)],
                            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    api = f"http://127.0.0.1:{port}/api"
    deadline = time.monotonic() + 120
    while True:
        try:
            if httpx.get(f"{api}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail("prefect server did not start:\n" + (tmp_path / "server.log").read_text()[-3000:])
        time.sleep(0.5)
    yield api, env
    proc.terminate()
    proc.wait(timeout=30)


def test_flow_against_real_server(prefect_server, tmp_path):
    api, env = prefect_server
    script = tmp_path / "flow.py"
    script.write_text(FLOW)
    out = subprocess.run([sys.executable, str(script), str(tmp_path / "counter")],
                         env={**env, "PREFECT_API_URL": api}, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    result = json.loads(next(l for l in out.stdout.splitlines() if l.startswith("RESULT "))[7:])
    assert result == {"flaky": "COMPLETED", "slow": "FAILED", "broken": "FAILED"}
    assert (tmp_path / "counter").read_text() == "2"  # one retry

    # The server recorded the flow and task runs.
    flows = httpx.post(f"{api}/flow_runs/filter", json={}).json()
    assert [(f["name"] is not None, f["state_type"]) for f in flows] == [(True, "COMPLETED")]
    tasks = {t["name"].split("-")[0]: t for t in httpx.post(f"{api}/task_runs/filter", json={}).json()}
    assert tasks["flaky"]["state_type"] == "COMPLETED" and tasks["flaky"]["run_count"] == 2
    assert tasks["slow"]["state_name"] == "TimedOut"
    assert tasks["broken"]["state_type"] == "FAILED"
