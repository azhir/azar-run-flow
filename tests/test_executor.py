"""M5: experiments executed by AzarRunFlow, locally and as Prefect tasks."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest
from mlflow.tracking import MlflowClient

from azar_run_flow import run_experiment
from azar_run_flow.research.executor import RunSpec, allocate_gpus, execute_run, fetch_run

from conftest import SYNTHETIC


def _spec(tmp_path, code=None, *, timeout=60, retries=0, gpus=0, key="k", overrides=None, workdir=None):
    synthetic = code is None
    return RunSpec(
        run_key=key, study_id="s", proposal_id=key, phase="search", iteration=1,
        overrides=overrides or {}, command=[sys.executable, "run.py"] if synthetic else [sys.executable, "-c", code],
        workdir=str(workdir or (SYNTHETIC if synthetic else tmp_path)), hydra=synthetic,
        tracking_uri=os.environ["MLFLOW_TRACKING_URI"], timeout_seconds=timeout,
        log_dir=str(tmp_path / "logs" / key), gpus=gpus, retries=retries, experiment_name="m5",
        tags={"azar.study_id": "s"})


def test_runner_env_hooks_route_and_tag_runs(monkeypatch):
    monkeypatch.setenv("AZAR_EXPERIMENT_NAME", "routed")
    monkeypatch.setenv("AZAR_RUN_TAGS", '{"azar.run_key": "abc", "x": "1"}')
    run_experiment(lambda run, cfg: None, config={"a": 1}, experiment_name="ignored", log_system_metrics=False)
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    assert client.get_experiment_by_name("ignored") is None
    run = client.search_runs([client.get_experiment_by_name("routed").experiment_id])[0]
    assert run.data.tags["azar.run_key"] == "abc" and run.data.tags["x"] == "1"


def test_gpu_allocation_is_exclusive():
    events = []

    def worker(name):
        with allocate_gpus(1, poll=0.05) as ids:
            events.append((name, "start", ids))
            time.sleep(0.3)
            events.append((name, "end", ids))

    threads = [threading.Thread(target=worker, args=(n,)) for n in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [e[1] for e in events] == ["start", "end", "start", "end"]  # never overlapping
    assert all(e[2] == [0] for e in events)


def test_more_gpus_than_visible_is_an_error():
    with pytest.raises(RuntimeError, match="only 1 visible"):
        with allocate_gpus(2):
            pass


def test_timeout_kills_the_process_group(tmp_path):
    marker = tmp_path / "child_alive"
    child = tmp_path / "child.py"
    child.write_text(f"import time\ntime.sleep(4)\nopen({str(marker)!r}, 'w').close()\n")
    code = f"import subprocess, sys, time; subprocess.Popen([sys.executable, {str(child)!r}]); time.sleep(60)"
    t0 = time.monotonic()
    res = execute_run(_spec(tmp_path, code, timeout=1))
    assert res.status == "timeout" and res.attempts == 1 and time.monotonic() - t0 < 20
    time.sleep(5)
    assert not marker.exists()  # the grandchild was killed too


def test_failures_are_retried_and_reported(tmp_path):
    res = execute_run(_spec(tmp_path, "import os; print('GPU', os.environ['CUDA_VISIBLE_DEVICES']); raise SystemExit(3)",
                            retries=2, gpus=1))
    assert res.status == "failed" and res.attempts == 3 and res.returncode == 3
    assert res.gpu_ids == [0] and "returncode=3" in res.error
    assert "GPU 0" in (tmp_path / "logs" / "k" / "attempt1.log").read_text()


def test_synthetic_repo_run_is_found_via_injected_tags(tmp_path):
    res = execute_run(_spec(tmp_path, key="study/p1/search", gpus=1,
                            overrides={"model.degree": 8, "model.alpha": 0.001, "eval.split": "val"}))
    assert res.status == "completed", res.error
    info = fetch_run(os.environ["MLFLOW_TRACKING_URI"], res.mlflow_run_id)
    assert info["tags"]["azar.run_key"] == "study/p1/search" and info["tags"]["azar.study_id"] == "s"
    assert info["params"]["model.degree"] == "8" and info["params"]["eval.split"] == "val"
    assert 0 < info["metrics"]["val_mse"] < 1 and "test_mse" not in info["metrics"]
    # Hydra output goes to the run's log dir, not into the research repository
    assert (tmp_path / "logs" / "study" / "p1" / "search" / "hydra").exists()
    assert not (SYNTHETIC / "outputs").exists()
    # ... and MLflow artifacts go next to the tracking store, not into the repository
    assert not (SYNTHETIC / "mlruns").exists() and not (SYNTHETIC / "mlartifacts").exists()
    assert info_artifacts_under(tmp_path)


def info_artifacts_under(tmp_path) -> bool:
    return any((tmp_path / "mlartifacts").rglob("resolved.yaml"))


@pytest.mark.slow
def test_prefect_batch_executor_turns_failures_into_results(tmp_path, monkeypatch):
    from prefect import flow
    from prefect.testing.utilities import prefect_test_harness

    from azar_run_flow.research import flows

    real = flows.execute_run

    def maybe_explode(spec):
        if spec.run_key == "boom":
            raise RuntimeError("worker lost")  # outcome unknown
        return real(spec)

    monkeypatch.setattr(flows, "execute_run", maybe_explode)
    specs = [
        _spec(tmp_path, key="good", gpus=1, overrides={"model.degree": 3, "model.alpha": 0.01}),
        _spec(tmp_path, "import time; time.sleep(60)", key="slow", timeout=1),
        _spec(tmp_path, "pass", key="nolaunch", workdir=tmp_path / "missing"),
        _spec(tmp_path, "pass", key="boom", timeout=30, retries=1),
    ]

    @flow
    def batch():
        return flows.prefect_batch_executor(specs, max_concurrent=2)

    with prefect_test_harness():
        results = batch()
    assert [r.status for r in results] == ["completed", "timeout", "crashed", "crashed"]
    assert results[0].mlflow_run_id and results[0].gpu_ids == [0]
    assert results[1].wall_seconds < 20
    assert results[2].wall_seconds == 0 and "No such file" in results[2].error  # never started
    assert results[3].wall_seconds == 60 and "worker lost" in results[3].error  # charged in full
