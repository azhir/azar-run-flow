"""Robustness guarantees of the tracking core.

Each test reproduces a failure seen with plain MLflow: a store corrupted by
concurrent first use, runs stuck RUNNING after SIGTERM, artifacts scattered
into whatever directory a run started in, and failures masked by tracking.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from azar_run_flow import azar_run, run_experiment
from azar_run_flow.tracking import tracking_uri

from conftest import EXAMPLE


def client(uri: str | None = None) -> MlflowClient:
    return MlflowClient(tracking_uri=uri or os.environ["MLFLOW_TRACKING_URI"])


def runs(experiment: str, uri: str | None = None):
    exp = client(uri).get_experiment_by_name(experiment)
    return client(uri).search_runs([exp.experiment_id]) if exp else []


def script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "job.py"
    path.write_text(textwrap.dedent(body))
    return path


def test_env_hooks_route_and_tag_runs(monkeypatch):
    monkeypatch.setenv("AZAR_EXPERIMENT_NAME", "routed")
    monkeypatch.setenv("AZAR_RUN_TAGS", '{"azar.job_id": "abc", "x": "1"}')
    run_experiment(lambda run, cfg: None, config={"a": 1}, experiment_name="ignored", log_system_metrics=False)
    assert client().get_experiment_by_name("ignored") is None
    (run,) = runs("routed")
    assert run.data.tags["azar.job_id"] == "abc" and run.data.tags["x"] == "1"


def test_concurrent_first_use_of_a_fresh_store(tmp_path):
    """Plain MLflow corrupts a fresh SQLite store used by parallel processes."""
    body = """
        import sys
        from azar_run_flow import run_experiment
        def exp(run, cfg):
            for i in range(20):
                run.metric("loss", 1 / (i + 1), step=i)
        run_experiment(exp, config={"i": int(sys.argv[1])}, experiment_name="parallel",
                       log_system_metrics=False)
    """
    path = script(tmp_path, body)
    procs = [subprocess.Popen([sys.executable, str(path), str(i)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for i in range(8)]
    outputs = [p.communicate(timeout=300)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(o[-1500:] for o in outputs)
    assert sorted(int(r.data.params["i"]) for r in runs("parallel")) == list(range(8))


def test_artifacts_live_next_to_the_store_not_the_cwd(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{store / 'mlflow.db'}")
    for start_dir in ("a", "b"):
        (tmp_path / start_dir).mkdir()
        monkeypatch.chdir(tmp_path / start_dir)
        run_experiment(lambda run, cfg: run.text("note.txt", "hi"), config={}, experiment_name="where",
                       log_system_metrics=False)
    assert len(list((store / "mlruns").rglob("note.txt"))) == 2
    assert not list((tmp_path / "a").iterdir()) and not list((tmp_path / "b").iterdir())


def test_relative_store_is_pinned_to_the_starting_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    assert tracking_uri() == f"sqlite:///{tmp_path / 'mlflow.db'}"
    # hydra.job.chdir=true moves the job into its output directory; the store must not follow.
    out = subprocess.run([sys.executable, str(EXAMPLE / "train.py"), "hydra.job.chdir=true", "optim.steps=5"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=300, env=os.environ)
    assert out.returncode == 0, out.stderr[-2000:]
    assert list(tmp_path.rglob("mlflow.db")) == [tmp_path / "mlflow.db"]
    assert len(runs("hydra-example", f"sqlite:///{tmp_path / 'mlflow.db'}")) == 1


def test_sigterm_closes_the_run_as_killed(tmp_path):
    body = """
        import time
        from azar_run_flow import azar_run
        with azar_run(config={"a": 1}, experiment_name="term", log_system_metrics=False) as run:
            print("ready", flush=True)
            time.sleep(60)
    """
    proc = subprocess.Popen([sys.executable, str(script(tmp_path, body))], stdout=subprocess.PIPE, text=True)
    while "ready" not in proc.stdout.readline():
        pass
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == 128 + signal.SIGTERM
    (run,) = runs("term")
    assert run.info.status == "KILLED" and run.data.tags["azar.status"] == "killed"
    assert "runtime_seconds" in run.data.metrics


def test_keyboard_interrupt_closes_the_run_as_killed():
    with pytest.raises(KeyboardInterrupt):
        with azar_run(config={}, experiment_name="ctrlc", log_system_metrics=False):
            raise KeyboardInterrupt
    (run,) = runs("ctrlc")
    assert run.info.status == "KILLED" and run.data.tags["azar.status"] == "killed"


def test_an_applications_own_sigterm_handler_is_kept():
    def mine(signum, frame):
        pass

    previous = signal.signal(signal.SIGTERM, mine)
    try:
        with azar_run(config={}, experiment_name="handler", log_system_metrics=False):
            assert signal.getsignal(signal.SIGTERM) is mine
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_default_sigterm_behaviour_is_restored_after_the_run():
    with azar_run(config={}, experiment_name="restore", log_system_metrics=False):
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_tracking_failure_never_masks_the_experiments_error(monkeypatch):
    import mlflow

    def broken(*args, **kwargs):
        raise ConnectionError("tracking store unreachable")

    with pytest.warns(UserWarning, match="could not record the end"):
        with pytest.raises(ValueError, match="the real error"):
            with azar_run(config={}, experiment_name="masked", log_system_metrics=False):
                monkeypatch.setattr(mlflow, "log_text", broken)
                raise ValueError("the real error")
    assert mlflow.active_run() is None  # the run was still closed
    (run,) = runs("masked")
    assert run.info.status == "FAILED"


def test_every_run_gets_a_recorded_seed():
    seeds = []
    for _ in range(2):
        with azar_run(config={}, experiment_name="seeds", log_system_metrics=False) as run:
            seeds.append(int(client().get_run(run.id).data.tags["seed"]))
    assert seeds[0] != seeds[1]
    with azar_run(config={"seed": 5}, experiment_name="seeds", log_system_metrics=False) as run:
        pass
    assert client().get_run(run.id).data.tags["seed"] == "5"


def test_hydra_example_records_config_overrides_and_artifacts(tmp_path):
    out = subprocess.run([sys.executable, str(EXAMPLE / "train.py"), "model.degree=3", "seed=7"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=300, env=os.environ)
    assert out.returncode == 0, out.stderr[-2000:]
    (run,) = runs("hydra-example")
    assert run.info.status == "FINISHED" and run.data.tags["azar.status"] == "completed"
    assert run.data.params["model.degree"] == "3" and run.data.tags["seed"] == "7"
    assert 0 < run.data.metrics["final_val_mse"] < 1
    rid = run.info.run_id
    overrides = Path(client().download_artifacts(rid, "config/overrides.txt", str(tmp_path))).read_text()
    assert overrides.splitlines() == ["model.degree=3", "seed=7"]
    names = {f.path for f in client().list_artifacts(rid, "figures")}
    assert names == {"figures/fit.png"}
    prov = json.loads(Path(client().download_artifacts(rid, "provenance/provenance.json", str(tmp_path))).read_text())
    assert prov["seed"] == 7 and prov["command"][1:] == ["model.degree=3", "seed=7"]


def test_same_config_and_seed_reproduce_the_same_result(tmp_path):
    for _ in range(2):
        subprocess.run([sys.executable, str(EXAMPLE / "train.py"), "seed=3", "optim.steps=50"], cwd=tmp_path,
                       check=True, capture_output=True, timeout=300, env=os.environ)
    a, b = (r.data.metrics["final_val_mse"] for r in runs("hydra-example"))
    assert a == b
