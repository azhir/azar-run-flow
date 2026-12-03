"""Tests for the original AzarRunFlow tracking core (behaviour preserved)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import matplotlib
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

from azar_run_flow import Run, azar_run, run_experiment
from azar_run_flow.config import flatten_config, resolve_config
from azar_run_flow.seed import set_seed

from conftest import ROOT

matplotlib.use("Agg")


def client() -> MlflowClient:
    return MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])


def artifacts(run_id: str, path: str = "") -> set[str]:
    out = set()
    for f in client().list_artifacts(run_id, path):
        out |= artifacts(run_id, f.path) if f.is_dir else {f.path}
    return out


def git_repo(path):
    """A throwaway git repository to exercise git provenance."""
    run = lambda *a: subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (path / "code.py").write_text("x = 1\n")
    # as in real projects (and this repo), tracking output is ignored by git
    (path / ".gitignore").write_text("mlflow.db\nmlruns/\nmlartifacts/\n")
    run("add", ".")
    run("commit", "-q", "-m", "init")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def test_config_resolution_and_flattening():
    cfg = OmegaConf.create({"a": 2, "b": "${a}", "loss": {"alpha": 0.2, "terms": [1, 2]}, "n": None})
    resolved = resolve_config(cfg)
    assert resolved == {"a": 2, "b": 2, "loss": {"alpha": 0.2, "terms": [1, 2]}, "n": None}
    assert flatten_config(resolved) == {"a": 2, "b": 2, "loss.alpha": 0.2, "n": None}  # lists skipped
    assert resolve_config({"x": 1}) == {"x": 1}


def test_seed_is_reproducible():
    set_seed(7)
    a = np.random.rand(3)
    set_seed(7)
    assert np.array_equal(a, np.random.rand(3))
    set_seed(None)  # no-op


def test_run_experiment_logs_config_metrics_and_provenance(tmp_path):
    commit = git_repo(tmp_path)

    def experiment(run: Run, config: dict) -> dict:
        assert config["model"]["alpha"] == 0.5
        for step in range(3):
            run.metric("loss", 1.0 / (step + 1), step=step)
        run.metrics({"acc": 0.9, "f1": 0.8})
        run.tag("custom", "yes")
        run.array("weights", np.arange(4))
        run.text("notes.txt", "hello")
        run.json("summary.json", {"k": 1})
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([0, 1])
        run.figure("curve.png", fig)
        plt.close(fig)
        return {"ok": True, "seed_draw": float(np.random.rand())}

    cfg = OmegaConf.create({"seed": 3, "model": {"alpha": 0.5, "name": "m"}})
    result = run_experiment(experiment, config=cfg, experiment_name="core", run_name="r1",
                            log_system_metrics=False)
    assert result["ok"]
    set_seed(3)
    assert result["seed_draw"] == float(np.random.rand())  # seed taken from config

    runs = client().search_runs([client().get_experiment_by_name("core").experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED" and run.info.run_name == "r1"
    assert run.data.params == {"seed": "3", "model.alpha": "0.5", "model.name": "m"}
    assert run.data.metrics["loss"] == pytest.approx(1 / 3)
    assert [m.value for m in client().get_metric_history(run.info.run_id, "loss")] == pytest.approx([1, 0.5, 1 / 3])
    assert run.data.metrics["acc"] == 0.9 and "runtime_seconds" in run.data.metrics
    tags = run.data.tags
    assert tags["azar.status"] == "completed" and tags["custom"] == "yes"
    assert tags["git_commit"] == commit and tags["git_branch"] == "main" and tags["git_dirty"] == "False"

    files = artifacts(run.info.run_id)
    for expected in ("config/resolved.yaml", "config/resolved.json", "provenance/provenance.json",
                     "provenance/packages.txt", "arrays/weights.npy", "text/notes.txt",
                     "json/summary.json", "figures/curve.png"):
        assert expected in files
    assert "provenance/git_diff.patch" not in files
    local = client().download_artifacts(run.info.run_id, "provenance/provenance.json", str(tmp_path))
    prov = json.loads(open(local).read())
    assert prov["git_commit"] == commit and prov["seed"] == 3


def test_dirty_tree_records_git_diff(tmp_path):
    git_repo(tmp_path)
    (tmp_path / "code.py").write_text("x = 2\n")
    with azar_run(config={"a": 1}, experiment_name="dirty", log_system_metrics=False) as run:
        run.metric("m", 1.0)
    run_id = run.id
    assert client().get_run(run_id).data.tags["git_dirty"] == "True"
    files = artifacts(run_id)
    assert {"provenance/git_diff.patch", "provenance/git_status.txt"} <= files
    diff = open(client().download_artifacts(run_id, "provenance/git_diff.patch", str(tmp_path))).read()
    assert "+x = 2" in diff


def test_failure_is_recorded_and_reraised():
    def broken(run, config):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_experiment(broken, config={"a": 1}, experiment_name="fail", log_system_metrics=False)
    run = client().search_runs([client().get_experiment_by_name("fail").experiment_id])[0]
    assert run.info.status == "FAILED"
    assert run.data.tags["azar.status"] == "failed"
    assert "failure/traceback.txt" in artifacts(run.info.run_id)
    assert "runtime_seconds" in run.data.metrics


def test_basic_example_runs(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "basic.py")], cwd=tmp_path,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "MLflow run:" in out.stdout
    run = client().search_runs([client().get_experiment_by_name("azar-test").experiment_id])[0]
    assert run.data.metrics["loss"] == pytest.approx(1 / 20)
    assert run.data.params["method"] == "dummy"
    assert run.data.tags["azar.status"] == "completed"
