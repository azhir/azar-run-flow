from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# pytest's --basetemp (.azar/pytest, see pyproject) needs its parent to exist.
(ROOT / ".azar").mkdir(exist_ok=True)

# Prefect reads PREFECT_HOME at import time: keep it inside the repository.
os.environ.setdefault("PREFECT_HOME", str(ROOT / ".azar" / "prefect-test"))


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Keep every test away from $HOME, the real GPUs and real MLflow stores.

    Tests run inside tmp_path (under .azar/pytest), so MLflow's default
    artifact location (./mlruns, ./mlartifacts) also lands there.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AZAR_HOME", str(tmp_path / "azar_home"))
    monkeypatch.setenv("AZAR_GPU_LOCK_DIR", str(tmp_path / "gpu-locks"))
    monkeypatch.setenv("AZAR_GPUS", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.delenv("AZAR_RUN_TAGS", raising=False)
    monkeypatch.delenv("AZAR_EXPERIMENT_NAME", raising=False)
