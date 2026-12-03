from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "hydra_app"

# pytest's --basetemp (.azar/pytest, see pyproject) needs its parent to exist.
(ROOT / ".azar").mkdir(exist_ok=True)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Keep every test away from $HOME, the real GPUs and real MLflow stores.

    Tests run inside tmp_path (under .azar/pytest); the scheduler sees one
    fake GPU (id 0) whose locks live in tmp_path.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AZAR_HOME", str(tmp_path / "azar_home"))
    monkeypatch.setenv("AZAR_GPUS", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.delenv("AZAR_RUN_TAGS", raising=False)
    monkeypatch.delenv("AZAR_EXPERIMENT_NAME", raising=False)
