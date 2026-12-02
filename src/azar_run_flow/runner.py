"""Track one experiment as one MLflow run.

``azar_run`` / ``run_experiment`` record the resolved config, git state,
packages and seed, and guarantee the run ends in a truthful state:

    completed -> FINISHED   the experiment returned
    failed    -> FAILED     it raised (traceback saved as an artifact)
    killed    -> KILLED     Ctrl-C or SIGTERM (e.g. a scheduler timeout)

A run killed with SIGKILL (or by the OOM killer) cannot record anything
itself; the scheduler marks such runs afterwards.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import tempfile
import threading
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import mlflow
import numpy as np

from .config import (
    Config,
    config_yaml,
    flatten_config,
    hydra_overrides,
    resolve_config,
)
from .provenance import (
    collect_git_diff,
    collect_git_status,
    collect_packages,
    collect_provenance,
)
from .seed import set_seed
from .tracking import prepare_experiment, tracking_uri


class Terminated(SystemExit):
    """Raised in the main thread when the process receives SIGTERM during
    a run, so the run is closed as KILLED instead of being left RUNNING."""


class Run:
    """Handle passed to the experiment for logging to its MLflow run."""

    def __init__(self, run_id: str) -> None:
        self.id = run_id

    def metric(self, name: str, value: float, *, step: int | None = None) -> None:
        mlflow.log_metric(name, float(value), step=step)

    def metrics(self, values: dict[str, float], *, step: int | None = None) -> None:
        mlflow.log_metrics({key: float(value) for key, value in values.items()}, step=step)

    def tag(self, name: str, value: Any) -> None:
        mlflow.set_tag(name, value)

    def figure(self, name: str, figure: Any) -> None:
        mlflow.log_figure(figure, f"figures/{name}")

    def array(self, name: str, array: np.ndarray) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            if path.suffix != ".npy":
                path = path.with_suffix(".npy")
            np.save(path, array)
            mlflow.log_artifact(str(path), artifact_path="arrays")

    def artifact(self, path: str | Path, *, folder: str | None = None) -> None:
        mlflow.log_artifact(str(path), artifact_path=folder)

    def text(self, name: str, text: str, *, folder: str = "text") -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_text(text, encoding="utf-8")
            mlflow.log_artifact(str(path), artifact_path=folder)

    def json(self, name: str, value: dict) -> None:
        mlflow.log_dict(value, f"json/{name}")

    def checkpoint(self, path: str | Path) -> None:
        mlflow.log_artifact(str(path), artifact_path="checkpoints")


def _log_config(config: Config) -> None:
    # The complete, authoritative config that ran.
    mlflow.log_text(config_yaml(config), "config/resolved.yaml")
    mlflow.log_dict(resolve_config(config), "config/resolved.json")

    # The exact command-line deltas applied by Hydra.
    overrides = hydra_overrides()
    if overrides:
        mlflow.log_text("\n".join(overrides), "config/overrides.txt")

    # Scalar values as searchable MLflow parameters.
    params = flatten_config(resolve_config(config))
    if params:
        mlflow.log_params(params)


def _log_provenance(provenance: dict[str, Any]) -> None:
    mlflow.log_dict(provenance, "provenance/provenance.json")
    mlflow.log_text(collect_packages(), "provenance/packages.txt")

    git_status = collect_git_status()
    if git_status:
        mlflow.log_text(git_status, "provenance/git_status.txt")

    if provenance.get("git_dirty"):
        git_diff = collect_git_diff()
        if git_diff:
            mlflow.log_text(git_diff, "provenance/git_diff.patch")

    if provenance["git_commit"]:
        mlflow.set_tag("git_commit", provenance["git_commit"])
    if provenance["git_branch"]:
        mlflow.set_tag("git_branch", provenance["git_branch"])
    mlflow.set_tag("git_dirty", provenance["git_dirty"])
    mlflow.set_tag("seed", provenance["seed"])


@contextmanager
def _sigterm_raises() -> Iterator[None]:
    """Turn SIGTERM into ``Terminated`` while the run is open.

    Only in the main thread and only when no handler is installed, so an
    application's own signal handling is never replaced.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    ):
        yield
        return

    def handler(signum: int, frame: Any) -> None:
        raise Terminated(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _outcome(exc: BaseException) -> tuple[str, str]:
    """(azar.status, MLflow status) for a run that ended with ``exc``."""
    if isinstance(exc, (KeyboardInterrupt, Terminated)):
        return "killed", "KILLED"
    if isinstance(exc, SystemExit) and exc.code in (0, None):
        return "completed", "FINISHED"
    return "failed", "FAILED"


def _end_after_exception(run: Run, exc: BaseException, runtime: float) -> None:
    """Record how the run ended without ever masking the original exception."""
    status, mlflow_status = _outcome(exc)
    try:
        run.metric("runtime_seconds", runtime)
        if status != "completed":
            mlflow.log_text(traceback.format_exc(), "failure/traceback.txt")
        run.tag("azar.status", status)
    except Exception as log_exc:  # tracking unavailable: report, keep the real error
        warnings.warn(f"could not record the end of MLflow run {run.id}: {log_exc!r}", stacklevel=3)
    finally:
        try:
            mlflow.end_run(mlflow_status)
        except Exception as end_exc:
            warnings.warn(f"could not close MLflow run {run.id}: {end_exc!r}", stacklevel=3)


@contextmanager
def azar_run(
    *,
    config: Config,
    experiment_name: str = "default",
    run_name: str | None = None,
    seed: int | None = None,
    dataset: dict | None = None,
    log_system_metrics: bool = True,
) -> Iterator[Run]:
    """Open an MLflow run for one experiment and close it truthfully.

    The seed is ``seed``, else the config's integer ``seed``, else a freshly
    drawn one; it is always applied and recorded, so every run can be
    repeated. ``AZAR_EXPERIMENT_NAME`` and ``AZAR_RUN_TAGS`` (JSON), when
    set, override the experiment and add tags (used by the scheduler).
    """
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)

    resolved = resolve_config(config)
    if seed is None and isinstance(resolved.get("seed"), int):
        seed = resolved["seed"]
    if seed is None:
        seed = secrets.randbelow(2**31)
    set_seed(seed)

    experiment_name = os.getenv("AZAR_EXPERIMENT_NAME", experiment_name)
    experiment_id = prepare_experiment(uri, experiment_name)
    mlflow.set_experiment(experiment_id=experiment_id)

    injected_tags = json.loads(os.getenv("AZAR_RUN_TAGS") or "{}")

    provenance = collect_provenance()
    provenance.update({"seed": seed, "dataset": dataset})

    active_run = mlflow.start_run(
        run_name=run_name,
        log_system_metrics=log_system_metrics,
    )
    run = Run(active_run.info.run_id)
    print(f"MLflow run: {run.id} (experiment '{experiment_name}', {uri})", flush=True)

    start = time.perf_counter()
    try:
        with _sigterm_raises():
            if injected_tags:
                mlflow.set_tags(injected_tags)
            _log_config(config)
            _log_provenance(provenance)
            start = time.perf_counter()
            yield run
    except BaseException as exc:
        _end_after_exception(run, exc, time.perf_counter() - start)
        raise

    try:
        run.metric("runtime_seconds", time.perf_counter() - start)
        run.tag("azar.status", "completed")
    finally:
        mlflow.end_run("FINISHED")


def run_experiment(
    experiment: Callable[[Run, dict[str, Any]], Any],
    *,
    config: Config,
    experiment_name: str = "default",
    run_name: str | None = None,
    seed: int | None = None,
    dataset: dict | None = None,
    log_system_metrics: bool = True,
) -> Any:
    """Run ``experiment(run, resolved_config)`` inside ``azar_run``."""
    with azar_run(
        config=config,
        experiment_name=experiment_name,
        run_name=run_name,
        seed=seed,
        dataset=dataset,
        log_system_metrics=log_system_metrics,
    ) as run:
        return experiment(run, resolve_config(config))
