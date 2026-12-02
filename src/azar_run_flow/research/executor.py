"""Execute one experiment in an independent research repository.

The contract with the research code is deliberately small:

* it is a command (typically a Hydra app) run in its own working directory;
* configuration is passed as Hydra overrides on the command line;
* it logs to MLflow (e.g. via ``azar_run_flow.run_experiment``), honouring
  ``MLFLOW_TRACKING_URI``, ``AZAR_EXPERIMENT_NAME`` and ``AZAR_RUN_TAGS``.

GPUs are assigned with exclusive file locks, so allocation is respected
across concurrent studies, Prefect workers and processes on this machine.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from .paths import azar_home
from .proposal import to_hydra_overrides


@dataclass
class RunSpec:
    run_key: str
    study_id: str
    proposal_id: str
    phase: str
    iteration: int
    overrides: dict[str, Any]
    command: list[str]
    workdir: str
    tracking_uri: str
    timeout_seconds: float
    log_dir: str
    hydra: bool = True
    gpus: int = 0
    retries: int = 0
    experiment_name: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)

    def argv(self) -> list[str]:
        cmd = [sys.executable if c == "{python}" else c for c in self.command]
        args = to_hydra_overrides(self.overrides)
        if self.hydra:
            args.append(f"hydra.run.dir={Path(self.log_dir) / 'hydra'}")
        return cmd + args


@dataclass
class RunResult:
    run_key: str
    status: str  # completed | failed | timeout | crashed
    wall_seconds: float
    attempts: int
    returncode: int | None = None
    gpu_ids: list[int] = field(default_factory=list)
    mlflow_run_id: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BatchExecutor = Callable[[list[RunSpec], int], list[RunResult]]


# ----------------------------------------------------------------- GPUs
def visible_gpus() -> list[int]:
    env = os.getenv("AZAR_GPUS")
    if env is not None:
        return [int(x) for x in env.split(",") if x.strip()]
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL, timeout=10)
    except Exception:
        return []
    return [i for i, line in enumerate(out.splitlines()) if line.startswith("GPU ")]


def _lock_dir() -> Path:
    env = os.getenv("AZAR_GPU_LOCK_DIR")
    d = Path(env).expanduser() if env else azar_home() / "gpu-locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def allocate_gpus(n: int, *, wait_seconds: float = 24 * 3600, poll: float = 0.5) -> Iterator[list[int]]:
    """Hold ``n`` GPUs exclusively for the duration of the block."""
    if n <= 0:
        yield []
        return
    gpus = visible_gpus()
    if len(gpus) < n:
        raise RuntimeError(f"requested {n} GPU(s) but only {len(gpus)} visible")
    deadline = time.monotonic() + wait_seconds
    while True:
        with ExitStack() as stack:
            held: list[int] = []
            for g in gpus:
                fh = stack.enter_context(open(_lock_dir() / f"gpu{g}.lock", "w"))
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue  # busy; its file handle closes with the stack
                held.append(g)
                if len(held) == n:
                    break
            if len(held) == n:
                yield held
                return
        if time.monotonic() > deadline:
            raise TimeoutError(f"no {n} free GPU(s) within {wait_seconds}s")
        time.sleep(poll)


# ------------------------------------------------------------- subprocess
def _terminate(proc: subprocess.Popen) -> None:
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def find_mlflow_run(tracking_uri: str, run_key: str) -> str | None:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    exps = [e.experiment_id for e in client.search_experiments()]
    if not exps:
        return None
    runs = client.search_runs(
        exps, filter_string=f"tags.`azar.run_key` = '{run_key}'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    return runs[0].info.run_id if runs else None


def _mark_killed(tracking_uri: str, run_id: str) -> None:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_tag(run_id, "azar.status", "timeout")
    client.set_terminated(run_id, status="KILLED")


def execute_run(spec: RunSpec) -> RunResult:
    """Run one experiment with GPU allocation, timeout and retries.

    Never raises for experiment failures: the outcome is in the result.
    """
    log_dir = Path(spec.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "spec.json").write_text(json.dumps(asdict(spec), indent=2, default=str))

    if spec.experiment_name:
        ensure_experiment(spec.tracking_uri, spec.experiment_name)
    total = 0.0
    result = RunResult(spec.run_key, "failed", 0.0, 0)
    for attempt in range(1, spec.retries + 2):
        with allocate_gpus(spec.gpus) as gpu_ids:
            env = {
                **os.environ,
                **spec.env,
                "MLFLOW_TRACKING_URI": spec.tracking_uri,
                "AZAR_RUN_TAGS": json.dumps({**spec.tags, "azar.run_key": spec.run_key, "azar.attempt": str(attempt)}),
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
                "MLFLOW_DISABLE_AGENT_HINT": "1",
            }
            if spec.experiment_name:
                env["AZAR_EXPERIMENT_NAME"] = spec.experiment_name
            argv = spec.argv()
            with open(log_dir / f"attempt{attempt}.log", "w") as log:
                log.write("$ " + " ".join(argv) + "\n")
                log.flush()
                start = time.monotonic()
                try:
                    proc = subprocess.Popen(argv, cwd=spec.workdir, env=env, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as exc:
                    return RunResult(spec.run_key, "crashed", total, attempt, error=str(exc))
                try:
                    rc = proc.wait(timeout=spec.timeout_seconds)
                    status = "completed" if rc == 0 else "failed"
                except subprocess.TimeoutExpired:
                    _terminate(proc)
                    rc, status = None, "timeout"
                elapsed = time.monotonic() - start
        total += elapsed
        run_id = find_mlflow_run(spec.tracking_uri, spec.run_key)
        if status == "timeout" and run_id:
            _mark_killed(spec.tracking_uri, run_id)
        error = None
        if status != "completed":
            tail = (log_dir / f"attempt{attempt}.log").read_text(errors="replace")[-2000:]
            error = f"{status} (returncode={rc})\n{tail}"
        result = RunResult(spec.run_key, status, total, attempt, rc, gpu_ids, run_id, error)
        # Timeouts are not retried: a retry would almost surely time out too.
        if status in ("completed", "timeout"):
            break
    return result


def init_tracking_store(tracking_uri: str) -> None:
    """Create/migrate the tracking store once, before runs start concurrently
    (concurrent first use of a fresh SQLite store races on schema migration)."""
    from mlflow.tracking import MlflowClient

    MlflowClient(tracking_uri=tracking_uri).search_experiments(max_results=1)


def ensure_experiment(tracking_uri: str, name: str) -> None:
    """Create the experiment up front. With a local SQLite store, artifacts go
    next to the database; otherwise MLflow would default to ``./mlruns`` inside
    the research repository the run executes in."""
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    if client.get_experiment_by_name(name) is not None:
        return
    location = None
    if tracking_uri.startswith("sqlite:///"):
        location = (Path(tracking_uri[len("sqlite:///"):]).parent / "mlartifacts" / name).as_uri()
    try:
        client.create_experiment(name, artifact_location=location)
    except MlflowException:
        if client.get_experiment_by_name(name) is None:  # not a concurrent creation
            raise


def crashed(spec: RunSpec, error: str) -> RunResult:
    """Result for a run whose outcome is unknown; charged its full reservation."""
    return RunResult(spec.run_key, "crashed", spec.timeout_seconds * (spec.retries + 1), 0, error=error)


def fetch_run(tracking_uri: str, run_id: str) -> dict[str, Any]:
    from mlflow.tracking import MlflowClient

    run = MlflowClient(tracking_uri=tracking_uri).get_run(run_id)
    return {"metrics": dict(run.data.metrics), "params": dict(run.data.params), "tags": dict(run.data.tags),
            "status": run.info.status}


def local_batch_executor(specs: list[RunSpec], max_concurrent: int) -> list[RunResult]:
    """Default executor: run a batch in parallel threads (no Prefect)."""
    from concurrent.futures import ThreadPoolExecutor

    for uri in {s.tracking_uri for s in specs}:
        init_tracking_store(uri)
    with ThreadPoolExecutor(max_workers=max(1, max_concurrent)) as pool:
        futures = [pool.submit(execute_run, s) for s in specs]
        out = []
        for spec, fut in zip(specs, futures):
            try:
                out.append(fut.result())
            except Exception as exc:  # executor bug or GPU allocation failure
                out.append(crashed(spec, repr(exc)))
        return out
