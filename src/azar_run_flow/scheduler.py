"""A small job queue for one machine: submit commands, run them on free GPUs.

State lives in plain files under ``$AZAR_HOME`` (default ``./.azar``)::

    queue/pending/<id>.json   waiting; claimed oldest first
    queue/running/<id>.json   claimed by a worker
    queue/done/<id>.json      exited with code 0
    queue/failed/<id>.json    failed, timeout, cancelled, interrupted or lost
    queue/locks/<id>.lock     held for as long as the job's process lives
    jobs/<id>/attempt<N>.log  the job's stdout and stderr
    gpu-locks/gpu<N>.lock     held while a job uses GPU N

Robustness rules:

* Every state change is an atomic rename, so a crash at any moment leaves
  each job in exactly one directory.
* The job lock and GPU locks are inherited by the job's process: they stay
  held until it exits even if the worker dies, so a GPU is never handed out
  twice. A job in ``running/`` whose lock is free has lost its worker and is
  moved to ``failed/`` (status ``lost``); nothing is ever re-run silently.
* A job runs in its own process group; timeouts, cancellation and worker
  shutdown send SIGTERM to the whole group, then SIGKILL after a grace period.
* MLflow runs of a job that did not complete, and were left RUNNING (e.g. the
  process was SIGKILLed), are marked KILLED/FAILED afterwards.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import IO, Callable

from .tracking import DEFAULT_TRACKING_URI, sqlite_path

STATES = ("pending", "running", "done", "failed")
KILL_GRACE_SECONDS = 30.0


def azar_home() -> Path:
    """``$AZAR_HOME``, default ``./.azar``."""
    return Path(os.getenv("AZAR_HOME", ".azar")).expanduser().resolve()


@dataclass
class Job:
    id: str
    command: list[str]
    cwd: str
    env: dict[str, str]
    gpus: int = 0
    timeout: float | None = None
    retries: int = 0
    name: str | None = None
    submitted: float = 0.0
    # Filled in while running.
    status: str = "pending"  # pending|running|completed|failed|timeout|cancelled|interrupted|lost
    attempts: int = 0
    started: float | None = None
    finished: float | None = None
    returncode: int | None = None
    gpu_ids: list[int] = field(default_factory=list)
    pid: int | None = None
    worker: str | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Job":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def new_job_id() -> str:
    """Sortable in submission order: UTC time to the microsecond, plus a
    random suffix against collisions between processes."""
    now = time.time()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    return f"{stamp}-{int(now * 1e6) % 1_000_000:06d}{secrets.token_hex(1)}"


# --------------------------------------------------------------------- GPUs
def visible_gpus() -> list[int]:
    """``$AZAR_GPUS`` (e.g. ``0,1``; empty for none), else all GPUs nvidia-smi lists."""
    env = os.getenv("AZAR_GPUS")
    if env is not None:
        return [int(x) for x in env.split(",") if x.strip()]
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL, timeout=30)
    except Exception:
        return []
    return [i for i, line in enumerate(out.splitlines()) if line.startswith("GPU ")]


def acquire_gpus(
    n: int,
    lock_dir: Path,
    stop: threading.Event,
    wanted: Callable[[], bool] = lambda: True,
    poll: float = 1.0,
) -> list[tuple[int, IO]] | None:
    """Exclusively lock ``n`` GPUs, waiting until they are free.

    Returns (gpu id, open lock file) pairs; closing the files releases the
    GPUs. Returns ``None`` if ``stop`` is set, or ``wanted()`` turns false,
    while waiting.
    """
    if n <= 0:
        return []
    gpus = visible_gpus()
    if len(gpus) < n:
        raise RuntimeError(f"job needs {n} GPU(s) but only {len(gpus)} are visible")
    lock_dir.mkdir(parents=True, exist_ok=True)
    while True:
        held: list[tuple[int, IO]] = []
        for g in gpus:
            fh = open(lock_dir / f"gpu{g}.lock", "a")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            held.append((g, fh))
            if len(held) == n:
                return held
        for _, fh in held:
            fh.close()
        if stop.wait(poll) or not wanted():
            return None


# ------------------------------------------------------------------ processes
def _signal_group(pgid: int, sig: int) -> bool:
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False


def _terminate(proc: subprocess.Popen) -> None:
    """SIGTERM the job's process group, SIGKILL it after the grace period."""
    _signal_group(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(proc.pid, signal.SIGKILL)
    proc.wait()


# ---------------------------------------------------------------------- queue
class Queue:
    def __init__(self, home: Path | str | None = None) -> None:
        self.home = Path(home).resolve() if home else azar_home()
        self.root = self.home / "queue"
        for d in (*STATES, "locks"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # -- paths
    def _path(self, state: str, job_id: str) -> Path:
        return self.root / state / f"{job_id}.json"

    def _lock_path(self, job_id: str) -> Path:
        return self.root / "locks" / f"{job_id}.lock"

    def _cancel_path(self, job_id: str) -> Path:
        return self.root / "locks" / f"{job_id}.cancel"

    def log_dir(self, job_id: str) -> Path:
        return self.home / "jobs" / job_id

    # -- files
    def _write(self, state: str, job: Job) -> None:
        """Atomically (re)write a job file; private (0600): it holds the environment."""
        target = self._path(state, job.id)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{job.id}.", suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(asdict(job), fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)

    @staticmethod
    def _read(path: Path) -> Job:
        return Job.from_dict(json.loads(path.read_text()))

    def jobs(self, state: str) -> list[Job]:
        out = []
        for path in sorted((self.root / state).glob("*.json")):
            try:
                out.append(self._read(path))
            except FileNotFoundError:  # moved meanwhile
                continue
        return out

    def find(self, job_id: str) -> tuple[str, Job]:
        """State and job for an id or a unique id prefix."""
        while True:
            matches = [(s, p) for s in STATES for p in (self.root / s).glob(f"{job_id}*.json")]
            if not matches:
                raise KeyError(f"no job {job_id!r}")
            if len({p.stem for _, p in matches}) > 1:
                raise KeyError(f"{job_id!r} matches several jobs: {sorted(p.stem for _, p in matches)}")
            state, path = matches[0]
            try:
                return state, self._read(path)
            except FileNotFoundError:
                # A worker moved it between listing and reading (e.g. claimed it). Jobs
                # only move forward through STATES, so looking again finds it.
                continue

    # -- client operations
    def submit(
        self,
        command: list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        gpus: int = 0,
        timeout: float | None = None,
        retries: int = 0,
        name: str | None = None,
    ) -> Job:
        """Queue ``command``; it will run in ``cwd`` with ``env`` (default:
        the current directory and environment, as if run right now)."""
        if not command:
            raise ValueError("empty command")
        if gpus < 0 or retries < 0 or (timeout is not None and timeout <= 0):
            raise ValueError("gpus and retries must be >= 0 and timeout > 0")
        job = Job(
            id=new_job_id(),
            command=list(command),
            cwd=str(Path(cwd or os.getcwd()).resolve()),
            env=dict(os.environ if env is None else env),
            gpus=gpus,
            timeout=timeout,
            retries=retries,
            name=name,
            submitted=time.time(),
        )
        self._write("pending", job)
        return job

    def cancel(self, job_id: str) -> str:
        """Cancel a pending job, or ask the worker to stop a running one."""
        state, job = self.find(job_id)
        if state == "pending":
            try:
                os.rename(self._path("pending", job.id), self._path("failed", job.id))
            except FileNotFoundError:  # claimed meanwhile: it is running now
                state = "running"
            else:
                job.status, job.finished = "cancelled", time.time()
                self._write("failed", job)
                return "cancelled"
        if state == "running":
            self._cancel_path(job.id).touch()
            return "cancelling"
        raise ValueError(f"job {job.id} has already finished ({job.status})")

    def retry(self, job_id: str) -> Job:
        """Queue a finished job again, as a new job with the same settings."""
        state, job = self.find(job_id)
        if state not in ("done", "failed"):
            raise ValueError(f"job {job.id} is {state}; only finished jobs can be retried")
        return self.submit(job.command, cwd=job.cwd, env=job.env, gpus=job.gpus,
                           timeout=job.timeout, retries=job.retries, name=job.name)

    # -- worker operations
    def _claim(self, job_id: str) -> IO | None:
        """Move a pending job to running/; returns its held lock, or ``None``
        if another worker took it or it was cancelled."""
        lock = open(self._lock_path(job_id), "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.rename(self._path("pending", job_id), self._path("running", job_id))
        except (BlockingIOError, FileNotFoundError):
            lock.close()
            return None
        return lock

    def next_job(self, stop: threading.Event) -> tuple[Job, IO, list[tuple[int, IO]]] | None:
        """Claim the oldest pending job as soon as the GPUs it needs are free.

        Jobs therefore start in submission order. Returns the job, its lock and
        its GPU locks; ``None`` when nothing is pending or ``stop`` is set.
        """
        while not stop.is_set():
            pending = sorted((self.root / "pending").glob("*.json"))
            if not pending:
                return None
            try:
                job = self._read(pending[0])
            except FileNotFoundError:  # claimed or cancelled meanwhile
                continue
            try:
                gpus = acquire_gpus(job.gpus, self.home / "gpu-locks", stop, wanted=pending[0].exists)
            except RuntimeError as exc:  # can never run on this machine
                lock = self._claim(job.id)
                if lock is not None:
                    job.status, job.error = "failed", str(exc)
                    self._finish(job, lock)
                continue
            if gpus is None:  # stopping, or the job was taken/cancelled while we waited
                continue
            lock = self._claim(job.id)
            if lock is None:
                for _, fh in gpus:
                    fh.close()
                continue
            job.status, job.started = "running", time.time()
            job.gpu_ids = [g for g, _ in gpus]
            job.worker = f"{socket.gethostname()}:{os.getpid()}"
            self._write("running", job)
            return job, lock, gpus
        return None

    def _finish(self, job: Job, lock: IO) -> None:
        job.pid = None
        job.finished = time.time()
        self._write("running", job)
        dest = "done" if job.status == "completed" else "failed"
        os.rename(self._path("running", job.id), self._path(dest, job.id))
        self._cancel_path(job.id).unlink(missing_ok=True)
        self._lock_path(job.id).unlink(missing_ok=True)
        lock.close()

    def reap(self) -> list[Job]:
        """Move running jobs whose process is gone without a worker to failed/."""
        lost = []
        for path in sorted((self.root / "running").glob("*.json")):
            with open(self._lock_path(path.stem), "a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue  # still running
                try:
                    job = self._read(path)
                except FileNotFoundError:  # finished normally meanwhile
                    self._lock_path(path.stem).unlink(missing_ok=True)
                    continue
                job.status = "lost"
                job.error = "the worker exited while this job was running; its outcome is unknown"
                _close_mlflow_runs(job, self.log_dir(job.id))
                self._finish(job, lock)
                lost.append(job)
        return lost

    def run(self, job: Job, lock: IO, gpus: list[tuple[int, IO]], stop: threading.Event) -> Job:
        """Run a job from ``next_job`` to its end; file it under done/ or failed/."""
        log_dir = self.log_dir(job.id)
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            for attempt in range(1, job.retries + 2):
                job.attempts = attempt
                self._attempt(job, lock, gpus, log_dir / f"attempt{attempt}.log", stop)
                if job.status != "failed" or job.returncode is None or stop.is_set():
                    break  # only ordinary non-zero exits are retried
        except Exception as exc:  # a scheduler problem: record it on the job
            job.status, job.error = "failed", f"scheduler error: {type(exc).__name__}: {exc}"
        finally:
            for _, fh in gpus:
                fh.close()
        if job.status != "completed":
            _close_mlflow_runs(job, log_dir)
        self._finish(job, lock)
        return job

    def _attempt(self, job: Job, lock: IO, gpus: list[tuple[int, IO]], log_path: Path,
                 stop: threading.Event) -> None:
        tags = json.loads(job.env.get("AZAR_RUN_TAGS") or "{}")
        tags.update({"azar.job_id": job.id, "azar.attempt": str(job.attempts)})
        env = {
            **job.env,
            "AZAR_JOB_ID": job.id,
            "AZAR_RUN_TAGS": json.dumps(tags),
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, job.gpu_ids)),
        }
        with open(log_path, "a") as log:
            log.write(f"# job {job.id} attempt {job.attempts} on GPUs [{env['CUDA_VISIBLE_DEVICES']}]"
                      f" at {time.strftime('%Y-%m-%d %H:%M:%S')}\n# cwd {job.cwd}\n"
                      f"$ {subprocess.list2cmdline(job.command)}\n")
            log.flush()
            try:
                proc = subprocess.Popen(
                    job.command, cwd=job.cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    # The job's process inherits the locks: they stay held while it lives.
                    pass_fds=[lock.fileno(), *(fh.fileno() for _, fh in gpus)],
                )
            except OSError as exc:
                job.status, job.returncode, job.error = "failed", None, f"could not start: {exc}"
                return
            job.pid = proc.pid
            self._write("running", job)
            try:
                job.status = self._wait(proc, job, stop)
            finally:
                if proc.poll() is None:  # unexpected error while waiting
                    _terminate(proc)
                # Leftover children (e.g. data loader workers) must not keep the GPU.
                _signal_group(proc.pid, signal.SIGKILL)
            job.returncode = proc.returncode
            job.error = None if job.status == "completed" else f"{job.status} (exit code {proc.returncode})"
            log.write(f"\n# {job.status} (exit code {proc.returncode})\n")

    def _wait(self, proc: subprocess.Popen, job: Job, stop: threading.Event) -> str:
        deadline = time.monotonic() + job.timeout if job.timeout else None
        while True:
            try:
                return "completed" if proc.wait(timeout=1.0) == 0 else "failed"
            except subprocess.TimeoutExpired:
                pass
            if stop.is_set():
                reason = "interrupted"
            elif self._cancel_path(job.id).exists():
                reason = "cancelled"
            elif deadline is not None and time.monotonic() > deadline:
                reason = "timeout"
            else:
                continue
            _terminate(proc)
            return reason


def _close_mlflow_runs(job: Job, log_dir: Path) -> None:
    """Mark the job's MLflow runs still RUNNING as KILLED (or FAILED).

    Normally the run closes itself (``azar_run`` handles SIGTERM); this covers
    SIGKILL and crashes. Best effort: problems are written to the job log.
    """
    uri = job.env.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    db = sqlite_path(uri)
    if db is not None:
        db = db if db.is_absolute() else Path(job.cwd) / db
        if not db.exists():
            return  # the job never created a store
        uri = "sqlite:///" + str(db)
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=uri)
        experiments = [e.experiment_id for e in client.search_experiments()]
        if not experiments:
            return
        runs = client.search_runs(
            experiments,
            filter_string=f"tags.`azar.job_id` = '{job.id}' and attributes.status = 'RUNNING'",
        )
        status = "FAILED" if job.status == "failed" else "KILLED"
        for run in runs:
            client.set_tag(run.info.run_id, "azar.status", "failed" if status == "FAILED" else "killed")
            client.set_terminated(run.info.run_id, status=status)
    except Exception as exc:
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "scheduler.log", "a") as fh:
            fh.write(f"could not close MLflow runs at {uri}: {exc!r}\n")


# --------------------------------------------------------------------- worker
def work(
    queue: Queue,
    *,
    slots: int = 1,
    exit_when_empty: bool = False,
    poll: float = 2.0,
    log: Callable[[str], None] = print,
) -> None:
    """Run queued jobs, ``slots`` at a time, until SIGINT/SIGTERM (or until
    the queue is empty with ``exit_when_empty``). On shutdown, running jobs
    are terminated and filed as ``interrupted``."""
    stop = threading.Event()

    def slot() -> None:
        while not stop.is_set():
            for job in queue.reap():
                log(f"lost     {job.id}  (its worker died; see `azar status`)")
            claimed = queue.next_job(stop)
            if claimed is None:
                if exit_when_empty:
                    return
                stop.wait(poll)
                continue
            job, lock, gpus = claimed
            log(f"started  {job.id}  {job.name or subprocess.list2cmdline(job.command)}")
            job = queue.run(job, lock, gpus, stop)
            log(f"{job.status:<8} {job.id}" + (f"  {job.error.splitlines()[0]}" if job.error else ""))

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        threads = [threading.Thread(target=slot, daemon=True) for _ in range(max(1, slots))]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(0.2)
            if stop.is_set():
                log("stopping: terminating running jobs ...")
                for t in threads:
                    t.join()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
