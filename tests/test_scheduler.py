"""The job queue: scheduling, GPU exclusivity, timeouts, cancellation, crash recovery."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from azar_run_flow import cli, scheduler
from azar_run_flow.scheduler import Queue, work

from conftest import EXAMPLE


@pytest.fixture(autouse=True)
def short_grace(monkeypatch):
    monkeypatch.setattr(scheduler, "KILL_GRACE_SECONDS", 2.0)


def py(code: str) -> list[str]:
    return [sys.executable, "-c", textwrap.dedent(code)]


def drain(queue: Queue, slots: int = 1) -> None:
    work(queue, slots=slots, exit_when_empty=True, poll=0.1, log=lambda msg: None)


def mlflow_runs(experiment: str):
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    exp = client.get_experiment_by_name(experiment)
    return client.search_runs([exp.experiment_id]) if exp else []


def wait_for(predicate, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.1)


def test_job_runs_in_its_directory_and_environment_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SETTING", "42")
    queue = Queue()
    job = queue.submit(py("import os; print('setting', os.environ['MY_SETTING'], os.getcwd())"), cwd=tmp_path)
    monkeypatch.setenv("MY_SETTING", "changed after submit")
    drain(queue)
    state, job = queue.find(job.id)
    assert (state, job.status, job.returncode, job.attempts) == ("done", "completed", 0, 1)
    log = (queue.log_dir(job.id) / "attempt1.log").read_text()
    assert f"setting 42 {tmp_path}" in log  # the environment and directory at submit time
    assert (queue.root / "done" / f"{job.id}.json").stat().st_mode & 0o077 == 0  # env is private


def test_hydra_job_is_tracked_in_mlflow_with_its_job_id(tmp_path):
    queue = Queue()
    job = queue.submit([sys.executable, str(EXAMPLE / "train.py"), "optim.steps=20", "model.degree=4"],
                       cwd=tmp_path, gpus=1)
    drain(queue)
    _, job = queue.find(job.id)
    assert job.status == "completed", (queue.log_dir(job.id) / "attempt1.log").read_text()[-2000:]
    assert job.gpu_ids == [0]
    (run,) = mlflow_runs("hydra-example")
    assert run.data.tags["azar.job_id"] == job.id and run.data.params["model.degree"] == "4"
    assert run.info.status == "FINISHED"


def test_failures_are_retried_then_filed_as_failed():
    queue = Queue()
    job = queue.submit(py("raise SystemExit(3)"), retries=2)
    drain(queue)
    state, job = queue.find(job.id)
    assert (state, job.status, job.returncode, job.attempts) == ("failed", "failed", 3, 3)
    assert sorted(p.name for p in queue.log_dir(job.id).iterdir()) == [f"attempt{i}.log" for i in (1, 2, 3)]


def test_a_command_that_cannot_start_fails_without_retrying():
    queue = Queue()
    job = queue.submit(["/no/such/program"], retries=3)
    drain(queue)
    state, job = queue.find(job.id)
    assert (state, job.status, job.attempts) == ("failed", "failed", 1)
    assert "could not start" in job.error


def test_needing_more_gpus_than_exist_fails_the_job_not_the_worker():
    queue = Queue()
    bad = queue.submit(py("pass"), gpus=2)
    good = queue.submit(py("pass"))
    drain(queue)
    assert queue.find(bad.id)[1].status == "failed" and "only 1 are visible" in queue.find(bad.id)[1].error
    assert queue.find(good.id)[1].status == "completed"


def test_jobs_never_share_a_gpu_and_start_in_submission_order(tmp_path):
    queue = Queue()
    code = f"""
        import os, sys, time
        with open({str(tmp_path / 'events')!r}, 'a') as f:
            f.write(f"start {{sys.argv[1]}} gpu {{os.environ['CUDA_VISIBLE_DEVICES']}}\\n"); f.flush()
            time.sleep(0.5)
            f.write('end\\n')
    """
    for i in range(4):
        queue.submit(py(code) + [str(i)], gpus=1)
    cpu_job = queue.submit(py("import os; assert os.environ['CUDA_VISIBLE_DEVICES'] == ''"))
    drain(queue, slots=3)
    events = (tmp_path / "events").read_text().splitlines()
    assert events == [x for i in range(4) for x in (f"start {i} gpu 0", "end")]
    assert queue.find(cpu_job.id)[1].status == "completed"  # CPU-only jobs see no GPU


def test_timeout_kills_the_whole_process_group_and_closes_the_mlflow_run(tmp_path):
    queue = Queue()
    marker = tmp_path / "grandchild_survived"
    grandchild = f"import time; time.sleep(15); open({str(marker)!r}, 'w')"
    code = f"""
        import subprocess, sys, time
        from azar_run_flow import azar_run
        subprocess.Popen([sys.executable, '-c', {grandchild!r}])
        with azar_run(config={{}}, experiment_name='timeouts', log_system_metrics=False):
            time.sleep(120)
    """
    job = queue.submit(py(code), timeout=8)
    t0 = time.monotonic()
    drain(queue)
    _, job = queue.find(job.id)
    assert job.status == "timeout" and time.monotonic() - t0 < 30
    time.sleep(max(0.0, t0 + 20 - time.monotonic()))  # past the grandchild's 15 s
    assert not marker.exists()
    (run,) = mlflow_runs("timeouts")
    assert run.info.status == "KILLED" and run.data.tags["azar.status"] == "killed"


def test_runs_left_running_by_a_sigkilled_job_are_closed_by_the_scheduler():
    queue = Queue()
    code = """
        import signal, time, mlflow
        from azar_run_flow.tracking import prepare_experiment, tracking_uri
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # ignores SIGTERM: needs SIGKILL
        mlflow.set_tracking_uri(tracking_uri())
        mlflow.set_experiment(experiment_id=prepare_experiment(tracking_uri(), 'stubborn'))
        mlflow.start_run(tags={'azar.job_id': __import__('os').environ['AZAR_JOB_ID']})
        time.sleep(120)
    """
    job = queue.submit(py(code), timeout=8)
    drain(queue)
    assert queue.find(job.id)[1].status == "timeout"
    (run,) = mlflow_runs("stubborn")
    assert run.info.status == "KILLED"


def test_cancel_pending_and_running_jobs(tmp_path):
    queue = Queue()
    running = queue.submit(py("import time; time.sleep(120)"))
    pending = queue.submit(py("pass"))
    assert queue.cancel(pending.id) == "cancelled"
    worker = threading.Thread(target=drain, args=(queue,))
    worker.start()
    wait_for(lambda: queue.find(running.id)[0] == "running" and queue.find(running.id)[1].pid)
    assert queue.cancel(running.id[:-1]) == "cancelling"  # unique prefixes work
    worker.join(timeout=60)
    assert queue.find(running.id)[1].status == "cancelled"
    assert queue.find(pending.id)[1].status == "cancelled" and queue.find(pending.id)[1].attempts == 0
    with pytest.raises(ValueError, match="already finished"):
        queue.cancel(pending.id)


def test_find_follows_a_job_that_a_worker_moves_while_it_is_being_read(monkeypatch):
    # The race CI hit: find() lists pending/, then a worker claims the job (pending ->
    # running) before find() reads the file. Forced here on the first read.
    queue = Queue()
    job = queue.submit(py("pass"))
    read = Queue._read
    raced = []

    def claimed_first(path):
        if not raced:
            raced.append(path)
            os.rename(queue._path("pending", job.id), queue._path("running", job.id))
        return read(path)

    monkeypatch.setattr(Queue, "_read", staticmethod(claimed_first))
    assert queue.find(job.id) == ("running", job)
    assert raced == [queue._path("pending", job.id)]


def test_retry_queues_a_new_job_with_the_same_settings():
    queue = Queue()
    job = queue.submit(py("raise SystemExit(1)"), gpus=1, timeout=30, name="flaky")
    drain(queue)
    again = queue.retry(job.id)
    assert again.id != job.id and queue.find(again.id)[0] == "pending"
    assert (again.command, again.gpus, again.timeout, again.name) == (job.command, 1, 30, "flaky")


def _start_worker(tmp_path: Path) -> subprocess.Popen:
    log = open(tmp_path / "worker.log", "w")
    return subprocess.Popen([sys.executable, "-m", "azar_run_flow.cli", "worker"], stdout=log,
                            stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})


def test_a_dead_worker_never_double_books_a_gpu_and_its_job_is_filed_as_lost(tmp_path):
    queue = Queue()
    job = queue.submit(py("import time; time.sleep(6)"), gpus=1)
    worker = _start_worker(tmp_path)
    wait_for(lambda: queue.find(job.id)[0] == "running" and queue.find(job.id)[1].pid)
    worker.kill()  # SIGKILL: no clean-up at all
    worker.wait()
    # The job's process still holds its locks: it is not lost, and its GPU is not free.
    assert queue.reap() == [] and queue.find(job.id)[0] == "running"
    with pytest.raises(BlockingIOError):
        import fcntl
        with open(queue.home / "gpu-locks" / "gpu0.lock", "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    wait_for(lambda: queue.reap() != [] or queue.find(job.id)[0] != "running", timeout=30)
    state, job = queue.find(job.id)
    assert (state, job.status) == ("failed", "lost")


def test_stopping_a_worker_interrupts_its_jobs(tmp_path):
    queue = Queue()
    job = queue.submit(py("import time; time.sleep(120)"))
    worker = _start_worker(tmp_path)
    wait_for(lambda: queue.find(job.id)[1].pid is not None)
    pid = queue.find(job.id)[1].pid
    worker.send_signal(signal.SIGTERM)
    assert worker.wait(timeout=60) == 0
    state, job = queue.find(job.id)
    assert (state, job.status) == ("failed", "interrupted")
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_cli_round_trip(capsys):
    assert cli.main(["submit", "--timeout", "1m", "--name", "hello", "--", sys.executable, "-c", "print('hi there')"]) == 0
    job_id = capsys.readouterr().out.strip()
    cli.main(["status"])
    assert "hello" in capsys.readouterr().out
    cli.main(["worker", "--exit-when-empty"])
    capsys.readouterr()
    cli.main(["logs", job_id])
    assert "hi there" in capsys.readouterr().out
    cli.main(["retry", job_id])
    new_id = capsys.readouterr().out.split()[-1]
    cli.main(["cancel", new_id])
    assert "cancelled" in capsys.readouterr().out
    job = json.loads((Queue().root / "done" / f"{job_id}.json").read_text())
    assert job["timeout"] == 60 and job["status"] == "completed"
    with pytest.raises(SystemExit, match="no job"):
        cli.main(["logs", "nonexistent"])


@pytest.mark.parametrize("text,seconds", [("90", 90), ("90s", 90), ("15m", 900), ("2h", 7200), ("1.5d", 129600)])
def test_parse_duration(text, seconds):
    assert cli.parse_duration(text) == seconds
