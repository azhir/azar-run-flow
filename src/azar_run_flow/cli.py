"""``azar``: schedule experiments and open the MLflow UI.

    azar submit [--gpus N] [--timeout 2h] [--retries N] [--name NAME] -- CMD ...
    azar worker [--slots N] [--gpus 0,1] [--exit-when-empty]
    azar status [--all]
    azar logs JOB [-f]
    azar cancel JOB ...
    azar retry JOB ...
    azar ui [--host 127.0.0.1] [--port 5050] [--tailscale]

Jobs and logs live under ``$AZAR_HOME`` (default ``./.azar``); use the same
``AZAR_HOME`` for ``submit`` and ``worker``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from .scheduler import STATES, Job, Queue, work
from .tracking import artifact_root, sqlite_path, tracking_uri

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> float:
    """``90``, ``90s``, ``15m``, ``2h`` or ``1d`` -> seconds."""
    text = text.strip().lower()
    try:
        if text and text[-1] in _UNITS:
            value = float(text[:-1]) * _UNITS[text[-1]]
        else:
            value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a duration: {text!r} (e.g. 90, 15m, 2h)") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("duration must be positive")
    return value


def _elapsed(job: Job) -> str:
    if job.started is None:
        return "-"
    seconds = int((job.finished or time.time()) - job.started)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def _print_jobs(jobs: list[Job]) -> None:
    print(f"{'JOB':<24} {'STATUS':<11} {'GPUS':<6} {'TRY':<4} {'ELAPSED':<9} COMMAND")
    for job in jobs:
        gpus = ",".join(map(str, job.gpu_ids)) if job.gpu_ids else str(job.gpus)
        what = job.name or subprocess.list2cmdline(job.command)
        print(f"{job.id:<24} {job.status:<11} {gpus:<6} {job.attempts:<4} {_elapsed(job):<9} {what[:80]}")


def cmd_submit(args: argparse.Namespace) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        sys.exit("azar submit: give the command after --, e.g. azar submit -- python train.py lr=0.1")
    job = Queue().submit(command, gpus=args.gpus, timeout=args.timeout, retries=args.retries, name=args.name)
    print(job.id)
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    if args.gpus is not None:
        os.environ["AZAR_GPUS"] = args.gpus
    queue = Queue()
    print(f"worker: queue {queue.root}, {args.slots} slot(s); Ctrl-C to stop", flush=True)
    work(queue, slots=args.slots, exit_when_empty=args.exit_when_empty,
         log=lambda msg: print(time.strftime("%H:%M:%S"), msg, flush=True))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    queue = Queue()
    queue.reap()
    active = queue.jobs("running") + queue.jobs("pending")
    finished = sorted(queue.jobs("done") + queue.jobs("failed"), key=lambda j: j.finished or 0)
    if not args.all:
        finished = finished[-10:]
    _print_jobs(active + finished)
    counts = {s: len(list((queue.root / s).glob("*.json"))) for s in STATES}
    print("\n" + "  ".join(f"{s}: {n}" for s, n in counts.items()))
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    queue = Queue()
    _, job = queue.find(args.job)
    logs = sorted(queue.log_dir(job.id).glob("attempt*.log"), key=lambda p: int(p.stem[7:]))
    if not logs:
        print(f"job {job.id} has not started yet ({job.status})")
        return 0
    if args.follow:
        os.execvp("tail", ["tail", "-n", "+1", "-F", str(logs[-1])])
    sys.stdout.write(logs[-1].read_text(errors="replace"))
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    queue = Queue()
    for job_id in args.jobs:
        print(job_id, queue.cancel(job_id))
    return 0


def cmd_retry(args: argparse.Namespace) -> int:
    queue = Queue()
    for job_id in args.jobs:
        print(job_id, "->", queue.retry(job_id).id)
    return 0


def tailscale_names() -> tuple[str, list[str]] | None:
    """This machine's Tailscale IPv4 address and the names other devices reach
    it by (MagicDNS short name, full name, address); ``None`` if Tailscale is
    not installed or not running."""
    try:
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True,
                             text=True, timeout=10, check=True).stdout
        status = json.loads(out)
        if status.get("BackendState") != "Running":
            return None
        me = status["Self"]
        ip = next(a for a in me["TailscaleIPs"] if "." in a)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, StopIteration):
        return None
    fqdn = (me.get("DNSName") or "").rstrip(".")
    return ip, ([fqdn.split(".")[0], fqdn] if fqdn else []) + [ip]


def cmd_ui(args: argparse.Namespace) -> int:
    uri = tracking_uri()
    host, shown = args.host, args.host
    if args.tailscale:
        found = tailscale_names()
        if found is None:
            sys.exit("azar ui: --tailscale needs Tailscale up on this machine (see `tailscale status`)")
        host, names = found
        shown = names[0]
        # MLflow answers only to host names it knows (DNS-rebinding protection) and
        # refuses the UI's own requests from other origins: allow this machine's names.
        os.environ["MLFLOW_SERVER_ALLOWED_HOSTS"] = ",".join(f"{n}:{args.port}" for n in names)
        os.environ["MLFLOW_SERVER_CORS_ALLOWED_ORIGINS"] = ",".join(f"http://{n}:{args.port}" for n in names)
    argv = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri,
            "--host", host, "--port", str(args.port)]
    db = sqlite_path(uri)
    if db is not None:
        if not db.exists():
            sys.exit(f"azar ui: no tracking store at {db} (set MLFLOW_TRACKING_URI or run from your project)")
        argv += ["--artifacts-destination", str(artifact_root(db))]
    print(f"MLflow UI for {uri} at http://{shown}:{args.port}", flush=True)
    if args.tailscale:
        print("Reachable from every device on your Tailscale network; the UI has no login.", flush=True)
    os.execv(sys.executable, argv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="azar", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("submit", help="queue a command")
    p.add_argument("--gpus", type=int, default=0, help="GPUs the job needs (default 0)")
    p.add_argument("--timeout", type=parse_duration, help="kill the job after this long (e.g. 2h)")
    p.add_argument("--retries", type=int, default=0, help="re-run after a non-zero exit (default 0)")
    p.add_argument("--name", help="label shown by `azar status`")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- command and its arguments")
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("worker", help="run queued jobs")
    p.add_argument("--slots", type=int, default=1, help="jobs to run at the same time (default 1)")
    p.add_argument("--gpus", help="GPU ids this worker may use, e.g. 0,1 (default: all)")
    p.add_argument("--exit-when-empty", action="store_true", help="stop when no job is pending")
    p.set_defaults(func=cmd_worker)

    p = sub.add_parser("status", help="list jobs")
    p.add_argument("--all", action="store_true", help="show all finished jobs, not just the last 10")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("logs", help="print a job's output")
    p.add_argument("job")
    p.add_argument("-f", "--follow", action="store_true")
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("cancel", help="cancel pending or running jobs")
    p.add_argument("jobs", nargs="+")
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("retry", help="queue finished jobs again")
    p.add_argument("jobs", nargs="+")
    p.set_defaults(func=cmd_retry)

    p = sub.add_parser("ui", help="open the MLflow UI on the tracking store")
    p.add_argument("--host", default="127.0.0.1")
    # Not MLflow's 5000: on macOS that port belongs to the AirPlay Receiver, so a
    # port forwarded to a Mac (VS Code Remote-SSH, ssh -L) cannot use it.
    p.add_argument("--port", type=int, default=5050)
    p.add_argument("--tailscale", action="store_true",
                   help="serve on this machine's Tailscale address, for your other devices (no login!)")
    p.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError) as exc:
        sys.exit(f"azar {args.cmd}: {exc.args[0] if exc.args else exc}")


if __name__ == "__main__":
    sys.exit(main())
