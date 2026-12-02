# Architecture

AzarRunFlow is deliberately small: three modules on top of Hydra and MLflow, plus a
CLI. Each decision below gives its reason; change a decision only by editing it here.

```text
src/azar_run_flow/
  runner.py      run_experiment / azar_run / Run: one experiment = one MLflow run
  config.py      Hydra/OmegaConf config -> resolved dict, YAML, flat params, overrides
  provenance.py  git commit/branch/status/diff, packages, host, command
  seed.py        seed random, NumPy, PyTorch
  tracking.py    tracking URI resolution, safe store initialisation, artifact location
  scheduler.py   file-based job queue, GPU locks, worker
  cli.py         azar submit | worker | status | logs | cancel | retry | ui
```

## Decisions

**D1. Research code depends only on `run_experiment` / `azar_run` / `Run`.** Their
API is stable and backward compatible. Two optional environment variables,
`AZAR_EXPERIMENT_NAME` and `AZAR_RUN_TAGS`, let a scheduler route and tag runs
without changes to research code. *Reason:* research repositories should never
have to change when the infrastructure does.

**D2. Hydra owns configuration; MLflow owns results.** AzarRunFlow adds no config
system and no results database of its own. It logs the resolved config, the
Hydra overrides and scalar params. *Reason:* established, well-documented tools;
nothing to migrate away from.

**D3. Runs end in a truthful state.** FINISHED/`completed`, FAILED/`failed` (with
traceback) or KILLED/`killed`. SIGTERM is turned into an exception while a run is
open, unless the application has its own handler. Errors while recording a failure
are reported as warnings and never replace the experiment's exception. Runs of a
job killed with SIGKILL are closed by the scheduler. *Reason:* a monitoring UI that
shows dead runs as RUNNING cannot be trusted.

**D4. SQLite stores are initialised under a file lock; artifacts live next to the
store.** The lock (`mlruns/.mlflow.db.lock`) serialises schema creation, which
otherwise corrupts a fresh store used by several processes. New experiments put
artifacts in `mlruns/<experiment>/` beside the database. Relative store paths are
resolved against the starting directory (Hydra's original cwd). *Reason:* a store
and its artifacts must travel together; `mlruns/` is already git-ignored in
practice, so tracking never makes a repository look dirty.

**D5. Every run is reproducible by construction.** A seed is always applied and
recorded (drawn if none is given), along with the git commit, any diff, the command,
the resolved config and installed packages. *Reason:* reproducibility cannot be
added after the fact.

**D6. Scheduling is a file-based queue on one machine, not a service.** States are
directories (`pending/ running/ done/ failed/`), and every transition is an atomic
`rename`. Job and GPU locks are `flock`s inherited by the job's process, so they are
held exactly as long as the job runs, even if the worker dies. A running job whose
lock is free is filed as `lost`, never re-run automatically. Jobs start in
submission order once their GPUs are free, and run in their own process group, so
timeouts and cancellation reach every child. *Reason:* no daemon or database to
keep alive or upgrade; crash-safe by design; easy to inspect with `ls` and `cat`.

**D7. All runtime state is under `AZAR_HOME` (queue, logs, GPU locks) and the MLflow
store.** `AZAR_HOME` defaults to `./.azar`. *Reason:* local-first; no changes outside
the project unless the user chooses a shared location.

## Known limitations (accepted)

- One machine. GPU locks are local `flock`s; for several machines, use an MLflow
  server for tracking and a cluster scheduler (e.g. SLURM via Hydra's submitit
  launcher) for jobs.
- Files that git does not track are listed in the provenance but not saved.
- GPU results are reproducible to within non-deterministic kernels unless the
  research code enables deterministic algorithms.
