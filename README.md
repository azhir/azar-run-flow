# AzarRunFlow

A small, robust base for machine-learning research: **Hydra** for configs,
**MLflow** for tracking and monitoring, and a GPU-aware **job queue** for
scheduling. It records everything needed to reproduce a run, and guarantees that
what MLflow shows is true, even when runs crash, time out or are killed.

```text
your research repo:  train.py (Hydra app)  ──run_experiment──►  MLflow store  ◄── azar ui
                            ▲                                       (sqlite file or server)
                     azar submit ─► queue ─► azar worker (GPU locks, timeouts, retries, logs)
```

## Install

```bash
pip install azar-run-flow        # or: uv add azar-run-flow
```

Python 3.10 or newer, on Linux or macOS. This gives you the library
(`run_experiment`, `azar_run`, `Run`) and the `azar` command (job queue and UI).

**Use it in your project**

1. Choose where the project's runs live, once per project (in your shell, `.envrc` or
   job script); otherwise they go to `./mlflow.db` and `./.azar` of the directory you
   start in:
   ```bash
   export MLFLOW_TRACKING_URI=sqlite:///$HOME/research/myproject/runs/mlflow.db
   export AZAR_HOME=$HOME/research/myproject/runs/azar   # job queue and logs
   ```
2. Wrap your training code in `run_experiment` (next section).
3. Watch the runs: `azar ui` (or `azar ui --tailscale` from another device, see
   [Monitor](#monitor)); queue long runs with `azar submit` ([Schedule](#schedule)).

New here? The [quickstart notebook](https://github.com/azhir/azar-run-flow/blob/main/examples/quickstart.ipynb) walks through it
in a few minutes: two MLP variants trained, compared and watched live in the MLflow UI.

## Track an experiment

```python
import hydra
from omegaconf import DictConfig
from azar_run_flow import run_experiment

def experiment(run, cfg: dict):
    for step in range(cfg["steps"]):
        loss = ...
        run.metric("loss", loss, step=step)
    run.figure("curve.png", fig)          # also: run.array, run.json, run.text,
    run.checkpoint("model.pt")            #       run.artifact, run.tag, run.metrics
    return {"loss": loss}

@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    run_experiment(experiment, config=cfg, experiment_name=cfg.experiment_name)

if __name__ == "__main__":
    main()
```

```bash
python train.py                                  # defaults
python train.py model.depth=8 optim.lr=3e-4      # override anything
python train.py -m optim.lr=1e-3,3e-4 seed=0,1   # sweep: one MLflow run per combination
```

A complete example is in [examples/hydra_app/](https://github.com/azhir/azar-run-flow/blob/main/examples/hydra_app/).
`azar_run(config=...)` is the context-manager form when you don't want a function.

### What every run records

| Where in MLflow | What |
| --- | --- |
| params | every scalar config value (`model.depth`, `optim.lr`, …), searchable |
| `config/resolved.yaml`, `config/overrides.txt` | the full resolved config and the exact Hydra overrides |
| tags `git_commit`, `git_branch`, `git_dirty` | code version |
| `provenance/git_diff.patch`, `git_status.txt` | uncommitted changes, when the tree is dirty |
| `provenance/provenance.json`, `packages.txt` | command line, seed, host, Python, every installed package |
| tag `seed` | the seed applied to `random`, NumPy and PyTorch: `seed=` argument, else the config's `seed`, else freshly drawn |
| metric `runtime_seconds`, `system/*` | duration; CPU, memory and GPU utilisation/memory/power over time |
| tag `azar.status` + run status | `completed`/FINISHED, `failed`/FAILED (with `failure/traceback.txt`) or `killed`/KILLED |

## Monitor

```bash
uv run azar ui                    # MLflow UI on ./mlflow.db at http://127.0.0.1:5050
uv run azar ui --tailscale        # the same, for your other devices: http://<machine>:5050
```

**Opening the UI when the code runs on another machine** (a GPU server, VS Code Remote-SSH):

- **Tailscale** (simplest, when the machines are on the same tailnet): start it with
  `azar ui --tailscale` (or `make ui-tailscale`) and open the printed address, e.g.
  `http://gpubox:5050`, from your laptop or phone. The UI has no login, so every
  device on your tailnet can view and delete runs: use this on a tailnet you trust.
- **VS Code Remote-SSH**: start `azar ui`, open the **Ports** panel, and open the
  *Forwarded Address* of port 5050 (usually `localhost:5050`).

Opening the machine's own address without `--tailscale` fails: the UI then listens
only on 127.0.0.1, and MLflow refuses unknown host names (HTTP 403). The default port
is 5050, not MLflow's 5000, because macOS uses port 5000 for the AirPlay Receiver.

Runs go to `$MLFLOW_TRACKING_URI`, default `sqlite:///mlflow.db` in the directory
you start from. Set it once per project (e.g. in your shell or `.envrc`) so every
run lands in the same store:

```bash
export MLFLOW_TRACKING_URI=sqlite:///$HOME/research/myproject/mlflow.db
```

A SQLite store handles one workstation well, including parallel jobs. To watch runs
from another machine, run an MLflow server on the store and point
`MLFLOW_TRACKING_URI` at it (`http://host:5000`); nothing else changes.

## Schedule

```bash
azar submit --gpus 1 --timeout 12h -- python train.py model.depth=8   # prints a job id
azar submit --gpus 1 --retries 2 --name big -- python train.py model.depth=16
for lr in 1e-3 3e-4 1e-4; do azar submit --gpus 1 -- python train.py optim.lr=$lr; done

azar worker --slots 2            # runs jobs, 2 at a time; Ctrl-C stops it (jobs -> interrupted)
azar status                      # pending, running and recent jobs
azar logs JOB -f                 # follow a job's output (any unique id prefix works)
azar cancel JOB                  # pending: removed; running: SIGTERM, then SIGKILL after 30 s
azar retry JOB                   # queue a finished job again
```

- A job runs exactly as if you had run it at submit time: same directory, same
  environment variables. `CUDA_VISIBLE_DEVICES` is set to the GPUs it was given
  (empty for `--gpus 0`).
- Jobs start in submission order as soon as the GPUs they need are free. A GPU is
  never given to two jobs, across workers and even after a worker crashes.
- Each job's MLflow runs carry the tag `azar.job_id`. Its output is in
  `$AZAR_HOME/jobs/<id>/attempt<N>.log`.
- The queue lives in `$AZAR_HOME` (default `./.azar`). Use the same `AZAR_HOME` for
  `submit` and `worker`; for one queue across projects, `export AZAR_HOME=~/azar`.
- `azar worker --gpus 0,1` restricts a worker to some GPUs. To keep a worker running
  after you log out, start it in `tmux` (or as a service).

## Reproduce a run

Everything needed is attached to the run in MLflow:

```bash
git checkout <git_commit tag>
git apply provenance/git_diff.patch       # only if git_dirty is True
uv sync --locked                          # the environment, if uv.lock is committed
python train.py $(cat config/overrides.txt)
```

The seed comes back with the config (or pass the recorded `seed` tag as
`seed=<value>`). On the same machine and software this reproduces CPU results
exactly; GPU kernels can differ slightly between runs unless you also enable
`torch.use_deterministic_algorithms(True)`. Untracked files are listed in
`git_status.txt` but not saved, so commit new source files before important runs.

## Robustness guarantees

Each is covered by a test in `tests/`:

- Parallel processes can start using a fresh SQLite store at the same time; without
  the initialisation lock, plain MLflow corrupts the database.
- A run never stays RUNNING after it ends: Ctrl-C and SIGTERM (timeouts, `kill`,
  cluster schedulers) close it as KILLED, and the scheduler closes runs of jobs that
  were SIGKILLed or died.
- A tracking error while recording a failure never hides the experiment's own error.
- Artifacts always live next to their SQLite store (`mlruns/`), not in whatever
  directory a run started in; `hydra.job.chdir=true` does not create a second store.
- Queue state changes are atomic renames; a crashed worker's job is filed as `lost`
  and never silently re-run; timeouts and cancellation kill the job's whole process
  group, including data-loader workers.

## Development

To work on azar-run-flow itself:

```bash
git clone https://github.com/azhir/azar-run-flow && cd azar-run-flow
uv sync --locked --extra dev     # isolated Python 3.12 env in .venv (see CLAUDE.md)
make test                        # uv run pytest -q, about 2 minutes
make example                     # run the example into ./.azar/mlflow.db
make ui                          # browse it
```

To use a local checkout from another project while changing it:
`pip install -e path/to/azar-run-flow` (or `uv add --editable path/to/azar-run-flow`).
The quickstart notebook needs `uv sync --locked --extra dev --extra notebook`.

**Releasing.** Bump `version` in `pyproject.toml`, merge to `main`, then
`git tag vX.Y.Z && git push origin vX.Y.Z`. The GitHub workflow tests, builds and
publishes the release to PyPI.

Design: [ARCHITECTURE.md](https://github.com/azhir/azar-run-flow/blob/main/ARCHITECTURE.md). Plans: [ROADMAP.md](https://github.com/azhir/azar-run-flow/blob/main/ROADMAP.md).
