# CLAUDE.md — working rules for this repository

These rules are set by the repository owner and apply to every Claude Code session.

## Environment restrictions (mandatory)

- Do **not** modify the base environment, the system Python, global packages,
  existing Conda environments or system configuration.
- Do **not** use `sudo`.
- Do **not** install Python packages globally (no `pip install` outside `.venv`,
  no `uv pip install --system`, no `conda install`, no `make conda-env`).
- Do **not** modify `.bashrc`, `.profile` or global `PATH` settings.
- Use **uv** to manage an isolated **Python 3.12** environment inside this
  repository (`.python-version` pins 3.12; the venv is `.venv/`).
- Install all project dependencies into the project's `.venv` only.
- Use `pyproject.toml` and `uv.lock` for reproducible dependency management
  (`uv lock`, `uv sync --locked --extra dev`). Commit `uv.lock`.
- Run Python through the isolated environment: `uv run python ...`,
  `uv run pytest`, `uv run azar ...`.
- **Ask for explicit approval before making any change outside this repository**,
  except uv-managed Python installations and uv caches. This includes systemd
  units, files under `$HOME` (e.g. `~/.azar`, `~/.prefect`, `~/.config`),
  Tailscale configuration and anything requiring elevated rights.

## Where runtime state goes

All runtime state stays inside the repository, under `.azar/` (gitignored):
MLflow store (`.azar/mlflow.db`, artifacts in `.azar/mlruns/`, via `make`), job
queue and logs (`.azar/queue/`, `.azar/jobs/`), GPU locks (`.azar/gpu-locks/`) and
pytest temp files (`.azar/pytest/`). `AZAR_HOME` defaults to `./.azar`.

## Development practice

- Work in small milestones, each with explicit acceptance criteria; run real tests,
  inspect real outputs, fix failures before moving on, commit each verified milestone
  separately (feature branch, not `main`).
- Do not introduce speculative features; prefer correctness, simplicity and
  reliability. Long-term ideas go to `ROADMAP.md`, not into code.
- Never suppress errors or claim success without execution evidence.
- Preserve existing functionality and backward compatibility of `azar_run_flow`
  (`run_experiment`, `azar_run`, `Run`).

## Useful commands

```bash
uv sync --locked --extra dev        # create/refresh .venv from uv.lock
uv run pytest -q                    # all tests
uv run pytest -q -m "not slow"      # skip the MLflow-server test
make example && make ui             # run the example, browse it in MLflow
```

See `VISION.md`, `ARCHITECTURE.md` and `ROADMAP.md`.
