# Roadmap

Milestones are completed in order. Each has acceptance criteria that must be met
with execution evidence (real tests, inspected outputs) before it is committed.

## M1 — Isolated, reproducible environment

- [x] uv-managed Python 3.12 venv in `.venv/` (`.python-version`).
- [x] `uv.lock` committed; `uv lock --check` and `uv sync --locked --extra dev` succeed.
- [x] `uv pip check` reports no dependency conflicts.
- [x] `.azar/` (all runtime state) gitignored; pytest temp files go to `.azar/pytest`.
- [x] Restrictions recorded in `CLAUDE.md`.

## M2 — Existing AzarRunFlow functionality verified

- [x] Tests for the original core (`run_experiment`, `azar_run`, `Run`, config
      resolution/flattening, provenance, seeding, failure handling) pass —
      verified in a clean worktree against the unmodified core.
- [x] `examples/basic.py` runs and its run is readable from MLflow.

## M3 — MLflow validated independently

- [x] A real `mlflow server` on a SQLite store inside the repo accepts runs over
      HTTP, serves metrics/params/tags back and proxies artifacts.

## M4 — Prefect validated independently

- [x] A flow runs against a real local Prefect server (state recorded via API).
- [x] Task retries, task timeouts and failure states behave as expected.

## M5 — Prefect integrated with AzarRunFlow

- [x] A research repo run (synthetic Hydra app) executes as a Prefect task, with GPU
      lock, timeout and retries, and its MLflow run is found via injected tags.
- [x] Failures and timeouts become results, not crashed flows.
- [x] Protocol parsing and proposal validation tested.
- [x] `AZAR_HOME` (default `./.azar`) holds runtime state; GPU locks under it.
- [x] Fresh SQLite tracking store initialised once before concurrent runs (fixes a
      schema-migration race); runs with unknown outcome charged their full reservation.

## M6 — Minimal agent-driven experimental loop

- [x] Loop: baselines → agent proposals → validation → Prefect execution → MLflow
      evidence → budget/stopping/leakage checks → single hold-out evaluation → report.
- [x] Hash-chained journal; resume after interruption.
- [x] End-to-end tests with a deterministic agent; Claude Code adapter tested with a
      fake binary.
- [x] Demonstration: Claude Code completes ≥3 iterations on the synthetic study within
      budget; report and journal committed (`examples/synthetic_research/demo/`).

## Later (not started; do not implement before M6 is complete)

- Persistent services (MLflow/Prefect servers, Prefect deployment for studies) and
  private mobile access over Tailscale — require owner approval (changes outside
  the repository: systemd units, Tailscale configuration).
- Human approval workflow for out-of-protocol proposals (approve/reject, then run);
  today they are recorded as `needs_approval` and never run.
- `reproduce` command (re-execute confirmatory runs and compare metrics).
- Remote compute plane: Prefect workers on other workstations / HPC / cloud.
- Additional agent providers; multi-agent review of conclusions.
- Statistical comparisons (multiple seeds, confidence intervals) in reports.
- Docker image refresh (current Dockerfile targets Python 3.11 and is untested here;
  Docker is not installed on this workstation).
