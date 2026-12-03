# Roadmap

Milestones are completed in order. Each has acceptance criteria that are met with
execution evidence (real tests, inspected outputs) before it is committed.

## Done

- **M1 Environment.** uv-managed Python 3.12 in `.venv/`, `uv.lock` committed,
  runtime state in `.azar/`, rules in `CLAUDE.md`.
- **M2 Tracking core tested.** `run_experiment`, `azar_run`, `Run`, config
  resolution, provenance, seeding and failure handling covered by tests.
- **M3 Simplified to a robust base.** The autonomous research loop (agents,
  protocols, journal, reports, Prefect) was removed; it remains in git history at
  commit `0a9f996` (branch `autonomous-research-loop`). Hardening, each with a test:
  locked store initialisation (fixes store corruption under concurrent first use),
  artifacts next to the store, truthful run states on SIGTERM/Ctrl-C, tracking errors
  never mask experiment errors, every run seeded and recorded, GPU system metrics.
- **M4 Scheduling.** File-based GPU job queue and `azar` CLI: submission order,
  exclusive GPUs, timeouts, retries, cancellation, crash recovery (`lost` jobs),
  closing MLflow runs of killed jobs; verified on the workstation's GPU.

## Later (not started; only when a real need appears)

- Persistent services: an MLflow server and an `azar worker` as user services, with
  private remote access over Tailscale. Requires owner approval (systemd units,
  Tailscale configuration are outside the repository).
- `azar reproduce RUN_ID`: check out the recorded commit and diff in a worktree,
  re-run with the recorded overrides and compare metrics.
- Optionally save small untracked source files with the provenance.
- Multi-machine execution (cluster scheduler or remote workers).
- Agent-driven research on top of this base (see the history above).
