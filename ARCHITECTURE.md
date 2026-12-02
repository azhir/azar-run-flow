# Architecture

This document records the architectural decisions behind AzarRunFlow. Each
decision lists its reason; change a decision only by editing it here.

## Layers

```text
Research repository (independent; Hydra app + azar_run_flow tracking)
        ▲  command line + Hydra overrides          │ MLflow runs (metrics, params, tags)
        │                                          ▼
Compute plane    azar_run_flow.research.executor   (one run: GPU lock, subprocess, timeout, retries)
        ▲  RunSpec (plain data)                    │ RunResult (plain data)
        │                                          ▼
Orchestration    azar_run_flow.research.flows      (Prefect task per run, flow per study) — optional
        ▲                                          │
Control plane    azar_run_flow.research.loop       (protocol, agent, validation, budget, stopping, journal, report)
                 azar_run_flow.research.agents     (Claude Code headless | deterministic heuristic)
Tracking core    azar_run_flow (run_experiment / azar_run / Run)  — the original package, unchanged API
```

## Decisions

**D1. The tracking core stays as it was.** `run_experiment`, `azar_run` and `Run`
keep their API and behaviour. The only addition is three optional environment
variables read by `azar_run` (`AZAR_EXPERIMENT_NAME`, `AZAR_RUN_TAGS`, and the
existing `MLFLOW_TRACKING_URI`), with no effect when unset. *Reason:* backward
compatibility; research code needs no change to be driven by the loop.

**D2. Research repositories are driven only through their command line and read
back only through MLflow.** The contract is: a command run in the repo directory,
configured by Hydra overrides; metrics logged to MLflow; the evaluation split
selected by one override (e.g. `eval.split=val|test`) with split-prefixed metric
names (`val_mse`, `test_mse`). *Reason:* independence from scientific code; any
language or framework can satisfy it.

**D3. The investigation (study), not the run, is the unit.** A study is a
directory holding the pinned protocol, an append-only journal, agent prompts and
responses, run logs and the report. *Reason:* the vision's unit of work; it makes
hypotheses, decisions and evidence one auditable object.

**D4. The journal is the single source of truth.** `journal.jsonl` is append-only
and hash-chained; budget usage, iteration progress and results are derived from
it, never stored separately. *Reason:* one place to audit; resumable after a
crash; tampering is detectable (`azar-research verify`).

**D5. Control plane and compute plane communicate only through plain data**
(`RunSpec` → `RunResult`, JSON-serialisable). The loop accepts any *batch
executor* callable. *Reason:* the compute plane can later move to other machines
(Prefect workers, HPC) without changing the loop.

**D6. Prefect is the orchestrator but is optional.** With `--prefect`, every run
is a Prefect task inside a study flow (states, timeouts, UI); without it a thread
pool executes the same `execute_run`. Process-level timeouts are enforced by the
executor itself (process-group kill), because Prefect timeouts cannot kill a
child process. *Reason:* established software, but no hard dependency for tests
or simple use.

**D7. Agents are pure reasoning engines behind a one-method interface**
(`decide(context) -> AgentDecision`). Claude Code runs headless with no tools
(`--tools ""`), a JSON schema for its output and a per-call cost cap. A
deterministic heuristic agent implements the same interface. *Reason:* no vendor
lock-in; the agent cannot modify code or data; tests need no API.

**D8. Safeguards are enforced by the loop, not trusted to the agent.**
- Proposals are validated against the protocol: inside the search space → run;
  outside it → recorded as `needs_approval` and not run; touching the evaluation
  split, data, seeds or Hydra internals → rejected.
- Search runs are forced to the validation split; what MLflow actually recorded
  is checked, and a run with hold-out evidence is quarantined and stops the study.
  The hold-out split is evaluated once, after the search.
- Budgets are charged conservatively (a run costs its full timeout × retries until
  it finishes), so they cannot be exceeded; runs for the final evaluation are reserved.
- A changed protocol file stops a resumed study unless the change is explicitly
  accepted (journaled).

**D9. All runtime state lives under `AZAR_HOME`, default `./.azar`.** MLflow
SQLite store and artifacts, Prefect home, studies, GPU locks. *Reason:* local-first,
no changes outside the project directory, trivially relocatable.

**D10. GPUs are assigned by exclusive file locks** (`CUDA_VISIBLE_DEVICES`).
*Reason:* correct across threads, processes and Prefect workers on one machine
without a scheduler service.

## Known limitations (accepted for the minimal loop)

- Single machine only; no remote workers yet.
- SQLite stores; fine for one workstation, not for many concurrent writers.
- No persistent service deployment or remote (mobile) access is configured by the
  project; see `ROADMAP.md`.
