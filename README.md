# AzarRunFlow

Lightweight experiment tracking and reproducibility for research code.

```text
Research project
    ↓
Hydra / optional hydra-zen
    ↓
AzarRunFlow
    ↓
MLflow
```

## Key commands

Build:

```bash
make build
```

Run tests:

```bash
make test
```

Run the smoke test:

```bash
make smoke
```

Open a Docker shell:

```bash
make shell
```

Start MLflow:

```bash
make mlflow
```

Then open:

http://localhost:5001

Clean local Docker/MLflow state:

```bash
make clean
```

> `make clean` deletes local MLflow runs and artifacts.

## Experiment workflow

Experiment YAMLs live in the research project:

```text
eigenfun/
├── experiments/
│   └── run.py
└── configs/
    ├── config.yaml
    ├── dataset/
    ├── solver/
    └── loss/
```

Run the default Hydra experiment:

```bash
python experiments/run.py
```

Override values:

```bash
python experiments/run.py \
    dataset=fastmri \
    loss.alpha=0.3 \
    seed=7
```

Run a sweep:

```bash
python experiments/run.py -m \
    loss.alpha=0.1,0.2,0.3 \
    seed=1,2,3
```

## What gets logged

AzarRunFlow records:

- resolved configuration
- Git commit, branch, and dirty state
- Git diff when dirty
- package/environment snapshot
- seed
- runtime
- metrics
- figures, arrays, checkpoints, and other artifacts
- failure tracebacks

For important runs, preferably commit first:

```bash
git status
git add .
git commit -m "Prepare experiment"
```

Inspect runs in MLflow:

http://localhost:5001

The main reproducibility artifact is:

```text
config/resolved.yaml
```
---

## Local environment (uv)

Development uses an isolated uv-managed Python 3.12 environment in `.venv/`
(see `CLAUDE.md`). Runtime state (MLflow store, Prefect home, studies) lives in
`./.azar/`, which is gitignored.

```bash
uv sync --locked --extra dev    # or: make venv
uv run pytest -q                # all tests (~3 min); make test-fast skips end-to-end ones
```

## Autonomous research loop (optional)

`azar_run_flow.research` runs a small loop in which an AI agent proposes, runs and
evaluates experiments under a pre-registered protocol. Nothing above changes, and
research repositories need no code from it. Design: `ARCHITECTURE.md`; plans: `ROADMAP.md`.

```text
protocol.yaml ─► baselines ─► ┌─ agent interprets results, proposes runs (Claude Code, no tools)
                              │  validate against the protocol (out-of-protocol → not run)
                              │  execute (Prefect task · GPU lock · timeout · retries)
                              │  read metrics from MLflow ─► leakage + budget checks
                              └─ stopping rules ─┐
                                                 ▼
                       one hold-out evaluation ─► hypothesis verdict ─► report.md
```

**Contract with a research repository:** a command (normally a Hydra app) run in its
own directory and configured by Hydra overrides; metrics logged to MLflow (e.g. with
`run_experiment`); the evaluation split selected by one override (`eval.split=val|test`)
with split-prefixed metric names (`val_mse`, `test_mse`). See `examples/synthetic_research/`.

**Protocol** (`examples/synthetic_research/protocol.yaml`): question, hypothesis with
baseline and success threshold, primary metric, baselines, the search space (the only
thing the agent may change), forbidden overrides, hold-out policy, compute budget and
stopping criteria. It is pinned (sha256) when a study starts.

```bash
uv run azar-research run PROTOCOL --agent claude --prefect   # make demo
uv run azar-research run PROTOCOL --agent heuristic          # offline, deterministic
uv run azar-research run PROTOCOL --study-dir DIR            # resume an interrupted study
uv run azar-research status DIR
uv run azar-research verify DIR                              # journal hash chain + protocol
uv run azar-research report DIR                              # regenerate report.md
```

A study directory (`.azar/studies/<name>-<time>/`) holds the pinned protocol, the
hash-chained `journal.jsonl`, the agent's prompts and responses, run logs, `report.md`
and `progress.png`.

**Safeguards enforced by the loop:**

- *Hold-out isolation:* search runs are forced to the validation split and checked
  against what MLflow recorded; a run with hold-out evidence is quarantined and stops
  the study; the agent never sees hold-out metrics; the hold-out split is evaluated
  once, after the search.
- *Budgets:* iterations, runs, run wall-clock seconds, GPU-seconds and agent cost;
  runs are charged their full timeout until they finish, so limits cannot be exceeded.
- *Approval boundary:* proposals outside the search space are recorded as needing
  approval and not run; changes to data, seeds, the evaluation split or Hydra internals
  are rejected; a changed protocol needs `--accept-protocol-change` (journaled).
- *Provenance:* every prompt, decision, proposal, validation, launch and result is
  journaled; every run keeps AzarRunFlow's provenance in MLflow and is tagged with
  study, proposal, phase and protocol hash.

To browse results: `uv run mlflow ui --backend-store-uri sqlite:///.azar/mlflow.db`.
