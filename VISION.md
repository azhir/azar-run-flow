# AzarRunFlow — Vision

## Mission

A robust, local-first research environment for modern machine-learning and
deep-learning research: the base that every future experiment is built on.

A researcher should be able to change any setting from the command line, queue
experiments on their GPUs, watch them in MLflow, and, months later, reproduce any
result from what was recorded. The base must be **trustworthy before it is
featureful**: what the tools show must be true, and nothing may be lost or silently
corrupted when runs crash, time out or are killed.

## What the base provides

- **Configuration:** Hydra (overrides, sweeps, composition).
- **Tracking and monitoring:** MLflow (metrics, params, artifacts, system metrics,
  UI), with truthful run states.
- **Scheduling:** a GPU-aware job queue with timeouts, retries and cancellation.
- **Reproducibility:** resolved config, overrides, seed, git commit and diff, and
  packages recorded for every run.

## Principles

- Use established software (Hydra, MLflow, git, uv) instead of reinventing it;
  write only the glue they lack.
- Research code stays independent: it depends only on `run_experiment`.
- Prefer fewer features that are tested and verified over many that are not.
  Every robustness guarantee has a test that reproduces the failure it prevents.
- Local-first: one workstation, no services required, all state in the project
  unless the user chooses otherwise.

## Long term (built on top of this base, not into it)

- Persistent services and private remote (mobile) monitoring over Tailscale.
- Multi-machine and cluster execution.
- Agent-driven research loops that propose, run and evaluate experiments under
  budgets and human approval (an earlier prototype is in git history).
- Automated reports and statistical comparisons across seeds.
