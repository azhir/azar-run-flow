# Demonstration: Claude Code runs the synthetic study

Produced at commit `bfcee17` with

```bash
uv run azar-research run examples/synthetic_research/protocol.yaml --agent claude --prefect \
    --study-dir .azar/studies/synthetic-ridge-bfcee17
```

Claude Code (headless, no tools, no MCP servers) completed three agent iterations
(12 experiments) after two baselines; the pre-registered patience rule then stopped the
search, and the selected configuration and the linear baseline were evaluated once on
the hold-out split. Result: H1 supported (test MSE 0.134 vs 0.877, −84.7%), within
budget (16/24 runs, $0.20/$5 agent cost). See `report.md`.

Contents: `report.md` and `progress.png` (generated from the journal), `journal.jsonl`
(hash-chained record of every decision, proposal and result), `protocol.yaml` (pinned
protocol), `agent/` (each prompt sent to Claude and its raw response). The MLflow runs
and per-run logs stayed in the local, gitignored `.azar/` directory.

Checks performed:

- `uv run azar-research verify examples/synthetic_research/demo` — journal chain intact,
  pinned protocol matches.
- Re-executing the report's command for the selected configuration reproduced
  `test_mse = 0.13432509777270224` exactly.

The agent is stochastic: re-running the study may take a different path (an earlier run
used four iterations, selected degree 11 / alpha 0.03 and reached test MSE 0.143).
