"""Scientific safeguards: compute budgets and hold-out (test-set) protection.

Budget enforcement is conservative: a run is launched only if the budget
would still hold even if every launched run used its full timeout (and all
retries). Unfinished runs (e.g. after a crash) are charged their full
reservation. Budgets therefore cannot be exceeded by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .protocol import ResearchProtocol
from .study import StudyState


@dataclass
class BudgetUsage:
    runs: int
    wall_seconds: float
    gpu_seconds: float
    agent_cost_usd: float
    iterations: int

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def reservation_seconds(protocol: ResearchProtocol) -> float:
    return protocol.budget.run_timeout_seconds * (1 + protocol.execution.retries)


def usage(state: StudyState) -> BudgetUsage:
    wall = gpu = 0.0
    for r in state.runs.values():
        seconds = r.wall_seconds if r.finished else r.reserved_seconds
        wall += seconds
        gpu += seconds * r.gpus_per_run
    return BudgetUsage(
        runs=len(state.runs),
        wall_seconds=wall,
        gpu_seconds=gpu,
        agent_cost_usd=state.agent_cost_usd,
        iterations=state.iterations_completed,
    )


def launchable_runs(protocol: ResearchProtocol, state: StudyState, *, reserve_runs: int = 0) -> tuple[int, str]:
    """How many more runs may start now, keeping ``reserve_runs`` in hand
    (for the final confirmatory evaluation). Returns (n, binding_limit)."""
    b = protocol.budget
    u = usage(state)
    per_run = reservation_seconds(protocol)
    limits = {
        "max_runs": b.max_runs - u.runs - reserve_runs,
        "max_wall_seconds": int((b.max_wall_seconds - u.wall_seconds) // per_run) - reserve_runs,
    }
    gpus = protocol.execution.gpus_per_run
    if b.max_gpu_seconds is not None and gpus > 0:
        limits["max_gpu_seconds"] = int((b.max_gpu_seconds - u.gpu_seconds) // (per_run * gpus)) - reserve_runs
    name, n = min(limits.items(), key=lambda kv: kv[1])
    return max(0, n), name


def is_hidden(protocol: ResearchProtocol, metric: str) -> bool:
    return any(metric.startswith(p) for p in protocol.holdout.hidden_metric_prefixes)


def split_metrics(protocol: ResearchProtocol, metrics: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    visible = {k: v for k, v in metrics.items() if not is_hidden(protocol, k)}
    hidden = {k: v for k, v in metrics.items() if is_hidden(protocol, k)}
    return visible, hidden


def leakage_findings(protocol: ResearchProtocol, phase: str, params: dict[str, str], metrics: dict[str, float]) -> list[str]:
    """Verify, from what MLflow actually recorded, that a non-final run did
    not evaluate on the hold-out split."""
    if phase == "final":
        return []
    findings = []
    h = protocol.holdout
    logged = params.get(h.override)
    if logged is not None and str(logged) != h.search_value:
        findings.append(f"run logged {h.override}={logged!r}, expected {h.search_value!r}")
    hidden = sorted(k for k in metrics if is_hidden(protocol, k))
    if hidden:
        findings.append(f"run logged hold-out metrics {hidden}")
    return findings
