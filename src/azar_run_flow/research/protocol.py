"""Machine-readable research protocols.

A protocol is a YAML file that fixes, before any experiment is run, what is
being tested and under which rules: hypothesis, baselines, primary metric,
search space, compute budget, stopping criteria and hold-out policy.
Everything an agent may change is declared here; anything else requires
human approval.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ProtocolError(ValueError):
    pass


_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


@dataclass(frozen=True)
class Param:
    name: str
    type: str  # float | int | choice | bool
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple[Any, ...] | None = None

    def describe(self) -> str:
        if self.type in ("float", "int"):
            scale = ", log-scale" if self.log else ""
            return f"{self.type} in [{self.low}, {self.high}]{scale}"
        if self.type == "choice":
            return f"one of {list(self.choices or ())}"
        return "true or false"


@dataclass(frozen=True)
class Hypothesis:
    id: str
    statement: str
    baseline: str
    min_relative_improvement: float


@dataclass(frozen=True)
class Baseline:
    name: str
    overrides: dict[str, Any]


@dataclass(frozen=True)
class Budget:
    max_iterations: int
    max_runs: int
    max_runs_per_iteration: int
    run_timeout_seconds: float
    max_wall_seconds: float
    max_gpu_seconds: float | None = None
    max_agent_cost_usd: float | None = None


@dataclass(frozen=True)
class Stopping:
    target: float | None = None
    patience: int | None = None
    min_relative_delta: float = 0.0
    min_iterations: int = 0  # discretionary stops (agent, target, patience) only after this


@dataclass(frozen=True)
class Holdout:
    """How the research code selects its evaluation split.

    During search every run is forced to ``override=search_value``; only the
    final confirmatory evaluation uses ``final_value``. Metrics whose names
    start with any ``hidden_metric_prefixes`` are never shown to the agent,
    and their presence in a search run is treated as leakage.
    """

    override: str
    search_value: str
    final_value: str
    final_metric: str
    hidden_metric_prefixes: tuple[str, ...]


@dataclass(frozen=True)
class Execution:
    command: tuple[str, ...]
    workdir: str
    hydra: bool = True
    gpus_per_run: int = 0
    max_concurrent: int = 1
    retries: int = 0
    experiment_name: str | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ResearchProtocol:
    name: str
    question: str
    hypothesis: Hypothesis
    primary_metric: str
    goal: str  # minimize | maximize
    secondary_metrics: tuple[str, ...]
    baselines: tuple[Baseline, ...]
    search_space: dict[str, Param]
    fixed_overrides: dict[str, Any]
    forbidden_overrides: tuple[str, ...]
    budget: Budget
    stopping: Stopping
    holdout: Holdout
    execution: Execution
    source_path: str
    sha256: str
    raw: dict[str, Any]

    def better(self, a: float, b: float | None) -> bool:
        """True if metric value ``a`` is strictly better than ``b``."""
        if b is None:
            return True
        return a < b if self.goal == "minimize" else a > b

    def relative_improvement(self, value: float, reference: float) -> float:
        """Improvement of ``value`` over ``reference``; positive is better."""
        if reference == 0:
            return 0.0
        delta = reference - value if self.goal == "minimize" else value - reference
        return delta / abs(reference)

    def baseline(self, name: str) -> Baseline:
        for b in self.baselines:
            if b.name == name:
                return b
        raise KeyError(name)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "question": self.question,
            "hypothesis": asdict(self.hypothesis),
            "primary_metric": self.primary_metric,
            "goal": self.goal,
            "secondary_metrics": list(self.secondary_metrics),
            "baselines": [asdict(b) for b in self.baselines],
            "search_space": {k: p.describe() for k, p in self.search_space.items()},
            "budget": asdict(self.budget),
            "stopping": asdict(self.stopping),
        }


def _req(d: dict, key: str, ctx: str) -> Any:
    if key not in d:
        raise ProtocolError(f"{ctx}: missing required field '{key}'")
    return d[key]


def _param(name: str, spec: dict) -> Param:
    if not _KEY_RE.match(name):
        raise ProtocolError(f"search_space: invalid override key '{name}'")
    ptype = _req(spec, "type", f"search_space.{name}")
    if ptype in ("float", "int"):
        low, high = float(_req(spec, "low", name)), float(_req(spec, "high", name))
        if low > high:
            raise ProtocolError(f"search_space.{name}: low > high")
        log = bool(spec.get("log", False))
        if log and low <= 0:
            raise ProtocolError(f"search_space.{name}: log scale needs low > 0")
        return Param(name, ptype, low, high, log)
    if ptype == "choice":
        choices = tuple(_req(spec, "choices", name))
        if not choices:
            raise ProtocolError(f"search_space.{name}: empty choices")
        return Param(name, ptype, choices=choices)
    if ptype == "bool":
        return Param(name, ptype)
    raise ProtocolError(f"search_space.{name}: unknown type '{ptype}'")


def parse_protocol(raw: dict[str, Any], *, source_path: str, sha256: str) -> ResearchProtocol:
    ctx = "protocol"
    hyp = _req(raw, "hypothesis", ctx)
    baselines = tuple(
        Baseline(name=_req(b, "name", "baseline"), overrides=dict(b.get("overrides") or {}))
        for b in _req(raw, "baselines", ctx)
    )
    if not baselines:
        raise ProtocolError("protocol: at least one baseline is required")

    hypothesis = Hypothesis(
        id=str(_req(hyp, "id", "hypothesis")),
        statement=_req(hyp, "statement", "hypothesis"),
        baseline=_req(hyp, "baseline", "hypothesis"),
        min_relative_improvement=float(hyp.get("min_relative_improvement", 0.0)),
    )
    if hypothesis.baseline not in {b.name for b in baselines}:
        raise ProtocolError(f"hypothesis.baseline '{hypothesis.baseline}' is not a declared baseline")

    metrics = _req(raw, "metrics", ctx)
    primary = _req(metrics, "primary", "metrics")
    goal = metrics.get("goal", "minimize")
    if goal not in ("minimize", "maximize"):
        raise ProtocolError("metrics.goal must be 'minimize' or 'maximize'")

    b = _req(raw, "budget", ctx)
    budget = Budget(
        max_iterations=int(_req(b, "max_iterations", "budget")),
        max_runs=int(_req(b, "max_runs", "budget")),
        max_runs_per_iteration=int(b.get("max_runs_per_iteration", 4)),
        run_timeout_seconds=float(_req(b, "run_timeout_seconds", "budget")),
        max_wall_seconds=float(_req(b, "max_wall_seconds", "budget")),
        max_gpu_seconds=None if b.get("max_gpu_seconds") is None else float(b["max_gpu_seconds"]),
        max_agent_cost_usd=None if b.get("max_agent_cost_usd") is None else float(b["max_agent_cost_usd"]),
    )
    if min(budget.max_iterations, budget.max_runs, budget.max_runs_per_iteration) < 1:
        raise ProtocolError("budget: limits must be >= 1")

    s = raw.get("stopping") or {}
    stopping = Stopping(
        target=None if s.get("target") is None else float(s["target"]),
        patience=None if s.get("patience") is None else int(s["patience"]),
        min_relative_delta=float(s.get("min_relative_delta", 0.0)),
        min_iterations=int(s.get("min_iterations", 0)),
    )

    h = _req(raw, "holdout", ctx)
    holdout = Holdout(
        override=_req(h, "override", "holdout"),
        search_value=str(_req(h, "search_value", "holdout")),
        final_value=str(_req(h, "final_value", "holdout")),
        final_metric=str(_req(h, "final_metric", "holdout")),
        hidden_metric_prefixes=tuple(_req(h, "hidden_metric_prefixes", "holdout")),
    )
    if any(primary.startswith(p) for p in holdout.hidden_metric_prefixes):
        raise ProtocolError("metrics.primary must not be a hidden (hold-out) metric")
    if not any(holdout.final_metric.startswith(p) for p in holdout.hidden_metric_prefixes):
        raise ProtocolError("holdout.final_metric must carry a hidden prefix")

    e = _req(raw, "execution", ctx)
    command = e.get("command") or ["{python}", "run.py"]
    workdir = Path(_req(e, "workdir", "execution")).expanduser()
    if not workdir.is_absolute():
        workdir = (Path(source_path).parent / workdir).resolve()
    execution = Execution(
        command=tuple(str(c) for c in command),
        workdir=str(workdir),
        hydra=bool(e.get("hydra", True)),
        gpus_per_run=int(e.get("gpus_per_run", 0)),
        max_concurrent=int(e.get("max_concurrent", 1)),
        retries=int(e.get("retries", 0)),
        experiment_name=e.get("experiment_name"),
        env={str(k): str(v) for k, v in (e.get("env") or {}).items()},
    )

    search_space = {k: _param(k, v) for k, v in (_req(raw, "search_space", ctx) or {}).items()}
    forbidden = tuple(raw.get("forbidden_overrides") or ())
    if holdout.override in search_space:
        raise ProtocolError("the hold-out override cannot be part of the search space")

    return ResearchProtocol(
        name=_req(raw, "name", ctx),
        question=_req(raw, "question", ctx),
        hypothesis=hypothesis,
        primary_metric=primary,
        goal=goal,
        secondary_metrics=tuple(metrics.get("secondary") or ()),
        baselines=baselines,
        search_space=search_space,
        fixed_overrides=dict(raw.get("fixed_overrides") or {}),
        forbidden_overrides=forbidden,
        budget=budget,
        stopping=stopping,
        holdout=holdout,
        execution=execution,
        source_path=source_path,
        sha256=sha256,
        raw=raw,
    )


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol(path: str | Path) -> ResearchProtocol:
    path = Path(path).resolve()
    text = path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ProtocolError(f"{path}: protocol must be a YAML mapping")
    return parse_protocol(raw, source_path=str(path), sha256=hashlib.sha256(text.encode()).hexdigest())
