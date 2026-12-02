"""Reasoning agents that interpret evidence and propose experiments.

Agents only see a curated context (protocol, validation-split results, budget)
and return a structured decision. They never get tool access, cannot touch
the research repository, and never see hold-out metrics.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "interpretation": {
            "type": "string",
            "description": "What the evidence so far shows, citing run ids and numbers.",
        },
        "evidence": {
            "type": "string",
            "enum": ["supports", "refutes", "inconclusive"],
            "description": "Current status of the hypothesis on validation data.",
        },
        "decision": {"type": "string", "enum": ["continue", "stop"]},
        "stop_reason": {"type": "string"},
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "overrides": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "value": {"type": ["number", "string", "boolean"]},
                            },
                            "required": ["key", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "rationale": {"type": "string"},
                    "expected_outcome": {"type": "string"},
                },
                "required": ["overrides", "rationale", "expected_outcome"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["interpretation", "evidence", "decision", "stop_reason", "proposals"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a careful computational scientist running a pre-registered study.
Each turn you receive the research protocol, every result so far (validation split only)
and the remaining compute budget. You must:
1. Interpret the evidence honestly, citing run ids and numbers. Do not overclaim.
2. Decide whether further experiments are worth their cost.
3. If continuing, propose the next batch of experiments as Hydra overrides.

Rules:
- Stay inside the declared search space. Anything else is queued for human approval and
  will not run in this study automatically.
- Never propose changes to the evaluation split, data generation, seeds or any forbidden
  override: they are rejected as potential test-set leakage.
- Do not repeat configurations that have already been run.
- Prefer proposals that discriminate between competing explanations, not just optimise.
- Respect the per-iteration batch limit.
Respond only with the requested JSON."""


@dataclass
class AgentDecision:
    interpretation: str
    evidence: str
    decision: str
    stop_reason: str
    proposals: list[dict[str, Any]]
    cost_usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_structured(cls, data: dict[str, Any], *, cost_usd: float = 0.0, raw: dict | None = None) -> "AgentDecision":
        proposals = []
        for p in data.get("proposals") or []:
            ov = p.get("overrides")
            if isinstance(ov, list):
                ov = {item["key"]: item["value"] for item in ov}
            proposals.append({"overrides": ov or {}, "rationale": p.get("rationale", ""),
                              "expected_outcome": p.get("expected_outcome", "")})
        return cls(
            interpretation=str(data.get("interpretation", "")),
            evidence=str(data.get("evidence", "inconclusive")),
            decision=str(data.get("decision", "continue")),
            stop_reason=str(data.get("stop_reason", "")),
            proposals=proposals,
            cost_usd=cost_usd,
            raw=raw or data,
        )


class Agent(Protocol):
    name: str

    def decide(self, context: dict[str, Any], *, workdir: Path) -> AgentDecision: ...


def render_prompt(context: dict[str, Any]) -> str:
    """Human-readable prompt; also saved to the study for provenance."""
    p = context["protocol"]
    lines = [
        f"# Study: {p['name']} — iteration {context['iteration']}",
        "",
        f"**Question.** {p['question']}",
        f"**Hypothesis {p['hypothesis']['id']}.** {p['hypothesis']['statement']}",
        f"Primary metric: `{p['primary_metric']}` ({p['goal']}). "
        f"Success requires ≥{p['hypothesis']['min_relative_improvement']:.0%} relative improvement "
        f"over baseline `{p['hypothesis']['baseline']}` on the hold-out set, which is evaluated "
        "once, after the search, on the configuration with the best validation score.",
        "",
        "## Search space (autonomous changes allowed only here)",
        *[f"- `{k}`: {v}" for k, v in p["search_space"].items()],
        "",
        "## Baselines",
        *[f"- `{b['name']}`: {b['overrides']}" for b in p["baselines"]],
        "",
        "## Results so far (validation split)",
        "| run | iter | phase | overrides | status | metrics |",
        "|---|---|---|---|---|---|",
    ]
    for r in context["history"]:
        metrics = ", ".join(f"{k}={v:.6g}" for k, v in sorted(r["metrics"].items()))
        lines.append(f"| {r['proposal_id']} | {r['iteration']} | {r['phase']} | {r['overrides']} | {r['status']} | {metrics} |")
    best = context.get("best")
    lines += ["", f"Best so far: {best}" if best else "No successful search run yet."]
    if context.get("previous_interpretations"):
        lines += ["", "## Your previous interpretations"]
        lines += [f"- iteration {i['iteration']}: {i['interpretation']}" for i in context["previous_interpretations"]]
    if context.get("rejected"):
        lines += ["", "## Proposals not run (and why)"]
        lines += [f"- {r['overrides']}: {r['validation']} — {'; '.join(r['reasons'])}" for r in context["rejected"]]
    budget = context["budget"]
    lines += [
        "",
        "## Budget",
        f"- iterations: {budget['iterations_used']}/{budget['max_iterations']}",
        f"- runs: {budget['runs_used']}/{budget['max_runs']} (final evaluation reserves {budget['reserved_runs']})",
        f"- runs you may propose now: at most {budget['proposable_now']}",
        f"- stopping rules: {p['stopping']}",
        "",
        "Interpret the evidence, then decide: continue with new proposals, or stop.",
    ]
    if context["iteration"] <= budget.get("min_iterations", 0):
        lines.append(f"The protocol requires at least {budget['min_iterations']} iterations: "
                     "this iteration must propose experiments.")
    return "\n".join(lines)


class ClaudeCodeAgent:
    """Claude Code in headless mode as a pure reasoning engine (no tools)."""

    name = "claude-code"

    def __init__(self, *, model: str | None = None, max_cost_per_call_usd: float = 1.0,
                 timeout_seconds: float = 900, binary: str | None = None) -> None:
        self.model = model
        self.max_cost = max_cost_per_call_usd
        self.timeout = timeout_seconds
        self.binary = binary or os.getenv("AZAR_CLAUDE_BIN") or shutil.which("claude") or "claude"

    def command(self, max_cost: float) -> list[str]:
        # No built-in tools, and no MCP servers (--strict-mcp-config without
        # --mcp-config): the agent is a pure reasoning engine.
        cmd = [self.binary, "-p", "--output-format", "json", "--tools", "", "--strict-mcp-config",
               "--no-session-persistence", "--system-prompt", SYSTEM_PROMPT,
               "--json-schema", json.dumps(DECISION_SCHEMA), "--max-budget-usd", f"{max_cost:.2f}"]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def decide(self, context: dict[str, Any], *, workdir: Path) -> AgentDecision:
        prompt = render_prompt(context)
        remaining = context["budget"].get("agent_cost_remaining_usd")
        cap = self.max_cost if remaining is None else max(0.01, min(self.max_cost, remaining))
        proc = subprocess.run(self.command(cap), input=prompt, capture_output=True, text=True,
                              timeout=self.timeout, cwd=workdir)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"claude returned non-JSON output (rc={proc.returncode}): "
                               f"{proc.stdout[-500:]} {proc.stderr[-500:]}") from exc
        if out.get("is_error") or "structured_output" not in out:
            raise RuntimeError(f"claude failed: {out.get('subtype')} {str(out.get('result'))[:500]}")
        return AgentDecision.from_structured(out["structured_output"], cost_usd=float(out.get("total_cost_usd") or 0.0),
                                             raw={k: out.get(k) for k in ("session_id", "total_cost_usd", "num_turns",
                                                                          "duration_ms", "modelUsage", "structured_output")})


class HeuristicAgent:
    """Deterministic, offline agent: space-filling exploration followed by
    shrinking local refinement around the best validation result.

    Useful without API access, in tests, and as a baseline for agent quality.
    """

    name = "heuristic"

    def __init__(self, space: dict[str, Any], seed: int = 0) -> None:
        self.space = space  # name -> Param
        self.seed = seed

    def _sample(self, rng: np.random.Generator, center: dict[str, Any] | None, radius: float) -> dict[str, Any]:
        out = {}
        for name, p in self.space.items():
            if p.type in ("float", "int"):
                lo, hi = (math.log(p.low), math.log(p.high)) if p.log else (p.low, p.high)
                if center is None:
                    u = rng.uniform(lo, hi)
                else:
                    # baselines may sit outside the space (e.g. alpha=0): clamp first
                    c = min(max(float(center[name]), p.low), p.high)
                    c = math.log(c) if p.log else c
                    u = float(np.clip(c + rng.normal(0, radius * (hi - lo)), lo, hi))
                v = math.exp(u) if p.log else u
                out[name] = int(round(v)) if p.type == "int" else float(f"{v:.4g}")
            elif p.type == "choice":
                out[name] = p.choices[int(rng.integers(len(p.choices)))]
            else:
                out[name] = bool(rng.integers(2))
        return out

    def decide(self, context: dict[str, Any], *, workdir: Path) -> AgentDecision:
        it = context["iteration"]
        rng = np.random.default_rng(self.seed + it)
        n = context["budget"]["proposable_now"]
        best = context.get("best")
        center = None
        if best and all(k in best["overrides"] for k in self.space):
            center = best["overrides"]
        radius = 0.25 / (2 ** max(0, it - 2))
        seen = {json.dumps(r["overrides"], sort_keys=True) for r in context["history"]}
        proposals: list[dict[str, Any]] = []
        for _ in range(50 * max(1, n)):
            if len(proposals) >= n:
                break
            cand = self._sample(rng, center, radius)
            key = json.dumps(cand, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            proposals.append({"overrides": cand, "rationale": "explore" if center is None else f"refine around best (radius {radius:.3g})",
                              "expected_outcome": "lower primary metric" if center else "map the response surface"})
        summary = f"Best so far {best['metrics']} with {best['overrides']}" if best else "No search results yet."
        return AgentDecision(interpretation=summary, evidence="inconclusive", decision="continue",
                             stop_reason="", proposals=proposals)
