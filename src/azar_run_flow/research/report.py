"""Scientific report, generated only from the journal.

The report is a pure function of the journal (plus the plot), so it can be
regenerated and checked at any time with ``azar-research report``.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from .protocol import ResearchProtocol
from .safeguards import usage
from .study import RunRecord, Study, StudyState

# Reference palette (dataviz skill), light surface: categorical slots 1-2.
_SERIES_1 = "#257de0"  # experiment runs
_SERIES_2 = "#f47230"  # best-so-far
_TEXT_2 = "#666666"
_TEXT_1 = "#191919"
_GRID = "#e6e6e6"


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _git(cwd: str, *args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _plot(protocol: ResearchProtocol, state: StudyState, path: Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = protocol.primary_metric
    search = sorted((r for r in state.runs_in("search") if m in r.metrics and not r.leakage),
                    key=lambda r: (r.iteration, r.proposal_id))
    baselines = [r for r in state.runs_in("baseline") if m in r.metrics]
    if not search and not baselines:
        return False

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    xs = [r.iteration for r in search]
    ys = [r.metrics[m] for r in search]
    ax.scatter(xs, ys, s=36, color=_SERIES_1, edgecolor="white", linewidth=1.5, zorder=3, label="experiment run")

    best, bx, by = None, [], []
    for r in baselines:
        v = r.metrics[m]
        best = v if best is None or protocol.better(v, best) else best
    iters = sorted({0, *xs})
    for it in iters:
        for r in search:
            if r.iteration == it and (best is None or protocol.better(r.metrics[m], best)):
                best = r.metrics[m]
        if best is not None:
            bx.append(it)
            by.append(best)
    if bx:
        ax.step(bx, by, where="post", color=_SERIES_2, linewidth=2, zorder=2, label="best so far")

    xmax = max(iters) + 0.6
    for r in baselines:
        v = r.metrics[m]
        ax.axhline(v, color=_TEXT_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(xmax, v, f" {r.proposal_id.removeprefix('baseline-')}", va="center", ha="left",
                color=_TEXT_2, fontsize=8, clip_on=False)

    values = ys + [r.metrics[m] for r in baselines]
    if min(values) > 0 and max(values) / min(values) > 20:
        ax.set_yscale("log")
    ax.set_xlim(-0.4, xmax)
    ax.set_xticks(iters)
    ax.set_xlabel("iteration (0 = baselines)", color=_TEXT_1)
    ax.set_ylabel(f"{m} ({'lower' if protocol.goal == 'minimize' else 'higher'} is better)", color=_TEXT_1)
    ax.set_title(f"{protocol.name}: search progress on the validation split", color=_TEXT_1, fontsize=10, loc="left")
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_TEXT_2)
    ax.tick_params(colors=_TEXT_2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def _reproduce_cmd(ev: dict[str, Any]) -> str:
    argv = list(ev["argv"])
    argv = [a for a in argv if not a.startswith("hydra.run.dir=")]
    return (f"cd {shlex.quote(ev['workdir'])} && MLFLOW_TRACKING_URI=<tracking-uri> "
            + " ".join(shlex.quote(a) for a in argv))


def render(study: Study) -> tuple[str, StudyState]:
    protocol = study.protocol()
    state = study.state()
    events = study.events()
    head = study.verify()
    created = state.created or {}
    launches = {e["run_key"]: e for e in events if e["type"] == "run_launched"}
    assessment = next((e["assessment"] for e in reversed(events) if e["type"] == "hypothesis_assessed"), None)
    u = usage(state)
    b = protocol.budget
    m = protocol.primary_metric
    workdir = protocol.execution.workdir

    L: list[str] = []
    L += [f"# Study report — {protocol.name}", ""]
    L += [f"*Study* `{study.id}` · *created* {created.get('ts', '?')} · *protocol sha256* `{protocol.sha256[:16]}` · "
          f"*journal head* `{head[:16]}` ({state.events} events)", ""]

    L += ["## Question and pre-registered hypothesis", "",
          f"**Question.** {protocol.question}", "",
          f"**{protocol.hypothesis.id}.** {protocol.hypothesis.statement}", "",
          f"Decision rule (fixed before any run): the configuration with the best validation `{m}` is "
          f"evaluated once on the held-out split (`{protocol.holdout.override}={protocol.holdout.final_value}`), "
          f"together with baseline `{protocol.hypothesis.baseline}`. {protocol.hypothesis.id} is supported if "
          f"`{protocol.holdout.final_metric}` improves by at least "
          f"{protocol.hypothesis.min_relative_improvement:.0%} relative to the baseline.", ""]

    L += ["## Result", ""]
    if assessment and "test_relative_improvement" in assessment:
        a = assessment
        L += [f"**{protocol.hypothesis.id} is {a['verdict'].upper()}.** The selected configuration "
              f"`{a['selected_overrides']}` ({a['selected']}) reached {a['test_metric']} = {_fmt(a['test_selected'])} "
              f"versus {_fmt(a['test_baseline'])} for baseline `{a['baseline']}`, a relative improvement of "
              f"{a['test_relative_improvement']:.1%} (threshold {a['threshold']:.0%}).", "",
              "| | validation " + f"`{m}`" + " | hold-out " + f"`{a['test_metric']}`" + " |", "|---|---|---|",
              f"| selected ({a['selected']}) | {_fmt(a['val_selected'])} | {_fmt(a['test_selected'])} |",
              f"| baseline `{a['baseline']}` | {_fmt(a['val_baseline'])} | {_fmt(a['test_baseline'])} |",
              f"| relative improvement | {_fmt(a.get('val_relative_improvement'))} | "
              f"{_fmt(a['test_relative_improvement'])} |", "",
              "The hold-out split was evaluated exactly once, after the search had stopped; "
              "no hold-out value was available to the agent at any point.", ""]
    else:
        L += [f"Verdict: {(assessment or {}).get('verdict', 'not assessed')}.", ""]

    stopped = state.stopped or {}
    L += [f"The search stopped because: **{stopped.get('reason', 'not stopped')}**"
          + (f" — {stopped['detail'].rstrip('.')}" if stopped.get("detail") else "") + ".", ""]

    if _plot(protocol, state, study.root / "progress.png"):
        L += ["![search progress](progress.png)", "",
              f"*Each dot is one experiment run's validation `{m}`; the orange step line is the best value "
              "found so far; dashed lines are the protocol baselines.*", ""]

    L += ["## Experiments", "",
          f"| run | iter | overrides | status | {m} | other metrics | MLflow run |", "|---|---|---|---|---|---|---|"]
    for r in sorted(state.runs.values(), key=lambda r: ({"baseline": 0, "search": 1, "final": 2}[r.phase], r.iteration, r.proposal_id)):
        others = ", ".join(f"{k}={_fmt(v)}" for k, v in sorted({**r.metrics, **r.hidden_metrics}.items())
                           if k not in (m, "runtime_seconds") and not k.startswith("system/"))
        L.append(f"| {r.proposal_id} | {r.iteration} | `{r.overrides}` | {r.status} | {_fmt(r.metrics.get(m))} | "
                 f"{others} | `{(r.mlflow_run_id or '—')[:12]}` |")
    L.append("")

    L += ["## Agent reasoning by iteration", ""]
    props = state.proposals
    for d in state.agent_decisions:
        dec = d["decision"]
        L += [f"### Iteration {d['iteration']} — {d['agent']} ({dec['evidence']}, {dec['decision']})", "",
              dec["interpretation"], ""]
        if dec["decision"] == "stop" and dec.get("stop_reason"):
            L += [f"*Stop reason:* {dec['stop_reason']}", ""]
        rows = [p for p in props.values() if p["iteration"] == d["iteration"] and p["source"] == "agent"]
        if rows:
            L += ["| proposal | overrides | validation | rationale |", "|---|---|---|---|"]
            for p in rows:
                why = p["rationale"] + ("" if not p["reasons"] else f" — *{'; '.join(p['reasons'])}*")
                L.append(f"| {p['id']} | `{p['overrides']}` | {p['validation']} | {why} |")
            L.append("")

    L += ["## Safeguards", ""]
    leak = [r for r in state.runs.values() if r.leakage]
    blocked = [p for p in props.values() if p["validation"] in ("rejected", "needs_approval")]
    L += [f"- **Hold-out isolation:** every non-final run was forced to `{protocol.holdout.override}="
          f"{protocol.holdout.search_value}` and checked against what MLflow recorded; "
          f"{'NO leakage detected' if not leak else f'{len(leak)} run(s) QUARANTINED'}.",
          f"- **Protocol integrity:** pinned protocol sha256 `{protocol.sha256}`; "
          f"{sum(e['type'] == 'protocol_change_approved' for e in events)} approved change(s).",
          f"- **Proposals not run:** {len(blocked)} "
          f"({sum(p['validation'] == 'needs_approval' for p in blocked)} outside the protocol, which would need "
          f"human approval; {sum(p['validation'] == 'rejected' for p in blocked)} rejected as unsafe, malformed "
          "or duplicate).", ""]

    L += ["## Compute budget", "", "| resource | used | limit |", "|---|---|---|",
          f"| iterations (agent decisions; {sum(e['runs'] > 0 for e in state.iteration_log if e['iteration'] > 0)}"
          f" with experiments) | {u.iterations} | {b.max_iterations} |",
          f"| runs (incl. baselines and final) | {u.runs} | {b.max_runs} |",
          f"| run wall-clock seconds | {u.wall_seconds:.1f} | {b.max_wall_seconds:.0f} |",
          f"| GPU-seconds | {u.gpu_seconds:.1f} | {_fmt(b.max_gpu_seconds)} |",
          f"| agent cost (USD, as reported by Claude Code) | {u.agent_cost_usd:.2f} | {_fmt(b.max_agent_cost_usd)} |", ""]

    L += ["## Reproducibility", "",
          f"- Research code: `{workdir}` at commit `{_git(workdir, 'rev-parse', 'HEAD') or 'unknown'}`"
          f"{' (working tree dirty)' if _git(workdir, 'status', '--porcelain') else ''}.",
          f"- Framework commit: `{created.get('framework_commit', 'unknown')}`.",
          f"- Every run's resolved config, git state, packages and seed are logged in MLflow "
          "(`config/resolved.yaml`, `provenance/`).",
          "- The journal is hash-chained; verify it with `azar-research verify <study>`.",
          "- Re-running a command below repeats the confirmatory evaluation exactly as executed.", "",
          "Confirmatory runs, exactly as executed:", "", "```bash"]
    for key, ev in launches.items():
        if ev["phase"] == "final":
            L.append(f"# {ev['proposal_id']}")
            L.append(_reproduce_cmd(ev))
    L += ["```", ""]
    return "\n".join(L), state


def write_report(study: Study) -> Path:
    text, _ = render(study)
    path = study.root / "report.md"
    path.write_text(text, encoding="utf-8")
    return path
