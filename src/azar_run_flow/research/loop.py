"""The autonomous experimental loop.

    baselines → [ agent interprets & proposes → validate → execute →
                  retrieve MLflow results → check leakage/budget/stopping ]*
              → single confirmatory hold-out evaluation → hypothesis verdict → report

Every step is journaled before and after it happens, so the loop is
resumable: re-running it on the same study continues where it stopped.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from .agents import Agent, AgentDecision, render_prompt
from .executor import BatchExecutor, RunSpec, fetch_run, find_mlflow_run, local_batch_executor
from .proposal import config_key, validate_proposal
from .protocol import ResearchProtocol
from .safeguards import launchable_runs, leakage_findings, reservation_seconds, split_metrics, usage
from .paths import azar_home
from .study import RunRecord, Study, StudyState

MAX_AGENT_ERRORS = 3
MAX_EMPTY_ITERATIONS = 2


def default_tracking_uri() -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    home = azar_home()
    home.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{home / 'mlflow.db'}"


class ResearchLoop:
    def __init__(
        self,
        study: Study,
        agent: Agent,
        *,
        executor: BatchExecutor = local_batch_executor,
        tracking_uri: str | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.study = study
        self.agent = agent
        self.executor = executor
        self.tracking_uri = tracking_uri or default_tracking_uri()
        self.log = log
        self.protocol: ResearchProtocol = study.protocol()
        self.experiment_name = self.protocol.execution.experiment_name or self.protocol.name

    # ------------------------------------------------------------- helpers
    def _final_runs_needed(self) -> int:
        return 2  # selected configuration + hypothesis baseline

    def primary(self, rec: RunRecord) -> float | None:
        return rec.metrics.get(self.protocol.primary_metric)

    def best(self, state: StudyState, *, upto_iteration: int | None = None) -> RunRecord | None:
        best = None
        for r in sorted(state.runs_in("baseline", "search"), key=lambda r: (r.iteration, r.proposal_id)):
            if r.status != "completed" or r.leakage or self.primary(r) is None:
                continue
            if upto_iteration is not None and r.iteration > upto_iteration:
                continue
            if best is None or self.protocol.better(self.primary(r), self.primary(best)):
                best = r
        return best

    def _spec(self, proposal_id: str, phase: str, iteration: int, overrides: dict[str, Any]) -> RunSpec:
        p = self.protocol
        h = p.holdout
        full = {**p.fixed_overrides, **overrides,
                h.override: h.final_value if phase == "final" else h.search_value}
        run_key = f"{self.study.id}/{proposal_id}/{phase}"
        return RunSpec(
            run_key=run_key, study_id=self.study.id, proposal_id=proposal_id, phase=phase, iteration=iteration,
            overrides=full, command=list(p.execution.command), workdir=p.execution.workdir,
            tracking_uri=self.tracking_uri, timeout_seconds=p.budget.run_timeout_seconds,
            log_dir=str(self.study.root / "logs" / f"{proposal_id}-{phase}"), hydra=p.execution.hydra,
            gpus=p.execution.gpus_per_run, retries=p.execution.retries, experiment_name=self.experiment_name,
            env=dict(p.execution.env),
            tags={"azar.study_id": self.study.id, "azar.proposal_id": proposal_id, "azar.phase": phase,
                  "azar.iteration": str(iteration), "azar.protocol_sha256": p.sha256,
                  "azar.hypothesis": p.hypothesis.id},
        )

    def _record_result(self, spec: RunSpec, status: str, wall: float, attempts: int,
                       run_id: str | None, error: str | None) -> RunRecord:
        metrics: dict[str, float] = {}
        params: dict[str, str] = {}
        if run_id:
            info = fetch_run(self.tracking_uri, run_id)
            metrics, params = info["metrics"], info["params"]
        visible, hidden = split_metrics(self.protocol, metrics)
        findings = leakage_findings(self.protocol, spec.phase, params, metrics)
        if findings:
            status = "quarantined"
            from mlflow.tracking import MlflowClient
            MlflowClient(tracking_uri=self.tracking_uri).set_tag(run_id, "azar.leakage", "; ".join(findings))
        self.study.append("run_finished", run_key=spec.run_key, status=status, wall_seconds=round(wall, 3),
                          attempts=attempts, mlflow_run_id=run_id, metrics=visible, hidden_metrics=hidden,
                          leakage=findings, error=error)
        return self.study.state().runs[spec.run_key]

    def _launch(self, items: list[tuple[str, str, int, dict[str, Any]]]) -> list[RunRecord]:
        """items: (proposal_id, phase, iteration, proposal_overrides)."""
        specs = []
        for pid, phase, it, ov in items:
            spec = self._spec(pid, phase, it, ov)
            self.study.append("run_launched", run_key=spec.run_key, proposal_id=pid, phase=phase, iteration=it,
                              overrides=ov, full_overrides=spec.overrides, config_key=config_key(ov),
                              reserved_seconds=reservation_seconds(self.protocol),
                              gpus_per_run=spec.gpus, argv=spec.argv(), workdir=spec.workdir)
            specs.append(spec)
        self.log(f"  launching {len(specs)} run(s): " + ", ".join(s.proposal_id for s in specs))
        results = self.executor(specs, self.protocol.execution.max_concurrent)
        records = []
        for spec, res in zip(specs, results):
            rec = self._record_result(spec, res.status, res.wall_seconds, res.attempts, res.mlflow_run_id, res.error)
            self.log(f"    {rec.proposal_id:<18} {rec.status:<11} {self.protocol.primary_metric}="
                     f"{self.primary(rec)}  ({rec.wall_seconds:.1f}s)")
            records.append(rec)
        return records

    def _recover_orphans(self) -> None:
        """Runs launched before a crash: recover from MLflow or charge in full."""
        for rec in self.study.state().runs.values():
            if rec.finished:
                continue
            spec = self._spec(rec.proposal_id, rec.phase, rec.iteration, rec.overrides)
            run_id = find_mlflow_run(self.tracking_uri, rec.run_key)
            if run_id and fetch_run(self.tracking_uri, run_id)["status"] == "FINISHED":
                runtime = fetch_run(self.tracking_uri, run_id)["metrics"].get("runtime_seconds", rec.reserved_seconds)
                self._record_result(spec, "completed", float(runtime), 1, run_id, None)
            else:
                self._record_result(spec, "lost", rec.reserved_seconds, 1, run_id, "orphaned by an interrupted loop")

    # ----------------------------------------------------------- stopping
    def stop_reason(self, state: StudyState) -> str | None:
        p = self.protocol
        if any(r.leakage for r in state.runs.values()):
            return "leakage_detected"
        if state.agent_errors >= MAX_AGENT_ERRORS:
            return "agent_errors"
        log = state.iteration_log
        if len(log) >= MAX_EMPTY_ITERATIONS and all(e["runs"] == 0 for e in log[-MAX_EMPTY_ITERATIONS:]):
            return "no_valid_proposals"
        if state.iterations_completed >= p.budget.max_iterations:
            return "max_iterations"
        if p.budget.max_agent_cost_usd is not None and state.agent_cost_usd >= p.budget.max_agent_cost_usd:
            return "agent_budget"
        n, binding = launchable_runs(p, state, reserve_runs=self._final_runs_needed())
        if n == 0:
            return f"budget:{binding}"
        if state.iterations_completed < p.stopping.min_iterations:
            return None  # discretionary stopping rules apply only after the minimum
        best = self.best(state)
        if p.stopping.target is not None and best is not None:
            v = self.primary(best)
            if (v <= p.stopping.target) if p.goal == "minimize" else (v >= p.stopping.target):
                return "target_reached"
        k = p.stopping.patience
        if k and state.iterations_completed >= k:
            now = self.best(state)
            before = self.best(state, upto_iteration=state.iterations_completed - k)
            if now is not None and before is not None:
                gain = p.relative_improvement(self.primary(now), self.primary(before))
                if gain <= p.stopping.min_relative_delta:
                    return "no_improvement"
        return None

    # ------------------------------------------------------------ context
    def context(self, state: StudyState, iteration: int, proposable: int) -> dict[str, Any]:
        p = self.protocol
        history = [
            {"proposal_id": r.proposal_id, "iteration": r.iteration,
             "phase": r.phase, "overrides": r.overrides, "status": r.status, "metrics": r.metrics}
            for r in sorted(state.runs_in("baseline", "search"), key=lambda r: (r.iteration, r.proposal_id))
        ]
        best = self.best(state)
        u = usage(state)
        rejected = [pr for pr in state.proposals.values() if pr["validation"] != "ok"]
        cost_left = None if p.budget.max_agent_cost_usd is None else p.budget.max_agent_cost_usd - u.agent_cost_usd
        return {
            "iteration": iteration,
            "protocol": p.summary(),
            "history": history,
            "best": None if best is None else {"proposal_id": best.proposal_id, "overrides": best.overrides,
                                               "metrics": best.metrics},
            "previous_interpretations": [{"iteration": d["iteration"], "interpretation": d["decision"]["interpretation"]}
                                         for d in state.agent_decisions[-5:]],
            "rejected": rejected[-10:],
            "budget": {"iterations_used": state.iterations_completed, "max_iterations": p.budget.max_iterations,
                       "runs_used": u.runs, "max_runs": p.budget.max_runs,
                       "reserved_runs": self._final_runs_needed(), "proposable_now": proposable,
                       "min_iterations": p.stopping.min_iterations,
                       "wall_seconds_used": round(u.wall_seconds, 1), "max_wall_seconds": p.budget.max_wall_seconds,
                       "agent_cost_remaining_usd": cost_left},
        }

    # ---------------------------------------------------------------- run
    def run_baselines(self) -> None:
        state = self.study.state()
        launched = {r.proposal_id for r in state.runs.values()}
        todo = [b for b in self.protocol.baselines if f"baseline-{b.name}" not in launched]
        if not todo:
            return
        n, binding = launchable_runs(self.protocol, state, reserve_runs=self._final_runs_needed())
        if n < len(todo):
            raise RuntimeError(f"budget ({binding}) cannot cover the protocol's baselines")
        self.log(f"[{self.study.id}] iteration 0: baselines")
        items = []
        for b in todo:
            pid = f"baseline-{b.name}"
            self.study.append("proposal", iteration=0, validation="ok", reasons=[],
                              proposal={"id": pid, "iteration": 0, "overrides": b.overrides, "source": "baseline",
                                        "rationale": "protocol baseline", "expected_outcome": ""})
            items.append((pid, "baseline", 0, b.overrides))
        self._launch(items)
        self.study.append("iteration_finished", iteration=0, runs=len(items), best=None)

    def iterate(self, iteration: int) -> None:
        p = self.protocol
        state = self.study.state()
        n, _ = launchable_runs(p, state, reserve_runs=self._final_runs_needed())
        n = min(n, p.budget.max_runs_per_iteration)
        self.log(f"[{self.study.id}] iteration {iteration}: up to {n} run(s)")
        batch: list[tuple[str, str, int, dict[str, Any]]] = []

        ctx = self.context(state, iteration, n - len(batch))
        agent_dir = self.study.root / "agent"
        agent_dir.mkdir(exist_ok=True)
        (agent_dir / f"iter{iteration:02d}_prompt.md").write_text(render_prompt(ctx), encoding="utf-8")
        try:
            decision: AgentDecision = self.agent.decide(ctx, workdir=agent_dir)
        except Exception as exc:
            self.study.append("agent_error", iteration=iteration, error=repr(exc)[:2000])
            self.log(f"  agent error: {exc!r}")
            if batch:
                self._launch(batch)
            self.study.append("iteration_finished", iteration=iteration, runs=len(batch), best=self._best_id())
            return
        (agent_dir / f"iter{iteration:02d}_response.json").write_text(
            json.dumps(decision.raw or decision.__dict__, indent=2, default=str), encoding="utf-8")
        self.study.append("agent_decision", iteration=iteration, agent=self.agent.name, cost_usd=decision.cost_usd,
                          decision={"interpretation": decision.interpretation, "evidence": decision.evidence,
                                    "decision": decision.decision, "stop_reason": decision.stop_reason,
                                    "proposals": decision.proposals})
        self.log(f"  agent ({self.agent.name}): {decision.evidence}; {decision.decision}; "
                 f"{len(decision.proposals)} proposal(s)")

        if decision.decision == "stop" and iteration <= p.stopping.min_iterations:
            self.study.append("agent_stop_overridden", iteration=iteration, min_iterations=p.stopping.min_iterations,
                              detail=decision.stop_reason)
            self.log(f"  agent asked to stop before the protocol minimum of {p.stopping.min_iterations} iterations")
        elif decision.decision == "stop":
            if batch:
                self._launch(batch)
            self.study.append("iteration_finished", iteration=iteration, runs=len(batch), best=self._best_id())
            self.study.append("study_stopped", reason="agent_stop", detail=decision.stop_reason)
            return

        seen = set(state.seen_configs) | {config_key(ov) for _, _, _, ov in batch}
        for j, prop in enumerate(decision.proposals):
            pid = f"i{iteration:02d}-p{j}"
            v = validate_proposal(p, prop["overrides"], seen_configs=seen)
            status = v.status
            reasons = list(v.reasons)
            if status == "ok" and len(batch) >= n:
                status, reasons = "deferred", ["per-iteration batch or budget limit reached"]
            self.study.append("proposal", iteration=iteration, validation=status, reasons=reasons,
                              proposal={"id": pid, "iteration": iteration, "overrides": v.overrides or prop["overrides"],
                                        "rationale": prop.get("rationale", ""),
                                        "expected_outcome": prop.get("expected_outcome", ""), "source": "agent"})
            if status == "ok":
                batch.append((pid, "search", iteration, v.overrides))
                seen.add(config_key(v.overrides))
            else:
                self.log(f"  {pid} {status}: {'; '.join(reasons)}")
        if batch:
            self._launch(batch)
        self.study.append("iteration_finished", iteration=iteration, runs=len(batch), best=self._best_id())

    def _best_id(self) -> str | None:
        b = self.best(self.study.state())
        return b.proposal_id if b else None

    def final_evaluation(self) -> dict[str, Any] | None:
        """Evaluate the selected configuration and the hypothesis baseline on
        the hold-out split, exactly once per study."""
        p = self.protocol
        state = self.study.state()
        if any(r.leakage for r in state.runs.values()):
            return None
        best = self.best(state)
        if best is None:
            return None
        base_pid = f"baseline-{p.hypothesis.baseline}"
        base_val = next((r for r in state.runs_in("baseline") if r.proposal_id == base_pid), None)
        if not state.runs_in("final"):
            items = [("final-selected", "final", state.iterations_completed, best.overrides)]
            items.append((f"final-{base_pid}", "final", state.iterations_completed,
                          p.baseline(p.hypothesis.baseline).overrides))
            self.study.append("final_evaluation_started", selected=best.proposal_id, baseline=base_pid,
                              selection_metric=p.primary_metric, selection_value=self.primary(best))
            self.log(f"[{self.study.id}] final hold-out evaluation of {best.proposal_id} vs {base_pid}")
            self._launch(items)
            state = self.study.state()
        finals = {r.proposal_id: r for r in state.runs_in("final")}
        sel, base = finals.get("final-selected"), finals.get(f"final-{base_pid}")
        fm = p.holdout.final_metric
        out: dict[str, Any] = {"selected": best.proposal_id, "selected_overrides": best.overrides,
                               "baseline": p.hypothesis.baseline,
                               "val_selected": self.primary(best),
                               "val_baseline": self.primary(base_val) if base_val else None}
        if sel and base and fm in sel.hidden_metrics and fm in base.hidden_metrics:
            ts, tb = sel.hidden_metrics[fm], base.hidden_metrics[fm]
            imp = p.relative_improvement(ts, tb)
            out.update(test_metric=fm, test_selected=ts, test_baseline=tb, test_relative_improvement=imp,
                       threshold=p.hypothesis.min_relative_improvement,
                       verdict="supported" if imp >= p.hypothesis.min_relative_improvement else "not supported")
        else:
            out.update(verdict="inconclusive (final evaluation incomplete)")
        if out["val_baseline"] is not None and out["val_selected"] is not None:
            out["val_relative_improvement"] = p.relative_improvement(out["val_selected"], out["val_baseline"])
        return out

    def run(self) -> dict[str, Any]:
        from .report import write_report

        self._recover_orphans()
        state = self.study.state()
        if state.stopped is None:
            self.run_baselines()
            while True:
                state = self.study.state()
                if state.stopped is not None:
                    break
                reason = self.stop_reason(state)
                if reason:
                    self.study.append("study_stopped", reason=reason, usage=usage(state).as_dict())
                    break
                self.iterate(state.iterations_completed + 1)
        state = self.study.state()
        self.log(f"[{self.study.id}] stopped: {state.stopped['reason']}")
        assessment = self.final_evaluation()
        if not any(e["type"] == "hypothesis_assessed" for e in self.study.events()):
            self.study.append("hypothesis_assessed", assessment=assessment)
        report = write_report(self.study)
        self.log(f"[{self.study.id}] report: {report}")
        return {"study_dir": str(self.study.root), "report": str(report), "stopped": state.stopped["reason"],
                "assessment": assessment, "usage": usage(self.study.state()).as_dict()}
