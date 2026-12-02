"""End-to-end tests: the loop drives the synthetic research repo through
real subprocesses and a real (temporary) MLflow store."""

from __future__ import annotations

import json
import os

import mlflow
import pytest

from azar_run_flow.research.agents import AgentDecision, HeuristicAgent
from azar_run_flow.research.cli import open_study
from azar_run_flow.research.executor import RunSpec, execute_run, fetch_run
from azar_run_flow.research.loop import ResearchLoop
from azar_run_flow.research.safeguards import usage

pytestmark = pytest.mark.slow


class Spy:
    """Wraps an agent and records every context it was shown."""

    name = "spy"

    def __init__(self, inner):
        self.inner, self.contexts = inner, []

    def decide(self, context, *, workdir):
        self.contexts.append(json.loads(json.dumps(context, default=str)))
        return self.inner.decide(context, workdir=workdir)


class Scripted:
    name = "scripted"

    def __init__(self, script):
        self.script = script  # iteration -> callable(context) -> AgentDecision

    def decide(self, context, *, workdir):
        return self.script[context["iteration"]](context)


def decision(*overrides, stop=False):
    return AgentDecision("scripted", "inconclusive", "stop" if stop else "continue", "enough" if stop else "",
                         [{"overrides": o, "rationale": "test", "expected_outcome": ""} for o in overrides])


def _loop(study, agent):
    return ResearchLoop(study, agent, log=lambda *_: None)


def test_full_autonomous_study(make_protocol, tmp_path):
    path = make_protocol(budget={"max_iterations": 3, "max_runs_per_iteration": 2},
                         stopping={"patience": None},
                         execution={"gpus_per_run": 1, "max_concurrent": 2})
    study = open_study(str(path), str(tmp_path / "study"))
    spy = Spy(HeuristicAgent(study.protocol().search_space))
    summary = _loop(study, spy).run()

    state = study.state()
    assert summary["stopped"] == "max_iterations"
    assert state.iterations_completed == 3 and len(spy.contexts) == 3
    phases = [r.phase for r in state.runs.values()]
    assert phases.count("baseline") == 2 and phases.count("search") == 6 and phases.count("final") == 2
    assert all(r.status == "completed" for r in state.runs.values())

    # The agent never saw hold-out values, and search runs never evaluated on test.
    assert "test_mse" not in json.dumps(spy.contexts)
    for r in state.runs.values():
        assert (r.phase == "final") == bool(r.hidden_metrics)
    launches = [e for e in study.events() if e["type"] == "run_launched"]
    for e in launches:
        assert e["full_overrides"]["eval.split"] == ("test" if e["phase"] == "final" else "val")

    a = summary["assessment"]
    assert a["verdict"] in ("supported", "not supported")
    assert a["test_selected"] > 0 and a["test_baseline"] > 0
    report = (study.root / "report.md").read_text()
    assert report.startswith("# Study report")
    assert "| iterations (agent decisions; 3 with experiments) | 3 | 3 |" in report
    # reproduction commands set the tracking URI for the experiment, not for `cd`
    assert "&& MLFLOW_TRACKING_URI=<tracking-uri> " in report
    assert (study.root / "progress.png").exists()
    assert usage(state).runs <= study.protocol().budget.max_runs
    study.verify()

    # The hold-out set is evaluated exactly once: running the loop again adds nothing.
    _loop(study, spy).run()
    assert [r.phase for r in study.state().runs.values()].count("final") == 2

    # Every run is traceable in MLflow through its study tag.
    uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(uri)
    tagged = mlflow.search_runs(search_all_experiments=True, filter_string=f"tags.`azar.study_id` = '{study.id}'")
    assert len(tagged) == 10

    # Re-executing the confirmatory runs exactly as journaled reproduces their metrics.
    p = study.protocol()
    for ev in (e for e in study.events() if e["type"] == "run_launched" and e["phase"] == "final"):
        res = execute_run(RunSpec(run_key=ev["run_key"] + "/again", study_id=study.id, proposal_id=ev["proposal_id"],
                                  phase="reproduce", iteration=0, overrides=ev["full_overrides"],
                                  command=list(p.execution.command), workdir=ev["workdir"], tracking_uri=uri,
                                  timeout_seconds=120, log_dir=str(tmp_path / "again" / ev["proposal_id"]),
                                  experiment_name=p.execution.experiment_name))
        original = state.runs[ev["run_key"]].hidden_metrics["test_mse"]
        assert fetch_run(uri, res.mlflow_run_id)["metrics"]["test_mse"] == original


def test_unsafe_and_out_of_protocol_proposals_are_never_run(make_protocol, tmp_path):
    path = make_protocol(budget={"max_iterations": 2}, stopping={"patience": None, "min_iterations": 0})
    study = open_study(str(path), str(tmp_path / "study"))
    agent = Scripted({
        1: lambda ctx: decision({"model.degree": 25, "model.alpha": 1e-3},     # outside range -> needs approval
                                {"eval.split": "test", "model.degree": 5},      # leakage -> rejected
                                {"model.degree": 5, "model.alpha": 1e-3}),      # ok
        2: lambda ctx: decision({"model.degree": 5, "model.alpha": 1e-3}),     # duplicate -> rejected
    })
    _loop(study, agent).run()
    st = study.state()
    v = {pid: p["validation"] for pid, p in st.proposals.items()}
    assert v["i01-p0"] == "needs_approval" and v["i01-p1"] == "rejected" and v["i01-p2"] == "ok"
    assert v["i02-p0"] == "rejected"
    ran = {r.proposal_id for r in st.runs.values()}
    assert "i01-p2" in ran and not {"i01-p0", "i01-p1", "i02-p0"} & ran
    # the reasons were fed back to the agent in the next iteration
    prompt = (study.root / "agent" / "iter02_prompt.md").read_text()
    assert "leak the hold-out" in prompt and "outside declared range" in prompt
    report = (study.root / "report.md").read_text()
    assert "3 (1 outside the protocol" in report


LEAKY = """
import sys
from azar_run_flow import run_experiment

def exp(run, cfg):
    run.metrics({"val_mse": 1.0, "test_mse": 0.5})   # peeks at the test set

run_experiment(exp, config={"eval": {"split": "val"}, "argv": " ".join(sys.argv[1:])},
               experiment_name="leaky", log_system_metrics=False)
"""


def test_leakage_is_detected_and_quarantined(make_protocol, tmp_path):
    repo = tmp_path / "leaky_repo"
    repo.mkdir()
    (repo / "run.py").write_text(LEAKY)
    path = make_protocol(execution={"workdir": str(repo), "hydra": False, "gpus_per_run": 0})
    study = open_study(str(path), str(tmp_path / "study"))
    summary = _loop(study, HeuristicAgent(study.protocol().search_space)).run()
    assert summary["stopped"] == "leakage_detected"
    assert summary["assessment"] is None  # no confirmatory evaluation on a compromised study
    st = study.state()
    assert all(r.status == "quarantined" for r in st.runs.values())
    assert all("test_mse" not in r.metrics for r in st.runs.values())
    assert "QUARANTINED" in (study.root / "report.md").read_text()


def test_resume_after_crash_charges_orphaned_runs(make_protocol, tmp_path):
    path = make_protocol(budget={"max_iterations": 2, "max_runs_per_iteration": 1},
                         stopping={"patience": None}, execution={"gpus_per_run": 0})
    study = open_study(str(path), str(tmp_path / "study"))

    class Crash:
        name = "crash"

        def decide(self, context, *, workdir):
            raise KeyboardInterrupt  # process killed mid-iteration

    with pytest.raises(KeyboardInterrupt):
        _loop(study, Crash()).run()
    # a run that was launched when the process died
    study.append("run_launched", run_key=f"{study.id}/i01-px/search", proposal_id="i01-px", phase="search",
                 iteration=1, overrides={"model.degree": 4}, full_overrides={}, config_key="x",
                 reserved_seconds=240.0, gpus_per_run=0)

    resumed = open_study(str(path), str(tmp_path / "study"))
    summary = _loop(resumed, HeuristicAgent(resumed.protocol().search_space)).run()
    st = resumed.state()
    assert st.runs[f"{study.id}/i01-px/search"].status == "lost"
    assert st.runs[f"{study.id}/i01-px/search"].wall_seconds == 240.0  # charged in full
    assert summary["stopped"] == "max_iterations" and summary["assessment"]["verdict"]
    assert sum(r.phase == "baseline" for r in st.runs.values()) == 2  # baselines not re-run
    resumed.verify()


def test_agent_stop_respects_minimum_and_final_evaluation_still_runs(make_protocol, tmp_path):
    path = make_protocol(execution={"gpus_per_run": 0}, stopping={"min_iterations": 1})
    study = open_study(str(path), str(tmp_path / "study"))
    agent = Scripted({1: lambda c: decision({"model.degree": 7, "model.alpha": 1e-2}, stop=True),  # too early
                      2: lambda c: decision(stop=True)})
    summary = _loop(study, agent).run()
    assert summary["stopped"] == "agent_stop"
    assert [e["iteration"] for e in study.events() if e["type"] == "agent_stop_overridden"] == [1]
    assert "i01-p0" in {r.proposal_id for r in study.state().runs.values()}
    assert summary["assessment"]["selected"] in ("i01-p0", "baseline-cubic-ols", "baseline-linear-ols")
    assert summary["assessment"]["verdict"] in ("supported", "not supported")
