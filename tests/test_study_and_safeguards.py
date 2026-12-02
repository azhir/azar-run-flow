import json

import pytest

from azar_run_flow.research.protocol import load_protocol
from azar_run_flow.research.safeguards import launchable_runs, leakage_findings, split_metrics, usage
from azar_run_flow.research.study import JournalCorrupted, ProtocolChanged, Study


def _launch(study, key, phase="search", reserved=240.0, gpus=1):
    study.append("run_launched", run_key=key, proposal_id=key, phase=phase, iteration=1, overrides={},
                  full_overrides={}, config_key=key, reserved_seconds=reserved, gpus_per_run=gpus)


def test_journal_hash_chain_detects_tampering(tmp_path, make_protocol):
    study = Study.create(tmp_path / "s", load_protocol(make_protocol()))
    study.append("note", text="a")
    study.append("note", text="b")
    head = study.verify()
    assert len(head) == 64
    lines = study.journal_path.read_text().splitlines()
    ev = json.loads(lines[1])
    ev["text"] = "tampered"
    lines[1] = json.dumps(ev, sort_keys=True)
    study.journal_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(JournalCorrupted):
        study.verify()


def test_protocol_change_requires_approval(tmp_path, make_protocol):
    path = make_protocol()
    study = Study.create(tmp_path / "s", load_protocol(path))
    study.check_protocol(path)  # unchanged: fine
    path.write_text(path.read_text().replace("max_iterations: 5", "max_iterations: 50"))
    with pytest.raises(ProtocolChanged):
        study.check_protocol(path)
    study.check_protocol(path, accept_change=True)
    assert study.protocol().budget.max_iterations == 50
    assert any(e["type"] == "protocol_change_approved" for e in study.events())
    study.check_protocol(None)  # pinned copy consistent with journal


def test_budget_reserves_worst_case_and_final_runs(tmp_path, make_protocol):
    p = load_protocol(make_protocol(budget={"max_runs": 6, "max_wall_seconds": 1000, "run_timeout_seconds": 100},
                                    execution={"retries": 1}))
    study = Study.create(tmp_path / "s", p)
    # reservation per run = 100 * (1 + 1 retry) = 200s -> 5 runs by wall, minus 2 reserved for final.
    assert launchable_runs(p, study.state(), reserve_runs=2) == (3, "max_wall_seconds")
    _launch(study, "a", reserved=200)
    _launch(study, "b", reserved=200)
    # unfinished runs are charged in full
    assert usage(study.state()).wall_seconds == 400
    assert launchable_runs(p, study.state(), reserve_runs=2) == (1, "max_wall_seconds")
    study.append("run_finished", run_key="a", status="completed", wall_seconds=3.0, attempts=1)
    st = study.state()
    assert usage(st).wall_seconds == 203.0 and usage(st).gpu_seconds == 203.0
    # (1000 - 203) // 200 = 3 by wall, minus 2 reserved; max_runs allows 6 - 2 - 2 = 2
    assert launchable_runs(p, st, reserve_runs=2) == (1, "max_wall_seconds")


def test_leakage_detection_and_metric_hiding(make_protocol):
    p = load_protocol(make_protocol())
    visible, hidden = split_metrics(p, {"val_mse": 1.0, "test_mse": 2.0})
    assert visible == {"val_mse": 1.0} and hidden == {"test_mse": 2.0}
    assert leakage_findings(p, "search", {"eval.split": "val"}, {"val_mse": 1.0}) == []
    assert leakage_findings(p, "search", {"eval.split": "test"}, {"val_mse": 1.0})
    assert leakage_findings(p, "search", {"eval.split": "val"}, {"test_mse": 1.0})
    assert leakage_findings(p, "final", {"eval.split": "test"}, {"test_mse": 1.0}) == []


def test_out_of_protocol_proposals_are_listed_as_blocked(tmp_path, make_protocol):
    study = Study.create(tmp_path / "s", load_protocol(make_protocol()))
    study.append("proposal", iteration=1, validation="needs_approval", reasons=["x"],
                 proposal={"id": "i01-p0", "iteration": 1, "overrides": {"model.degree": 40}, "source": "agent",
                           "rationale": "", "expected_outcome": ""})
    assert [p["id"] for p in study.state().blocked_proposals()] == ["i01-p0"]
