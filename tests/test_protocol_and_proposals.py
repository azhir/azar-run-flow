import pytest

from azar_run_flow.research.proposal import to_hydra_overrides, validate_proposal, config_key
from azar_run_flow.research.protocol import ProtocolError, load_protocol

from conftest import SYNTHETIC


@pytest.fixture
def protocol():
    return load_protocol(SYNTHETIC / "protocol.yaml")


def test_demo_protocol_loads(protocol):
    assert protocol.primary_metric == "val_mse"
    assert protocol.hypothesis.baseline == "linear-ols"
    assert protocol.execution.workdir == str(SYNTHETIC)
    assert protocol.search_space["model.alpha"].log
    assert len(protocol.sha256) == 64


@pytest.mark.parametrize("update, message", [
    ({"metrics": {"primary": "test_mse"}}, "hidden"),
    ({"hypothesis": {"baseline": "nope"}}, "not a declared baseline"),
    ({"search_space": {"eval.split": {"type": "choice", "choices": ["val", "test"]}}}, "hold-out override"),
    ({"budget": {"max_runs": 0}}, ">= 1"),
    ({"search_space": {"model.alpha": {"type": "float", "low": 0.0, "high": 1.0, "log": True}}}, "log scale"),
])
def test_invalid_protocols_are_rejected(make_protocol, update, message):
    with pytest.raises(ProtocolError, match=message):
        load_protocol(make_protocol(**update))


def test_in_space_proposal_is_ok_and_coerced(protocol):
    v = validate_proposal(protocol, {"model.degree": "8", "model.alpha": "1e-3"})
    assert v.status == "ok"
    assert v.overrides == {"model.degree": 8, "model.alpha": 0.001}
    assert to_hydra_overrides(v.overrides) == ["model.alpha=0.001", "model.degree=8"]


@pytest.mark.parametrize("overrides, reason", [
    ({"model.degree": 30}, "outside declared range"),
    ({"model.basis": "chebyshev"}, "not in the declared search space"),
])
def test_out_of_protocol_needs_approval(protocol, overrides, reason):
    v = validate_proposal(protocol, overrides)
    assert v.status == "needs_approval"
    assert reason in " ".join(v.reasons)


@pytest.mark.parametrize("overrides, reason", [
    ({"eval.split": "test"}, "leak the hold-out"),
    ({"model.degree": 5, "eval.split": "test"}, "leak the hold-out"),
    ({"data.n_train": 1000}, "forbidden"),
    ({"seed": 3}, "forbidden"),
    ({"hydra.run.dir": "/tmp/x"}, "forbidden"),
    ({"model.alpha": "1; rm -rf /"}, "not a plain scalar"),
    ({"model.degree": 2.5}, "expected an integer"),
    ({"model.alpha": float("nan")}, "non-finite"),
    ({}, "no overrides"),
])
def test_unsafe_proposals_are_rejected(protocol, overrides, reason):
    v = validate_proposal(protocol, overrides)
    assert v.status == "rejected"
    assert reason in " ".join(v.reasons)


def test_duplicates_are_rejected(protocol):
    seen = {config_key({"model.degree": 8, "model.alpha": 0.001})}
    v = validate_proposal(protocol, {"model.alpha": 0.001, "model.degree": 8}, seen_configs=seen)
    assert v.status == "rejected" and "duplicate" in v.reasons[0]
