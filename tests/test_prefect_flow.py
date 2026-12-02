"""The study loop as a Prefect flow, against a temporary local Prefect API."""

import pytest

prefect = pytest.importorskip("prefect")

from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from azar_run_flow.research.study import Study  # noqa: E402

pytestmark = pytest.mark.slow


def test_study_runs_as_prefect_flow(make_protocol, tmp_path):
    from azar_run_flow.research.flows import research_study_flow

    path = make_protocol(budget={"max_iterations": 1, "max_runs_per_iteration": 2},
                         stopping={"patience": None}, execution={"gpus_per_run": 1, "max_concurrent": 2})
    with prefect_test_harness():
        summary = research_study_flow(protocol_path=str(path), study_dir=str(tmp_path / "study"),
                                      agent="heuristic")
    st = Study(tmp_path / "study").state()
    assert summary["stopped"] == "max_iterations"
    assert [r.phase for r in st.runs.values()].count("search") == 2
    assert all(r.status == "completed" for r in st.runs.values())
    assert summary["assessment"]["verdict"] in ("supported", "not supported")
