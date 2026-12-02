"""Agents: Claude Code adapter (with a fake binary) and the heuristic agent."""

import json
import stat
import sys

from azar_run_flow.research.agents import DECISION_SCHEMA, ClaudeCodeAgent, HeuristicAgent
from azar_run_flow.research.protocol import load_protocol


def _context(n=3):
    return {"iteration": 2, "protocol": {"name": "x", "question": "q",
            "hypothesis": {"id": "H1", "statement": "s", "baseline": "b", "min_relative_improvement": 0.5},
            "primary_metric": "val_mse", "goal": "minimize", "search_space": {}, "baselines": [], "stopping": {}},
            "history": [], "best": None, "budget": {"iterations_used": 1, "max_iterations": 5, "runs_used": 2,
            "max_runs": 10, "reserved_runs": 2, "proposable_now": n, "agent_cost_remaining_usd": 0.5}}


def test_claude_code_agent_invocation_and_parsing(tmp_path, monkeypatch):
    """Uses a fake `claude` binary: checks flags and structured-output parsing."""
    record = tmp_path / "argv.json"
    fake = tmp_path / "claude"
    fake.write_text(f"""#!{sys.executable}
import json, sys
json.dump({{"argv": sys.argv[1:], "stdin": sys.stdin.read()}}, open({str(record)!r}, "w"))
print(json.dumps({{"type": "result", "is_error": False, "total_cost_usd": 0.12, "structured_output": {{
    "interpretation": "deg 8 best", "evidence": "supports", "decision": "continue", "stop_reason": "",
    "proposals": [{{"overrides": [{{"key": "model.degree", "value": 9}}, {{"key": "model.alpha", "value": 0.01}}],
                    "rationale": "r", "expected_outcome": "e"}}]}}}}))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    agent = ClaudeCodeAgent(binary=str(fake), model="claude-sonnet-5-5", max_cost_per_call_usd=2.0)
    d = agent.decide(_context(), workdir=tmp_path)
    assert d.proposals == [{"overrides": {"model.degree": 9, "model.alpha": 0.01}, "rationale": "r", "expected_outcome": "e"}]
    assert d.cost_usd == 0.12 and d.evidence == "supports"
    sent = json.loads(record.read_text())
    argv = sent["argv"]
    assert argv[argv.index("--tools") + 1] == ""                       # no built-in tools
    assert "--strict-mcp-config" in argv and "--mcp-config" not in argv  # no MCP servers
    assert json.loads(argv[argv.index("--json-schema") + 1]) == DECISION_SCHEMA
    assert argv[argv.index("--max-budget-usd") + 1] == "0.50"          # capped by remaining study budget
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert "Study: x" in sent["stdin"]


def test_heuristic_agent_stays_in_space(make_protocol, tmp_path):
    from azar_run_flow.research.proposal import validate_proposal

    p = load_protocol(make_protocol())
    d = HeuristicAgent(p.search_space).decide(_context(4), workdir=tmp_path)
    assert len(d.proposals) == 4
    assert all(validate_proposal(p, x["overrides"]).status == "ok" for x in d.proposals)


def test_heuristic_agent_refines_around_out_of_space_baseline(make_protocol, tmp_path):
    from azar_run_flow.research.proposal import validate_proposal

    p = load_protocol(make_protocol())
    ctx = _context(3)
    ctx["best"] = {"proposal_id": "baseline-linear-ols", "overrides": {"model.degree": 1, "model.alpha": 0.0},
                   "metrics": {"val_mse": 0.9}}
    d = HeuristicAgent(p.search_space).decide(ctx, workdir=tmp_path)
    assert len(d.proposals) == 3
    assert all(validate_proposal(p, x["overrides"]).status == "ok" for x in d.proposals)
