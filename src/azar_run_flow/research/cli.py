"""``azar-research`` command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

from .agents import ClaudeCodeAgent, HeuristicAgent
from .paths import azar_home
from .protocol import ResearchProtocol, load_protocol
from .safeguards import usage
from .study import Study, new_study_dir


def _framework_commit() -> dict[str, Any]:
    from .report import _git

    here = str(Path(__file__).resolve().parent)
    return {"framework_commit": _git(here, "rev-parse", "HEAD"),
            "framework_dirty": bool(_git(here, "status", "--porcelain")),
            "hostname": socket.gethostname()}


def open_study(protocol_path: str | None, study_dir: str | None, *, accept_protocol_change: bool = False) -> Study:
    """Resume ``study_dir`` if it exists, otherwise create a new study."""
    if study_dir and Study(study_dir).exists():
        study = Study(study_dir)
        study.check_protocol(protocol_path, accept_change=accept_protocol_change)
        return study
    if not protocol_path:
        raise SystemExit("a protocol is required to start a new study")
    protocol = load_protocol(protocol_path)
    return Study.create(study_dir or new_study_dir(protocol), protocol, extra=_framework_commit())


def make_agent(name: str, protocol: ResearchProtocol, *, model: str | None = None):
    if name == "claude":
        return ClaudeCodeAgent(model=model)
    if name == "heuristic":
        return HeuristicAgent(protocol.search_space)
    raise SystemExit(f"unknown agent '{name}' (claude | heuristic)")


def cmd_run(a: argparse.Namespace) -> int:
    if a.prefect:
        from .flows import research_study_flow

        summary = research_study_flow(protocol_path=str(Path(a.protocol).resolve()),
                                      study_dir=a.study_dir, agent=a.agent, model=a.model,
                                      tracking_uri=a.tracking_uri, accept_protocol_change=a.accept_protocol_change)
    else:
        from .loop import ResearchLoop

        study = open_study(a.protocol, a.study_dir, accept_protocol_change=a.accept_protocol_change)
        summary = ResearchLoop(study, make_agent(a.agent, study.protocol(), model=a.model),
                               tracking_uri=a.tracking_uri).run()
    print(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    study = Study(a.study)
    st = study.state()
    print(json.dumps({"study": study.id, "iterations": st.iterations_completed,
                      "runs": {r.proposal_id + "/" + r.phase: r.status for r in st.runs.values()},
                      "blocked_proposals": [p["id"] for p in st.blocked_proposals()],
                      "usage": usage(st).as_dict(), "stopped": (st.stopped or {}).get("reason")}, indent=2))
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from .report import write_report

    print(write_report(Study(a.study)))
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    study = Study(a.study)
    head = study.verify()
    study.check_protocol(None)
    print(f"journal OK: {study.state().events} events, head {head}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Keep Prefect's state inside AZAR_HOME unless the user configured it.
    os.environ.setdefault("PREFECT_HOME", str(azar_home() / "prefect"))

    ap = argparse.ArgumentParser(prog="azar-research", description="Autonomous computational research loop.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="start or resume a study")
    r.add_argument("protocol")
    r.add_argument("--study-dir", help="resume this study, or create it here (default: $AZAR_HOME/studies/...)")
    r.add_argument("--agent", default="claude", choices=["claude", "heuristic"])
    r.add_argument("--model", help="Claude model for the agent (default: Claude Code's default)")
    r.add_argument("--tracking-uri", help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI or $AZAR_HOME/mlflow.db)")
    r.add_argument("--prefect", action="store_true", help="orchestrate with Prefect (flow + one task per run)")
    r.add_argument("--accept-protocol-change", action="store_true",
                   help="approve a change to the protocol since the study started (journaled)")
    r.set_defaults(fn=cmd_run)

    for name, fn, hlp in (("status", cmd_status, "study progress and budget"),
                          ("report", cmd_report, "regenerate the report from the journal"),
                          ("verify", cmd_verify, "verify the journal hash chain and pinned protocol")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("study")
        p.set_defaults(fn=fn)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
