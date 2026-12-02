"""Study directory: pinned protocol plus an append-only, hash-chained journal.

The journal (``journal.jsonl``) is the single source of truth. Budget usage,
iteration progress and run results are all derived from it, which
makes a study resumable after a crash and its history tamper-evident.

Layout::

    <study>/
        protocol.yaml        pinned copy of the protocol used
        journal.jsonl        hash-chained event log
        agent/               prompts and raw responses of the agent
        logs/                stdout/stderr of every run, Hydra output dirs
        report.md            generated scientific report
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml

from .paths import azar_home
from .protocol import ResearchProtocol, file_sha256, parse_protocol

GENESIS = "0" * 64


class JournalCorrupted(RuntimeError):
    pass


class ProtocolChanged(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


@dataclass
class RunRecord:
    run_key: str
    proposal_id: str
    phase: str  # baseline | search | final
    iteration: int
    overrides: dict[str, Any]
    config_key: str
    reserved_seconds: float
    gpus_per_run: int
    status: str = "launched"
    wall_seconds: float = 0.0
    attempts: int = 0
    mlflow_run_id: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    hidden_metrics: dict[str, float] = field(default_factory=dict)
    leakage: list[str] = field(default_factory=list)
    error: str | None = None
    label: str | None = None

    @property
    def finished(self) -> bool:
        return self.status != "launched"


@dataclass
class StudyState:
    created: dict[str, Any] | None = None
    iterations_completed: int = 0
    runs: dict[str, RunRecord] = field(default_factory=dict)
    proposals: dict[str, dict[str, Any]] = field(default_factory=dict)
    agent_decisions: list[dict[str, Any]] = field(default_factory=list)
    agent_cost_usd: float = 0.0
    iteration_log: list[dict[str, Any]] = field(default_factory=list)
    agent_errors: int = 0
    stopped: dict[str, Any] | None = None
    events: int = 0
    head: str = GENESIS

    def runs_in(self, *phases: str) -> list[RunRecord]:
        return [r for r in self.runs.values() if r.phase in phases]

    @property
    def seen_configs(self) -> set[str]:
        return {r.config_key for r in self.runs.values() if r.phase != "final"}

    def blocked_proposals(self) -> list[dict[str, Any]]:
        """Proposals outside the protocol (``needs_approval``): recorded, never run."""
        return [p for p in self.proposals.values() if p["validation"] == "needs_approval"]


class Study:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.journal_path = self.root / "journal.jsonl"
        self.protocol_path = self.root / "protocol.yaml"

    # ---------------------------------------------------------------- setup
    @property
    def id(self) -> str:
        return self.root.name

    def exists(self) -> bool:
        return self.journal_path.exists()

    @classmethod
    def create(cls, root: str | Path, protocol: ResearchProtocol, extra: dict[str, Any] | None = None) -> "Study":
        study = cls(root)
        if study.exists():
            raise FileExistsError(f"study already exists: {study.root}")
        study.root.mkdir(parents=True, exist_ok=True)
        for sub in ("agent", "logs"):
            (study.root / sub).mkdir(exist_ok=True)
        shutil.copyfile(protocol.source_path, study.protocol_path)
        study.append(
            "study_created",
            study_id=study.id,
            protocol_source=protocol.source_path,
            protocol_sha256=protocol.sha256,
            **(extra or {}),
        )
        return study

    def protocol(self) -> ResearchProtocol:
        """Load the pinned protocol (relative paths resolve against the original)."""
        created = self.state().created or {}
        text = self.protocol_path.read_text(encoding="utf-8")
        return parse_protocol(
            yaml.safe_load(text),
            source_path=created.get("protocol_source", str(self.protocol_path)),
            sha256=hashlib.sha256(text.encode()).hexdigest(),
        )

    def check_protocol(self, source: str | Path | None = None, *, accept_change: bool = False) -> None:
        """Refuse to continue if the protocol changed since the study was pinned.

        Changing the protocol mid-study is a change outside the agreed
        research plan, so it needs explicit human approval (``accept_change``),
        which is recorded in the journal.
        """
        state = self.state()
        pinned = file_sha256(self.protocol_path)
        expected = (state.created or {}).get("protocol_sha256")
        for ev in self.events():
            if ev["type"] == "protocol_change_approved":
                expected = ev["new_sha256"]
        if pinned != expected:
            raise JournalCorrupted("pinned protocol.yaml does not match the journal")
        if source is None:
            return
        current = file_sha256(source)
        if current == pinned:
            return
        if not accept_change:
            raise ProtocolChanged(
                f"protocol {source} changed since the study started "
                f"({pinned[:12]} -> {current[:12]}). Re-run with --accept-protocol-change "
                "to approve the change (it will be recorded in the journal)."
            )
        shutil.copyfile(source, self.protocol_path)
        self.append("protocol_change_approved", old_sha256=pinned, new_sha256=current, by=os.getenv("USER", "unknown"))

    # -------------------------------------------------------------- journal
    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / ".journal.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def append(self, event_type: str, **payload: Any) -> dict[str, Any]:
        with self._locked():
            prev, seq = GENESIS, 0
            if self.journal_path.exists():
                lines = self.journal_path.read_text(encoding="utf-8").splitlines()
                if lines:
                    prev, seq = _hash(lines[-1]), len(lines)
            event = {"seq": seq, "ts": _now(), "type": event_type, "prev": prev, **payload}
            line = json.dumps(event, sort_keys=True, default=str)
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return event

    def events(self) -> list[dict[str, Any]]:
        if not self.journal_path.exists():
            return []
        return [json.loads(l) for l in self.journal_path.read_text(encoding="utf-8").splitlines() if l]

    def verify(self) -> str:
        """Check the hash chain; return the head hash."""
        prev = GENESIS
        for i, line in enumerate(self.journal_path.read_text(encoding="utf-8").splitlines()):
            ev = json.loads(line)
            if ev.get("prev") != prev or ev.get("seq") != i:
                raise JournalCorrupted(f"journal chain broken at event {i}")
            prev = _hash(line)
        return prev

    def state(self) -> StudyState:
        st = StudyState()
        if not self.journal_path.exists():
            return st
        lines = self.journal_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            ev = json.loads(line)
            t = ev["type"]
            if t == "study_created":
                st.created = ev
            elif t == "proposal":
                st.proposals[ev["proposal"]["id"]] = {**ev["proposal"], "validation": ev["validation"], "reasons": ev["reasons"]}
            elif t == "agent_decision":
                st.agent_decisions.append(ev)
                st.agent_cost_usd += float(ev.get("cost_usd") or 0.0)
            elif t == "run_launched":
                st.runs[ev["run_key"]] = RunRecord(
                    run_key=ev["run_key"], proposal_id=ev["proposal_id"], phase=ev["phase"],
                    iteration=ev["iteration"], overrides=ev["overrides"], config_key=ev["config_key"],
                    reserved_seconds=ev["reserved_seconds"], gpus_per_run=ev["gpus_per_run"],
                    label=ev.get("label"),
                )
            elif t == "run_finished":
                rec = st.runs[ev["run_key"]]
                for k in ("status", "wall_seconds", "attempts", "mlflow_run_id", "metrics",
                          "hidden_metrics", "leakage", "error"):
                    if k in ev:
                        setattr(rec, k, ev[k])
            elif t == "agent_error":
                st.agent_errors += 1
            elif t == "iteration_finished":
                st.iterations_completed = max(st.iterations_completed, ev["iteration"])
                st.iteration_log.append(ev)
            elif t == "study_stopped":
                st.stopped = ev
        st.events = len(lines)
        st.head = _hash(lines[-1]) if lines else GENESIS
        return st


def new_study_dir(protocol: ResearchProtocol, base: str | Path | None = None) -> Path:
    base = Path(base) if base else azar_home() / "studies"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return base / f"{protocol.name}-{stamp}"
