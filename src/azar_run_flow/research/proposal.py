"""Experiment proposals and their validation against a research protocol.

Validation outcomes:

* ``ok``              inside the declared search space; may run autonomously.
* ``needs_approval``  outside the protocol (unknown key, out-of-range value);
                      queued for a human, never run automatically.
* ``rejected``        never allowed: touches the hold-out split or a forbidden
                      override, is malformed, or duplicates an earlier run.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from .protocol import Param, ResearchProtocol

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_STR_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")


@dataclass
class Proposal:
    id: str
    iteration: int
    overrides: dict[str, Any]
    rationale: str = ""
    expected_outcome: str = ""
    source: str = "agent"  # agent | baseline | approved

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Validation:
    status: str  # ok | needs_approval | rejected
    reasons: list[str] = field(default_factory=list)
    overrides: dict[str, Any] = field(default_factory=dict)


def config_key(overrides: dict[str, Any]) -> str:
    """Stable identity of a configuration, used for de-duplication."""
    canon = json.dumps(overrides, sort_keys=True, default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def _coerce(param: Param, value: Any) -> tuple[Any, str | None, bool]:
    """Return (value, problem, approvable)."""
    if param.type == "float":
        if isinstance(value, bool):
            return value, f"{param.name}: expected a number", False
        try:
            v = float(value)
        except (TypeError, ValueError):
            return value, f"{param.name}: expected a number", False
        if not math.isfinite(v):
            return value, f"{param.name}: non-finite value", False
        if not (param.low <= v <= param.high):
            return v, f"{param.name}={v} outside declared range [{param.low}, {param.high}]", True
        return v, None, True
    if param.type == "int":
        if isinstance(value, bool):
            return value, f"{param.name}: expected an integer", False
        try:
            f = float(value)
        except (TypeError, ValueError):
            return value, f"{param.name}: expected an integer", False
        if not f.is_integer():
            return value, f"{param.name}: expected an integer", False
        v = int(f)
        if not (param.low <= v <= param.high):
            return v, f"{param.name}={v} outside declared range [{param.low}, {param.high}]", True
        return v, None, True
    if param.type == "bool":
        if isinstance(value, bool):
            return value, None, True
        if str(value).lower() in ("true", "false"):
            return str(value).lower() == "true", None, True
        return value, f"{param.name}: expected true/false", False
    # choice
    if value in (param.choices or ()):
        return value, None, True
    return value, f"{param.name}={value!r} not among declared choices", True


def _scalar_ok(value: Any) -> bool:
    if isinstance(value, (bool, int, float)):
        return True
    return isinstance(value, str) and bool(_STR_RE.match(value))


def validate_proposal(
    protocol: ResearchProtocol,
    overrides: dict[str, Any],
    *,
    seen_configs: set[str] | frozenset[str] = frozenset(),
) -> Validation:
    reasons: list[str] = []
    hard: list[str] = []
    out: dict[str, Any] = {}

    if not isinstance(overrides, dict) or not overrides:
        return Validation("rejected", ["proposal has no overrides"])

    for key, value in overrides.items():
        if not isinstance(key, str) or not _KEY_RE.match(key):
            hard.append(f"malformed override key {key!r}")
            continue
        if key == protocol.holdout.override or key.startswith(protocol.holdout.override + "."):
            hard.append(f"'{key}' selects the evaluation split; changing it would leak the hold-out set")
            continue
        if key.startswith("hydra.") or any(fnmatch.fnmatch(key, pat) for pat in protocol.forbidden_overrides):
            hard.append(f"'{key}' is a forbidden override under the protocol")
            continue
        if key in protocol.fixed_overrides:
            hard.append(f"'{key}' is fixed by the protocol")
            continue
        if not _scalar_ok(value):
            hard.append(f"'{key}': value {value!r} is not a plain scalar")
            continue
        param = protocol.search_space.get(key)
        if param is None:
            reasons.append(f"'{key}' is not in the declared search space")
            out[key] = value
            continue
        v, problem, approvable = _coerce(param, value)
        if problem:
            (reasons if approvable else hard).append(problem)
        out[key] = v

    if hard:
        return Validation("rejected", hard + reasons, out)
    if config_key(out) in seen_configs:
        return Validation("rejected", ["duplicate of a configuration already run"], out)
    if reasons:
        return Validation("needs_approval", reasons, out)
    return Validation("ok", [], out)


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def to_hydra_overrides(overrides: dict[str, Any]) -> list[str]:
    return [f"{k}={format_value(v)}" for k, v in sorted(overrides.items())]
