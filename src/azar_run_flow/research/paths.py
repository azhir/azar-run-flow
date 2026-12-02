"""Location of AzarRunFlow runtime state."""

from __future__ import annotations

import os
from pathlib import Path


def azar_home() -> Path:
    """``$AZAR_HOME``, default ``./.azar``: all runtime state stays in the project."""
    return Path(os.getenv("AZAR_HOME", ".azar")).expanduser().resolve()
