from importlib.metadata import PackageNotFoundError, version

from .runner import (
    Run,
    azar_run,
    run_experiment,
)

try:
    __version__ = version("azar-run-flow")
except PackageNotFoundError:  # imported from a source tree that is not installed
    __version__ = "unknown"

__all__ = [
    "Run",
    "azar_run",
    "run_experiment",
]
