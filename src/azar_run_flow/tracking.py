"""Where runs are stored, and safe first use of that store.

Two problems this module exists to prevent:

* A fresh SQLite store used by several processes at once (parallel jobs, a
  Hydra sweep with a parallel launcher, two terminals) races on MLflow's
  schema migration and is left permanently broken. The store is therefore
  initialised under an exclusive file lock before anything else touches it.
* MLflow puts artifacts of a new experiment in ``./mlruns`` of whatever
  directory the run happens to start in. New experiments on a SQLite store
  get their artifacts next to the database instead, so a store and its
  artifacts always travel together.
"""

from __future__ import annotations

import fcntl
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
_SQLITE_PREFIX = "sqlite:///"


def _base_dir() -> Path:
    """The directory relative paths refer to: Hydra's original working
    directory when Hydra has changed into a run directory, else the cwd."""
    try:
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            from hydra.utils import get_original_cwd

            return Path(get_original_cwd())
    except Exception:  # Hydra not in use or not configured
        pass
    return Path.cwd()


def tracking_uri(uri: str | None = None) -> str:
    """``uri``, else ``$MLFLOW_TRACKING_URI``, else ``sqlite:///mlflow.db``.

    A relative SQLite path is made absolute, so a later change of directory
    (e.g. ``hydra.job.chdir=true``) cannot silently start a second store.
    """
    uri = uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    path = sqlite_path(uri)
    if path is not None and not path.is_absolute():
        uri = _SQLITE_PREFIX + str((_base_dir() / path).resolve())
    return uri


def sqlite_path(uri: str) -> Path | None:
    """The database file of a ``sqlite:///`` URI, else ``None``."""
    if not uri.startswith(_SQLITE_PREFIX):
        return None
    return Path(uri[len(_SQLITE_PREFIX):].split("?", 1)[0])


def artifact_root(db: Path) -> Path:
    """Where experiments created on SQLite store ``db`` keep their artifacts.

    ``mlruns`` (MLflow's own default name) next to the database: research
    repositories already git-ignore it, so it never makes a run look "dirty".
    """
    return db.parent / "mlruns"


@contextmanager
def _store_lock(uri: str) -> Iterator[None]:
    """Exclusive lock for a SQLite store (no-op for servers, which serialise
    their own writes). The lock file lives in the artifact root, which is
    git-ignored like the database itself."""
    path = sqlite_path(uri)
    if path is None:
        yield
        return
    root = artifact_root(path)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f".{path.name}.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "experiment"


def prepare_experiment(uri: str, name: str) -> str:
    """Initialise the store (once, under a lock) and return the id of
    experiment ``name``, creating it if needed."""
    with _store_lock(uri):
        # Creating the client opens the store, which creates/migrates a fresh
        # SQLite database: this must happen under the lock.
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(name)
        if experiment is not None:
            return experiment.experiment_id
        location = None
        db = sqlite_path(uri)
        if db is not None:
            location = (artifact_root(db) / _safe_name(name)).as_uri()
        try:
            return client.create_experiment(name, artifact_location=location)
        except MlflowException:
            # Created concurrently through another route (e.g. a server).
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                raise
            return experiment.experiment_id
