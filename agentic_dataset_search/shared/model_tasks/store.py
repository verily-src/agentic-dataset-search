"""Git-tracked store of model answers, shared across runs.

One file per task and scope:

  results/model_outputs/{task.path_name}/{*scope}.json
  +-- model, source_hash, settings    the task's version()
  +-- meta                            optional, the caller's, never read
  +-- entries
      +-- {key}: {ts, answer, usage} | {ts, refused: true, usage}

A file holds one version() of its task. Writing another version clears it,
and reading one is an error.
"""

import datetime
import json
import logging
import os
import pathlib
import tempfile

from agentic_dataset_search import paths
from agentic_dataset_search.shared.model_tasks import entry
from agentic_dataset_search.shared.model_tasks import task as task_lib

logger = logging.getLogger(__name__)


class StaleOutputsError(RuntimeError):
    """The stored answers came from a different model or different task code."""


def _path(path_name: str, scope: tuple[str, ...]) -> pathlib.Path:
    return paths.MODEL_OUTPUTS_DIR.joinpath(
        path_name, *scope[:-1], f"{scope[-1]}.json"
    )


def _read(path: pathlib.Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _version(stored: dict) -> dict:
    return {
        "model": stored["model"],
        "source_hash": stored["source_hash"],
        "settings": stored["settings"],
    }


def stored_header(path_name: str, scope: tuple[str, ...]) -> dict | None:
    """Returns a task file without its entries, or None if there is no file."""
    stored = _read(_path(path_name, scope))
    return (
        {k: v for k, v in stored.items() if k != "entries"}
        if stored is not None
        else None
    )


def load(
    task: task_lib.ModelTask, scope: tuple[str, ...]
) -> dict[str, entry.Entry]:
    """Returns the task's stored entries by key, empty if there is no file.

    Raises:
        StaleOutputsError: The file holds another version() of the task.
    """
    stored = _read(_path(task.path_name, scope))
    if stored is None:
        return {}
    if _version(stored) != task.version():
        raise StaleOutputsError(
            f"{task.path_name} {'/'.join(scope)} holds answers from "
            f"{_version(stored)}, not {task.version()}. "
            "Rerun the job that writes it."
        )
    return {
        key: entry.from_json(stored_entry)
        for key, stored_entry in stored["entries"].items()
    }


def put(
    task: task_lib.ModelTask,
    scope: tuple[str, ...],
    new: dict[str, entry.Entry],
    keep: set[str],
    meta: dict | None,
) -> None:
    """Leaves the file holding the stored entries in keep, the new, and meta.

    Not safe for two concurrent writers of one file.
    """
    path = _path(task.path_name, scope)
    version = task.version()
    stored = _read(path)
    if stored is not None and _version(stored) != version:
        logger.warning(
            "%s %s: dropping %d entries from %s",
            task.path_name,
            "/".join(scope),
            len(stored["entries"]),
            _version(stored),
        )
        stored = None
    old = stored["entries"] if stored is not None else {}
    entries = {key: entry for key, entry in old.items() if key in keep}
    if len(entries) < len(old):
        logger.info(
            "%s %s: dropping %d entries outside the current items",
            task.path_name,
            "/".join(scope),
            len(old) - len(entries),
        )
    now = datetime.datetime.now(datetime.UTC).isoformat()
    for key, new_entry in new.items():
        entries[key] = {"ts": now, **entry.to_json(new_entry)}
    if stored is not None and entries == old and stored.get("meta") == meta:
        return
    header = {**version, **({"meta": meta} if meta is not None else {})}
    _write_atomic(
        path,
        json.dumps({**header, "entries": entries}, indent=2, sort_keys=True),
    )


def _write_atomic(path: pathlib.Path, text: str) -> None:
    """Writes via a temp file and rename, so a crash leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        pathlib.Path(tmp).replace(path)
    except BaseException:
        pathlib.Path(tmp).unlink()
        raise
