"""File-backed run store.

results/runs/<run_id>/
  run.json                experiment, run name, status, timestamps, and the
                          full resolved config
  query_results.json      each query's prediction and stats
  index_build_usage.json  the embedder tokens read once to build the index
  transcripts/
    <query_id>.jsonl.gz   the agent transcript, in the schema of
                          agents/transcript.py. Tool results other than
                          index searches are redacted to their first line.

Stdlib only, so the reproduction scripts can import it from their own
environments.
"""

from collections.abc import Callable
from collections.abc import Generator
import contextlib
import datetime
import gzip
import json
import os
import pathlib
import tempfile
import uuid


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(
        timespec="milliseconds"
    )


def write_json(path: pathlib.Path, obj: object) -> None:
    """Atomically writes obj as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    pathlib.Path(tmp).replace(path)


class Run:
    """One run's directory and the records in it."""

    def __init__(self, path: pathlib.Path) -> None:
        """Initializes the run from its directory, named by its run id."""
        self.path = pathlib.Path(path)

    @property
    def run_id(self) -> str:
        """The run's id, its directory's name."""
        return self.path.name

    def info(self) -> dict:
        """Returns the run's run.json record."""
        return json.loads((self.path / "run.json").read_text())

    @property
    def config(self) -> dict:
        """The run's full resolved config."""
        return self.info()["config"]

    def log_artifact(self, obj: dict | list, name: str) -> None:
        """Writes obj as the JSON artifact name."""
        write_json(self.path / name, obj)

    def load_artifact(self, name: str) -> dict | list:
        """Returns the JSON artifact name."""
        return json.loads((self.path / name).read_text())

    def has_artifact(self, name: str) -> bool:
        """Returns whether the run has the artifact name."""
        return (self.path / name).exists()

    def save_transcript(self, query_id: str, text: str) -> None:
        """Writes a query's transcript, gzipped."""
        out = self.path / "transcripts" / f"{query_id}.jsonl.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gzip.compress(text.encode()))

    def _finish(self, status: str) -> None:
        info = self.info()
        info["status"] = status
        info["end_time"] = _now()
        write_json(self.path / "run.json", info)


@contextlib.contextmanager
def start_run(
    experiment: str, run_name: str, config: dict, runs_dir: pathlib.Path
) -> Generator[Run, None, None]:
    """Creates a run, yields it, and marks it FINISHED, or FAILED on a raise."""
    run = Run(pathlib.Path(runs_dir) / uuid.uuid4().hex)
    write_json(
        run.path / "run.json",
        {
            "run_id": run.run_id,
            "run_name": run_name,
            "experiment": experiment,
            "status": "RUNNING",
            "start_time": _now(),
            "end_time": None,
            "config": config,
        },
    )
    try:
        yield run
    except BaseException:
        run._finish("FAILED")
        raise
    run._finish("FINISHED")


def find_runs(
    experiment: str | None,
    runs_dir: pathlib.Path,
    where: Callable[[dict], bool],
) -> list[Run]:
    """Returns the experiment's runs (or all) that where accepts, newest first.

    where is given each run's config.
    """
    matches = []
    for info_path in pathlib.Path(runs_dir).glob("*/run.json"):
        info = json.loads(info_path.read_text())
        if (experiment is None or info["experiment"] == experiment) and where(
            info["config"]
        ):
            matches.append((info["start_time"], Run(info_path.parent)))
    return [run for _, run in sorted(matches, key=lambda m: m[0], reverse=True)]
