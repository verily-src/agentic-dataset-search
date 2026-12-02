"""The per-query working directory, the only place the agent can write.

  paths.SANDBOXES_DIR/<query_id>_*/
    corpus/  read-only, hard-linked from the run's materialized corpus
    tmp/     the agent's $TMPDIR

Each harness confines its agent with its own settings:

  writes  the sandbox except corpus/. Sandboxes live under STATE_DIR, not
          temp, so no other query's sandbox is in a writable root.
  reads   the sandbox and system paths (Codex's :minimal, Claude Code's
          blockReadsOutsideWorkingDirectories)
"""

import dataclasses
import os
import pathlib
import shutil
import tempfile
from typing import Self

from agentic_dataset_search import paths


@dataclasses.dataclass(frozen=True)
class FileStamp:
    """What a corpus file's snapshot compares."""

    size: int
    mtime_ns: int


# Corpus path to a file's stamp, or None for a directory.
CorpusSnapshot = dict[str, FileStamp | None]


def snapshot_corpus(corpus_dir: pathlib.Path) -> CorpusSnapshot:
    """Returns every file and directory under corpus_dir, following symlinks."""
    snapshot: CorpusSnapshot = {}
    for root, dirs, files in corpus_dir.walk(follow_symlinks=True):
        for name in dirs:
            snapshot[str((root / name).relative_to(corpus_dir))] = None
        for name in files:
            path = root / name
            st = path.stat()
            snapshot[str(path.relative_to(corpus_dir))] = FileStamp(
                st.st_size, st.st_mtime_ns
            )
    return snapshot


@dataclasses.dataclass
class Sandbox:
    """A query's working directory.

    Deleted on exit when used as a context manager.
    """

    path: pathlib.Path
    query_id: str
    corpus_dir: pathlib.Path  # the materialized corpus its corpus/ links
    candidate_ids: frozenset[str]  # the IDs a ranking may contain

    @classmethod
    def create(
        cls,
        query_id: str,
        corpus_dir: pathlib.Path,
        candidate_ids: frozenset[str],
    ) -> Self:
        """Returns a new sandbox with corpus/ hard-linked from corpus_dir."""
        paths.SANDBOXES_DIR.mkdir(parents=True, exist_ok=True)
        sandbox_dir = pathlib.Path(
            tempfile.mkdtemp(prefix=f"{query_id}_", dir=paths.SANDBOXES_DIR)
        )
        shutil.copytree(
            corpus_dir, sandbox_dir / "corpus", copy_function=os.link
        )
        sandbox = cls(
            path=sandbox_dir,
            query_id=query_id,
            corpus_dir=corpus_dir,
            candidate_ids=candidate_ids,
        )
        sandbox.tmp_dir.mkdir()
        return sandbox

    @property
    def tmp_dir(self) -> pathlib.Path:
        """The agent's temp directory."""
        return self.path / "tmp"

    @property
    def path_roots(self) -> dict[str, pathlib.Path]:
        """The roots recorded paths are rewritten under, by placeholder name."""
        return {"sandbox": self.path, "corpus": self.corpus_dir}

    def verify_corpus(self, expected: CorpusSnapshot) -> None:
        """Raises if the agent changed or removed anything in corpus/.

        The corpus's files are hard links shared by every query, so a change
        to one reaches them all. Anything added stays in this sandbox.
        """
        actual = snapshot_corpus(self.path / "corpus")
        changed = sorted(
            p
            for p in expected.keys() & actual.keys()
            if expected[p] != actual[p]
        )
        removed = sorted(expected.keys() - actual.keys())
        if changed or removed:
            raise RuntimeError(
                f"[{self.query_id}] agent modified the read-only corpus: "
                f"changed={changed} removed={removed}"
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
