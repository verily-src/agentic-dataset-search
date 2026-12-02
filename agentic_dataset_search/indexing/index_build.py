"""The base class for an index part built once and kept across runs."""

import abc
import functools
import hashlib
import pathlib
from typing import Any
from typing import ClassVar

from agentic_dataset_search import paths
from agentic_dataset_search.shared import producer

# Every build lists the lockfile in its source files, so a dependency change
# rebuilds the indexes.
UV_LOCKFILE = paths.ROOT / "uv.lock"


class IndexBuild[T](producer.Producer):
    """One part of an index, built from the data it reads.

    Its stored output goes stale when its source files, settings or data
    change.
    """

    # Names the build's files in the store.
    name: ClassVar[str]

    @abc.abstractmethod
    def data_fingerprint(self) -> str:
        """Returns a hash of the data it is built from."""

    @abc.abstractmethod
    async def build(self) -> T:
        """Builds the output."""

    def version(self) -> dict[str, Any]:
        """Returns the source files, settings and data the output depends on."""
        return {
            **super().version(),
            "data_fingerprint": self.data_fingerprint(),
        }


@functools.cache
def corpus_fingerprint(corpus_dir: pathlib.Path) -> str:
    """Returns a hash of the corpus's files.

    What each file contributes:

      linked benchmark file       its target's path, size and mtime, since
                                  these files are large
      written preprocessing file  its contents
    """
    h = hashlib.sha256()
    for root, dirnames, filenames in corpus_dir.walk(follow_symlinks=True):
        dirnames.sort()
        for name in sorted(filenames):
            f = root / name
            h.update(f"{f.relative_to(corpus_dir)}\0".encode())
            if f.is_symlink():
                target = f.resolve()
                stat = target.stat()
                h.update(
                    f"{target}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()
                )
            else:
                h.update(f.read_bytes())
            h.update(b"\0")
    return h.hexdigest()
