"""The base class for what produces outputs from its code and settings."""

import abc
from collections.abc import Iterable
import hashlib
import json
import pathlib
from typing import Any
from typing import ClassVar


def _source_hash(source_files: Iterable[pathlib.Path | str]) -> str:
    """Returns the first 12 hex digits of a SHA-256 over the files' bytes."""
    h = hashlib.sha256()
    for src in source_files:
        h.update(pathlib.Path(src).read_bytes())
    return h.hexdigest()[:12]


class Producer(abc.ABC):
    """Produces outputs that go stale when its source files or settings change.

      source_files --sha256--> source_hash --+
                                             +--> version() --> version_hash()
      settings() ----------------------------+

    A comment edit in a source file changes the hash too.
    """

    # Every file whose contents change an output.
    source_files: ClassVar[tuple[pathlib.Path | str, ...]]

    @abc.abstractmethod
    def settings(self) -> dict[str, Any]:
        """Returns the configured values that change the outputs, if any."""

    def version(self) -> dict[str, Any]:
        """Returns what the outputs depend on.

        The settings go through JSON so a version read back from a stored
        file compares equal.
        """
        return {
            "source_hash": _source_hash(self.source_files),
            "settings": json.loads(json.dumps(self.settings())),
        }

    def version_hash(self) -> str:
        """Returns the first 16 hex digits of a SHA-256 over version()."""
        encoded = json.dumps(self.version(), sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]
