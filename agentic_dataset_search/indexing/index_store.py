"""Index builds kept on disk.

paths.INDEX_CACHE_DIR/
  <name>-<version_hash>.pkl   the build's output
  <name>-<version_hash>.json  its version(), for inspection
"""

import asyncio
import json
import logging
import os
import pickle
from typing import Any

from agentic_dataset_search import paths
from agentic_dataset_search.indexing import index_build

logger = logging.getLogger(__name__)


async def load_or_build[T](build: index_build.IndexBuild[T]) -> T:
    """Returns the build's stored output, building and storing it if absent."""
    stem = f"{build.name}-{build.version_hash()}"
    path = paths.INDEX_CACHE_DIR / f"{stem}.pkl"
    if path.exists():
        logger.info("Loading %s from %s", build.name, path)

        def load() -> T:
            with path.open("rb") as f:
                return pickle.load(f)

        return await asyncio.to_thread(load)
    output = await build.build()
    await asyncio.to_thread(_save, stem, output, build.version())
    logger.info("Saved %s to %s", build.name, path)
    return output


def _save(stem: str, output: object, version: dict[str, Any]) -> None:
    paths.INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Written aside and then renamed, so a reader never sees a partial file.
    partial = paths.INDEX_CACHE_DIR / f"{stem}.pkl.{os.getpid()}.partial"
    with partial.open("wb") as f:
        pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)
    (paths.INDEX_CACHE_DIR / f"{stem}.json").write_text(
        json.dumps(version, indent=2) + "\n"
    )
    partial.replace(paths.INDEX_CACHE_DIR / f"{stem}.pkl")
