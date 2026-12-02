"""The corpus tree the agent sees.

  paths.MATERIALIZED_DIR/corpus_*/
    <candidate_id>/
      <source file>          symlink to the benchmark's file
      <preprocessor output>  written from the stored answers

One tree per preprocessing setting. The arms of one invocation share it, each
query's sandbox hard-links from it, and it is deleted when the process exits.
"""

import atexit
from collections.abc import Iterable
from collections.abc import Sequence
import dataclasses
import logging
import pathlib
import shutil
import tempfile

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.preprocessing import preprocessor
from agentic_dataset_search.preprocessing import registry
from agentic_dataset_search.shared.clients import llm

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _AssemblyKey:
    """What makes two assembled trees the same."""

    candidates_dir: str
    candidate_ids: frozenset[str]
    preprocessors: tuple[str, ...]
    preprocessing_model: str
    preprocessing_reasoning: llm.Reasoning
    card: candidate_card.PreprocessingCard


# The arms of one invocation share a single assembled tree so the index builds
# once.
_assembled: dict[_AssemblyKey, pathlib.Path] = {}


def written_preprocessors(names: Sequence[str]) -> tuple[str, ...]:
    """Returns the preprocessors whose answers are files in the corpus."""
    return tuple(
        name
        for name in names
        if issubclass(registry.CLASSES[name], preprocessor.FilePreprocessor)
    )


def corpus_preprocessors(
    steps: Sequence[str], preprocessing_on: bool
) -> tuple[str, ...]:
    """Returns the preprocessors a run needs: the benchmark's steps when on."""
    return tuple(steps) if preprocessing_on else ()


def materialize(
    scope: scopes.Scope,
    candidates_dir: pathlib.Path,
    *,
    candidate_ids: Iterable[str],
    steps: Sequence[str],
    preprocessing_on: bool,
    preprocessing_model: str,
    preprocessing_reasoning: llm.Reasoning,
    card: candidate_card.PreprocessingCard,
) -> pathlib.Path:
    """Builds the corpus tree for a run and returns its path.

    Preprocessor files come from the answers that
    python -m agentic_dataset_search.preprocessing stored.
    """
    candidates_dir = pathlib.Path(candidates_dir)
    ids = frozenset(candidate_ids)
    names = written_preprocessors(corpus_preprocessors(steps, preprocessing_on))

    key = _AssemblyKey(
        str(candidates_dir),
        ids,
        names,
        preprocessing_model,
        preprocessing_reasoning,
        card,
    )
    if key in _assembled:
        return _assembled[key]

    candidate_dirs = [candidates_dir / cid for cid in sorted(ids)]
    available = registry.preprocessors(
        preprocessing_model, card, preprocessing_reasoning
    )
    preprocessed = preprocessor.stored_outputs(
        [
            p
            for name in names
            if isinstance(p := available[name], preprocessor.FilePreprocessor)
        ],
        scope.corpus_parts,
        candidate_dirs,
    )

    paths.MATERIALIZED_DIR.mkdir(parents=True, exist_ok=True)
    corpus_dir = pathlib.Path(
        tempfile.mkdtemp(prefix="corpus_", dir=paths.MATERIALIZED_DIR)
    )
    atexit.register(shutil.rmtree, corpus_dir, ignore_errors=True)
    for candidate_dir in candidate_dirs:
        dest = corpus_dir / candidate_dir.name
        dest.mkdir(parents=True)
        for src_file in candidate_dir.iterdir():
            if src_file.is_file():
                (dest / src_file.name).symlink_to(src_file.resolve())
        for file_name, text in preprocessed.get(candidate_dir.name, {}).items():
            (dest / file_name).write_text(text)

    logger.info("Materialized %d candidates at %s", len(ids), corpus_dir)
    _assembled[key] = corpus_dir
    return corpus_dir
