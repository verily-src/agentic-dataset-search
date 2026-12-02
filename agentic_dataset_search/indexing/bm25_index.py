"""BM25 index builder and search.

  score = BM25(metadata) + data_weight * BM25(data)

Metadata and data are separate fields because one merged bag collapses to
data-only quality. The data field is a seeded random sample of a candidate's
field values: a CSV's cells or an N-Triples file's triples.
"""

import asyncio
from collections.abc import Callable
import concurrent.futures
import functools
import logging
import pathlib
from typing import Any
from typing import Self
from typing import override

import bm25s

from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.benchmarks import pneuma_datasheet
from agentic_dataset_search.benchmarks import stopwords
from agentic_dataset_search.indexing import index_build
from agentic_dataset_search.indexing import search_outcome

logger = logging.getLogger(__name__)


def _stems(text: str) -> list[str]:
    return [word.stem for word in extract_candidate_text.stemmed_words(text)]


def _field_stems(
    candidate_dir: pathlib.Path, max_field_values: int
) -> tuple[list[str], list[str]] | None:
    """Returns the candidate's metadata and data stems, or None for neither.

    metadata  metadata.json, a table's column names, the datasheet answers,
              and the preprocessing outputs
    data      an RDF file's property names, and a sample of max_field_values
              field values
    """
    metadata = [
        f"{field}: {value}"
        for field, value in extract_candidate_text.read_metadata(
            candidate_dir
        ).items()
    ]
    rdf = extract_candidate_text.is_rdf(candidate_dir)
    if not rdf:
        columns = extract_candidate_text.read_csv_header(
            candidate_dir / extract_candidate_text.TABLE_FILE
        )
        metadata.append(f"columns: {', '.join(columns)}")
    if (candidate_dir / "context.jsonl").exists():
        entries = extract_candidate_text.read_datasheet(candidate_dir)
        metadata.append(f"context: {' '.join(e.answer for e in entries)}")
    outputs = extract_candidate_text.read_preprocessing_outputs(candidate_dir)
    if outputs.summary:
        metadata.append(f"summary: {outputs.summary}")
    if outputs.related_queries:
        queries = "; ".join(outputs.related_queries)
        metadata.append(f"related queries: {queries}")
    if outputs.expanded_columns:
        metadata.append(
            f"expanded columns: {', '.join(outputs.expanded_columns.values())}"
        )
    if outputs.subject_area:
        metadata.append(f"subject area: {outputs.subject_area.line()}")
    sample = extract_candidate_text.sample_field_values(
        candidate_dir, max_field_values
    )
    data = [stem for fv in sample for stem in _stems(fv.value)]
    if rdf:
        data += _stems(" ".join({fv.field for fv in sample}))
    metadata_stems = _stems("\n".join(metadata))
    if not metadata_stems and not data:
        return None
    return metadata_stems, data


def _index(corpus: list[list[str]]) -> bm25s.BM25:
    index = bm25s.BM25()
    index.index(corpus, show_progress=False)
    return index


class BM25Index:
    """BM25 over a corpus, with metadata and data as separate fields."""

    def __init__(
        self,
        metadata_index: bm25s.BM25,
        data_index: bm25s.BM25,
        candidate_ids: list[str],
        data_weight: float,
    ) -> None:
        """Initializes the index.

        Args:
            metadata_index: BM25 over each candidate's metadata text.
            data_index: BM25 over each candidate's data text.
            candidate_ids: The candidates, in the indexes' document order.
            data_weight: How much the data field's score counts against the
                metadata field's.
        """
        self._metadata_index = metadata_index
        self._data_index = data_index
        self._candidate_ids = candidate_ids
        self._data_weight = data_weight

    @classmethod
    def from_corpus(
        cls,
        corpus_dir: pathlib.Path,
        max_field_values: int,
        data_weight: float,
    ) -> Self:
        """Builds the two field indexes."""
        all_stems = extract_candidate_text.map_candidates(
            functools.partial(_field_stems, max_field_values=max_field_values),
            corpus_dir,
        )
        stems = {c: f for c, f in all_stems.items() if f is not None}
        logger.info("Building BM25 index over %d candidates...", len(stems))
        return cls(
            metadata_index=_index([m for m, _ in stems.values()]),
            data_index=_index([d for _, d in stems.values()]),
            candidate_ids=list(stems),
            data_weight=data_weight,
        )

    def search(
        self, query: str, top_k: int
    ) -> list[search_outcome.ScoredCandidate]:
        """Returns the top_k candidates with a positive score, best first."""
        stems = _stems(query)
        if not stems:
            return []
        scores = self._metadata_index.get_scores(
            stems
        ) + self._data_weight * self._data_index.get_scores(stems)
        ranked_indices = scores.argsort()[::-1][:top_k]
        return [
            search_outcome.ScoredCandidate(
                self._candidate_ids[i], float(scores[i])
            )
            for i in ranked_indices
            if scores[i] > 0
        ]


async def _in_own_process[**P, T](
    fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Runs fn in a child process, off this process's GIL."""
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
        return await asyncio.wrap_future(pool.submit(fn, *args, **kwargs))


class BM25Build(index_build.IndexBuild[BM25Index]):
    """The BM25 index over a corpus."""

    name = "bm25"
    source_files = (
        __file__,
        extract_candidate_text.__file__,
        pneuma_datasheet.__file__,
        stopwords.__file__,
        stopwords.STOPWORDS_PATH,
        index_build.UV_LOCKFILE,
    )

    def __init__(
        self,
        corpus_dir: pathlib.Path,
        max_field_values: int,
        data_weight: float,
    ) -> None:
        """Initializes the build."""
        self._corpus_dir = corpus_dir
        self._max_field_values = max_field_values
        self._data_weight = data_weight

    @override
    def settings(self) -> dict[str, Any]:
        return {
            "max_field_values": self._max_field_values,
            "data_weight": self._data_weight,
        }

    @override
    def data_fingerprint(self) -> str:
        return index_build.corpus_fingerprint(self._corpus_dir)

    @override
    async def build(self) -> BM25Index:
        return await _in_own_process(
            BM25Index.from_corpus,
            self._corpus_dir,
            self._max_field_values,
            data_weight=self._data_weight,
        )
