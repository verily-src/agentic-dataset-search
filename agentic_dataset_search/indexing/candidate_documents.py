"""The documents the dense index embeds and the reranker scores per candidate.

A candidate is several documents and scores as its best one, as in Pneuma's
and ACORDAR's own retrievers:

  metadata  Pneuma: one per datasheet section, each answer labeled by its tag.
            ACORDAR: one holding its metadata.json fields.
            With preprocessing: one more holding its outputs.
  data      one, of up to max_sample_instances sampled instances, a line each,
            under the expanded column names from preprocessing.
"""

import asyncio
import dataclasses
import enum
import functools
import pathlib
from typing import Any
from typing import override

from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.benchmarks import pneuma_datasheet
from agentic_dataset_search.benchmarks import stopwords
from agentic_dataset_search.indexing import index_build

# An instance line's bounds, about 500 tokens at most.
_MAX_CHARS_PER_VALUE = 80
_MAX_FIELDS_PER_INSTANCE = 20


class DocumentKind(enum.StrEnum):
    """Whether a document is about the candidate's data or metadata."""

    DATA = "data"
    METADATA = "metadata"


@dataclasses.dataclass(frozen=True)
class Document:
    """One document of a candidate."""

    kind: DocumentKind
    text: str


@dataclasses.dataclass(frozen=True)
class ScoredDocument:
    """A candidate's document and its dense score for the query."""

    document: Document
    score: float


@dataclasses.dataclass(frozen=True)
class CandidateDocuments:
    """One candidate's documents."""

    candidate_id: str
    documents: list[Document]


def _datasheet_sections(
    entries: list[extract_candidate_text.DatasheetEntry],
) -> list[str]:
    sections: dict[str, list[str]] = {}
    for entry in entries:
        sections.setdefault(
            entry.question.section,
            [f"datasheet section: {entry.question.section}"],
        ).append(f"{entry.question.tag}: {entry.answer}")
    return ["\n".join(lines) for lines in sections.values()]


def _with_expanded_column_names(
    instance: extract_candidate_text.Instance, expanded_columns: dict[str, str]
) -> extract_candidate_text.Instance:
    """Renames columns to their expanded names, unless that name is taken."""
    values: dict[str, list[str]] = {}
    for field, field_values in instance.values.items():
        name = expanded_columns.get(field, field)
        values[field if name in values else name] = field_values
    return dataclasses.replace(instance, values=values)


def _documents(
    candidate_dir: pathlib.Path, max_sample_instances: int
) -> list[Document]:
    metadata_texts = []
    if (candidate_dir / "context.jsonl").exists():
        metadata_texts += _datasheet_sections(
            extract_candidate_text.read_datasheet(candidate_dir)
        )
    metadata = extract_candidate_text.read_metadata(candidate_dir)
    if metadata:
        metadata_texts.append(
            "\n".join(f"{field}: {value}" for field, value in metadata.items())
        )
    outputs = extract_candidate_text.read_preprocessing_outputs(candidate_dir)
    preprocessed = []
    if outputs.summary:
        preprocessed.append(f"summary: {outputs.summary}")
    if outputs.related_queries:
        preprocessed.append(
            f"related queries: {'; '.join(outputs.related_queries)}"
        )
    if outputs.subject_area:
        preprocessed.append(f"subject area: {outputs.subject_area.line()}")
    if preprocessed:
        metadata_texts.append("\n".join(preprocessed))
    data = "\n".join(
        _with_expanded_column_names(
            instance, outputs.expanded_columns
        ).sampled_line(_MAX_CHARS_PER_VALUE, _MAX_FIELDS_PER_INSTANCE)
        for instance in extract_candidate_text.sample_instances(
            candidate_dir, max_sample_instances
        )
    )
    documents = [Document(DocumentKind.METADATA, t) for t in metadata_texts]
    if data:
        documents.append(Document(DocumentKind.DATA, data))
    return documents


def build_candidate_documents(
    corpus_dir: pathlib.Path, max_sample_instances: int
) -> list[CandidateDocuments]:
    """Returns every candidate's documents, in corpus order."""
    documents = extract_candidate_text.map_candidates(
        functools.partial(
            _documents, max_sample_instances=max_sample_instances
        ),
        corpus_dir,
    )
    return [
        CandidateDocuments(candidate_id, candidate_documents)
        for candidate_id, candidate_documents in documents.items()
    ]


class DocumentsBuild(index_build.IndexBuild[list[CandidateDocuments]]):
    """Every candidate's documents in a corpus."""

    name = "documents"
    source_files = (
        __file__,
        extract_candidate_text.__file__,
        pneuma_datasheet.__file__,
        stopwords.__file__,
        stopwords.STOPWORDS_PATH,
        index_build.UV_LOCKFILE,
    )

    def __init__(
        self, corpus_dir: pathlib.Path, max_sample_instances: int
    ) -> None:
        """Initializes the build."""
        self._corpus_dir = corpus_dir
        self._max_sample_instances = max_sample_instances

    @override
    def settings(self) -> dict[str, Any]:
        return {"max_sample_instances": self._max_sample_instances}

    @override
    def data_fingerprint(self) -> str:
        return index_build.corpus_fingerprint(self._corpus_dir)

    @override
    async def build(self) -> list[CandidateDocuments]:
        return await asyncio.to_thread(
            build_candidate_documents,
            self._corpus_dir,
            self._max_sample_instances,
        )
