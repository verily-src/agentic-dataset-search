"""Dense embedding index builder and search.

Each of a candidate's documents (candidate_documents.py) has its own vector,
and a candidate's score is its best document's.
"""

import asyncio
import dataclasses
import hashlib
import itertools
import logging
from typing import Any
from typing import override

import numpy as np
import torch
import vllm.inputs

from agentic_dataset_search.indexing import candidate_documents
from agentic_dataset_search.indexing import index_build
from agentic_dataset_search.indexing import models
from agentic_dataset_search.indexing import search_outcome
from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)

# The corpus goes to the embedder in tasks of _DOCUMENTS_PER_TASK documents,
# _TASKS_IN_FLIGHT at a time.
_DOCUMENTS_PER_TASK = 256
_TASKS_IN_FLIGHT = 8
# The model card's instructions for each kind of input.
_QUERY_PREFIX = "query:"
_DOCUMENT_PREFIX = "passage:"


def _prompt(
    model: models.Model, prefix: str, text: str
) -> vllm.inputs.TextPrompt:
    return model.render(
        [
            {"role": "system", "content": prefix},
            {"role": "user", "content": text},
        ]
    )


@dataclasses.dataclass(frozen=True)
class DenseOutcome(search_outcome.SearchOutcome):
    """A dense search's ranking, and every candidate's scored documents."""

    _index: DenseIndex = dataclasses.field(repr=False)
    _document_scores: list[float] = dataclasses.field(repr=False)

    def scored_documents(
        self, candidate_id: str
    ) -> list[candidate_documents.ScoredDocument]:
        """Returns the candidate's scored documents, in document order."""
        rows = self._index._document_rows[candidate_id]
        return [
            candidate_documents.ScoredDocument(
                self._index._documents[row], self._document_scores[row]
            )
            for row in rows
        ]


@dataclasses.dataclass(frozen=True)
class DenseVectors:
    """A corpus's encoded documents.

    embeddings         one normalized row per document
    document_rows      each candidate's rows, in corpus order
    index_build_usage  the embedder requests that encoded them
    """

    embeddings: torch.Tensor
    document_rows: dict[str, range]
    index_build_usage: token_usage.Usage


async def encode_corpus(
    documents: list[candidate_documents.CandidateDocuments],
    model: models.Model,
) -> DenseVectors:
    """Encodes the documents, a few tasks of them at a time.

    Raises if there are no documents, or one exceeds the embedder's context.
    """
    document_rows, start = {}, 0
    for candidate in documents:
        end = start + len(candidate.documents)
        document_rows[candidate.candidate_id] = range(start, end)
        start = end
    tasks = list(
        itertools.batched(
            [
                _prompt(model, _DOCUMENT_PREFIX, d.text)
                for c in documents
                for d in c.documents
            ],
            _DOCUMENTS_PER_TASK,
        )
    )
    in_flight = asyncio.Semaphore(_TASKS_IN_FLIGHT)

    async def encode(
        task: tuple[vllm.inputs.TextPrompt, ...],
    ) -> models.CallResult:
        async with in_flight:
            return await model.encode(task)

    calls = await asyncio.gather(*(encode(task) for task in tasks))
    rows = [r.data for call in calls for r in call.results]
    if not rows:
        raise ValueError("the corpus has no documents to encode")
    embeddings = torch.from_numpy(np.stack(rows))
    logger.info(
        "Built dense index: %d vectors for %d candidates, dim=%d",
        embeddings.shape[0],
        len(document_rows),
        embeddings.shape[1],
    )
    return DenseVectors(
        embeddings=embeddings,
        document_rows=document_rows,
        index_build_usage=token_usage.Usage.sum(call.usage for call in calls),
    )


class DenseVectorsBuild(index_build.IndexBuild[DenseVectors]):
    """The encoded documents of a corpus."""

    name = "dense"
    source_files = (__file__, models.__file__, index_build.UV_LOCKFILE)

    def __init__(
        self,
        documents: list[candidate_documents.CandidateDocuments],
        embedding_model: str,
    ) -> None:
        """Initializes the build.

        Args:
            documents: The documents it encodes.
            embedding_model: The model that encodes them, started for the
                build alone.
        """
        self._documents = documents
        self._embedding_model = embedding_model

    @override
    def settings(self) -> dict[str, Any]:
        return {"embedding_model": self._embedding_model}

    @override
    def data_fingerprint(self) -> str:
        h = hashlib.sha256()
        for candidate in self._documents:
            h.update(f"{candidate.candidate_id}\0".encode())
            for d in candidate.documents:
                h.update(f"{d.kind}\0{d.text}\0".encode())
        return h.hexdigest()

    @override
    async def build(self) -> DenseVectors:
        with models.embedder(
            self._embedding_model, models.gpu_count()
        ) as model:
            return await encode_corpus(self._documents, model)


class DenseIndex:
    """Exact top-k search over normalized embeddings.

    The embedder L2-normalizes the document vectors and the query, so a dot
    product is their cosine similarity, the model's similarity function.
    """

    def __init__(
        self,
        vectors: DenseVectors,
        documents: list[candidate_documents.CandidateDocuments],
        model: models.Model,
    ) -> None:
        """Initializes the index.

        Args:
            vectors: The corpus's encoded documents.
            documents: The documents the vectors encode, in their order.
            model: The embedding model, which encodes queries.

        Raises:
            ValueError: The vectors don't encode these documents.
        """
        self._documents = [d for c in documents for d in c.documents]
        if [c.candidate_id for c in documents] != list(
            vectors.document_rows
        ) or len(self._documents) != vectors.embeddings.shape[0]:
            raise ValueError("the vectors don't encode these documents")
        self._embeddings = vectors.embeddings
        self._document_rows = vectors.document_rows
        self._candidate_ids = list(vectors.document_rows)
        self._document_starts = [
            rows.start for rows in vectors.document_rows.values()
        ]
        self._model = model
        self._index_build_usage = vectors.index_build_usage

    @property
    def index_build_usage(self) -> token_usage.Usage:
        """The embedder requests that encoded the corpus once."""
        return self._index_build_usage

    async def search(self, query: str, top_k: int) -> DenseOutcome:
        """Returns the top_k candidates and the embedder's query tokens."""
        call = await self._model.encode(
            [_prompt(self._model, _QUERY_PREFIX, query)]
        )
        ranked, document_scores = await asyncio.to_thread(
            self._score, call.results[0].data, top_k
        )
        return DenseOutcome(ranked, call.usage, self, document_scores)

    def _score(
        self, query_embedding: np.ndarray, top_k: int
    ) -> tuple[list[search_outcome.ScoredCandidate], list[float]]:
        """Returns the top_k candidates and every document's score."""
        query_vector = torch.nan_to_num(
            torch.from_numpy(query_embedding), nan=0.0, posinf=0.0, neginf=0.0
        )
        document_scores = self._embeddings @ query_vector
        # Each candidate's score is its best document's.
        scores = torch.from_numpy(
            np.maximum.reduceat(document_scores.numpy(), self._document_starts)
        )
        top = torch.topk(scores, k=min(top_k, scores.shape[0]))
        ranked = [
            search_outcome.ScoredCandidate(self._candidate_ids[i], score)
            for i, score in zip(top.indices.tolist(), top.values.tolist())
        ]
        return ranked, document_scores.tolist()
