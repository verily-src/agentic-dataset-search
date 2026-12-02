"""The strongest single-index search.

          +-> BM25  --+
  query --+           +-> RRF -> rerank_pool -> reranker -> top_k
          +-> dense --+
         (fusion_depth each)

- Shared by the hybrid_rerank arm and the agent's search tool, so both see
  the same index.
- Fusing recovers candidates either index alone misses. RRF fuses on rank,
  so the lexical and cosine scales never have to be reconciled.
- The reranker reads each candidate's data document and its best metadata
  documents by dense score. Reading them all is several times slower and no
  better.
"""

import asyncio
import collections
from collections.abc import AsyncGenerator
import contextlib
import pathlib

from agentic_dataset_search.indexing import bm25_index
from agentic_dataset_search.indexing import candidate_documents
from agentic_dataset_search.indexing import dense_index
from agentic_dataset_search.indexing import index_store
from agentic_dataset_search.indexing import models
from agentic_dataset_search.indexing import rerank_index
from agentic_dataset_search.indexing import search_outcome
from agentic_dataset_search.shared.clients import token_usage


class HybridRerankIndex:
    """BM25 and dense fused by reciprocal rank, then reranked."""

    def __init__(
        self,
        bm25: bm25_index.BM25Index,
        dense: dense_index.DenseIndex,
        reranker: rerank_index.Reranker,
        rrf_k: int,
        rerank_metadata_documents: int,
    ) -> None:
        """Initializes the index.

        Args:
            bm25: The lexical index.
            dense: The embedding index.
            reranker: The cross-encoder that reorders the fused candidates.
            rrf_k: The reciprocal rank fusion constant.
            rerank_metadata_documents: How many of a candidate's best metadata
                documents the reranker reads, with its data document.
        """
        self._bm25 = bm25
        self._dense = dense
        self._reranker = reranker
        self._rrf_k = rrf_k
        self._rerank_metadata_documents = rerank_metadata_documents

    @classmethod
    @contextlib.asynccontextmanager
    async def serve(
        cls,
        corpus_dir: pathlib.Path,
        *,
        bm25_max_field_values: int,
        max_sample_instances: int,
        embedding_model: str,
        reranker_model: str,
        bm25_data_weight: float,
        rrf_k: int,
        rerank_metadata_documents: int,
    ) -> AsyncGenerator[HybridRerankIndex]:
        """Serves the index over a corpus until the context ends.

        Its parts load from disk if an earlier run built them. Otherwise they
        are built before its models start.
        """
        bm25, documents, vectors = await _parts(
            corpus_dir,
            bm25_max_field_values,
            bm25_data_weight,
            max_sample_instances,
            embedding_model,
        )
        # The embedder only embeds queries here, so one GPU is enough and the
        # others keep their memory for the reranker.
        with (
            models.embedder(embedding_model, 1) as embedder,
            models.reranker(reranker_model, models.gpu_count()) as reranker,
        ):
            yield cls(
                bm25,
                dense_index.DenseIndex(vectors, documents, embedder),
                rerank_index.Reranker(reranker),
                rrf_k=rrf_k,
                rerank_metadata_documents=rerank_metadata_documents,
            )

    @property
    def index_build_usage(self) -> token_usage.Usage:
        """The embedder tokens read once to encode the corpus."""
        return self._dense.index_build_usage

    def _fuse(
        self,
        rankings: list[list[search_outcome.ScoredCandidate]],
        rerank_pool: int,
    ) -> list[str]:
        fused: collections.defaultdict[str, float] = collections.defaultdict(
            float
        )
        for ranked in rankings:
            for rank, candidate in enumerate(ranked):
                fused[candidate.candidate_id] += 1.0 / (self._rrf_k + rank + 1)
        return sorted(fused, key=fused.__getitem__, reverse=True)[:rerank_pool]

    def _documents_to_rerank(
        self, scored: list[candidate_documents.ScoredDocument]
    ) -> list[candidate_documents.Document]:
        """Returns the data documents and the best metadata documents."""
        by_score = [s.document for s in sorted(scored, key=lambda s: -s.score)]
        data = [
            d
            for d in by_score
            if d.kind == candidate_documents.DocumentKind.DATA
        ]
        metadata = [
            d
            for d in by_score
            if d.kind == candidate_documents.DocumentKind.METADATA
        ]
        return data + metadata[: self._rerank_metadata_documents]

    async def search(
        self, query: str, top_k: int, fusion_depth: int, rerank_pool: int
    ) -> search_outcome.SearchOutcome:
        """Returns the top_k candidates and the tokens each model read.

        BM25 and dense each contribute their top fusion_depth, and the reranker
        reorders the top rerank_pool fused candidates.
        """
        lexical, dense = await asyncio.gather(
            asyncio.to_thread(self._bm25.search, query, fusion_depth),
            self._dense.search(query, fusion_depth),
        )
        candidates = self._fuse([lexical, dense.ranked], rerank_pool)
        reranked = await self._reranker.rerank(
            query,
            [
                candidate_documents.CandidateDocuments(
                    c, self._documents_to_rerank(dense.scored_documents(c))
                )
                for c in candidates
            ],
            top_k=top_k,
        )
        return search_outcome.SearchOutcome(
            reranked.ranked,
            dense.usage + reranked.usage,
        )


async def _parts(
    corpus_dir: pathlib.Path,
    bm25_max_field_values: int,
    bm25_data_weight: float,
    max_sample_instances: int,
    embedding_model: str,
) -> tuple[
    bm25_index.BM25Index,
    list[candidate_documents.CandidateDocuments],
    dense_index.DenseVectors,
]:
    """Returns the BM25 index, the dense index's documents and their vectors."""

    async def documents_and_vectors() -> tuple[
        list[candidate_documents.CandidateDocuments], dense_index.DenseVectors
    ]:
        documents = await index_store.load_or_build(
            candidate_documents.DocumentsBuild(corpus_dir, max_sample_instances)
        )
        vectors = await index_store.load_or_build(
            dense_index.DenseVectorsBuild(documents, embedding_model)
        )
        return documents, vectors

    bm25, (documents, vectors) = await asyncio.gather(
        index_store.load_or_build(
            bm25_index.BM25Build(
                corpus_dir, bm25_max_field_values, bm25_data_weight
            )
        ),
        documents_and_vectors(),
    )
    return bm25, documents, vectors
