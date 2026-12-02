"""Cross-encoder rerank of a retrieved candidate list.

A candidate's score is its best document's score.
"""

import vllm.inputs

from agentic_dataset_search.indexing import candidate_documents
from agentic_dataset_search.indexing import models
from agentic_dataset_search.indexing import search_outcome
from agentic_dataset_search.shared.clients import token_usage


class Reranker:
    """Reorders candidates by a cross-encoder's score of their documents."""

    def __init__(self, model: models.Model) -> None:
        """Initializes the reranker."""
        self._model = model

    def _prompt(self, query: str, document: str) -> vllm.inputs.TextPrompt:
        return self._model.render(
            [
                {"role": "query", "content": query},
                {"role": "document", "content": document},
            ]
        )

    async def rerank(
        self,
        query: str,
        candidates: list[candidate_documents.CandidateDocuments],
        top_k: int,
    ) -> search_outcome.SearchOutcome:
        """Returns the top_k candidates by their best document's score.

        Raises if a pair exceeds the reranker's context.
        """
        if not candidates:
            return search_outcome.SearchOutcome([], token_usage.Usage.empty())
        # One pair per document, and a candidate usually has several.
        owners = [c.candidate_id for c in candidates for _ in c.documents]
        prompts = [
            self._prompt(query, d.text) for c in candidates for d in c.documents
        ]
        call = await self._model.encode(prompts)
        best: dict[str, float] = {}
        for candidate_id, result in zip(owners, call.results, strict=True):
            score = float(result.data[0])
            best[candidate_id] = max(best.get(candidate_id, score), score)
        # Stable, so tied candidates keep their input order.
        ranked = sorted(
            (c.candidate_id for c in candidates), key=lambda c: -best[c]
        )[:top_k]
        return search_outcome.SearchOutcome(
            [search_outcome.ScoredCandidate(c, best[c]) for c in ranked],
            call.usage,
        )
