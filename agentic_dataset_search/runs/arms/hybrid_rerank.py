"""Runs the hybrid search alone as an arm, with no agent."""

from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.indexing import hybrid_rerank_index
from agentic_dataset_search.indexing import search_outcome
from agentic_dataset_search.runs import runner as runs_runner


class HybridRerankQueryRunner:
    """Returns the hybrid search's reranked ranking as the prediction."""

    def __init__(
        self,
        index: hybrid_rerank_index.HybridRerankIndex,
        result_count: int,
        fusion_depth: int,
        rerank_pool: int,
    ) -> None:
        """Initializes the runner."""
        self._index = index
        self._result_count = result_count
        self._fusion_depth = fusion_depth
        self._rerank_pool = rerank_pool

    async def run_query(
        self, query: data_loader.Query, run_id: str
    ) -> runs_runner.QueryResult:
        """Searches the index for query and returns its ranking."""
        start_ms = search_outcome.now_ms()
        outcome = await self._index.search(
            query.text,
            self._result_count,
            self._fusion_depth,
            self._rerank_pool,
        )
        span = search_outcome.Span.since(start_ms)
        stats = stats_lib.QueryStats()
        stats.add_index_search(outcome.usage, span)
        stats.finish(span.ms, {})
        return runs_runner.QueryResult(
            query_id=query.query_id,
            prediction=[c.candidate_id for c in outcome.ranked],
            stats=stats,
            error=None,
            transcript=None,
        )
