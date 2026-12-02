"""What runs' queries cost: tokens, time, model requests, and tool calls."""

import collections
from collections.abc import Iterable
import dataclasses
from typing import Self

from agentic_dataset_search.agents import query_stats
from agentic_dataset_search.scoring import runs as runs_lib
from agentic_dataset_search.shared.clients import token_usage


@dataclasses.dataclass(frozen=True)
class QueryUsage:
    """The usage of a set of queries, pooled over the runs that answered them.

    Tokens and tool calls are summed over the queries. The rest are means
    per query.
    """

    tokens: token_usage.Usage
    n_queries: int
    latency_s: float
    searching_s: float  # time with at least one search running
    steps: float  # model requests
    tool_calls: collections.Counter[str]

    @classmethod
    def of(cls, runs: Iterable[runs_lib.Run]) -> Self:
        """Returns the usage of every query the runs answered."""
        stats = [
            query_stats.QueryStats.from_dict(q["stats"])
            for run in runs
            for q in run.results()
        ]
        n = len(stats)
        tool_calls: collections.Counter[str] = collections.Counter()
        for s in stats:
            tool_calls.update(s.tool_call_counts)
        return cls(
            tokens=token_usage.Usage.sum(s.usage for s in stats),
            n_queries=n,
            latency_s=sum(s.latency_ms for s in stats) / n / 1000.0,
            searching_s=sum(s.searching_ms for s in stats) / n / 1000.0,
            steps=sum(s.num_steps for s in stats) / n,
            tool_calls=tool_calls,
        )

    def cost_per_query(self) -> float:
        """Returns the mean list-price cost per query, in USD."""
        return self.tokens.cost_usd() / self.n_queries
