"""What the experiment is: its configurations, metrics, and query types."""

import dataclasses

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes

# The unit the tables report by: the scope without its collection, with
# Pneuma's query types named content (bc) or context (bx), e.g.
# acordar/keyword or pneuma/content.
BenchmarkQueryType = str
BENCHMARK_QUERY_TYPES = [
    "acordar/keyword",
    "acordar/question",
    "pneuma/content",
    "pneuma/context",
]
# The grades of each benchmark whose scale has more than two, for agreement
# on the full scale.
ORDINAL_GRADES: dict[data_loader.Benchmark, tuple[int, ...]] = {
    "acordar": (0, 1, 2)
}
# The metric each benchmark's headline comparison and ablation figures report.
PRIMARY_METRIC: dict[data_loader.Benchmark, str] = {
    "pneuma": "hit_rate@1",
    "acordar": "ndcg@10",
}
# The smallest lead on the primary metric the study was sized to detect,
# fixed before the runs. It is also the margin within which correcting the
# labels counts as leaving a comparison unchanged.
TARGET_LEAD: dict[data_loader.Benchmark, float] = {
    "pneuma": 0.10,
    "acordar": 0.05,
}
# The metrics each benchmark's figures and tables report, primary first.
REPORTED_METRICS: dict[data_loader.Benchmark, list[str]] = {
    "pneuma": ["hit_rate@1", "hit_rate@5", "precision@5", "mrr"],
    "acordar": ["ndcg@10", "ndcg@20", "map@10", "mrr"],
}
# Every metric a run is scored on: the reported ones, and recall@20 for
# ACORDAR, which the leads table adds to check the comparison on one more.
METRICS: dict[data_loader.Benchmark, list[str]] = {
    "pneuma": REPORTED_METRICS["pneuma"],
    "acordar": [*REPORTED_METRICS["acordar"], "recall@20"],
}


def benchmark_query_type(scope: scopes.Scope) -> BenchmarkQueryType:
    """Returns the scope's benchmark and query type, e.g. pneuma/content."""
    if scope.benchmark == "acordar":
        return f"acordar/{scope.query_type}"
    kind = "content" if scope.query_type.startswith("bc") else "context"
    return f"pneuma/{kind}"


@dataclasses.dataclass(frozen=True)
class Configuration:
    """An arm with its preprocessing setting, from a run's Hydra config."""

    arm: str
    preprocessing: str  # on | off


# The agent configuration the headline comparison and the flaw tables use.
HEADLINE = Configuration("search_filesystem", "on")
# What the ablation and cost tables compare the agent arms against.
HYBRID_RERANK = Configuration("hybrid_rerank", "on")
# The headline agent's harness. Any other harness is the cross-vendor
# comparison.
PRIMARY_HARNESS = "claude"
