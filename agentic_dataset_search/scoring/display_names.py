"""Display names for everything the tables and figures show."""

from collections.abc import Iterable

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes

BENCH_TITLE: dict[data_loader.Benchmark, str] = {
    "pneuma": "Pneuma",
    "acordar": "ACORDAR",
}
# Pneuma's source collections (which Pneuma calls datasets), by corpus
# directory name.
COLLECTION_TITLE: dict[data_loader.PneumaCollection, str] = {
    "adventure_works": "Adventure Works",
    "chembl_10K": "ChEMBL",
    "chicago_10K": "Chicago",
    "fetaqa": "FeTaQA",
    "public_bi": "Public BI",
}
_METRIC_LABEL = {
    "hit_rate@1": "hit rate@1",
    "hit_rate@5": "hit rate@5",
    "precision@5": "precision@5",
    "ndcg@10": "nDCG@10",
    "ndcg@20": "nDCG@20",
    "map@10": "MAP@10",
    "recall@20": "recall@20",
    "mrr": "MRR@20",  # agents and baselines return at most 20
}


def metric_label(m: str) -> str:
    """Returns a metric id as a chart shows it, e.g. ndcg@10 -> nDCG@10."""
    return _METRIC_LABEL[m]


# Keeps run-id jargon (pneuma_full, fsdm, ...) out of the charts and tables.
SYSTEM_LABEL = {
    "pneuma_full": "Pneuma",
    "fsdm": "FSDM (sparse)",
    "bm25": "BM25 (sparse)",
    "lmd": "LMD (sparse)",
    "tfidf": "TF-IDF (sparse)",
    "dpr": "DPR (dense)",
    "colbert": "ColBERT (dense)",
}


def pretty_system(name: str) -> str:
    """Returns a system id as a chart shows it, e.g. fsdm -> FSDM (sparse)."""
    return SYSTEM_LABEL[name]


HARNESS_LABEL = {"claude": "Claude Code", "codex": "Codex"}


def agent_label(harness: str, model: str) -> str:
    """Returns an agent's harness and model, e.g. Codex (gpt-6.1-sol)."""
    return f"{HARNESS_LABEL[harness]} ({model})"


def pneuma_collections(scopes_used: Iterable[scopes.Scope]) -> str:
    """Returns the Pneuma collections a table covers, e.g. FeTaQA.

    Several read as pooled, e.g. 5 collections pooled.
    """
    # Only Pneuma scopes have a collection.
    collections = sorted(
        {s.collection for s in scopes_used if s.collection is not None}
    )
    if len(collections) == 1:
        return COLLECTION_TITLE[collections[0]]
    return f"{len(collections)} collections pooled"


def pretty_query_type(
    query_type: str, scopes_used: Iterable[scopes.Scope]
) -> str:
    """Returns a query type as a reader sees it, with its Pneuma collections.

    For example, with FeTaQA the only Pneuma collection among scopes_used:
      pneuma/content   ->  Pneuma FeTaQA content
      acordar/keyword  ->  ACORDAR keyword
    """
    benchmark, kind = query_type.split("/")
    collections = (
        [pneuma_collections(scopes_used)] if benchmark == "pneuma" else []
    )
    return " ".join(
        [
            BENCH_TITLE[data_loader.parse_benchmark(benchmark)],
            *collections,
            QUERY_TYPE_TITLE[kind],
        ]
    )


# The label-error audits, by the judge's name.
AUDIT_LABEL: dict[str, str] = {
    "missing": "Missing",
    "spurious": "Spurious",
}

# Query-type ids to display names. The id stays the filter key.
QUERY_TYPE_TITLE = {
    "bc2": "content",
    "bx2": "context",
    "keyword": "keyword",
    "question": "question",
    "content": "content",
    "context": "context",
}


def pretty_scope(label: str) -> str:
    """Returns a scope or query-type id as a reader sees it.

    For example:
      pneuma/fetaqa/bc2  ->  Pneuma FeTaQA content
      acordar/keyword    ->  ACORDAR keyword
    """
    scope = scopes.Scope.parse(label)
    return " ".join(
        [
            BENCH_TITLE[scope.benchmark],
            *([COLLECTION_TITLE[scope.collection]] if scope.collection else []),
            QUERY_TYPE_TITLE[scope.query_type],
        ]
    )


# The models that spend tokens, in the order a token cell lists them.
MODEL_LABEL = {
    "claude-sonnet-5-5": "Sonnet 5.5",
    "claude-haiku-5-5": "Haiku 5.5",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "nvidia/Nemotron-3.5-Embed-8B-BF16": "Nemotron Embed",
    "nvidia/Nemotron-3.5-Rerank-8B-BF16": "Nemotron Rerank",
}
