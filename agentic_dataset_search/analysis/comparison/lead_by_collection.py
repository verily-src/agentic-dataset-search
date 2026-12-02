"""Does the agent's lead hold across Pneuma collections of different shape?

Writes results/tables/lead_by_collection.tex: per Pneuma collection, ordered
by corpus size, the agent's adjudicated lead over Pneuma's retriever on the
primary metric, for content and context queries.
"""

import dataclasses

import pandas as pd

from agentic_dataset_search import paths
from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.comparison import leads
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs

# Each Pneuma query type's scope suffix.
QUERY_TYPES = {"pneuma/content": "bc2", "pneuma/context": "bx2"}


@dataclasses.dataclass(frozen=True)
class Shape:
    """A collection's shape as Pneuma reports it (Balaka et al. 2025)."""

    tables: int
    avg_rows: int
    avg_cols: int


PUBLISHED_SHAPE = {
    "chembl_10K": Shape(tables=78, avg_rows=5_161, avg_cols=7),
    "adventure_works": Shape(tables=88, avg_rows=9_127, avg_cols=8),
    "public_bi": Shape(tables=203, avg_rows=20, avg_cols=66),
    "chicago_10K": Shape(tables=802, avg_rows=2_812, avg_cols=17),
    "fetaqa": Shape(tables=10_330, avg_rows=14, avg_cols=6),
}


def _shape(collection: str) -> Shape:
    """Returns the published shape, checked against our corpus's table count."""
    shape = PUBLISHED_SHAPE[collection]
    run = next(
        r
        for r in runs.load(runs.Role.HEADLINE_AGENT)
        if r.scope.collection == collection and r.scope.query_type == "bc2"
    )
    corpus = paths.ROOT / run.config["benchmark"]["candidates_dir"]
    tables = sum(1 for p in corpus.glob("*") if p.is_dir())
    if tables != shape.tables:
        raise ValueError(
            f"{collection} has {tables} tables, Pneuma reports {shape.tables}"
        )
    return shape


def table() -> pd.DataFrame:
    """Returns one row per collection, ordered by corpus size.

    Each row carries

      tables, avg_rows, avg_cols  the published shape
      <kind>_mean                 the agent's adjudicated lead over Pneuma's
                                  retriever on the primary metric, for kind
                                  content and context
      <kind>_lo, _hi              its bootstrap 95% CI
    """
    pneuma = {
        run.scope
        for run in runs.load(runs.Role.HEADLINE_AGENT)
        if run.scope.benchmark == "pneuma"
    }
    scored = leads.headline_scores(pneuma)
    metric = experiment_design.PRIMARY_METRIC["pneuma"]
    rows = []
    for collection in data_loader.PNEUMA_COLLECTIONS:
        row: dict[str, object] = {
            "collection": collection,
            **dataclasses.asdict(_shape(collection)),
        }
        for query_type, suffix in QUERY_TYPES.items():
            scope = scopes.Scope("pneuma", collection, suffix)
            gap = leads.lead(
                scored[scored["scope"] == scope.label()],
                leads.PUBLISHED[query_type]["published"],
                f"adj_{metric}",
            )
            kind = query_type.split("/")[1]
            row |= {
                f"{kind}_mean": gap.mean,
                f"{kind}_lo": gap.lo,
                f"{kind}_hi": gap.hi,
            }
        rows.append(row)
    return pd.DataFrame(rows).sort_values("tables", kind="stable")


def _caption() -> str:
    """Returns the caption, with each sample's size read from its runs."""
    sampled = {
        run.scope: len(run.results())
        for run in runs.load(runs.Role.HEADLINE_AGENT)
        if run.scope.benchmark == "pneuma"
    }
    fetaqa = {
        kind: sampled[scopes.Scope("pneuma", "fetaqa", suffix)]
        for kind, suffix in QUERY_TYPES.items()
    }
    others = {n for scope, n in sampled.items() if scope.collection != "fetaqa"}
    if len(others) != 1:
        raise ValueError(f"other collections differ in sample size: {others}")
    return (
        r"\textbf{On adjudicated labels the agent's lead over Pneuma's "
        r"retriever is positive on every collection.} Lead on hit rate@1 "
        rf"(95\% CI). FeTaQA uses the {fetaqa['pneuma/content']} content and "
        rf"{fetaqa['pneuma/context']} context queries of the main comparison, "
        rf"and each other collection {others.pop()} sampled queries per type."
    )


PRETTY = {
    "collection": "Collection",
    "tables": "Tables",
    "content": "Content",
    "context": "Context",
}


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the agent's lead per collection and query type."""
    df = table()
    shown = pd.DataFrame(
        {
            "collection": df["collection"].map(display_names.COLLECTION_TITLE),
            "tables": df["tables"].map("{:,}".format),
        }
    )
    for kind in ("content", "context"):
        shown[kind] = [
            # Both systems score the same on every query, so no CI.
            "tie"
            if lo == hi == 0
            else f"{mean:+.3f} {formatting.ci_string(lo, hi)}"
            for mean, lo, hi in zip(
                df[f"{kind}_mean"], df[f"{kind}_lo"], df[f"{kind}_hi"]
            )
        ]
    return tables.Table(
        shown,
        caption=_caption(),
        pretty=PRETTY,
        small=True,
    )


if __name__ == "__main__":
    render_artifact()
