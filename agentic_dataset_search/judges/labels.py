"""What the benchmark and the runs say about a scope's pairs. No judging.

ScopeLabels holds the facts the judges start from: the labels, which of them
are trusted, and what every run returned.
"""

from collections.abc import Iterable
import dataclasses
import functools
import json
import pathlib
from typing import Literal
from typing import Self

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import relevance
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.runs import run_store

# A trusted label's place in a judge's calibration: a known irrelevant, a
# known partially relevant, or a known relevant pair.
CalibrationRole = Literal["negative", "partial", "positive"]


def scope_runs(scope: scopes.Scope) -> list[run_store.Run]:
    """Returns every run of the scope with query results."""
    runs = run_store.find_runs(
        None,
        paths.RUNS_DIR,
        lambda c: scopes.Scope.from_benchmark_config(c["benchmark"]) == scope,
    )
    return [run for run in runs if run.has_artifact("query_results.json")]


def run_ids(scope: scopes.Scope) -> list[str]:
    """Returns the scope's run ids, sorted, as a judge file records them."""
    return sorted(run.run_id for run in scope_runs(scope))


@dataclasses.dataclass(frozen=True)
class ScopeLabels:
    """What the benchmark and the runs say about a scope's pairs."""

    scope: scopes.Scope
    candidates_dir: pathlib.Path
    run_ids: tuple[str, ...]  # the runs whose returns are pooled
    text: dict[ids.QueryId, str]
    # The datasheet answer each query was written from. None for all but
    # Pneuma's context queries.
    datasheet_tag: dict[ids.QueryId, str | None]
    raw: ids.Grades  # the benchmark's labels
    trusted: frozenset[ids.PairId]  # never disputed, the calibration pool
    returns: frozenset[ids.PairId]  # every run's returns

    @classmethod
    @functools.cache
    def from_scope(cls, scope: scopes.Scope) -> Self:
        """Reads the scope's labels and returns for the queries its runs ran."""
        runs = scope_runs(scope)
        if not runs:
            raise FileNotFoundError(
                f"no runs of {scope} under {paths.RUNS_DIR}"
            )
        benchmark = runs[0].config["benchmark"]
        returns = returned_by(run.run_id for run in runs)
        query_ids = {p.query_id for p in returns}
        query_set = data_loader.load_queries(
            scope.benchmark,
            paths.ROOT / benchmark["data_dir"],
            query_type=scope.query_type,
            collections=[scope.collection] if scope.collection else None,
        )
        raw = {
            ids.PairId(qid, cid): grade
            for qid in query_ids
            for cid, grade in query_set.ground_truth[qid].relevant.items()
        }
        return cls(
            scope=scope,
            candidates_dir=paths.ROOT / benchmark["candidates_dir"],
            run_ids=tuple(sorted(run.run_id for run in runs)),
            text={
                q.query_id: q.text
                for q in query_set.queries
                if q.query_id in query_ids
            },
            datasheet_tag={
                qid: query_set.ground_truth[qid].source_datasheet_tag
                for qid in query_ids
            },
            raw=ids.Grades(raw),
            trusted=_trusted(scope, query_set, query_ids, raw),
            returns=returns,
        )

    @property
    def unlabelled_returns(self) -> frozenset[ids.PairId]:
        """Returned pairs with no label."""
        return self.returns - self.raw.pairs

    @property
    def zero_returns(self) -> frozenset[ids.PairId]:
        """Returned pairs the labels grade 0."""
        return frozenset(
            p for p in self.returns if self.raw.by_pair.get(p) == 0
        )

    @property
    def positive_labels(self) -> frozenset[ids.PairId]:
        """Labels with a grade above 0."""
        return frozenset(p for p, g in self.raw.by_pair.items() if g > 0)

    def pairs(self, pair_ids: frozenset[ids.PairId]) -> list[ids.Pair]:
        """Returns the pairs with their query text, sorted, ready to judge."""
        return [
            ids.Pair(p, self.text[p.query_id], self.datasheet_tag[p.query_id])
            for p in sorted(pair_ids)
        ]

    def calibration_role(self, pair: ids.PairId) -> CalibrationRole:
        """Returns a trusted label's calibration role.

        0 is negative, the top grade positive, a middle grade partial.
        """
        top = len(relevance.RELEVANCE[self.scope.benchmark].grades) - 1
        grade = self.raw.by_pair[pair]
        if grade == 0:
            return "negative"
        return "positive" if grade == top else "partial"


def _trusted(
    scope: scopes.Scope,
    query_set: data_loader.QuerySet,
    query_ids: set[ids.QueryId],
    raw: dict[ids.PairId, int],
) -> frozenset[ids.PairId]:
    """Returns the labels no judge disputes.

    They were graded against this query text or hold by construction.
    """
    match scope.benchmark, scope.query_type:
        case "acordar", "keyword":
            # Annotators graded each pair against the keyword query.
            return frozenset(raw)
        case "acordar", "question":
            # Question queries are LLM rewrites of the keyword queries that
            # share their qrels (Chen et al. 2024, section 2.4). The authors
            # checked each question's intent against its keyword query, but
            # no one regraded the pairs against the question.
            return frozenset()
        case "pneuma", query_type if query_type.startswith("bc"):
            # The content question's SQL was built from its source table's
            # values, and the question was checked against that SQL.
            return frozenset(
                ids.PairId(qid, cid)
                for qid in query_ids
                for cid in query_set.ground_truth[qid].source_tables
            )
        case "pneuma", _:
            # A context question's source table is only where an LLM wrote
            # the question from (section 6.2.3), so it is disputed too.
            return frozenset()
        case _:
            raise NotImplementedError(scope)


def returned_by(run_ids: Iterable[str]) -> frozenset[ids.PairId]:
    """Returns every pair in these runs' query_results.json."""
    pairs: set[ids.PairId] = set()
    for run_id in run_ids:
        results = json.loads(
            (paths.RUNS_DIR / run_id / "query_results.json").read_text()
        )
        for q in results:
            pairs.update(
                ids.PairId(q["query_id"], str(c)) for c in q["prediction"]
            )
    return frozenset(pairs)
