"""How do the benchmarks' labels cover and credit each system?

Computes, for label_fairness, one row per scope and system over the system's
top TOP_K returns per query.

  graded    the share the benchmark graded, at any grade
  added     labels the missing judge adds, per query
  removed   credited returns the spurious judge grades irrelevant, per query

Systems, on the ablation scopes:

  agent          the headline agent
  hybrid_rerank  with preprocessing on
  baselines      every published baseline that ran on the scope
"""

import dataclasses

import pandas as pd

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as judge_labels
from agentic_dataset_search.judges import verdicts
from agentic_dataset_search.scoring import audits
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import stats_methods

# ACORDAR's pool depth, and the depth of its primary metric.
TOP_K = 10
# The benchmarks that grade candidates irrelevant, so a return can be graded
# without being credited. Pneuma labels only its positives.
GRADES_IRRELEVANT: frozenset[data_loader.Benchmark] = frozenset({"acordar"})
AGENT = "agent"
# The per-pair flags that query_counts sums per query.
COUNTED = ["added", "added_outside", "added_zero", "removed"]


@dataclasses.dataclass(frozen=True)
class _ScopeGrades:
    """A scope's labels and both judges' grades on the pairs they audit."""

    labels: judge_labels.ScopeLabels
    missing: ids.Grades
    # None where every label is trusted, so the spurious audit has no pairs.
    spurious: ids.Grades | None


def _scope_grades(scope: scopes.Scope) -> _ScopeGrades:
    labels = judge_labels.ScopeLabels.from_scope(scope)
    missing = verdicts.stored_grades(scope, judge_lib.MissingJudge).restricted(
        judge_lib.MissingJudge.pairs(labels)
    )
    spurious = (
        verdicts.stored_grades(scope, judge_lib.SpuriousJudge).restricted(
            judge_lib.SpuriousJudge.pairs(labels)
        )
        if audits.applies(scope, judge_lib.SpuriousJudge.NAME)
        else None
    )
    return _ScopeGrades(labels, missing, spurious)


def shown_runs() -> dict[str, list[runs.Run]]:
    """Returns the runs the table shows, by system name."""
    ablated = runs.ablation_scopes()
    shown: dict[str, list[runs.Run]] = {}
    for run in runs.load(*runs.REPORTED):
        if run.scope not in ablated:
            continue
        if run.role == runs.Role.BASELINE:
            system = display_names.pretty_system(run.system)
        elif run.role == runs.Role.HEADLINE_AGENT:
            system = AGENT
        elif run.configuration == experiment_design.HYBRID_RERANK:
            system = experiment_design.HYBRID_RERANK.arm
        else:
            continue
        shown.setdefault(system, []).append(run)
    return shown


def _top_returns(run: runs.Run, grades: _ScopeGrades) -> pd.DataFrame:
    """Returns the run's top TOP_K returns per query as a pair table.

    A stats_methods pair table with one row per returned pair:

      graded         whether the benchmark graded the pair
      added          whether the missing judge graded it relevant
      added_outside  added, and the pair is outside the pool, so irrelevant
                     by default
      added_zero     added, and annotators graded the pair 0
      removed        whether the spurious judge graded its positive label
                     irrelevant
    """
    spurious = grades.spurious.by_pair if grades.spurious else {}
    rows = []
    for result in run.results():
        for candidate in result["prediction"][:TOP_K]:
            pair = ids.PairId(result["query_id"], str(candidate))
            graded = pair in grades.labels.raw.by_pair
            added = grades.missing.by_pair.get(pair, 0) > 0
            rows.append(
                {
                    "query": pair.query_id,
                    "weight": 1.0,
                    "graded": graded,
                    "added": added,
                    "added_outside": added and not graded,
                    "added_zero": added and graded,
                    "removed": spurious.get(pair) == 0,
                }
            )
    return pd.DataFrame(rows)


def query_counts(run: runs.Run) -> pd.DataFrame:
    """Returns the labels the judges add and remove in each query's top TOP_K.

    Indexed by query, over all the run's queries, with the columns COUNTED.
    A query with no such return counts 0.
    """
    return _counts(run, _top_returns(run, _scope_grades(run.scope)))


def _counts(run: runs.Run, returns: pd.DataFrame) -> pd.DataFrame:
    query_ids = [result["query_id"] for result in run.results()]
    return (
        returns.groupby("query")[COUNTED]
        .sum()
        .reindex(query_ids, fill_value=0)
        .rename_axis("query")
    )


def table() -> pd.DataFrame:
    """Returns one row per (scope, system), with the columns the module lists.

    graded is None for a benchmark that grades no candidate irrelevant, and
    removed is None where the spurious audit does not apply.
    """
    rows = []
    for system, system_runs in shown_runs().items():
        for run in system_runs:
            grades = _scope_grades(run.scope)
            returns = _top_returns(run, grades)
            counts = _counts(run, returns)
            rows.append(
                {
                    "scope": run.scope.label(),
                    "system": system,
                    "graded": (
                        stats_methods.rate_ci(returns, "graded")
                        if run.scope.benchmark in GRADES_IRRELEVANT
                        else None
                    ),
                    "added": stats_methods.mean_ci(counts["added"]),
                    "removed": (
                        stats_methods.mean_ci(counts["removed"])
                        if grades.spurious
                        else None
                    ),
                }
            )
    order = [
        AGENT,
        experiment_design.HYBRID_RERANK.arm,
        *display_names.SYSTEM_LABEL.values(),
    ]
    return pd.DataFrame(rows).sort_values(
        ["scope", "system"],
        key=lambda col: col.map(order.index) if col.name == "system" else col,
        kind="stable",
    )
