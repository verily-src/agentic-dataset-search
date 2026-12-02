"""Per-query scores of a set of runs.

per_query(runs) scores the runs against one shared set of labels per scope,
and returns one row per (run, query):

  run_id, role, system, arm, preprocessing   the run (arm and preprocessing
                                             are None for a baseline)
  benchmark, scope, query_type               where it ran, e.g. pneuma,
                                             pneuma/fetaqa/bc2, pneuma/content
  query_id
  raw_<metric>   against the benchmark's labels
  adj_<metric>   against the adjudicated labels: the benchmark's labels with
                 the judges' grades applied, see judges.verdicts.ScopeTruth

The runs passed in are the label pool:

  runs --returns--> judges' grades on them --> adjudicated labels
    |                                                  |
    +----------> raw_<metric>, adj_<metric> <----------+

So an analysis scores exactly the runs it compares, and other runs never
change its numbers.
"""

import collections

import pandas as pd

from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import labels as judge_labels
from agentic_dataset_search.judges import verdicts
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import retrieval_metrics
from agentic_dataset_search.scoring import runs as runs_lib

# A scope's labels by query, the shape the metrics read.
type _Labels = dict[ids.QueryId, dict[ids.CandidateId, int]]


def _truths(
    runs: list[runs_lib.Run],
) -> dict[scopes.Scope, verdicts.ScopeTruth]:
    """Returns each scope's labels, adjudicated on the runs' returns there."""
    by_scope: dict[scopes.Scope, list[str]] = collections.defaultdict(list)
    for run in runs:
        by_scope[run.scope].append(run.run_id)
    return {
        scope: verdicts.ScopeTruth.from_scope(
            scope, judge_labels.returned_by(run_ids)
        )
        for scope, run_ids in by_scope.items()
    }


def _unscorable(run: runs_lib.Run, adjusted: _Labels) -> set[ids.QueryId]:
    """Returns answered queries that adjudication leaves no relevant label.

    The spurious judge lowered every positive label and no return was graded
    relevant. trec_eval cannot score such a query.
    """
    return {
        q["query_id"]
        for q in run.results()
        if q["query_id"] in adjusted
        and not any(grade > 0 for grade in adjusted[q["query_id"]].values())
    }


def unscorable_counts(runs: list[runs_lib.Run]) -> dict[str, int]:
    """Returns, per run id, how many answered queries per_query leaves out."""
    truths = _truths(runs)
    return {
        run.run_id: len(_unscorable(run, truths[run.scope].adjusted.by_query()))
        for run in runs
    }


def per_query(runs: list[runs_lib.Run]) -> pd.DataFrame:
    """Returns one row per (run, query), with raw and adjudicated metrics.

    Each benchmark's runs carry its experiment_design.METRICS. Unscorable
    queries are left out of both raw and adjudicated, keeping the two a
    paired set.
    """
    truths = _truths(runs)
    rows = []
    for run in runs:
        raw = truths[run.scope].raw.by_query()
        adjusted = truths[run.scope].adjusted.by_query()
        dropped = _unscorable(run, adjusted)
        predictions = {
            q["query_id"]: q["prediction"]
            for q in run.results()
            if q["query_id"] not in dropped
        }
        metrics = experiment_design.METRICS[run.scope.benchmark]
        scored = {
            prefix: retrieval_metrics.per_query_metrics(
                predictions,
                {qid: labels.get(qid, {}) for qid in predictions},
                metrics,
            )
            for prefix, labels in (("raw", raw), ("adj", adjusted))
        }
        configuration = run.configuration
        rows += [
            {
                "run_id": run.run_id,
                "role": run.role,
                "system": run.system,
                "arm": configuration.arm if configuration else None,
                "preprocessing": (
                    configuration.preprocessing if configuration else None
                ),
                "benchmark": run.scope.benchmark,
                "scope": run.scope.label(),
                "query_type": experiment_design.benchmark_query_type(run.scope),
                "query_id": qid,
                **{
                    f"{prefix}_{m}": scored[prefix][qid][m]
                    for prefix in scored
                    for m in metrics
                },
            }
            for qid in sorted(predictions)
        ]
    return pd.DataFrame(rows)


def by_query(scores: pd.DataFrame) -> pd.DataFrame:
    """Returns one run's or system's rows indexed by (scope, query_id).

    Raises:
        ValueError: A (scope, query) appears twice, so the rows hold more
            than one run per scope.
    """
    return scores.set_index(
        ["scope", "query_id"], verify_integrity=True
    ).sort_index()
