"""The headline agent's lead over hybrid_rerank and the published baselines.

Agent and baselines are scored against one set of labels per scope, at
cutoffs up to the 20 results every system may return. A system that returns
fewer is scored as trec_eval does, with the missing ranks counted as misses.
"""

from collections.abc import Collection
from collections.abc import Mapping

import pandas as pd

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores
from agentic_dataset_search.scoring import stats_methods

# The published baselines the agent is compared with, per query type, by role.
#   ACORDAR  its strongest sparse and dense models on that query type, by
#            the nDCG@10 its paper reports for the default variants
#   Pneuma   its full system
PUBLISHED: dict[experiment_design.BenchmarkQueryType, dict[str, str]] = {
    "acordar/keyword": {"sparse": "fsdm", "dense": "dpr"},
    "acordar/question": {"sparse": "tfidf", "dense": "dpr"},
    "pneuma/content": {"published": "pneuma_full"},
    "pneuma/context": {"published": "pneuma_full"},
}
# The columns _change fills, None off the primary metric.
CHANGE_COLUMNS = ["change_mean", "change_lo", "change_hi", "verdict"]
# The label sets a lead is measured on, by score column prefix.
LABEL_SETS = {"raw": "raw", "adj": "adjudicated"}


def headline_scores(on: Collection[scopes.Scope]) -> pd.DataFrame:
    """Returns per-query scores of the headline agent and the baselines.

    A scores.per_query table. The other reported runs feed the adjudicated
    labels but have no rows.
    """
    scored = scores.per_query(
        [run for run in runs.load(*runs.REPORTED) if run.scope in on]
    )
    return scored[
        scored["role"].isin([runs.Role.HEADLINE_AGENT, runs.Role.BASELINE])
    ]


def lead(
    scored: pd.DataFrame, baseline: str, column: str
) -> stats_methods.PairedGap:
    """Returns the agent's score minus the baseline's on shared queries."""
    agent = scored[scored["role"] == runs.Role.HEADLINE_AGENT]
    other = scored[
        (scored["role"] == runs.Role.BASELINE) & (scored["system"] == baseline)
    ]
    if agent.empty or other.empty:
        raise ValueError(f"no agent or no {baseline} rows to compare")
    return stats_methods.paired_gap(
        scores.by_query(agent), scores.by_query(other), column
    )


def compared_with(of_type: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Returns the systems the agent is compared with, each's rows by query.

    hybrid_rerank with preprocessing on, then the query type's published
    baselines, keyed by display name.
    """
    (query_type,) = of_type["query_type"].unique()
    hybrid = experiment_design.HYBRID_RERANK
    compared = {
        hybrid.arm: of_type[
            (of_type["arm"] == hybrid.arm)
            & (of_type["preprocessing"] == hybrid.preprocessing)
        ]
    }
    for baseline in PUBLISHED[query_type].values():
        compared[display_names.pretty_system(baseline)] = of_type[
            (of_type["role"] == runs.Role.BASELINE)
            & (of_type["system"] == baseline)
        ]
    return {name: scores.by_query(rows) for name, rows in compared.items()}


def _change(
    agent: pd.DataFrame,
    other: pd.DataFrame,
    benchmark: data_loader.Benchmark,
    metric: str,
) -> dict[str, object]:
    """Returns how far adjudication moves the lead, on the primary metric.

    The margin is in the primary metric's units, so every other metric's
    change columns are None.
    """
    if metric != experiment_design.PRIMARY_METRIC[benchmark]:
        return dict.fromkeys(CHANGE_COLUMNS)
    change = stats_methods.paired_equivalence(
        stats_methods.paired_diffs(agent, other, f"adj_{metric}"),
        stats_methods.paired_diffs(agent, other, f"raw_{metric}"),
        experiment_design.TARGET_LEAD[benchmark],
    )
    return {
        "change_mean": change.difference,
        "change_lo": change.lower,
        "change_hi": change.upper,
        "verdict": change.verdict,
    }


def leads(metrics: Mapping[data_loader.Benchmark, list[str]]) -> pd.DataFrame:
    """Returns the agent's lead per (query type, compared system, metric).

    On the ablation scopes, over hybrid_rerank and each published baseline.
    For labels raw (the benchmark's) and adj (adjudicated):

      <labels>_mean     the lead
      <labels>_lo, _hi  its bootstrap 95% CI
      <labels>_p        its sign-flip permutation p

    And how far adjudication moves the lead, tested for equivalence within
    experiment_design.TARGET_LEAD, on the primary metric only:

      change_mean            adjudicated lead minus raw lead
      change_lo, change_hi   its 90% CI
      verdict                stats_methods.PairedEquivalence's verdict
    """
    ablated = runs.ablation_scopes()
    scored = scores.per_query(
        [run for run in runs.load(*runs.REPORTED) if run.scope in ablated]
    )
    rows = []
    for query_type in experiment_design.BENCHMARK_QUERY_TYPES:
        of_type = scored[scored["query_type"] == query_type]
        benchmark = data_loader.parse_benchmark(of_type["benchmark"].iat[0])
        agent = scores.by_query(
            of_type[of_type["role"] == runs.Role.HEADLINE_AGENT]
        )
        for against, other in compared_with(of_type).items():
            for metric in metrics[benchmark]:
                row: dict[str, object] = {
                    "query_type": query_type,
                    "against": against,
                    "metric": metric,
                }
                for labels in LABEL_SETS:
                    gap = stats_methods.paired_gap(
                        agent, other, f"{labels}_{metric}"
                    )
                    row |= {
                        f"{labels}_mean": gap.mean,
                        f"{labels}_lo": gap.lo,
                        f"{labels}_hi": gap.hi,
                        f"{labels}_p": gap.p,
                    }
                row |= _change(agent, other, benchmark, metric)
                rows.append(row)
    return pd.DataFrame(rows)
