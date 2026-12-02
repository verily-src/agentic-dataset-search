"""How many queries does the full run need to detect each effect?

Writes results/tables/sample_size.tex from the pilot runs. Per scope and
headline comparison, on the primary metric:

  sigma    the SD of the per-query paired difference
  n@delta  the queries needed to detect each effect size in DELTAS
  mde      the smallest gain the full run's queries can detect

The full runs' query counts are sized against hybrid_rerank. The published
baselines only report the gain those counts can detect.
"""

import itertools
import math

import numpy as np
import omegaconf
import pandas as pd
from statsmodels.stats import power as statsmodels_power

from agentic_dataset_search import paths
from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.comparison import leads
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores
from agentic_dataset_search.scoring import stats_methods

POWER = 0.80
# Smallest effects worth reporting, in each benchmark's metric units.
DELTAS: dict[data_loader.Benchmark, list[float]] = {
    "pneuma": [0.05, 0.10, 0.15],
    "acordar": [0.03, 0.05, 0.10],
}


def required_n(sigma: float, delta: float, alpha: float) -> int | None:
    """Returns the queries a paired t-test needs to detect a mean gain delta.

    sigma is the per-query SD of the paired difference. None when it is 0:
    both configurations scored the same on every pilot query, so there is no
    spread to size from.
    """
    if sigma == 0:
        return None
    # Smallest n where a two-sided one-sample t-test on the diffs, at effect
    # size d = delta / sigma, reaches POWER at alpha. Counting up from 2 is
    # exact, where solve_power fails to converge for large d.
    test = statsmodels_power.TTestPower()
    return next(
        n
        for n in itertools.count(2)
        if test.power(
            effect_size=delta / sigma,
            nobs=n,
            alpha=alpha,
            alternative="two-sided",
        )
        >= POWER
    )


def minimum_detectable_gain(sigma: float, n: int, alpha: float) -> float:
    """Returns the smallest mean difference n queries detect at POWER.

    The inverse of required_n, for a paired t-test with per-query SD sigma.
    """
    effect_size = statsmodels_power.TTestPower().solve_power(
        nobs=n, alpha=alpha, power=POWER, alternative="two-sided"
    )
    # solve_power returns a float or a one-element array, depending on its
    # root finder, and the two-sided test can give the negative root.
    return abs(float(np.asarray(effect_size).item())) * sigma


def _full_run_queries(scope: scopes.Scope) -> int:
    """Returns how many queries the full experiment samples for the scope."""
    experiment = omegaconf.OmegaConf.load(
        paths.CONFIGS_DIR / "experiment" / f"{scope.benchmark}.yaml"
    )
    return int(experiment.query_sample[scope.query_type])


def _configuration(
    scope_scores: pd.DataFrame, configuration: experiment_design.Configuration
) -> pd.DataFrame:
    """Returns one configuration's rows of a scope's pilot scores, by query."""
    return scores.by_query(
        scope_scores[
            (scope_scores["arm"] == configuration.arm)
            & (scope_scores["preprocessing"] == configuration.preprocessing)
        ]
    )


def _compared_with(
    scope_scores: pd.DataFrame, query_type: str
) -> dict[str, pd.DataFrame]:
    """Returns what the headline agent is compared with, each's rows by query.

    hybrid_rerank and each published baseline. The pilot sweeps every
    configuration and logs every baseline, so each must have rows.
    """
    compared = {
        "vs hybrid_rerank": _configuration(
            scope_scores, experiment_design.HYBRID_RERANK
        )
    }
    for baseline in leads.PUBLISHED[query_type].values():
        compared[f"vs {display_names.pretty_system(baseline)}"] = (
            scores.by_query(
                scope_scores[
                    scope_scores["arm"].isna()
                    & (scope_scores["system"] == baseline)
                ]
            )
        )
    for comparison, rows in compared.items():
        if rows.empty:
            raise ValueError(f"no pilot run for {comparison}")
    return compared


def _eligible(run: runs.Run) -> int:
    """Returns how many scope queries pass the run's sampling filters."""
    cfg = run.config
    benchmark = cfg["benchmark"]
    collection = benchmark.get("collection")
    query_set = data_loader.load_queries(
        benchmark_name=data_loader.parse_benchmark(benchmark["name"]),
        data_dir=paths.ROOT / benchmark["data_dir"],
        query_type=benchmark["query_type"],
        collections=[data_loader.parse_pneuma_collection(collection)]
        if collection is not None
        else None,
    )
    return len(
        data_loader.sample_queries(
            query_set, None, cfg["seed"], cfg["max_relevant_per_query"]
        ).queries
    )


def power_table() -> pd.DataFrame:
    """Returns one row per (scope, headline comparison), on the primary metric.

    Each row carries

      n_eligible  the scope's eligible queries
      sigma       the paired SD
      full_run    the queries the full run samples
      mde         the smallest gain those queries detect
      n@delta     the scored queries the test needs, per effect size
      run@delta   the queries to run for that many to be scored
    """
    pilots = runs.load(runs.Role.PILOT)
    scored = scores.per_query(pilots)
    rows = []
    for run in sorted(pilots, key=lambda r: r.scope.label()):
        if run.configuration != experiment_design.HEADLINE:
            continue
        scope = run.scope
        bench = scope.benchmark
        metric = experiment_design.PRIMARY_METRIC[bench]
        answered = len(run.results())
        eligible = _eligible(run)
        scope_scores = scored[scored["scope"] == scope.label()]
        headline = _configuration(scope_scores, experiment_design.HEADLINE)
        compared = _compared_with(
            scope_scores, experiment_design.benchmark_query_type(scope)
        )
        for comparison, other in compared.items():
            diffs = stats_methods.paired_diffs(headline, other, f"adj_{metric}")
            sigma = float(diffs.std(ddof=1))
            # The full run's queries expected to be scored, at the pilot's
            # scored share.
            full_scored = math.floor(
                _full_run_queries(scope) * len(diffs) / answered
            )
            row = {
                "scope": scope.label(),
                "benchmark": bench,
                "comparison": comparison,
                "metric": metric,
                "n_eligible": eligible,
                "sigma": sigma,
                "full_run": _full_run_queries(scope),
                "mde": minimum_detectable_gain(
                    sigma, full_scored, stats_methods.ALPHA
                ),
            }
            for delta in DELTAS[bench]:
                n = required_n(sigma, delta, stats_methods.ALPHA)
                row[f"n@{delta}"] = n
                # Run enough that n are scored at the pilot's scored share, up
                # to the queries there are.
                row[f"run@{delta}"] = (
                    None
                    if n is None
                    else min(math.ceil(n * answered / len(diffs)), eligible)
                )
            rows.append(row)
    return pd.DataFrame(rows)


_TARGET = experiment_design.TARGET_LEAD
CAPTION = (
    rf"\textbf{{We fixed the target leads in advance and sized each scope's "
    rf"sample to detect them against hybrid\_rerank: "
    rf"{_TARGET['acordar']:.2f} nDCG@10 on ACORDAR keyword and question, and "
    rf"{_TARGET['pneuma']:.2f} hit rate@1 on Pneuma FeTaQA content. Pneuma "
    rf"FeTaQA context has only 105 queries, so it detects 0.16, not the "
    rf"{_TARGET['pneuma']:.2f} target.}} Eligible is the scope's queries "
    rf"that pass the sampling filters, and Queries is how many the full run "
    rf"samples. Detectable is the smallest lead those queries find "
    rf"significant at {POWER:.0%} power and $\alpha={stats_methods.ALPHA}$, "
    rf"from the pilot's per-query SD $\sigma$. The published baselines need "
    rf"a larger lead. For each $\delta$, Scored is the queries a test needs "
    rf"and Run adds those adjudication leaves unscorable. A blank is a "
    rf"$\delta$ not considered for that metric."
).replace("%", r"\%")
TABLE_DELTAS = sorted({delta for deltas in DELTAS.values() for delta in deltas})
PRETTY = {
    "scope": "Scope",
    "comparison": "Comparison",
    "metric": "Metric",
    "eligible": "Eligible",
    "sigma": r"$\sigma$",
    "full_run": "Queries",
    "mde": "Detectable",
    **{f"n@{d}": "Scored" for d in TABLE_DELTAS},
    **{f"run@{d}": "Run" for d in TABLE_DELTAS},
}
GROUPS = {
    "Sampled": ["full_run", "mde"],
    **{rf"$\delta={d:.2f}$": [f"n@{d}", f"run@{d}"] for d in TABLE_DELTAS},
}


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the sample size table for the headline comparisons."""
    df = power_table()
    shown = pd.DataFrame(
        {
            "scope": df["scope"].map(display_names.pretty_scope),
            "comparison": df["comparison"],
            "metric": df["metric"].map(display_names.metric_label),
            "eligible": df["n_eligible"].map("{:,}".format),
            "sigma": df["sigma"].round(3),
            "full_run": df["full_run"],
            "mde": df["mde"].round(3),
        }
    )
    for d in TABLE_DELTAS:
        for col in (f"n@{d}", f"run@{d}"):
            # Blank for another benchmark's delta, n/a where the pilot showed
            # no spread to size from.
            shown[col] = [
                ""
                if d not in DELTAS[bench]
                else "n/a"
                if sigma == 0
                else f"{int(n):,}"
                for bench, sigma, n in zip(
                    df["benchmark"], df["sigma"], df[col], strict=True
                )
            ]
    return tables.Table(
        shown,
        caption=CAPTION,
        pretty=PRETTY,
        section_col="scope",
        column_groups=GROUPS,
        wide=True,
    )


if __name__ == "__main__":
    render_artifact()
