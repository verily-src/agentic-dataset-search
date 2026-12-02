"""Statistical methodology shared by every table and figure.

Queries are the unit of every CI, since a query's pairs are correlated.

  data              shape                         methods
  per-query scores  one number per query          BCa bootstrap CI, sign-flip
                                                  permutation p, paired t-test
                                                  for equivalence (TOST)
  sampled pairs     one row per (query,           Korn-Graubard CI (Korn and
                    candidate) pair, with query   Graubard, 1998) for rates,
                    and weight columns            BCa for Krippendorff's alpha

weight is the number of pool pairs a pair stands for, 1.0 when every pair is
used. Resampling is seeded and inputs arrive sorted, so reruns give identical
numbers.
"""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from typing import Literal

import numpy as np
import pandas as pd
import polars as pl
import scipy.stats
from statsmodels.stats import inter_rater
import svy

RESAMPLES = 100_000
SEED = 0
ALPHA = 0.05
CI_LEVEL = 1 - ALPHA


@dataclasses.dataclass(frozen=True)
class Estimate:
    """A mean, rate, or alpha with its 95% CI."""

    value: float
    lo: float
    hi: float


@dataclasses.dataclass(frozen=True)
class PairedGap:
    """A paired mean difference with its bootstrap 95% CI."""

    mean: float
    lo: float
    hi: float
    p: float  # sign-flip permutation p-value


@dataclasses.dataclass(frozen=True)
class Agreement:
    """How well two raters agree, each measure with its 95% CI."""

    # The weighted share of pairs graded alike. None when there are no pairs.
    rate: Estimate | None
    # Ordinal Krippendorff's alpha. None where krippendorff_ci has none.
    alpha: Estimate | None


@dataclasses.dataclass(frozen=True)
class RateNoninferiority:
    """Whether one rate exceeds another by less than a margin."""

    first: float
    second: float
    difference: float  # first minus second
    upper: float  # the difference's one-sided 1 - ALPHA upper bound
    # One-sided, against a difference of at least the margin. NaN when
    # neither rate varies between queries.
    p: float
    margin: float
    below_margin: bool  # whether upper lies below margin


Verdict = Literal["fair", "unfair", "inconclusive"]


@dataclasses.dataclass(frozen=True)
class PairedEquivalence:
    """Whether two paired measures differ by less than a margin.

    fair          the 1 - 2 * ALPHA CI lies within +-margin, a TOST at ALPHA
    unfair        not fair, and the difference differs from 0 at ALPHA
    inconclusive  neither
    """

    difference: float  # mean of first minus second
    lower: float  # the 1 - 2 * ALPHA CI
    upper: float
    p: float  # two-sided, against a difference of 0
    margin: float
    verdict: Verdict


def paired_diffs(
    first: pd.DataFrame, second: pd.DataFrame, column: str
) -> pd.Series:
    """Returns first[column] minus second[column] on the rows both share."""
    shared = first.index.intersection(second.index).sort_values()
    return first.loc[shared, column] - second.loc[shared, column]


def _bca(x: np.ndarray) -> tuple[float, float]:
    """Returns the BCa bootstrap CI of the mean of x, one value per query."""
    # BCa is undefined on a constant sample (scipy returns NaN), whose CI is
    # the point itself. Fewer than two values is a bug, and scipy raises.
    if len(x) > 1 and np.ptp(x) == 0:
        return float(x.mean()), float(x.mean())
    interval = scipy.stats.bootstrap(
        (x,),
        np.mean,
        n_resamples=RESAMPLES,
        confidence_level=CI_LEVEL,
        method="BCa",
        rng=np.random.default_rng(SEED),
    ).confidence_interval
    return float(interval.low), float(interval.high)


def mean_ci(values: Iterable[float]) -> Estimate:
    """Returns the values' mean with a bootstrap 95% CI over queries."""
    x = np.asarray(list(values), dtype=float)
    return Estimate(float(x.mean()), *_bca(x))


def gap(diffs: pd.Series) -> PairedGap:
    """Returns the diffs' mean, bootstrap CI, and sign-flip permutation p."""
    x = np.asarray(diffs, dtype=float)
    # H0: the mean diff is 0, so each diff is as likely positive as negative.
    test = scipy.stats.permutation_test(
        (x,),
        np.mean,
        permutation_type="samples",
        n_resamples=RESAMPLES,
        alternative="two-sided",
        rng=np.random.default_rng(SEED),
    )
    return PairedGap(float(x.mean()), *_bca(x), float(test.pvalue))


def paired_gap(
    first: pd.DataFrame, second: pd.DataFrame, column: str
) -> PairedGap:
    """Returns the gap of first[column] minus second[column] on shared rows."""
    return gap(paired_diffs(first, second, column))


def _require_two_queries(pairs: pd.DataFrame) -> None:
    """Raises unless the pairs span two queries, the least a CI can rest on.

    One query says nothing about how an estimate varies between queries.
    """
    queries = pairs["query"].unique()
    if len(queries) < 2:
        raise ValueError(
            f"a CI needs pairs from at least 2 queries, and these "
            f"{len(pairs)} pairs come from {list(queries)}"
        )


def _rate_frame(pairs: pd.DataFrame, column: str) -> pl.DataFrame:
    """Returns the pairs as a survey table: query, weight, and flagged."""
    _require_two_queries(pairs)
    return pl.DataFrame(
        {
            "query": pd.factorize(pairs["query"])[0],
            "weight": pairs["weight"].to_numpy(dtype=float),
            "flagged": pairs[column].to_numpy(dtype=bool),
        }
    )


def _rate_estimate(sample: svy.Sample) -> Estimate:
    """Returns the sample's weighted rate of flagged, with its CI.

    Raises:
        ValueError: Every query has the same rate, so the queries show no
            variation to size a CI from.
    """
    rate = sample.estimation.prop(
        "flagged", ci_method="korn-graubard", alpha=ALPHA
    )
    if not isinstance(rate, svy.estimation.Estimate):
        raise TypeError(f"one column should give one estimate, got {rate}")
    levels = rate.to_polars()
    by_level = {row["flagged"]: row for row in levels.iter_rows(named=True)}
    # svy has no True row when no pair is True. The standard error is
    # compared to 0 with a tolerance, since unequal weights leave rounding
    # noise.
    row = by_level.get(True)
    if row is None or np.isclose(row["se"], 0.0):
        raise ValueError(
            "every query has the same rate of flagged, so there is no "
            "variation between queries to size a CI from"
        )
    return Estimate(row["est"], row["lci"], row["uci"])


def rate_ci(pairs: pd.DataFrame, column: str) -> Estimate:
    """Returns a True/False column's weighted rate with a Korn-Graubard CI.

    Raises:
        ValueError: The pairs come from fewer than two queries, or every
            query has the same rate.
    """
    sample = svy.Sample(
        _rate_frame(pairs, column), svy.Design(psu="query", wgt="weight")
    )
    return _rate_estimate(sample)


def pooled_rate_ci(
    pairs: pd.DataFrame, column: str, pool_sizes: Mapping[str, float]
) -> Estimate:
    """Returns rate_ci for a stratified sample, with strata weighted by pool.

    The weights are post-stratified so each stratum's sum to its pool size.
    The pool sizes are exact counts, so the CI leaves out the variation
    between strata. pool_sizes is keyed by the values of pairs' stratum
    column.

    Raises:
        ValueError: The pairs come from fewer than two queries, or every
            query has the same rate.
    """
    strata = pairs["stratum"].to_list()
    sample = svy.Sample(
        _rate_frame(pairs, column).with_columns(pl.Series("stratum", strata)),
        svy.Design(psu="query", wgt="weight"),
    ).weighting.poststratify(
        {stratum: float(pool_sizes[stratum]) for stratum in set(strata)},
        cells="stratum",
        wgt_name="pool_weight",
    )
    return _rate_estimate(sample)


def relevant_vs_not(pairs: pd.DataFrame) -> pd.DataFrame:
    """Returns the pairs with both grades cut to relevant (1) or not (0)."""
    return pairs.assign(
        first=(pairs["first"] > 0).astype(int),
        second=(pairs["second"] > 0).astype(int),
    )


def krippendorff_ci(
    pairs: pd.DataFrame, grades: Sequence[int]
) -> Estimate | None:
    """Returns ordinal Krippendorff's alpha of first and second, with a CI.

    - Ordinal alpha uses the grades' order, not their spacing. On two grades
      it equals nominal alpha.
    - Each pair counts once.
    - The CI is BCa over resampled queries.
    - None when both raters give one grade throughout, where alpha is 0 / 0.

    Raises:
        ValueError: The pairs come from fewer than two queries, a grade is
            not one of grades, a pair's weight is not 1, or a resample's
            alpha is undefined, which leaves the CI non-finite.
    """
    _require_two_queries(pairs)
    graded = set(pairs["first"]) | set(pairs["second"])
    if not graded <= set(grades):
        raise ValueError(f"grades {graded - set(grades)} are not on {grades}")
    if not (pairs["weight"] == 1.0).all():
        raise ValueError("Krippendorff's alpha counts each pair once")
    ratings = pairs[["first", "second"]].to_numpy(dtype=float)
    if len(np.unique(ratings)) == 1:
        return None
    query = pd.factorize(pairs["query"])[0]
    by_query = [ratings[query == q] for q in range(query.max() + 1)]

    def alpha(queries: np.ndarray) -> float:
        return float(
            inter_rater.krippendorff_alpha(
                np.concatenate([by_query[q] for q in queries]),
                level="ordinal",
            )
        )

    every_query = np.arange(len(by_query))
    value = alpha(every_query)
    result = scipy.stats.bootstrap(
        (every_query,),
        alpha,
        vectorized=False,
        n_resamples=RESAMPLES,
        confidence_level=CI_LEVEL,
        method="BCa",
        rng=np.random.default_rng(SEED),
    )
    # BCa is undefined when every resample is the same, whose CI is the
    # point itself.
    if np.ptp(result.bootstrap_distribution) == 0:
        return Estimate(value, value, value)
    interval = result.confidence_interval
    lo, hi = float(interval.low), float(interval.high)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"alpha {value:.3f} has a non-finite BCa CI")
    return Estimate(value, lo, hi)


def agreement_ci(pairs: pd.DataFrame, grades: Sequence[int]) -> Agreement:
    """Returns two raters' agreement and alpha over the grades, with CIs.

    pairs holds the raters' grades in its first and second columns.
    """
    if pairs.empty:
        return Agreement(None, None)
    alike = pairs.assign(alike=pairs["first"] == pairs["second"])
    return Agreement(rate_ci(alike, "alike"), krippendorff_ci(pairs, grades))


def rate_noninferiority(
    first: pd.DataFrame, second: pd.DataFrame, margin: float
) -> RateNoninferiority:
    """Returns whether the first rate exceeds the second by less than margin.

    Each table's rate is the unweighted share of its flagged column. The
    difference is tested against the margin with a one-sided t-test at
    ALPHA, with queries as clusters.
    """
    pairs = pd.concat(
        [first.assign(in_first=True), second.assign(in_first=False)],
        ignore_index=True,
    )
    design = pl.DataFrame(
        {
            "query": pd.factorize(pairs["query"])[0],
            "weight": 1.0,
            "flagged": pairs["flagged"].to_numpy(dtype=float),
            "in_first": pairs["in_first"].to_numpy(),
        }
    )
    # A two-sided 1 - 2 * ALPHA interval's top is the one-sided 1 - ALPHA
    # upper bound.
    test = (
        svy.Sample(design, svy.Design(psu="query", wgt="weight"))
        .categorical.ttest(
            "flagged",
            group="in_first",
            mean_h0=margin,
            alternative="less",
            alpha=2 * ALPHA,
        )
        .to_dict()
    )
    difference = test["diff"][0]
    return RateNoninferiority(
        first=float(first["flagged"].mean()),
        second=float(second["flagged"].mean()),
        difference=difference["diff"],
        upper=difference["uci"],
        p=test["stats"]["p_value"],
        margin=margin,
        below_margin=difference["uci"] < margin,
    )


def paired_equivalence(
    first: pd.Series, second: pd.Series, margin: float
) -> PairedEquivalence:
    """Returns whether first and second, paired by query, differ by < margin.

    One paired t-test, queries as clusters. svy has no TOST, so the TOST at
    ALPHA is read from the 1 - 2 * ALPHA CI, which is the same decision.
    """
    shared = first.index.intersection(second.index).sort_values()
    design = pl.DataFrame(
        {
            "query": np.arange(len(shared)),
            "weight": 1.0,
            "first": first.loc[shared].to_numpy(dtype=float),
            "second": second.loc[shared].to_numpy(dtype=float),
        }
    )
    test = (
        svy.Sample(design, svy.Design(psu="query", wgt="weight"))
        .categorical.ttest("first", y_pair="second", mean_h0=0, alpha=2 * ALPHA)
        .to_dict()
    )
    estimate = test["estimates"][0]
    lower, upper = estimate["lci"], estimate["uci"]
    p = test["stats"]["p_value"]
    if -margin < lower and upper < margin:
        verdict: Verdict = "fair"
    elif p < ALPHA:
        verdict = "unfair"
    else:
        verdict = "inconclusive"
    return PairedEquivalence(
        difference=estimate["est"],
        lower=lower,
        upper=upper,
        p=p,
        margin=margin,
        verdict=verdict,
    )
