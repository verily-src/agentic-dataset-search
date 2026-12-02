"""Ablation configuration scores and the contrasts between pairs of them.

A configuration is an (arm, preprocessing) pair. Each arrow is a capability
step, with preprocessing on:

  no agent             one tool                  both tools
  hybrid_rerank --+--> search ---------------+--> search_filesystem
                  |    reasoning   scanning  |
                  +--> filesystem -----------+
                       reasoning   retrieval
                       and shell

  preprocessing      on vs off within each arm
  the agent's lead   search_filesystem vs hybrid_rerank

Only the capability steps claim an effect, so only they are Holm-adjusted,
together within a scope. Preprocessing claims no effect and is read from its
CIs. Scores use adjudicated labels.
"""

import dataclasses

import pandas as pd
from statsmodels.stats import multitest

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores
from agentic_dataset_search.scoring import stats_methods

# Cheapest to most capable.
ARMS = ["hybrid_rerank", "search", "filesystem", "search_filesystem"]
CONFIGURATIONS = [
    experiment_design.Configuration(arm, pp)
    for arm in ARMS
    for pp in ("on", "off")
]


@dataclasses.dataclass(frozen=True)
class Contrast:
    """Two configurations compared on the same queries."""

    family: str  # capability, preprocessing, or lead
    label: str
    first: experiment_design.Configuration
    second: experiment_design.Configuration


def _config(arm: str, pp: str) -> experiment_design.Configuration:
    return experiment_design.Configuration(arm, pp)


ADD_AGENT = Contrast(
    "capability",
    "add reasoning: search vs hybrid_rerank",
    _config("search", "on"),
    _config("hybrid_rerank", "on"),
)
ADD_AGENT_WITH_SHELL = Contrast(
    "capability",
    "add reasoning with the shell: filesystem vs hybrid_rerank",
    _config("filesystem", "on"),
    _config("hybrid_rerank", "on"),
)
ADD_FILESYSTEM = Contrast(
    "capability",
    "add scanning: search_filesystem vs search",
    _config("search_filesystem", "on"),
    _config("search", "on"),
)
ADD_SEARCH = Contrast(
    "capability",
    "add retrieval: search_filesystem vs filesystem",
    _config("search_filesystem", "on"),
    _config("filesystem", "on"),
)
PREPROCESSING = {
    arm: Contrast(
        "preprocessing",
        f"preprocessing on vs off, {arm}",
        _config(arm, "on"),
        _config(arm, "off"),
    )
    for arm in ARMS
}
AGENT_VS_HYBRID = Contrast(
    "lead",
    "the agent's lead: search_filesystem vs hybrid_rerank",
    experiment_design.HEADLINE,
    experiment_design.HYBRID_RERANK,
)
# One per arrow of the ablation figure, Holm-adjusted together.
CAPABILITY_STEPS = [
    ADD_AGENT,
    ADD_AGENT_WITH_SHELL,
    ADD_FILESYSTEM,
    ADD_SEARCH,
]
CONTRASTS = [
    *CAPABILITY_STEPS,
    *PREPROCESSING.values(),
    AGENT_VS_HYBRID,
]


def ablation_scores() -> pd.DataFrame:
    """Returns per-query scores of every arm on the ablation scopes.

    A scores.per_query table. The published baselines on those scopes feed
    the adjudicated labels but have no rows.
    """
    ablated = runs.ablation_scopes()
    scored = scores.per_query(
        [r for r in runs.load(*runs.REPORTED) if r.scope in ablated]
    )
    return scored[scored["role"].isin(runs.ABLATION_ARMS)]


def _primary(scope_scores: pd.DataFrame) -> str:
    """Returns the adjudicated primary metric column of one scope's scores."""
    benchmark = data_loader.parse_benchmark(scope_scores["benchmark"].iat[0])
    return f"adj_{experiment_design.PRIMARY_METRIC[benchmark]}"


def _of(
    scope_scores: pd.DataFrame, config: experiment_design.Configuration
) -> pd.DataFrame:
    """Returns one configuration's rows of a scope's scores, by query."""
    rows = scope_scores[
        (scope_scores["arm"] == config.arm)
        & (scope_scores["preprocessing"] == config.preprocessing)
    ]
    if rows.empty:
        raise ValueError(f"no run of {config} in the scope")
    return scores.by_query(rows)


def configuration_scores(scored: pd.DataFrame) -> pd.DataFrame:
    """Returns the adjudicated primary metric's mean and bootstrap 95% CI.

    One row per (scope, arm, preprocessing).
    """
    rows = []
    for scope, scope_scores in scored.groupby("scope"):
        column = _primary(scope_scores)
        for config in CONFIGURATIONS:
            ci = stats_methods.mean_ci(_of(scope_scores, config)[column])
            rows.append(
                {
                    "scope": scope,
                    "arm": config.arm,
                    "preprocessing": config.preprocessing,
                    "mean": ci.value,
                    "lo": ci.lo,
                    "hi": ci.hi,
                }
            )
    return pd.DataFrame(rows)


def _diffs(scope_scores: pd.DataFrame, c: Contrast, column: str) -> pd.Series:
    """Returns the contrast's per-query difference, first minus second."""
    return stats_methods.paired_diffs(
        _of(scope_scores, c.first), _of(scope_scores, c.second), column
    )


def contrasts(scored: pd.DataFrame) -> pd.DataFrame:
    """Returns each contrast's paired difference per scope, first minus second.

    On the primary metric. Each row carries

      contrast  the Contrast
      lo, hi    a bootstrap 95% CI
      p         a permutation p
      p_holm    Holm-adjusted over the capability steps, NaN for the rest
    """
    rows = []
    for scope, scope_scores in scored.groupby("scope"):
        column = _primary(scope_scores)
        gaps = [
            (c, stats_methods.gap(_diffs(scope_scores, c, column)))
            for c in CONTRASTS
        ]
        rows += [
            {
                "scope": scope,
                "family": c.family,
                "contrast": c,
                "diff": g.mean,
                "lo": g.lo,
                "hi": g.hi,
                "p": g.p,
            }
            for c, g in gaps
        ]
    df = pd.DataFrame(rows)
    steps = df["family"] == "capability"
    df.loc[steps, "p_holm"] = (
        df[steps]
        .groupby("scope")["p"]
        .transform(lambda p: multitest.multipletests(p, method="holm")[1])
    )
    return df
