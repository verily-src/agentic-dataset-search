"""Is the agent's edge reasoning, retrieval, or scanning?

Writes results/figures/capabilities.pdf: one panel per ablated scope, one
row per benchmark.

  points  each arm's adjudicated score, preprocessing on, laid out as in
          step_layout
  arrows  each adds one capability. Significant ones are solid and labeled
          with their gain, the rest faded
  right   the agent's lead over hybrid_rerank

contrasts_table has every effect with its CI and p, preprocessing included.
"""

from matplotlib import axes as mpl_axes
from matplotlib import lines
import matplotlib.pyplot as plt
import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import figures
from agentic_dataset_search.analysis.ablation import contrasts
from agentic_dataset_search.analysis.ablation import step_layout
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import stats_methods

STEP_CONTRAST = {
    ("hybrid_rerank", "search"): contrasts.ADD_AGENT,
    ("hybrid_rerank", "filesystem"): contrasts.ADD_AGENT_WITH_SHELL,
    ("search", "search_filesystem"): contrasts.ADD_FILESYSTEM,
    ("filesystem", "search_filesystem"): contrasts.ADD_SEARCH,
}
# The lead's arrow, right of the both-tools tier.
LEAD_X = 2.42
# Lines that only guide the eye.
GUIDE = "0.82"
FADED = 0.45


def _scores(scores: pd.DataFrame) -> dict[str, float]:
    """Returns each arm's mean score with preprocessing on."""
    return {arm: scores.loc[(arm, "on"), "mean"] for arm in contrasts.ARMS}


def _guide(ax: mpl_axes.Axes, x0: float, x1: float, y: float) -> None:
    ax.plot([x0, x1], [y, y], color=GUIDE, lw=0.5, ls=(0, (1, 2)), zorder=0)


def _step(
    ax: mpl_axes.Axes,
    at: dict[str, float],
    step: tuple[str, str],
    gain: float,
    significant: bool,
) -> None:
    """Draws one capability step, labeled with its gain if significant."""
    start = (step_layout.ARM_X[step[0]], at[step[0]])
    end = (step_layout.ARM_X[step[1]], at[step[1]])
    upper = step_layout.is_upper(at, step)
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": (
                "-|>,head_width=0.16,head_length=0.32" if significant else "-"
            ),
            "color": step_layout.color(step),
            "lw": 1.6 if significant else 0.7,
            "alpha": 1.0 if significant else FADED,
            "shrinkA": 5,
            "shrinkB": 5,
            "connectionstyle": step_layout.connection(upper),
        },
        zorder=2,
    )
    if significant:
        ax.annotate(
            f"{gain:+.3f}",
            xy=((start[0] + end[0]) / 2, (start[1] + end[1]) / 2),
            xytext=(-6, 5) if upper else (6, -5),
            textcoords="offset points",
            ha="right" if upper else "left",
            va="bottom" if upper else "top",
            fontsize=6.5,
            zorder=4,
        )


def _lead(ax: mpl_axes.Axes, at: dict[str, float], ct: pd.DataFrame) -> None:
    """Draws the agent's lead as a rise from hybrid_rerank's level."""
    base, top = at["hybrid_rerank"], at["search_filesystem"]
    lead = ct.loc[contrasts.AGENT_VS_HYBRID]
    significant = lead["p"] < stats_methods.ALPHA
    _guide(ax, step_layout.ARM_X["hybrid_rerank"] + 0.1, LEAD_X, base)
    _guide(ax, step_layout.ARM_X["search_filesystem"] + 0.12, LEAD_X, top)
    ax.annotate(
        "",
        xy=(LEAD_X, top),
        xytext=(LEAD_X, base),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.13,head_length=0.28",
            "color": figures.AGENT if significant else figures.REFERENCE,
            "lw": 0.9,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.text(
        LEAD_X,
        top + 0.006,
        f"{lead['diff']:+.3f}",
        ha="center",
        va="bottom",
        fontsize=6.5,
        fontweight="bold" if significant else "normal",
    )


def _capabilities(
    ax: mpl_axes.Axes, scores: pd.DataFrame, ct: pd.DataFrame
) -> None:
    """Draws one scope's arms, its capability steps, and the agent's lead."""
    at = _scores(scores)
    for step in step_layout.STEPS:
        row = ct.loc[STEP_CONTRAST[step]]
        _step(ax, at, step, row["diff"], row["p_holm"] < stats_methods.ALPHA)
    for arm, y in at.items():
        ax.plot(
            step_layout.ARM_X[arm],
            y,
            "o",
            markersize=5.5,
            color=figures.ARM_COLOR[arm],
            markeredgecolor="white",
            markeredgewidth=0.9,
            zorder=5,
        )
    _lead(ax, at, ct)
    step_layout.set_score_axis(ax, min(at.values()), max(at.values()))


def _style(ax: mpl_axes.Axes) -> None:
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_xlim(-0.65, 2.62)


def _legend(fig: plt.Figure) -> None:
    arms = [
        lines.Line2D(
            [],
            [],
            marker="o",
            ls="none",
            color=figures.ARM_COLOR[arm],
            markeredgecolor="white",
            markersize=5.5,
            label=arm,
        )
        for arm in contrasts.ARMS
    ]
    weights = [
        lines.Line2D([], [], color="0.35", lw=1.6, label="significant step"),
        lines.Line2D(
            [], [], color="0.35", lw=0.7, alpha=FADED, label="not significant"
        ),
    ]
    handles = [*arms, *weights]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=3,
        fontsize=6.5,
        handletextpad=0.3,
        columnspacing=0.9,
        handlelength=1.6,
    )


def panels() -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Returns each ablated scope with its scores and its contrasts.

    Scores are indexed by (arm, preprocessing), contrasts by contrast.
    """
    scored = contrasts.ablation_scores()
    scores = contrasts.configuration_scores(scored)
    ct = contrasts.contrasts(scored)
    return [
        (
            scope,
            scores[scores["scope"] == scope].set_index(
                ["arm", "preprocessing"]
            ),
            ct[ct["scope"] == scope].set_index("contrast"),
        )
        for scope in sorted(ct["scope"].unique())
    ]


CAPTION = (
    r"\textbf{The agent's first tool brings most of its gain.} Adjudicated "
    r"score of each configuration with preprocessing on. Thick arrows are "
    r"significant steps (Holm-adjusted within each scope), labelled with "
    r"their gain. The arrow at the right is the agent's lead over "
    r"hybrid\_rerank."
)


@artifact.renderer
def render_artifact() -> figures.Figure:
    """Draws the ablation figure, one panel per scope, one row per benchmark."""
    by_benchmark: dict[
        data_loader.Benchmark, list[tuple[str, pd.DataFrame, pd.DataFrame]]
    ] = {}
    for panel in panels():
        bench = scopes.Scope.parse(panel[0]).benchmark
        by_benchmark.setdefault(bench, []).append(panel)
    fig = plt.figure(figsize=(figures.COLUMN_WIDTH, 3.3), layout="constrained")
    groups = fig.subfigures(len(by_benchmark), 1, squeeze=False, hspace=0.03)[
        :, 0
    ]
    for group, (bench, drawn) in zip(groups, by_benchmark.items()):
        metric = display_names.metric_label(
            experiment_design.PRIMARY_METRIC[bench]
        )
        collections = (
            " "
            + display_names.pneuma_collections(
                scopes.Scope.parse(scope) for scope, _, _ in drawn
            )
            if bench == "pneuma"
            else ""
        )
        group.suptitle(
            f"{display_names.BENCH_TITLE[bench]}{collections}, {metric}",
            fontsize=8.5,
        )
        axes = group.subplots(1, len(drawn), squeeze=False)[0]
        for ax, (scope, scores, ct) in zip(axes, drawn):
            _capabilities(ax, scores, ct)
            query_type = scopes.Scope.parse(scope).query_type
            ax.set_title(
                display_names.QUERY_TYPE_TITLE[query_type],
                fontsize=7.5,
                color="0.35",
            )
            _style(ax)
            step_layout.set_tiers(ax)
            ax.tick_params(axis="x", labelsize=6.5)
        axes[0].set_ylabel("adjudicated score", fontsize=7)
    _legend(fig)
    return figures.Figure(fig, caption=CAPTION)


if __name__ == "__main__":
    render_artifact()
