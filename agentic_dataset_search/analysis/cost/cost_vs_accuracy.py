"""What does each step up in capability cost, and what does it buy?

Writes results/figures/cost_vs_accuracy.pdf: one panel per benchmark, with
query types pooled and preprocessing on.

  point  an arm's adjudicated primary metric (95% CI), laid out as in
         step_layout
  tick   the arm's name, cost, and time per query
  arrow  a step up in capability, labeled with the score it adds and its
         cost and time multiples

cost_per_corpus has the one-time costs.
"""

import dataclasses

from matplotlib import axes as mpl_axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import figures
from agentic_dataset_search.analysis import query_usage
from agentic_dataset_search.analysis.ablation import contrasts
from agentic_dataset_search.analysis.ablation import step_layout
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import stats_methods

# Cheapest to most capable, each with preprocessing on.
DEPLOYED = [
    experiment_design.Configuration(arm, "on") for arm in contrasts.ARMS
]


@dataclasses.dataclass(frozen=True)
class ArmPoint:
    """One arm on one benchmark, its query types pooled."""

    configuration: experiment_design.Configuration
    # Mean list-price USD per query, over every model the arm called.
    cost: float
    latency_s: float  # mean per query
    score: stats_methods.Estimate  # adjudicated primary metric, 95% CI

    @property
    def arm(self) -> str:
        """The arm's name, e.g. search."""
        return self.configuration.arm


def _arm_points(
    scored: pd.DataFrame, bench: data_loader.Benchmark, metric: str
) -> list[ArmPoint]:
    """Returns each deployed arm on the benchmark, cheapest to most capable."""
    arm_runs = runs.load(*runs.ABLATION_ARMS)
    points = []
    for configuration in DEPLOYED:
        rows = scored[
            (scored["benchmark"] == bench)
            & (scored["arm"] == configuration.arm)
            & (scored["preprocessing"] == configuration.preprocessing)
        ]
        scored_runs = set(rows["run_id"])
        usage = query_usage.QueryUsage.of(
            run for run in arm_runs if run.run_id in scored_runs
        )
        points.append(
            ArmPoint(
                configuration,
                usage.cost_per_query(),
                usage.latency_s,
                stats_methods.mean_ci(rows[f"adj_{metric}"]),
            )
        )
    return points


def _title(bench: data_loader.Benchmark, metric: str) -> str:
    """Returns the panel's benchmark, pooled query types, and metric."""
    ablated = sorted(
        (s for s in runs.ablation_scopes() if s.benchmark == bench), key=str
    )
    coverage = (
        f" {display_names.pneuma_collections(ablated)}"
        if bench == "pneuma"
        else ""
    )
    query_types = " and ".join(
        sorted({display_names.QUERY_TYPE_TITLE[s.query_type] for s in ablated})
    )
    return (
        f"{display_names.BENCH_TITLE[bench]}{coverage} ({query_types} pooled), "
        f"{display_names.metric_label(metric)}"
    )


def _usd(x: float) -> str:
    """Returns a cost to two significant figures, e.g. $0.33 or $0.000026."""
    return "$" + np.format_float_positional(
        x, precision=2, unique=False, fractional=False, trim="-"
    )


def _times(x: float) -> str:
    """Returns a ratio as a multiple, e.g. 4× or 2.3× or 12,692×."""
    return f"{x:,.0f}×" if x >= 10 else f"{x:.2g}×"


def _step_label(before: ArmPoint, after: ArmPoint) -> str:
    """Returns what a step buys, e.g. +0.16 (+30%) / 3.6× cost, 2.3× time.

    Two lines. The gain is absolute, then relative to the cheaper arm's
    score.
    """
    gain = after.score.value - before.score.value
    return (
        f"{gain:+.2f} ({gain / before.score.value:+.0%})\n"
        f"{_times(after.cost / before.cost)} cost, "
        f"{_times(after.latency_s / before.latency_s)} time"
    )


def _draw_step(
    ax: mpl_axes.Axes, before: ArmPoint, after: ArmPoint, *, above: bool
) -> None:
    """Draws an arrow from one arm to the next, labeled above or below it.

    The label touches the arrow's midpoint at one corner and extends away
    from it, up and back for the upper arrow, down and forward for the lower
    one, so no label lies across an arrow.
    """
    color = step_layout.color((before.arm, after.arm))
    start = (step_layout.ARM_X[before.arm], before.score.value)
    end = (step_layout.ARM_X[after.arm], after.score.value)
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "->",
            "color": color,
            "lw": 0.9,
            "shrinkA": 4,
            "shrinkB": 4,
            "connectionstyle": step_layout.connection(above),
        },
        zorder=2,
    )
    ax.annotate(
        _step_label(before, after),
        xy=((start[0] + end[0]) / 2, (start[1] + end[1]) / 2),
        xytext=(-3, 4) if above else (3, -4),
        textcoords="offset points",
        ha="right" if above else "left",
        va="bottom" if above else "top",
        fontsize=6,
        color=color,
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.5},
        zorder=7,
    )


def _seconds(x: float) -> str:
    """Returns a latency, e.g. 1.2 s or 290 s."""
    return f"{x:,.0f} s" if x >= 10 else f"{x:.2g} s"


def _set_arm_ticks(ax: mpl_axes.Axes, ordered: list[ArmPoint]) -> None:
    """Labels x at each arm with its name, cost, and time per query."""
    ax.set_xticks(
        [step_layout.ARM_X[p.arm] for p in ordered],
        [
            f"{p.arm.replace('_', '_\n')}\n"
            f"{_usd(p.cost)}, {_seconds(p.latency_s)}"
            for p in ordered
        ],
        fontsize=6,
    )
    ax.tick_params(axis="x", length=0)


def _whole_step(points: dict[str, ArmPoint]) -> str:
    """Returns the step from the cheapest arm to the headline, on one line."""
    first = points[DEPLOYED[0].arm]
    last = points[experiment_design.HEADLINE.arm]
    return f"{first.arm} to {last.arm}: " + _step_label(first, last).replace(
        "\n", ", "
    )


CAPTION = (
    r"\textbf{Almost all of the gain, and almost all of the cost, comes with "
    r"the agent's first tool. The second adds at most 0.02 but makes the "
    r"agent faster.} Adjudicated primary metric (95\% CI) of each "
    r"configuration with preprocessing on, each benchmark's query types "
    r"pooled. Under each configuration is its mean cost and time per query. "
    r"Each arrow is a step up in capability, labelled with the score it adds "
    r"and its cost and time multiples. Each title gives the same for the "
    r"whole step."
)


@artifact.renderer
def render_artifact() -> figures.Figure:
    """Draws one panel per benchmark, stacked, with an arrow per step up."""
    fig, axes = plt.subplots(
        len(experiment_design.PRIMARY_METRIC),
        1,
        figsize=(figures.COLUMN_WIDTH, 5.4),
        layout="constrained",
    )
    scored = contrasts.ablation_scores()
    for ax, (bench, metric) in zip(
        axes, experiment_design.PRIMARY_METRIC.items()
    ):
        ordered = _arm_points(scored, bench, metric)
        points = {p.arm: p for p in ordered}
        for p in ordered:
            ax.errorbar(
                step_layout.ARM_X[p.arm],
                p.score.value,
                yerr=figures.interval_err(
                    p.score.value, p.score.lo, p.score.hi
                ),
                fmt="o",
                color=figures.ARM_COLOR[p.arm],
                elinewidth=1.0,
                capsize=2,
                markersize=5,
                zorder=6,
            )
        at = {arm: p.score.value for arm, p in points.items()}
        for step in step_layout.STEPS:
            _draw_step(
                ax,
                points[step[0]],
                points[step[1]],
                above=step_layout.is_upper(at, step),
            )
        ax.set_title(
            f"{_title(bench, metric)}\n{_whole_step(points)}", fontsize=7
        )
        ax.margins(y=0.12)
        ax.set_xlim(-0.35, 2.35)
        _set_arm_ticks(ax, ordered)
        ax.set_ylabel(f"adjudicated {display_names.metric_label(metric)}")
    return figures.Figure(fig, caption=CAPTION)


if __name__ == "__main__":
    render_artifact()
