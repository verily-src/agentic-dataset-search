"""Where the capability figures put each arm and draw each step.

Shared by the ablation and cost figures, so the two read alike.

  no agent        one tool          both tools
  hybrid_rerank -+-> search ------+-> search_filesystem
                 +-> filesystem --+

  x      the tool count. The one-tool arms are spread apart so their
         points and arrows never overlap
  arrow  a step, colored by the one-tool arm it passes through. Of the two
         arrows in a tier, the upper bows up and is labeled above, the
         lower bows down and is labeled below
"""

from matplotlib import axes as mpl_axes
from matplotlib import ticker
import numpy as np

from agentic_dataset_search.analysis import figures

ARM_X = {
    "hybrid_rerank": 0.0,
    "search": 0.72,
    "filesystem": 1.28,
    "search_filesystem": 2.0,
}
TIERS = ["no agent", "one tool", "both tools"]
# (from, to)
STEPS = [
    ("hybrid_rerank", "search"),
    ("hybrid_rerank", "filesystem"),
    ("search", "search_filesystem"),
    ("filesystem", "search_filesystem"),
]
# How far an arrow bows off the straight line, as matplotlib's arc3 rad.
BOW = 0.1


def one_tool_arm(step: tuple[str, str]) -> str:
    """Returns the one-tool arm the step starts or ends at."""
    start, end = step
    return end if start == "hybrid_rerank" else start


def color(step: tuple[str, str]) -> str:
    """Returns the step's color, that of its one-tool arm."""
    return figures.ARM_COLOR[one_tool_arm(step)]


def _height(scores: dict[str, float], step: tuple[str, str], x: float) -> float:
    """Returns the score the step's straight line passes through at x."""
    start, end = step
    along = (x - ARM_X[start]) / (ARM_X[end] - ARM_X[start])
    return scores[start] + along * (scores[end] - scores[start])


def is_upper(scores: dict[str, float], step: tuple[str, str]) -> bool:
    """Returns whether the step runs above the other step in its tier.

    The two share an arm, so one is above the other all the way. Which one
    is read halfway along the shorter of the two.
    """
    (other,) = (
        s for s in STEPS if s != step and (s[0] == step[0] or s[1] == step[1])
    )
    shared = ARM_X[step[0]] if step[0] == other[0] else ARM_X[step[1]]
    nearer = min(
        (ARM_X[one_tool_arm(s)] for s in (step, other)),
        key=lambda x: abs(x - shared),
    )
    halfway = (shared + nearer) / 2
    return _height(scores, step, halfway) >= _height(scores, other, halfway)


def connection(upper: bool) -> str:
    """Returns the arrow's connectionstyle, bowing away from its partner."""
    return f"arc3,rad={-BOW if upper else BOW}"


def set_score_axis(ax: mpl_axes.Axes, low: float, high: float) -> None:
    """Sets y to end at the first tick above high, just under low.

    So every point sits below a labeled tick.
    """
    pad = 0.005
    ticks = np.asarray(
        ticker.MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(
            low - pad, high + pad
        )
    )
    top = ticks[ticks >= high + pad].min()
    bottom = low - pad - 0.06 * (top - low)
    ax.set_ylim(bottom, top)
    ax.set_yticks(ticks[(ticks >= bottom) & (ticks <= top)])


def set_tiers(ax: mpl_axes.Axes) -> None:
    """Labels x with the three tool-count tiers."""
    ax.set_xticks(np.arange(len(TIERS)), TIERS)
    ax.tick_params(axis="x", length=0)
