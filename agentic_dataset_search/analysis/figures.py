"""Matplotlib setup and figure output for the paper.

Importing this sets the backend, fonts, and rcParams, so every figure module
imports it before drawing.
"""

import dataclasses

import matplotlib
from matplotlib import figure
import matplotlib.pyplot as plt
import numpy as np

from agentic_dataset_search import paths
from agentic_dataset_search.scoring import experiment_design

matplotlib.use("Agg")

matplotlib.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "0.55",
        "axes.labelcolor": "0.15",
        "text.color": "0.15",
        "xtick.color": "0.3",
        "ytick.color": "0.3",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "0.9",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)

# acmart's text widths in inches (506pt and 241pt), so a figure drawn at
# either needs no rescaling in the paper and 8pt type stays 8pt.
FULL_WIDTH = 505.89 / 72.27
COLUMN_WIDTH = 241.15 / 72.27

# Each color means one thing in every figure:
#   ARM_COLOR   an arm's markers
#   AGENT       the headline agent
#   REFERENCE   zero lines (grey)
#   ANNOTATION  arrows and their labels (grey)
# Greys never carry data. The arm colors are Paul Tol's muted scheme
# (https://personal.sron.nl/~pault/), cheapest arm to most capable.
ARM_COLOR = {
    "hybrid_rerank": "#ddcc77",
    "search": "#cc6677",
    "filesystem": "#117733",
    "search_filesystem": "#332288",
}
AGENT = ARM_COLOR[experiment_design.HEADLINE.arm]


REFERENCE = "0.5"
ANNOTATION = "0.35"


@dataclasses.dataclass(frozen=True)
class Figure:
    """A figure for the paper."""

    fig: figure.Figure
    _: dataclasses.KW_ONLY
    caption: str  # LaTeX


def write_figure(drawn: Figure, name: str) -> None:
    r"""Writes drawn under results/figures/ as three files.

    <name>.pdf  the vector figure, for \includegraphics
    <name>.png  a preview
    <name>.tex  the caption, for \input
    """
    fig = drawn.fig
    paths.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        paths.FIGURES_DIR / f"{name}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "Producer": None, "Creator": None},
    )
    fig.savefig(paths.FIGURES_DIR / f"{name}.png", bbox_inches="tight", dpi=200)
    (paths.FIGURES_DIR / f"{name}.tex").write_text(drawn.caption + "\n")
    plt.close(fig)
    print(f"wrote {paths.FIGURES_DIR / name}.pdf (+ .png)")


def interval_err(
    mean: np.ndarray | list[float] | float,
    lo: np.ndarray | list[float] | float,
    hi: np.ndarray | list[float] | float,
) -> np.ndarray:
    """Returns intervals as matplotlib's 2xN xerr/yerr offsets from the mean."""
    m, low, high = np.atleast_1d(mean), np.atleast_1d(lo), np.atleast_1d(hi)
    return np.array([np.maximum(m - low, 0.0), np.maximum(high - m, 0.0)])
