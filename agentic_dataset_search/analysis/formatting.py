"""Number-to-string formatting for table cells and chart annotations.

Compute modules return floats. These run at render time only.
"""

import pandas as pd

from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import stats_methods
from agentic_dataset_search.shared.clients import token_usage


def ci_string(lo: float, hi: float) -> str:
    """Returns a confidence interval cell, e.g. [0.123, 0.456]."""
    return f"[{lo:.3f}, {hi:.3f}]"


def ci_strings(df: pd.DataFrame) -> list[str]:
    """Returns a confidence interval cell per row of lo and hi."""
    return [ci_string(lo, hi) for lo, hi in zip(df["lo"], df["hi"])]


def estimate_with_ci(ci: stats_methods.Estimate | None) -> str | None:
    """Returns an estimate and its CI as a cell, e.g. 0.020 [0.004, 0.062].

    None, a blank cell, when there is no estimate.
    """
    return None if ci is None else f"{ci.value:.3f} {ci_string(ci.lo, ci.hi)}"


def p_value(p: float) -> str:
    """Returns a bare p-value to 3 decimals, e.g. <.001, .012, or .470.

    A p just under .05 keeps more decimals, e.g. .0499, so it never prints
    as .050.
    """
    if p < 0.001:
        return "<.001"
    decimals = 3
    while p < stats_methods.ALPHA <= round(p, decimals):
        decimals += 1
    return f"{p:.{decimals}f}".removeprefix("0")


def p_label(p: float) -> str:
    """Returns a labeled p-value, e.g. p<.001 or p=.012."""
    v = p_value(p)
    return f"p{v}" if v.startswith("<") else f"p={v}"


def _compact(n: float) -> str:
    # Each unit starts where the smaller one would round up into it.
    if n >= 999_500:
        return f"{n / 1e6:.1f}M"
    if n >= 9_950:
        return f"{n / 1e3:.0f}K"
    if n >= 999.5:
        return f"{n / 1e3:.1f}K"
    return f"{n:.0f}"


# The header over a tokens_cell.
TOKENS_HEADER = "Tokens in/read/write/out"


def tokens_cell(usage: token_usage.Usage, n: int) -> tuple[str, ...]:
    """Returns one line per model with its token counts, each divided by n.

    A line reads uncached input / cache read / cache write / output. A model
    that only read input (the index models) shows its input alone.
    """
    order = list(display_names.MODEL_LABEL)
    lines = []
    by_model = usage.tokens_by_model()
    for model in sorted(by_model, key=order.index):
        t = by_model[model]
        counts = [
            t.input_tokens,
            t.cache_read_input_tokens,
            t.cache_creation_input_tokens,
            t.output_tokens,
        ]
        shown = counts if any(counts[1:]) else counts[:1]
        lines.append(
            f"{display_names.MODEL_LABEL[model]} "
            + " / ".join(_compact(c / n) for c in shown)
        )
    return tuple(lines)
