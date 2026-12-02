r"""DataFrames as booktabs LaTeX table floats, each with a Markdown copy.

The .tex file is for \input in the paper, the .md for reviewing.
"""

import dataclasses
import math
import re

import numpy as np
import pandas as pd

from agentic_dataset_search import paths

_NUMBER = re.compile(r"^[+-]?[\d,]*\.?\d+$")
# The sign of a negative number, not a hyphen inside a word or a range.
_NEGATIVE = re.compile(r"(?<![\w.$-])-(?=\.?\d)")


def _value(x: object) -> object:
    """Returns a cell's value: floats rounded, an empty stacked cell missing."""
    if isinstance(x, tuple) and not x:
        return None
    if isinstance(x, float) and not math.isnan(x):
        # Rates and metrics in [0, 1] read best at 3dp, larger quantities
        # (latency, steps) at 1dp.
        return f"{x:.3f}" if abs(x) <= 1 else f"{x:.1f}"
    if isinstance(x, np.integer):
        return int(x)
    return x


_LATEX_SPECIAL = re.compile(r"([&%$#_{}])")


def _stacked(x: tuple[str, ...]) -> str:
    """Returns lines of plain text as one LaTeX cell."""
    lines = [_LATEX_SPECIAL.sub(r"\\\1", line) for line in x]
    return r"\shortstack[l]{" + r" \\ ".join(lines) + "}"


def _stacked_section(x: tuple[str, ...]) -> str:
    """Returns lines of plain text as a label on a section's first row."""
    lines = [_LATEX_SPECIAL.sub(r"\\\1", line) for line in x]
    return (
        r"\begin{tabular}[t]{@{}l@{}}" + r" \\ ".join(lines) + r"\end{tabular}"
    )


# The header row that holds the column groups' spanning titles.
_GROUP_HEADER = re.compile(r"^.*\\multicolumn.*\\\\$", re.MULTILINE)
_SPAN = re.compile(r"\\multicolumn\{(\d+)\}\{\w\}\{(.*)\}")


def _with_group_rules(header: re.Match[str]) -> str:
    """Returns the group header row with a short rule under each title."""
    rules = []
    column = 1
    for cell in header.group().removesuffix("\\\\").split("&"):
        span = _SPAN.search(cell)
        width = int(span.group(1)) if span else 1
        if span and span.group(2):
            rules.append(f"\\cmidrule(lr){{{column}-{column + width - 1}}}")
        column += width
    return header.group() + "\n" + " ".join(rules)


def _right_aligned(values: pd.Series) -> bool:
    """Returns whether a column holds numbers, blank cells aside.

    Numbers formatted as strings (e.g. "11,737") count.
    """
    return pd.api.types.is_numeric_dtype(values) or all(
        v is None or v == "" or _NUMBER.match(str(v)) for v in values
    )


@dataclasses.dataclass(frozen=True)
class Table:
    r"""A booktabs table float plus a Markdown copy.

    Attributes:
        df: The rows.
        caption: The caption, as LaTeX.
        pretty: Every column's display name.
        wide: Spans both columns (table*) at \small.
        small: Sets a single-column table at \small.
        section_col: The column whose value groups rows. It shows once per
            group, in a first column spanning the group's rows. A tuple
            value stacks its lines.
        column_groups: Group title to its consecutive columns, drawn as a
            spanning header (a name prefix in the Markdown copy).
    """

    df: pd.DataFrame
    _: dataclasses.KW_ONLY
    caption: str
    pretty: dict[str, str]
    wide: bool = False
    small: bool = False
    section_col: str | None = None
    column_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=dict
    )


def write_table(table: Table, name: str) -> None:
    """Writes table as results/tables/<name>.tex and .md."""
    df, pretty, section_col, column_groups = (
        table.df,
        table.pretty,
        table.section_col,
        table.column_groups,
    )
    body = [c for c in df.columns if c != section_col]
    group_of = {
        c: title for title, members in column_groups.items() for c in members
    }
    header = (
        pd.MultiIndex.from_tuples(
            [(group_of.get(c, ""), pretty[c]) for c in body]
        )
        if column_groups
        else pd.Index([pretty[c] for c in body])
    )
    shown = df[body].map(_value).set_axis(header, axis=1)
    if section_col:
        shown.index = pd.MultiIndex.from_arrays(
            [df[section_col].to_numpy(), np.arange(len(df))]
        )
    stacked = [
        h
        for c, h in zip(body, header)
        if df[c].map(lambda x: isinstance(x, tuple) and bool(x)).any()
    ]
    styler = (
        shown.style.format(na_rep="--", escape="latex-math")
        .format_index(escape="latex-math", axis="columns")
        .format_index(escape="latex-math", axis="index")
    )
    if section_col and isinstance(df[section_col].iloc[0], tuple):
        styler = styler.format_index(_stacked_section, axis="index", level=0)
    if stacked:
        # _stacked escapes each line itself, since the cell is LaTeX.
        styler = styler.format(
            _stacked, subset=pd.IndexSlice[:, stacked], na_rep="--"
        )
    styler = (
        styler.hide(axis="index", level=1)
        if section_col
        else styler.hide(axis="index")
    )
    latex = styler.to_latex(
        environment="table*" if table.wide else "table",
        position="t",
        position_float="centering",
        caption=table.caption,
        label=f"tab:{name}",
        hrules=True,
        # No padding outside the first and last columns, as booktabs advises.
        column_format="@{}"
        + ("l" if section_col else "")
        + "".join("r" if _right_aligned(df[c]) else "l" for c in body)
        + "@{}",
        multicol_align="c",
        multirow_align="t",
        clines="skip-last;data" if section_col else None,
    )
    # booktabs rules between sections.
    latex = re.sub(r"\\cline\{[^}]*\}", r"\\midrule", latex)
    # A one-row last section still gets a rule above the bottom one.
    latex = latex.replace("\\midrule\n\\bottomrule", "\\bottomrule")
    if table.wide or table.small:
        latex = latex.replace("\\centering\n", "\\centering\n\\small\n", 1)
    if column_groups:
        latex = _GROUP_HEADER.sub(_with_group_rules, latex, count=1)
    # A true minus sign on negative numbers, where plain text has a hyphen.
    latex = _NEGATIVE.sub("$-$", latex)
    paths.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (paths.TABLES_DIR / f"{name}.tex").write_text(latex)
    md = (
        df.map(
            lambda x: (
                "<br>".join(x) if isinstance(x, tuple) and x else _value(x)
            )
        )
        .fillna("--")
        .map(lambda x: str(x).replace("|", r"\|"))
    )
    if section_col:
        # A section's label shows on its first row only, as in the LaTeX.
        repeats = df[section_col] == df[section_col].shift()
        md[section_col] = md[section_col].mask(repeats, "")
    md = md.set_axis(
        [
            f"{group_of[c]}: {pretty[c]}" if c in group_of else pretty[c]
            for c in df.columns
        ],
        axis=1,
    )
    markdown = md.to_markdown(index=False, disable_numparse=True)
    # The Markdown caption is all bold, so its \textbf markup is dropped.
    caption = re.sub(r"\\textbf\{([^}]*)\}", r"\1", table.caption)
    (paths.TABLES_DIR / f"{name}.md").write_text(
        f"**{caption}**\n\n{markdown}\n"
    )
    print(f"wrote {paths.TABLES_DIR / name}.tex + .md ({len(df)} rows)")
