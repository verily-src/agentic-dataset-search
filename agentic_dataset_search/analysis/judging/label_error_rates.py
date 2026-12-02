"""How often are the benchmarks' labels wrong, and can we trust the judge?

Writes results/tables/label_error_rates.tex: per query type and audit, the
label-error rate next to the judge's validity, on the ablation scopes.

  rate      a lower bound on one kind of label error
              missing   the share of the agent's uncredited returns the
                        missing judge grades relevant
              spurious  the share of positive labels the spurious judge
                        grades irrelevant
  validity  the judge's rates on direct labels, with their count
              false-positive rate  on known irrelevant pairs
              sensitivity          on known relevant and partially relevant
                                   pairs

ACORDAR question and Pneuma context have no direct labels.
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.scoring import audits
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import stats_methods

PRETTY = {
    "query_type": "Query type",
    "audit": "Audit",
    "rate": "Rate [95% CI]",
    "n_pairs": "Pairs",
    "fp_rate": "Irrelevant",
    "sensitivity": "Relevant",
    "partial_sensitivity": "Partially relevant",
}
# The columns holding a stats_methods.Estimate, or None for a blank cell.
ESTIMATES = list(audits.CALIBRATION_MEASURE.values())


def _headline_runs() -> list[runs.Run]:
    """Returns the headline agent runs on the ablation scopes."""
    ablated = runs.ablation_scopes()
    return [
        r for r in runs.load(runs.Role.HEADLINE_AGENT) if r.scope in ablated
    ]


def table() -> pd.DataFrame:
    """Returns one row per (query type, audit) the audit applies to.

    Rates are over the headline agent runs' audits on the ablation scopes,
    pooled by query type.
    """
    headline = _headline_runs()
    audited_scopes = sorted({r.scope for r in headline}, key=str)
    rows = []
    for audit in audits.AUDITS:
        pairs = audits.audited_pairs(headline, audit)
        applicable = [s for s in audited_scopes if audits.applies(s, audit)]
        calibration = audits.calibration_pairs(applicable, audit)
        for query_type, group_pairs in pairs.groupby("query_type"):
            graded = group_pairs[~group_pairs["refused"]]
            rate = stats_methods.rate_ci(graded, "flagged")
            row = {
                "query_type": query_type,
                "audit": audit,
                "rate": rate.value,
                "lo": rate.lo,
                "hi": rate.hi,
                "n_pairs": len(graded),
                "n_refused": int(group_pairs["refused"].sum()),
            }
            trusted = calibration[calibration["query_type"] == query_type]
            for role, measure in audits.CALIBRATION_MEASURE.items():
                of_role = trusted[trusted["role"] == role]
                row[measure] = (
                    None
                    if of_role.empty
                    else stats_methods.rate_ci(of_role, "relevant")
                )
                row[f"{measure}_n"] = len(of_role)
            rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["query_type", "audit"], kind="stable"
    )


CAPTION = (
    r"\textbf{A fifth to a third of the agent's uncredited returns are "
    r"relevant, and a third to seven tenths of the indirect positive labels "
    r"are not.} Missing is the share of the agent's uncredited returns that "
    r"the missing judge grades relevant, and Spurious the share of indirect "
    r"positive labels that the spurious judge grades irrelevant. Each rate "
    r"is a lower bound. The last three columns are the share of direct "
    r"labels of each grade that the judge grades relevant, with their number "
    r"in parentheses."
)
GROUPS = {"Share of direct labels graded relevant": ESTIMATES}


def _refused_note(refused: int) -> str:
    """Returns a caption sentence on the pairs the judges refused, if any."""
    if refused == 0:
        return ""
    return f" {refused} pairs the judges refused are left out of the rates."


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the label-error table per query type."""
    df = table()
    ablated = runs.ablation_scopes()
    shown = df.assign(
        query_type=[
            display_names.pretty_query_type(query_type, ablated)
            for query_type in df["query_type"]
        ],
        audit=df["audit"].map(display_names.AUDIT_LABEL),
        n_pairs=[f"{n:,}" for n in df["n_pairs"]],
        rate=[
            f"{rate:.3f} {formatting.ci_string(lo, hi)}"
            for rate, lo, hi in zip(df["rate"], df["lo"], df["hi"])
        ],
        **{
            col: [
                None
                if estimate is None
                else f"{formatting.estimate_with_ci(estimate)} ({n:,})"
                for estimate, n in zip(df[col], df[f"{col}_n"])
            ]
            for col in ESTIMATES
        },
    )[list(PRETTY)]
    return tables.Table(
        shown,
        caption=CAPTION
        + _refused_note(int(df["n_refused"].sum()))
        + r" Korn-Graubard 95\% CIs.",
        pretty=PRETTY,
        wide=True,
        section_col="query_type",
        column_groups=GROUPS,
    )


if __name__ == "__main__":
    render_artifact()
