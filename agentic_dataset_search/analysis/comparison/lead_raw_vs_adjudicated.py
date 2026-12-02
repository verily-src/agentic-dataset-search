"""Does the agent lead on the benchmark's labels, or only after adjudication?

Writes results/tables/lead_raw_vs_adjudicated.tex: the agent's lead on the
primary metric over hybrid_rerank and each published baseline, on the
benchmark's labels and on adjudicated labels, and whether adjudication moves
it by less than the target lead (leads.leads's verdict). leads_table has the
published baselines on every metric.
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.comparison import leads
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs


def table() -> pd.DataFrame:
    """Returns the agent's primary-metric lead per (query type, system).

    A leads.leads table.
    """
    return leads.leads(
        {b: [m] for b, m in experiment_design.PRIMARY_METRIC.items()}
    )


_TARGET = experiment_design.TARGET_LEAD
CAPTION = (
    r"\textbf{Where the benchmarks' labels are unfair, they understate the "
    r"agent's lead.} The headline agent's lead on each scope's primary "
    r"metric (95\% CI, permutation $p$) on both label sets. Change is the "
    r"adjudicated lead minus the benchmark's (90\% CI), and Labels is the "
    r"verdict of its equivalence test against the target lead "
    rf"({_TARGET['acordar']:.2f} nDCG@10, {_TARGET['pneuma']:.2f} hit rate@1)."
)
# The label sets shown, by column prefix, in column order.
LABEL_SETS = {"raw": "Benchmark's labels", "adj": "Adjudicated labels"}
PRETTY = {
    "section": "Query type",
    "against": "Against",
    **dict.fromkeys(LABEL_SETS, "Lead"),
    **{f"{labels}_p": "$p$" for labels in LABEL_SETS},
    "change": "Change",
    "verdict": "Labels",
}
# The benchmark's labels, how far adjudication moves the lead, then the
# adjudicated labels.
GROUPS = {
    title: [labels, f"{labels}_p"] for labels, title in LABEL_SETS.items()
}
COLUMNS = [
    "section",
    "against",
    *GROUPS[LABEL_SETS["raw"]],
    "change",
    *GROUPS[LABEL_SETS["adj"]],
    "verdict",
]


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes each lead on the benchmark's labels and on adjudicated ones."""
    df = table()
    ablated = runs.ablation_scopes()
    shown = pd.DataFrame(
        {
            "section": [
                (
                    display_names.pretty_query_type(query_type, ablated),
                    f"({display_names.metric_label(metric)})",
                )
                for query_type, metric in zip(df["query_type"], df["metric"])
            ],
            "against": df["against"],
        }
    )
    for labels in LABEL_SETS:
        shown[labels] = [
            f"{mean:+.3f} {formatting.ci_string(lo, hi)}"
            for mean, lo, hi in zip(
                df[f"{labels}_mean"],
                df[f"{labels}_lo"],
                df[f"{labels}_hi"],
            )
        ]
        shown[f"{labels}_p"] = df[f"{labels}_p"].map(formatting.p_value)
    shown["change"] = [
        f"{mean:+.3f} {formatting.ci_string(lo, hi)}"
        for mean, lo, hi in zip(
            df["change_mean"], df["change_lo"], df["change_hi"]
        )
    ]
    shown["verdict"] = df["verdict"]
    return tables.Table(
        shown[COLUMNS],
        caption=CAPTION,
        pretty=PRETTY,
        wide=True,
        section_col="section",
        column_groups=GROUPS,
    )


if __name__ == "__main__":
    render_artifact()
