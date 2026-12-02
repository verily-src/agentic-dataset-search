"""Does the agent's lead depend on the metric or on whose labels score it?

Writes results/tables/leads_table.tex: the agent's lead over each published
baseline on every metric, on the benchmark's labels and on adjudicated labels.
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.comparison import leads
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores

CAPTION = (
    r"\textbf{After adjudication the agent's lead is significant on every "
    r"metric, except against hybrid\_rerank in one scope.} The headline "
    r"agent's lead over hybrid\_rerank and each published baseline (95\% CI, "
    r"permutation $p$), on each benchmark's labels and after adjudication. "
    r"On Pneuma FeTaQA context its lead over hybrid\_rerank is positive on "
    r"every metric but significant on MRR and precision@5 only. On ACORDAR's "
    r"labels the agent has no significant lead over hybrid\_rerank, and FSDM "
    r"leads it on keyword queries."
)
PRETTY = {
    "query_type": "Query type",
    "against": "Against",
    "metric": "Metric",
    "raw": "Lead",
    "raw_ci": "95% CI",
    "raw_p": "$p$",
    "adj": "Lead",
    "adj_ci": "95% CI",
    "adj_p": "$p$",
}
GROUPS = {
    "Benchmark's labels": ["raw", "raw_ci", "raw_p"],
    "Adjudicated labels": ["adj", "adj_ci", "adj_p"],
}


def table() -> pd.DataFrame:
    """Returns the agent's lead per (query type, compared system, metric).

    A leads.leads table over every metric.
    """
    return leads.leads(experiment_design.METRICS)


def _dropped_note() -> str:
    """Returns a caption sentence counting the agent's unscorable queries."""
    ablated = runs.ablation_scopes()
    reported = [r for r in runs.load(*runs.REPORTED) if r.scope in ablated]
    dropped = scores.unscorable_counts(reported)
    by_type: dict[str, int] = {}
    for run in reported:
        if run.role == runs.Role.HEADLINE_AGENT and dropped[run.run_id]:
            query_type = display_names.pretty_query_type(
                experiment_design.benchmark_query_type(run.scope), ablated
            )
            by_type[query_type] = (
                by_type.get(query_type, 0) + dropped[run.run_id]
            )
    if not by_type:
        return ""
    parts = " and ".join(f"{n} {t}" for t, n in sorted(by_type.items()))
    return (
        f" Leaves out {parts} queries with no relevant candidate after "
        "adjudication."
    )


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the leads table."""
    df = table()
    ablated = runs.ablation_scopes()
    shown = pd.DataFrame(
        {
            "query_type": [
                display_names.pretty_query_type(query_type, ablated)
                for query_type in df["query_type"]
            ],
            "against": df["against"],
            "metric": df["metric"].map(display_names.metric_label),
        }
    )
    for labels in leads.LABEL_SETS:
        shown[labels] = df[f"{labels}_mean"].map("{:+.3f}".format)
        shown[f"{labels}_ci"] = [
            formatting.ci_string(lo, hi)
            for lo, hi in zip(df[f"{labels}_lo"], df[f"{labels}_hi"])
        ]
        shown[f"{labels}_p"] = df[f"{labels}_p"].map(formatting.p_value)
    return tables.Table(
        shown,
        caption=CAPTION + _dropped_note(),
        pretty=PRETTY,
        wide=True,
        section_col="query_type",
        column_groups=GROUPS,
    )


if __name__ == "__main__":
    render_artifact()
