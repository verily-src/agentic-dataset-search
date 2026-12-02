"""How do the benchmarks' label errors differ between the agent and others?

Writes results/tables/label_fairness.tex: for each system the paper compares
the agent with, over each system's top label_coverage.TOP_K returns per
query.

  graded         the share of the system's and of the agent's returns that
                 annotators graded (ACORDAR, whose labels come from a pool)
  added gap      labels the missing judge adds per query, agent minus system,
                 paired by query
  outside gap    the part of the added gap from returns outside the pool
                 (ACORDAR)
  zero gap       the part of the added gap from returns annotators graded 0
                 (ACORDAR)
  removed gap    credited returns the spurious judge grades irrelevant per
                 query, agent minus system, paired by query

Systems per scope: hybrid_rerank and the published baselines the agent is
compared with (leads.PUBLISHED).
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.comparison import leads
from agentic_dataset_search.analysis.judging import label_coverage
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.scoring import audits
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import stats_methods

GAPS = ["added", "added_outside", "added_zero", "removed"]
# The parts of the added gap that exist only where a pool decides what is
# graded.
POOL_GAPS = ["added_outside", "added_zero"]


def _compared(scope: scopes.Scope) -> list[str]:
    """Returns the systems the agent is compared with, hybrid_rerank first."""
    query_type = experiment_design.benchmark_query_type(scope)
    return [
        experiment_design.HYBRID_RERANK.arm,
        *(
            display_names.pretty_system(baseline)
            for baseline in leads.PUBLISHED[query_type].values()
        ),
    ]


def _by_scope() -> dict[scopes.Scope, dict[str, runs.Run]]:
    """Returns each scope's agent run and compared runs, by system name."""
    by_scope: dict[scopes.Scope, dict[str, runs.Run]] = {}
    for system, system_runs in label_coverage.shown_runs().items():
        for run in system_runs:
            by_scope.setdefault(run.scope, {})[system] = run
    return by_scope


def table() -> pd.DataFrame:
    """Returns one row per (scope, compared system).

    graded_* and the POOL_GAPS are None for a benchmark that grades no
    candidate irrelevant, and removed is None where the spurious audit does
    not apply.
    """
    coverage = label_coverage.table().set_index(["scope", "system"])["graded"]
    rows = []
    for scope, by_system in _by_scope().items():
        agent = by_system[label_coverage.AGENT]
        agent_counts = label_coverage.query_counts(agent)
        label = scope.label()
        for system in _compared(scope):
            counts = label_coverage.query_counts(by_system[system])
            row: dict[str, object] = {
                "scope": label,
                "system": system,
                "graded_system": coverage[(label, system)],
                "graded_agent": coverage[(label, label_coverage.AGENT)],
            }
            row["added"] = stats_methods.paired_gap(
                agent_counts, counts, "added"
            )
            for gap in POOL_GAPS:
                row[gap] = (
                    stats_methods.paired_gap(agent_counts, counts, gap)
                    if scope.benchmark in label_coverage.GRADES_IRRELEVANT
                    else None
                )
            row["removed"] = (
                stats_methods.paired_gap(agent_counts, counts, "removed")
                if audits.applies(scope, judge_lib.SpuriousJudge.NAME)
                else None
            )
            rows.append(row)
    return pd.DataFrame(rows).sort_values("scope", kind="stable")


def _gap(gap: stats_methods.PairedGap | None) -> str | None:
    if gap is None:
        return None
    return f"{gap.mean:+.3f} {formatting.ci_string(gap.lo, gap.hi)}"


CAPTION = (
    r"\textbf{ACORDAR's pool covers FSDM's top ten far better than the "
    r"agent's, and on Pneuma context the judges add more labels to the "
    r"agent's top ten than to Pneuma's.} For each system's top ten, the share "
    r"annotators graded, and how many more labels per query the judges add "
    r"or remove for the agent (95\% CI). On ACORDAR the added labels are also "
    r"split by whether the return was outside the pool or annotators graded "
    r"it 0."
)
PRETTY = {
    "scope": "Scope",
    "system": "Against",
    "graded_system": "Graded, system",
    "graded_agent": "Graded, agent",
    "added": "Labels added, agent minus system",
    "added_outside": "Added from outside the pool",
    "added_zero": "Added from an annotator's grade of 0",
    "removed": "Labels removed, agent minus system",
}


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the paired label-error gaps per scope and compared system."""
    df = table()
    shown = df.assign(
        scope=df["scope"].map(display_names.pretty_scope),
        graded_system=df["graded_system"].map(formatting.estimate_with_ci),
        graded_agent=df["graded_agent"].map(formatting.estimate_with_ci),
        **{gap: df[gap].map(_gap) for gap in GAPS},
    )[list(PRETTY)]
    return tables.Table(
        shown,
        caption=CAPTION,
        pretty=PRETTY,
        wide=True,
        section_col="scope",
    )


if __name__ == "__main__":
    render_artifact()
