"""How much do the headline agent's results change when it reruns?

Writes results/tables/rerun_stability.tex. Per scope, over the reruns of the
headline agent on the same queries:

  top-1 agreement  how often every rerun ranks the same candidate first
  mean, SD         the adjudicated primary metric across the reruns
"""

import collections

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores


def repeat_groups() -> list[list[runs.Run]]:
    """Returns the reruns grouped by agent, scope, and configuration.

    Raises:
        RuntimeError: A group has fewer than two reruns.
    """
    groups: dict[tuple, list[runs.Run]] = collections.defaultdict(list)
    for run in runs.load(runs.Role.REPEAT):
        key = (
            run.scope.label(),
            run.agent_label(),
            run.configuration,
            run.experiment,
            data_loader.scope_query_sample(
                run.config["query_sample"], run.scope.query_type
            ),
        )
        groups[key].append(run)
    for key, group in groups.items():
        if len(group) < 2:
            raise RuntimeError(
                f"stability needs at least 2 reruns, {key} has {len(group)}"
            )
    return [groups[key] for key in sorted(groups, key=str)]


def _top1_agreement(group: list[runs.Run]) -> tuple[int, float]:
    """Returns the answered queries and the share with one top candidate.

    Raises:
        RuntimeError: The reruns answered different queries.
    """
    # Queries down, reruns across. A prediction always has a first candidate.
    tops = pd.DataFrame(
        {
            run.run_id: {
                q["query_id"]: q["prediction"][0] for q in run.results()
            }
            for run in group
        }
    )
    if tops.isna().any(axis=None):
        raise RuntimeError(
            f"reruns of {group[0].scope} answered different queries"
        )
    return len(tops), float((tops.nunique(axis=1) == 1).mean())


def table() -> pd.DataFrame:
    """Returns one row per rerun group, on the primary metric.

    Each row carries the reruns and the queries they answered, the top-1
    agreement, and the mean and SD across reruns of the adjudicated score.
    """
    groups = repeat_groups()
    scored = scores.per_query([run for group in groups for run in group])
    rows = []
    for group in groups:
        first = group[0]
        metric = experiment_design.PRIMARY_METRIC[first.scope.benchmark]
        answered, top1 = _top1_agreement(group)
        of_group = scored[scored["run_id"].isin({r.run_id for r in group})]
        run_means = of_group.groupby("run_id")[f"adj_{metric}"].mean()
        rows.append(
            {
                "scope": first.scope.label(),
                "metric": metric,
                "repeats": len(group),
                "answered": answered,
                "top1_agreement": top1,
                "mean": run_means.mean(),
                "sd": run_means.std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


CAPTION = (
    r"\textbf{The agent's score barely moves between reruns, even where its "
    r"top answer does.} Three reruns of the headline agent on the same 20 "
    r"queries per scope, on adjudicated labels. On Pneuma FeTaQA context the "
    r"reruns rank the same table first on only 20\% of queries, yet score "
    r"the same: their different top tables are equally relevant."
)
PRETTY = {
    "scope": "Scope",
    "metric": "Metric",
    "top1_agreement": "Top-1 agreement",
    "mean": "Mean score",
    "sd": "SD across reruns",
}


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the rerun stability table."""
    df = table()
    shown = df.assign(
        scope=df["scope"].map(display_names.pretty_scope),
        metric=df["metric"].map(display_names.metric_label),
    )[list(PRETTY)]
    return tables.Table(shown, caption=CAPTION, pretty=PRETTY)


if __name__ == "__main__":
    render_artifact()
