"""Does the agent's result hold under a second vendor's harness and model?

Writes results/tables/harness_comparison.tex. Per scope, for the headline
configuration under each vendor:

  score     adjudicated, on the queries both vendors were scored on
  gap       the second vendor's score minus the first's
  requests  model requests per query
  latency   seconds per query

Both vendors' runs are scored against labels adjudicated on their own
returns.
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import query_usage
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores
from agentic_dataset_search.scoring import stats_methods


def table() -> pd.DataFrame:
    """Returns one row per scope the second vendor ran.

    first is the headline vendor and second the other. Each row carries

      first, second       the adjudicated primary metric
      gap, lo, hi         second minus first, and its bootstrap 95% CI
      <vendor>_steps      model requests per query
      <vendor>_latency_s  seconds per query
    """
    headline = {r.scope: r for r in runs.load(runs.Role.HEADLINE_AGENT)}
    rows = []
    for second in sorted(
        runs.load(runs.Role.CROSS_VENDOR), key=lambda r: r.scope.label()
    ):
        first = headline[second.scope]
        metric = experiment_design.PRIMARY_METRIC[second.scope.benchmark]
        scored = scores.per_query([first, second])
        first_scores, second_scores = (
            scores.by_query(scored[scored["run_id"] == run.run_id])
            for run in (first, second)
        )
        gap = stats_methods.paired_gap(
            second_scores, first_scores, f"adj_{metric}"
        )
        shared = first_scores.index.intersection(second_scores.index)
        first_usage, second_usage = (
            query_usage.QueryUsage.of([run]) for run in (first, second)
        )
        rows.append(
            {
                "scope": second.scope.label(),
                "metric": metric,
                "first": first_scores.loc[shared, f"adj_{metric}"].mean(),
                "second": second_scores.loc[shared, f"adj_{metric}"].mean(),
                "gap": gap.mean,
                "lo": gap.lo,
                "hi": gap.hi,
                "first_steps": first_usage.steps,
                "second_steps": second_usage.steps,
                "first_latency_s": first_usage.latency_s,
                "second_latency_s": second_usage.latency_s,
            }
        )
    return pd.DataFrame(rows)


def _vendors() -> tuple[str, str]:
    """Returns the headline and second vendors' harness display names."""
    (second,) = {
        run.config["agent"]["harness"]
        for run in runs.load(runs.Role.CROSS_VENDOR)
    }
    return (
        display_names.HARNESS_LABEL[experiment_design.PRIMARY_HARNESS],
        display_names.HARNESS_LABEL[second],
    )


CAPTION = (
    r"\textbf{Under a second vendor the agent scores close to Claude Code in "
    r"three scopes and lower on ACORDAR question, with more steps and higher "
    r"latency.} Codex with GPT-6.1 Sol "
    r"runs the headline configuration on the same queries. Scores are on "
    r"adjudicated labels. Gap is Codex minus Claude Code. Steps and latency "
    r"are per query, Claude Code then Codex."
)


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the cross-vendor table."""
    df = table()
    first, second = _vendors()
    shown = pd.DataFrame(
        {
            "scope": df["scope"].map(display_names.pretty_scope),
            "metric": df["metric"].map(display_names.metric_label),
            "first": df["first"].map("{:.3f}".format),
            "second": df["second"].map("{:.3f}".format),
            "gap": [
                # Both vendors score the same on every query, so no CI.
                "tie"
                if lo == hi == 0
                else f"{gap:+.3f} {formatting.ci_string(lo, hi)}"
                for gap, lo, hi in zip(df["gap"], df["lo"], df["hi"])
            ],
            "steps": [
                f"{a:.0f} / {b:.0f}"
                for a, b in zip(df["first_steps"], df["second_steps"])
            ],
            "latency_s": [
                f"{a:.0f} / {b:.0f}"
                for a, b in zip(df["first_latency_s"], df["second_latency_s"])
            ],
        }
    )
    return tables.Table(
        shown,
        caption=CAPTION,
        pretty={
            "scope": "Scope",
            "metric": "Metric",
            "first": first,
            "second": second,
            "gap": "Gap [95% CI]",
            "steps": "Steps",
            "latency_s": "Latency (s)",
        },
        wide=True,
    )


if __name__ == "__main__":
    render_artifact()
