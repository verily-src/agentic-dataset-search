"""Does each agent configuration score the same in its pilot and its full run?

Writes results/tables/pilot_agreement.tex.

- The full run keeps the pilot's queries, so each configuration has two
  independent runs on shared queries.
- A gap whose CI excludes zero means something beyond session noise changed
  between them, like the model or index.
- This extends the repeat check beyond the headline configuration at no
  extra cost.
"""

import numpy as np
import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs
from agentic_dataset_search.scoring import scores
from agentic_dataset_search.scoring import stats_methods


def _agent_runs(
    *roles: runs.Role,
) -> dict[tuple[str, experiment_design.Configuration], runs.Run]:
    """Returns the roles' agent runs by scope label and configuration."""
    return {
        (run.scope.label(), run.configuration): run
        for run in runs.load(*roles)
        if run.configuration is not None and run.runs_an_agent
    }


def pilot_agreement_table() -> pd.DataFrame:
    """Returns one row per agent configuration with a pilot and a full run.

    Every pilot and reported run is scored on one set of labels, so a gap
    reflects only the two runs.
    """
    pilots = _agent_runs(runs.Role.PILOT)
    full = _agent_runs(*runs.ABLATION_ARMS)
    pilot_scopes = {run.scope for run in pilots.values()}
    scored = scores.per_query(
        [
            run
            for run in runs.load(runs.Role.PILOT, *runs.REPORTED)
            if run.scope in pilot_scopes
        ]
    )
    rows = []
    for key in sorted(
        pilots.keys() & full.keys(),
        key=lambda k: (k[0], k[1].arm, k[1].preprocessing),
    ):
        scope, configuration = key
        main = full[key]
        metric = experiment_design.PRIMARY_METRIC[main.scope.benchmark]
        column = f"adj_{metric}"
        pilot_scores, full_scores = (
            scores.by_query(scored[scored["run_id"] == run.run_id])
            for run in (pilots[key], main)
        )
        diffs = stats_methods.paired_diffs(full_scores, pilot_scores, column)
        both = np.stack(
            [
                pilot_scores.loc[diffs.index, column].to_numpy(),
                full_scores.loc[diffs.index, column].to_numpy(),
            ]
        )
        rows.append(
            {
                "scope": scope,
                "arm": configuration.arm,
                "preprocessing": configuration.preprocessing,
                "metric": metric,
                "queries": len(diffs),
                "pilot": float(both[0].mean()),
                "full": float(both[1].mean()),
                "gap": stats_methods.gap(diffs),
                # Per query, the SD of its two scores, averaged over queries.
                "per_query_sd": float(both.std(axis=0, ddof=1).mean()),
            }
        )
    return pd.DataFrame(rows)


CAPTION = (
    r"\textbf{Each agent configuration scores about the same in its full "
    r"run as in its pilot.} The full run includes the pilot's queries, so "
    r"the two runs are compared on those queries, scored on adjudicated "
    r"labels. Gap is the full run minus the pilot, and ranges from $-0.03$ "
    r"to $+0.09$. Query SD is how much one query's score differs between "
    r"the two runs."
)
PRETTY = {
    "scope": "Scope",
    "arm": "Arm",
    "preprocessing": "Preprocessing",
    "metric": "Metric",
    "queries": "Queries",
    "pilot": "Pilot",
    "full": "Full",
    "gap_mean": "Gap",
    "ci": "95% CI",
    "per_query_sd": "Query SD",
}


def _row(r: pd.Series) -> dict[str, object]:
    gap: stats_methods.PairedGap = r["gap"]
    tie = gap.lo == gap.hi == 0
    return {
        "scope": r["scope"],
        "arm": r["arm"],
        "preprocessing": r["preprocessing"],
        "metric": display_names.metric_label(r["metric"]),
        "queries": int(r["queries"]),
        "pilot": f"{r['pilot']:.3f}",
        "full": f"{r['full']:.3f}",
        # Both runs score the same on every query, so no CI.
        "gap_mean": "tie" if tie else f"{gap.mean:+.3f}",
        "ci": "" if tie else formatting.ci_string(gap.lo, gap.hi),
        "per_query_sd": f"{r['per_query_sd']:.3f}",
    }


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the pilot agreement table."""
    df = pilot_agreement_table()
    shown = pd.DataFrame([_row(r) for _, r in df.iterrows()])
    shown["scope"] = shown["scope"].map(display_names.pretty_scope)
    return tables.Table(
        shown,
        caption=CAPTION,
        pretty=PRETTY,
        wide=True,
        section_col="scope",
    )


if __name__ == "__main__":
    render_artifact()
