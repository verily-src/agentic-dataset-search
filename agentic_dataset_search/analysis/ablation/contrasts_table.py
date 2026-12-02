"""Which configuration changes move the score, and by how much?

Writes results/tables/contrasts_table.tex: one row per scope and contrast,
the difference on the primary metric with its CI and p. The ablation figure
marks only which capability steps are significant.
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.ablation import contrasts
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design

CAPTION = (
    r"\textbf{Adding the agent lifts the score in every scope but Pneuma "
    r"FeTaQA context, and a second tool helps only on ACORDAR keyword.} "
    r"First configuration's score minus the second's, on the adjudicated "
    r"primary metric (95\% CI, permutation $p$). Capability steps and the "
    r"agent's lead have preprocessing on. $p$ is Holm-adjusted over the "
    rf"{len(contrasts.CAPABILITY_STEPS)} capability steps in a scope and "
    r"unadjusted for the rest."
)
PRETTY = {
    "scope": "Scope",
    "kind": "Kind",
    "contrast": "Contrast",
    "diff": "Difference",
    "ci": "95% CI",
    "p": "$p$",
}
KIND = {
    "capability": "capability step",
    "preprocessing": "preprocessing",
    "lead": "two steps",
}


def table() -> pd.DataFrame:
    """Returns one row per scope and contrast: the difference, its CI, and p.

    p is Holm-adjusted for the capability steps and unadjusted for the rest.
    """
    df = contrasts.contrasts(contrasts.ablation_scores())
    return pd.DataFrame(
        {
            "scope": df["scope"],
            "kind": df["family"].map(KIND),
            "contrast": df["contrast"].map(lambda c: c.label),
            "diff": df["diff"],
            "lo": df["lo"],
            "hi": df["hi"],
            "p": df["p_holm"].fillna(df["p"]),
        }
    )


def _section(scope_label: str) -> str:
    """Returns a scope's section title: the scope and its primary metric."""
    benchmark = scopes.Scope.parse(scope_label).benchmark
    metric = experiment_design.PRIMARY_METRIC[benchmark]
    return (
        f"{display_names.pretty_scope(scope_label)}, "
        f"{display_names.metric_label(metric)}"
    )


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the ablation contrast table."""
    df = table()
    shown = pd.DataFrame(
        {
            "scope": df["scope"].map(_section),
            "kind": df["kind"],
            "contrast": df["contrast"],
            "diff": df["diff"].map("{:+.3f}".format),
            "ci": formatting.ci_strings(df),
            "p": df["p"].map(formatting.p_value),
        }
    )
    return tables.Table(
        shown, caption=CAPTION, pretty=PRETTY, wide=True, section_col="scope"
    )


if __name__ == "__main__":
    render_artifact()
