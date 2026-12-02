"""Do the assessors agree with each other and with the benchmarks' labels?

Writes results/tables/assessor_agreement.tex: agreement and ordinal
Krippendorff's alpha between the two assessors, and between the main assessor
and the benchmark labels on control pairs, each on the pairs both graded.
"""

from collections.abc import Sequence

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.judging import assessment_grades
from agentic_dataset_search.assessment import records
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import labels as judge_labels
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import stats_methods


def _benchmark_grade(scope: str, query_id: str, candidate_id: str) -> int:
    """Returns the benchmark's grade for a labeled pair, from its qrels."""
    labels = judge_labels.ScopeLabels.from_scope(scopes.Scope.parse(scope))
    return labels.raw.by_pair[ids.PairId(query_id, candidate_id)]


def _row(
    comparison: str,
    items: str,
    graded: pd.DataFrame,
    second: pd.Series,
    grades: Sequence[int] | None,
) -> dict:
    """Returns the main assessor's agreement with a second grade on the pairs.

    Unweighted: agreement describes the pairs both graded, not the pools
    they were drawn from.
    """
    pairs = graded.assign(weight=1.0, first=graded["main_grade"], second=second)
    binary = stats_methods.agreement_ci(
        stats_methods.relevant_vs_not(pairs), (0, 1)
    )
    exact = (
        stats_methods.agreement_ci(pairs, grades)
        if grades
        else stats_methods.Agreement(None, None)
    )
    return {
        "comparison": comparison,
        "items": items,
        "n": len(pairs),
        "agreement": binary.rate,
        "alpha": binary.alpha,
        "exact_agreement": exact.rate,
        "scale_alpha": exact.alpha,
    }


BLIND = "Two assessors, blind overlap"
KIND_LABEL: dict[records.Kind, str] = {"flagged": "flags", "filler": "filler"}


def table() -> pd.DataFrame:
    """Returns the assessors' agreement with each other and the benchmarks.

    One row per comparison and set of items, measured on relevant vs. not,
    and for ACORDAR also on its 0-2 grades:

      blind overlap  all of it, its flags, its filler, and each benchmark's
                     part
      controls       per benchmark that has them
    """
    graded = assessment_grades.graded()
    control = graded["kind"] == "control"
    shared = graded[graded["overlap_grade"].notna()]
    blind = shared[shared["kind"] != "control"]
    subsets = (
        [("all", blind, None)]
        + [
            (label, blind[blind["kind"] == kind], None)
            for kind, label in KIND_LABEL.items()
        ]
        + [
            (
                display_names.BENCH_TITLE[benchmark],
                blind[blind["benchmark"] == benchmark],
                experiment_design.ORDINAL_GRADES.get(benchmark),
            )
            for benchmark in data_loader.BENCHMARKS
        ]
    )
    rows = [
        _row(BLIND, items, pairs, pairs["overlap_grade"], grades)
        for items, pairs, grades in subsets
    ]
    for benchmark, controls in graded[control].groupby("benchmark"):
        items = display_names.BENCH_TITLE[benchmark]
        grades = experiment_design.ORDINAL_GRADES.get(benchmark)
        shared_controls = controls[controls["overlap_grade"].notna()]
        rows.append(
            _row(
                "Two assessors, controls",
                items,
                shared_controls,
                shared_controls["overlap_grade"],
                grades,
            )
        )
        rows.append(
            _row(
                "Main assessor vs. benchmark labels, controls",
                items,
                controls,
                pd.Series(
                    [
                        _benchmark_grade(scope, query_id, candidate_id)
                        for scope, query_id, candidate_id in zip(
                            controls["scope"],
                            controls["query_id"],
                            controls["candidate_id"],
                        )
                    ],
                    index=controls.index,
                ),
                grades,
            )
        )
    return pd.DataFrame(rows).sort_values("comparison", kind="stable")


CAPTION = (
    r"\textbf{The two assessors agree on relevance for 78\% of the pairs "
    r"both graded, and the main assessor agrees with ACORDAR's annotators on "
    r"80\% of the controls.} Controls are direct ACORDAR keyword labels, "
    r"flags are labels a judge changed, and filler is labels it kept. The "
    r"0--2 columns use ACORDAR's three grades in place of relevant or not. "
    r"Each pair counts once. $\alpha$ is ordinal Krippendorff's "
    r"$\alpha$. Korn-Graubard 95\% CIs on agreement and BCa 95\% CIs on "
    r"$\alpha$."
)


PRETTY = {
    "comparison": "Comparison",
    "items": "Items",
    "n": "Pairs",
    "agreement": "Agreement",
    "alpha": r"$\alpha$",
    "exact_agreement": "Exact agreement, 0--2",
    "scale_alpha": r"$\alpha$, 0--2",
}


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the assessor agreement table."""
    df = table()
    estimates = ["agreement", "alpha", "exact_agreement", "scale_alpha"]
    df = df.assign(
        **{col: df[col].map(formatting.estimate_with_ci) for col in estimates},
    )
    return tables.Table(
        df,
        caption=CAPTION,
        pretty=PRETTY,
        section_col="comparison",
    )


if __name__ == "__main__":
    render_artifact()
