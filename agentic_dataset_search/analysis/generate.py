"""Regenerates every paper figure and table from committed runs, no API calls.

    python -m agentic_dataset_search.analysis.generate

Each output module also runs alone, e.g.
python -m agentic_dataset_search.analysis.ablation.capabilities.
"""

from collections.abc import Callable

from agentic_dataset_search.analysis.ablation import capabilities
from agentic_dataset_search.analysis.ablation import contrasts_table
from agentic_dataset_search.analysis.comparison import acordar_reproduction
from agentic_dataset_search.analysis.comparison import lead_by_collection
from agentic_dataset_search.analysis.comparison import lead_raw_vs_adjudicated
from agentic_dataset_search.analysis.comparison import leads_table
from agentic_dataset_search.analysis.comparison import pneuma_reproduction
from agentic_dataset_search.analysis.comparison import sample_size
from agentic_dataset_search.analysis.cost import cost_per_corpus
from agentic_dataset_search.analysis.cost import cost_vs_accuracy
from agentic_dataset_search.analysis.judging import assessor_agreement
from agentic_dataset_search.analysis.judging import judge_vs_assessors
from agentic_dataset_search.analysis.judging import label_error_rates
from agentic_dataset_search.analysis.judging import label_fairness
from agentic_dataset_search.analysis.robustness import harness_comparison
from agentic_dataset_search.analysis.robustness import pilot_agreement
from agentic_dataset_search.analysis.robustness import rerun_stability

ARTIFACTS: list[Callable[[], None]] = [
    leads_table.render_artifact,
    lead_raw_vs_adjudicated.render_artifact,
    acordar_reproduction.render_artifact,
    pneuma_reproduction.render_artifact,
    sample_size.render_artifact,
    lead_by_collection.render_artifact,
    capabilities.render_artifact,
    contrasts_table.render_artifact,
    cost_per_corpus.render_artifact,
    cost_vs_accuracy.render_artifact,
    rerun_stability.render_artifact,
    pilot_agreement.render_artifact,
    harness_comparison.render_artifact,
    label_error_rates.render_artifact,
    label_fairness.render_artifact,
    judge_vs_assessors.render_artifact,
    assessor_agreement.render_artifact,
]


def main() -> None:
    """Renders every artifact."""
    leaves = [r.__module__.rpartition(".")[-1] for r in ARTIFACTS]
    if len(set(leaves)) != len(leaves):
        raise RuntimeError(f"Output modules share a name: {sorted(leaves)}")
    for render in ARTIFACTS:
        render()


if __name__ == "__main__":
    main()
