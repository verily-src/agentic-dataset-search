"""What do the headline agent and hybrid_rerank cost to run?

Writes results/tables/cost_per_corpus.tex. Per corpus: the one-time index build
and preprocessing, the per-query run, and the LLM audit behind the label-error
rates.
"""

import collections
from collections.abc import Iterable
import dataclasses

import numpy as np
import pandas as pd

from agentic_dataset_search import paths
from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import query_usage
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.judges import stored
from agentic_dataset_search.judges import verdicts
from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.preprocessing import registry
from agentic_dataset_search.runs import corpus
from agentic_dataset_search.scoring import audits
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs as runs_lib
from agentic_dataset_search.shared import model_tasks
from agentic_dataset_search.shared.clients import llm
from agentic_dataset_search.shared.clients import token_usage

# Display names for the materialized corpora, Pneuma's by collection.
_CORPUS_LABEL = {
    ("acordar", None): display_names.BENCH_TITLE["acordar"],
    **{
        ("pneuma", c): " ".join(
            [
                display_names.BENCH_TITLE["pneuma"],
                display_names.COLLECTION_TITLE[c],
            ]
        )
        for c in data_loader.PNEUMA_COLLECTIONS
    },
}


@dataclasses.dataclass(frozen=True)
class SystemCost:
    """One system's cost on one corpus.

    preprocessing and audit are None except on the agent's row.
    """

    corpus: str
    system: str
    candidates: int
    index: token_usage.Usage
    query: query_usage.QueryUsage
    preprocessing: token_usage.Usage | None
    audit: token_usage.Usage | None


def _usage(entries: Iterable[model_tasks.Entry]) -> token_usage.Usage:
    return token_usage.Usage.sum(entry.usage for entry in entries)


def _preprocessing_usage(
    run: runs_lib.Run, candidates: list[str]
) -> token_usage.Usage:
    """Returns the usage of every preprocessor that built the run's corpus."""
    config = run.config
    available = registry.preprocessors(
        config["preprocessing"]["model"],
        candidate_card.PreprocessingCard.from_config(config),
        llm.Reasoning(
            config["preprocessing"]["effort"],
            config["preprocessing"]["thinking"],
        ),
    )
    total = token_usage.Usage.empty()
    for name in corpus.corpus_preprocessors(
        config["preprocessing"]["steps"], config["preprocessing_on"]
    ):
        stored = model_tasks.load(available[name], run.scope.corpus_parts)
        total += _usage(stored[cid] for cid in candidates)
    return total


def _audit_usage(run: runs_lib.Run) -> token_usage.Usage:
    """Returns the usage of the judging behind the run's label-error rates.

    Per audit, the run's audited pairs (the returns the labels do not credit,
    or the labels of its queries) and the scope's calibration pairs.
    """
    usage = token_usage.Usage.empty()
    for audit, spec in audits.AUDITS.items():
        if not audits.applies(run.scope, audit):
            continue
        graded = audits.audit_grades(run, audit)
        pairs = set(graded.pairs | graded.refused)
        calibration = verdicts.Calibration.from_scope(run.scope, spec.judge)
        for role in (
            calibration.negative,
            calibration.partial,
            calibration.positive,
        ):
            pairs |= role.pairs
        usage += _usage(stored.entries(run.scope, spec.judge, frozenset(pairs)))
    return usage


def _index_build_usage(run: runs_lib.Run) -> token_usage.Usage:
    stored = run.artifact("index_build_usage.json")
    if not isinstance(stored, list):
        raise TypeError(f"{run.run_id}: index_build_usage.json is not a list")
    return token_usage.Usage.from_dict(stored)


def _runs_by_corpus(
    runs: list[runs_lib.Run],
) -> dict[tuple[str, str | None], list[runs_lib.Run]]:
    """Returns the runs by the corpus they search, shared by all query types.

    ACORDAR has one corpus and Pneuma one per collection.
    """
    by_corpus: collections.defaultdict[
        tuple[str, str | None], list[runs_lib.Run]
    ] = collections.defaultdict(list)
    for run in runs:
        by_corpus[(run.scope.benchmark, run.scope.collection)].append(run)
    return dict(by_corpus)


def _system_cost(
    label: str,
    runs: list[runs_lib.Run],
    candidates: list[str],
    *,
    with_agent_extras: bool,
) -> SystemCost:
    """Returns the system's cost over its runs on one corpus.

    Per-query numbers are means over the runs' queries. The index is the
    first run's, since every run on a corpus builds the same one.
    """
    return SystemCost(
        corpus=label,
        system=runs[0].config["arm"]["name"],
        candidates=len(candidates),
        index=_index_build_usage(runs[0]),
        query=query_usage.QueryUsage.of(runs),
        preprocessing=(
            _preprocessing_usage(runs[0], candidates)
            if with_agent_extras
            else None
        ),
        audit=(
            token_usage.Usage.sum(_audit_usage(run) for run in runs)
            if with_agent_extras
            else None
        ),
    )


def corpus_costs() -> list[SystemCost]:
    """Returns the headline agent's and hybrid_rerank's costs per corpus."""
    agent_runs = _runs_by_corpus(runs_lib.load(runs_lib.Role.HEADLINE_AGENT))
    hybrid_runs = _runs_by_corpus(
        [
            r
            for r in runs_lib.load(*runs_lib.ABLATION_ARMS)
            if r.configuration == experiment_design.HYBRID_RERANK
        ]
    )
    costs = []
    for key, label in _CORPUS_LABEL.items():
        candidates = data_loader.get_candidate_ids(
            paths.ROOT
            / agent_runs[key][0].config["benchmark"]["candidates_dir"]
        )
        costs.append(
            _system_cost(
                label, agent_runs[key], candidates, with_agent_extras=True
            )
        )
        # hybrid_rerank runs only on the ablation's corpora.
        if key in hybrid_runs:
            costs.append(
                _system_cost(
                    label, hybrid_runs[key], candidates, with_agent_extras=False
                )
            )
    return costs


def _usd(x: float) -> str:
    """Returns a cost to the cent, or to two significant figures under a cent.

    hybrid_rerank's per-query costs would otherwise round to 0.01 or 0.00.
    """
    if x < 0.01:
        return np.format_float_positional(
            x, precision=2, unique=False, fractional=False, trim="-"
        )
    return f"{x:.2f}"


_COLUMNS = [
    "corpus",
    "system",
    "candidates",
    "index_tokens",
    "index_usd",
    "preprocessing_tokens",
    "preprocessing_usd",
    "query_tokens",
    "query_usd",
    "latency_s",
    "searching_s",
    "steps",
    "audit_tokens",
    "audit_usd",
]
PRETTY = {
    "corpus": "Corpus",
    "system": "System",
    "candidates": "Candidates",
    "index_tokens": formatting.TOKENS_HEADER,
    "index_usd": "Estimated USD",
    "preprocessing_tokens": formatting.TOKENS_HEADER,
    "preprocessing_usd": "Estimated USD",
    "query_tokens": formatting.TOKENS_HEADER,
    "query_usd": "Estimated USD",
    "latency_s": "s",
    "searching_s": "Searching, s",
    "steps": "Steps",
    "audit_tokens": formatting.TOKENS_HEADER,
    "audit_usd": "Estimated USD",
}
GROUPS = {
    "Index": ["index_tokens", "index_usd"],
    "Preprocessing": ["preprocessing_tokens", "preprocessing_usd"],
    "Per query": [
        "query_tokens",
        "query_usd",
        "latency_s",
        "searching_s",
        "steps",
    ],
    "Audit": ["audit_tokens", "audit_usd"],
}


def _caption(preprocessing_model: str) -> str:
    return (
        r"\textbf{The agent costs \$0.14 to \$0.40 and 2 to 5 minutes per "
        r"query, 45 to 48 times the cost and 10 to 14 times the time of "
        r"hybrid\_rerank.} Preparing a corpus is a one-time cost of at most "
        rf"\$34 to preprocess ({preprocessing_model}) and \$2 to index. "
        r"Costs are at list API prices. Token cells give each model's "
        r"uncached input / cache read / cache write / output. Index, "
        r"Preprocessing, and Audit are totals for the corpus, and per-query "
        r"columns are means: s is seconds, Searching is the seconds at least "
        r"one search was running, and Steps is model requests. Audit is the "
        r"cost of judging."
    )


def _row(cost: SystemCost) -> dict[str, object]:
    query = cost.query
    row = dict.fromkeys(_COLUMNS) | {
        "corpus": cost.corpus,
        "system": cost.system,
        "candidates": f"{cost.candidates:,}",
        "index_tokens": formatting.tokens_cell(cost.index, n=1),
        "index_usd": _usd(cost.index.cost_usd()),
        "query_tokens": formatting.tokens_cell(query.tokens, query.n_queries),
        "query_usd": _usd(query.cost_per_query()),
        "latency_s": f"{query.latency_s:.0f}",
        "searching_s": f"{query.searching_s:.0f}",
        # hybrid_rerank makes no model requests.
        "steps": f"{query.steps:.0f}" if query.steps else None,
    }
    if cost.preprocessing is not None:
        row["preprocessing_tokens"] = formatting.tokens_cell(
            cost.preprocessing, n=1
        )
        row["preprocessing_usd"] = _usd(cost.preprocessing.cost_usd())
    if cost.audit is not None:
        row["audit_tokens"] = formatting.tokens_cell(cost.audit, n=1)
        row["audit_usd"] = _usd(cost.audit.cost_usd())
    return row


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the cost table."""
    model = runs_lib.load(runs_lib.Role.HEADLINE_AGENT)[0].config[
        "preprocessing"
    ]["model"]
    return tables.Table(
        pd.DataFrame([_row(c) for c in corpus_costs()], columns=_COLUMNS),
        caption=_caption(display_names.MODEL_LABEL[model]),
        pretty=PRETTY,
        wide=True,
        column_groups=GROUPS,
    )


if __name__ == "__main__":
    render_artifact()
