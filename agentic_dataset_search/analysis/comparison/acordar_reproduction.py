"""Did we reproduce ACORDAR's published baselines faithfully?

Writes results/tables/acordar_reproduction.tex from the committed
results/reproduction/acordar/faithfulness.json: our NDCG and MAP for each
baseline next to the published numbers.
"""

import json

import pandas as pd

from agentic_dataset_search import paths
from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import tables

_ACORDAR_FAITH = (
    paths.REPRODUCTION_RESULTS_DIR / "acordar" / "faithfulness.json"
)
_ACORDAR_METHODS = [
    ("tfidf", "TF-IDF"),
    ("bm25", "BM25"),
    ("lmd", "LMD"),
    ("fsdm", "FSDM"),
    ("dpr", "DPR"),
    ("colbert", "ColBERT"),
]
_ACORDAR_METRICS = [
    ("ndcg@5", "NDCG@5"),
    ("ndcg@10", "NDCG@10"),
    ("map@5", "MAP@5"),
    ("map@10", "MAP@10"),
]

CAPTION = (
    r"\textbf{Our runs reproduce ACORDAR's published baselines to within "
    r"0.002.} nDCG and MAP of its six baseline methods on keyword and "
    r"question queries. $\Delta$ is ours minus the paper's."
)
PRETTY = {
    "method": "Method",
    "metric": "Metric",
    "kw_ours": "Keyword ours",
    "kw_paper": "Keyword paper",
    "kw_delta": r"Keyword $\Delta$",
    "q_ours": "Question ours",
    "q_paper": "Question paper",
    "q_delta": r"Question $\Delta$",
}


def _acordar_table() -> pd.DataFrame:
    faith = json.loads(_ACORDAR_FAITH.read_text())
    rows = []
    for key, label in _ACORDAR_METHODS:
        for mkey, mlabel in _ACORDAR_METRICS:
            kw, q = faith["keyword"][key][mkey], faith["question"][key][mkey]
            rows.append(
                {
                    "method": label,
                    "metric": mlabel,
                    "kw_ours": f"{kw['ours']:.4f}",
                    "kw_paper": f"{kw['paper']:.4f}",
                    "kw_delta": f"{kw['ours'] - kw['paper']:+.4f}",
                    "q_ours": f"{q['ours']:.4f}",
                    "q_paper": f"{q['paper']:.4f}",
                    "q_delta": f"{q['ours'] - q['paper']:+.4f}",
                }
            )
    return pd.DataFrame(rows)


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the ACORDAR reproduction table."""
    return tables.Table(
        _acordar_table(),
        caption=CAPTION,
        pretty=PRETTY,
        wide=True,
    )


if __name__ == "__main__":
    render_artifact()
