"""Did we reproduce Pneuma's published baselines faithfully?

Writes results/tables/pneuma_reproduction.tex from the committed
results/reproduction/pneuma/faithfulness/ files: our Hit Rate@1 per collection
next to the published numbers.
"""

import json

import pandas as pd

from agentic_dataset_search import paths
from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.scoring import display_names

_PNEUMA_FAITH = paths.REPRODUCTION_RESULTS_DIR / "pneuma" / "faithfulness"
# Each collection's faithfulness file stem and display name.
_PNEUMA_COLLECTIONS = [
    (
        data_loader.PNEUMA_COLLECTION_SHORT_NAMES[c],
        display_names.COLLECTION_TITLE[c],
    )
    for c in (
        "fetaqa",
        *(c for c in data_loader.PNEUMA_COLLECTIONS if c != "fetaqa"),
    )
]

CAPTION = (
    r"\textbf{Our runs match Pneuma's published hit rate@1 within about 1 "
    r"point on content queries and fall 3 to 6 points short on context "
    r"queries, for both retrievers.} Hit rate@1 (\%), ours next to the "
    r"published value, with $\Delta$ ours minus the paper's. BC2 and BX2 are "
    r"Pneuma's names for its content and context queries. Hybrid is Pneuma's "
    r"retriever without its LLM judge, and Full is the system we compare "
    r"against."
)
# Each faithfulness key and its column group title.
RETRIEVERS = {
    "hybrid": "Hybrid",
    "pneuma_full": "Full (hybrid + LLM Judge)",
}
# Each benchmark variant key and its row label.
VARIANTS = {"bc2": "BC2", "bx2": "BX2"}

PRETTY = {
    "collection": "Collection",
    "variant": "Benchmark",
    **{
        f"{r}_{c}": label
        for r in RETRIEVERS
        for c, label in [
            ("ours", "Ours"),
            ("paper", "Paper"),
            ("delta", r"$\Delta$"),
        ]
    },
}
GROUPS = {
    title: [f"{r}_ours", f"{r}_paper", f"{r}_delta"]
    for r, title in RETRIEVERS.items()
}


def _pneuma_table() -> pd.DataFrame:
    rows = []
    for key, label in _PNEUMA_COLLECTIONS:
        faith = json.loads((_PNEUMA_FAITH / f"{key}.json").read_text())
        for variant, variant_label in VARIANTS.items():
            row = {"collection": label, "variant": variant_label}
            for retriever in RETRIEVERS:
                ours = faith[variant][retriever]["ours"]
                paper = faith[variant][retriever]["paper"]
                row |= {
                    f"{retriever}_ours": f"{ours:.2f}",
                    f"{retriever}_paper": f"{paper:.2f}",
                    f"{retriever}_delta": f"{ours - paper:+.2f}",
                }
            rows.append(row)
    return pd.DataFrame(rows)


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the Pneuma reproduction table."""
    return tables.Table(
        _pneuma_table(),
        caption=CAPTION,
        pretty=PRETTY,
        wide=True,
        section_col="collection",
        column_groups=GROUPS,
    )


if __name__ == "__main__":
    render_artifact()
