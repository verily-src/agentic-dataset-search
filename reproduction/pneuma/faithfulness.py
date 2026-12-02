"""Reproduces one collection's published Pneuma hit rates.

- Source: pneuma_search.py, the baseline's search, over the indices and
  question embeddings run_repro.sh builds (see reproduction/README.md).
- Metrics: hit rate at k=1 on BC2/BX2, next to the paper's published values.
    hybrid       hybrid search alone
    pneuma_full  hybrid search with the LLM Judge, the baseline
- Env:
    PNEUMA_COLLECTION  Pneuma's short collection name (required): chembl,
                       adventure, chicago, public, fetaqa
    PNEUMA_RETRIEVER   the vendored experiments/pneuma_retriever dir
                       (required)
    PNEUMA_BENCH       our copy of Pneuma's benchmark files
"""

import json
import os
import pathlib

import numpy as np
import transformers

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import data_loader
from reproduction.pneuma import pneuma_search

# Published BC2/BX2 hit rates per collection: hybrid from the paper's
# retriever table, pneuma_full from the value labels of its per-benchmark
# figures (images/7-bc2-cr.pdf and 7-bx2-cr.pdf in its arXiv source).
TARGETS = {
    "chembl": {
        "bc2": {"hybrid": 83.00, "pneuma_full": 84.60},
        "bx2": {"hybrid": 50.88, "pneuma_full": 54.12},
    },
    "adventure": {
        "bc2": {"hybrid": 81.40, "pneuma_full": 83.40},
        "bx2": {"hybrid": 56.08, "pneuma_full": 59.90},
    },
    "public": {
        "bc2": {"hybrid": 71.10, "pneuma_full": 73.60},
        "bx2": {"hybrid": 57.75, "pneuma_full": 58.33},
    },
    "chicago": {
        "bc2": {"hybrid": 55.09, "pneuma_full": 58.08},
        "bx2": {"hybrid": 52.25, "pneuma_full": 54.51},
    },
    "fetaqa": {
        "bc2": {"hybrid": 56.14, "pneuma_full": 58.24},
        "bx2": {"hybrid": 46.96, "pneuma_full": 47.25},
    },
}

# Each variant's question type and question field, as Pneuma's
# hybrid_search.py names them. Both are its rephrased questions.
VARIANTS = {
    "bc2": ("content", "question"),
    "bx2": ("context", "question_bx2"),
}


def read_jsonl(path: str) -> list[dict]:
    """Parses the non-blank lines of a jsonl file."""
    with pathlib.Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def hit_rate(benchmark: list[dict], top_tables_per_q: list[list[str]]) -> float:
    """Returns the percent of questions with an answer table in their top."""
    hits = 0
    for datum, tables in zip(benchmark, top_tables_per_q):
        if set(tables) & set(datum["answer_tables"]):
            hits += 1
    return round(hits / len(benchmark) * 100, 2)


def hybrid_top1(
    benchmark: list[dict],
    qkey: str,
    *,
    q_emb: np.ndarray,
    index: pneuma_search.Index,
    hybrid_retriever: object,
    settings: pneuma_search.Settings,
) -> list[list[str]]:
    """Returns each question's top table by Pneuma's hybrid search."""
    return [
        pneuma_search.search(
            datum[qkey],
            q_emb[j].tolist(),
            index=index,
            hybrid_retriever=hybrid_retriever,
            k=1,
            settings=settings,
        )
        for j, datum in enumerate(benchmark)
    ]


def main() -> None:
    """Prints each variant against its targets and writes the comparison."""
    retriever_dir = pathlib.Path(os.environ["PNEUMA_RETRIEVER"])
    bench = os.environ.get(
        "PNEUMA_BENCH",
        str(paths.DATA_DIR / "pneuma" / "benchmarks"),
    )
    collection = os.environ.get("PNEUMA_COLLECTION")
    if not collection:
        raise SystemExit(
            "set PNEUMA_COLLECTION (chembl|adventure|chicago|public|fetaqa)"
        )
    if collection not in TARGETS:
        raise SystemExit(
            f"No targets for {collection!r}, expected one of {sorted(TARGETS)}"
        )
    # Content files use the full corpus name (chembl_10K), context dirs the
    # short one (chembl).
    content_name = data_loader.pneuma_collection_from_short_name(collection)
    content = read_jsonl(f"{bench}/content/{content_name}.jsonl")
    context = read_jsonl(f"{bench}/context/{collection}/bx_{collection}.jsonl")

    settings = pneuma_search.read_settings(retriever_dir)
    transformers.set_seed(settings.seed, deterministic=settings.deterministic)
    index = pneuma_search.open_index(retriever_dir, collection)
    plain = pneuma_search.retriever(None)
    # Pneuma's judge, from where hybrid_search.py loads it (../models/qwen).
    judged = pneuma_search.retriever(retriever_dir.parent / "models" / "qwen")

    retrievers = {"hybrid": plain, "pneuma_full": judged}
    print(f"=== {collection} ===")
    print(f"{'variant':8} {'retriever':14} {'ours':>8} {'paper':>8}")
    # Read by analysis/comparison/pneuma_reproduction.py.
    faith: dict[str, dict[str, dict[str, float]]] = {}
    for variant, targets in TARGETS[collection].items():
        btype, qkey = VARIANTS[variant]
        benchmark = content if btype == "content" else context
        q_emb = np.loadtxt(
            retriever_dir
            / f"embeddings/embed-{collection}-questions-{btype}-True.txt"
        )
        faith[variant] = {}
        for retriever_name, target in targets.items():
            hit = hit_rate(
                benchmark,
                hybrid_top1(
                    benchmark,
                    qkey,
                    q_emb=q_emb,
                    index=index,
                    hybrid_retriever=retrievers[retriever_name],
                    settings=settings,
                ),
            )
            print(f"{variant:8} {retriever_name:14} {hit:>8} {target:>8}")
            faith[variant][retriever_name] = {"ours": hit, "paper": target}

    out = (
        paths.REPRODUCTION_RESULTS_DIR
        / "pneuma"
        / "faithfulness"
        / f"{collection}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(faith, indent=2))
    print(f"wrote faithfulness -> {out}")


if __name__ == "__main__":
    main()
