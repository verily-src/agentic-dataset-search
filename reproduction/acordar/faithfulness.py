"""Writes results/reproduction/acordar/faithfulness.json.

- Source: the vendored run files only. The run store is left untouched.
- Metrics: full-corpus NDCG@5/@10 and MAP@5/@10 per baseline and query type,
  next to the paper's published values.

Usage: python -m reproduction.acordar.faithfulness
"""

import json
import statistics

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.scoring import retrieval_metrics
from reproduction.acordar import baseline_runs

METRICS = ["ndcg@5", "ndcg@10", "map@5", "map@10"]

# The paper's published values for the default metadata+data variant.
PAPER = {
    "keyword": {
        "tfidf": {
            "ndcg@5": 0.4572,
            "ndcg@10": 0.4605,
            "map@5": 0.1920,
            "map@10": 0.2654,
        },
        "bm25": {
            "ndcg@5": 0.5067,
            "ndcg@10": 0.5020,
            "map@5": 0.2134,
            "map@10": 0.2910,
        },
        "lmd": {
            "ndcg@5": 0.4725,
            "ndcg@10": 0.4783,
            "map@5": 0.2105,
            "map@10": 0.2848,
        },
        "fsdm": {
            "ndcg@5": 0.5222,
            "ndcg@10": 0.5078,
            "map@5": 0.2395,
            "map@10": 0.3080,
        },
        "dpr": {
            "ndcg@5": 0.3597,
            "ndcg@10": 0.3469,
            "map@5": 0.1452,
            "map@10": 0.1809,
        },
        "colbert": {
            "ndcg@5": 0.2788,
            "ndcg@10": 0.2676,
            "map@5": 0.1133,
            "map@10": 0.1387,
        },
    },
    "question": {
        "tfidf": {
            "ndcg@5": 0.2691,
            "ndcg@10": 0.2641,
            "map@5": 0.1070,
            "map@10": 0.1358,
        },
        "bm25": {
            "ndcg@5": 0.2429,
            "ndcg@10": 0.2337,
            "map@5": 0.1028,
            "map@10": 0.1235,
        },
        "lmd": {
            "ndcg@5": 0.2646,
            "ndcg@10": 0.2570,
            "map@5": 0.1174,
            "map@10": 0.1420,
        },
        "fsdm": {
            "ndcg@5": 0.2491,
            "ndcg@10": 0.2311,
            "map@5": 0.1130,
            "map@10": 0.1304,
        },
        "dpr": {
            "ndcg@5": 0.3134,
            "ndcg@10": 0.3042,
            "map@5": 0.1280,
            "map@10": 0.1592,
        },
        "colbert": {
            "ndcg@5": 0.0953,
            "ndcg@10": 0.0943,
            "map@5": 0.0406,
            "map@10": 0.0480,
        },
    },
}


def main() -> None:
    """Scores every baseline run file and writes the comparison."""
    out: dict[str, dict] = {}
    for query_type, targets in PAPER.items():
        gt = data_loader.load_queries(
            "acordar",
            paths.DATA_DIR,
            query_type=query_type,
            collections=None,
        ).ground_truth
        out[query_type] = {}
        for method, stem in baseline_runs.METHODS.items():
            rankings = baseline_runs.parse_run_file(
                baseline_runs.VENDOR
                / "Baselines"
                / baseline_runs.QT_DIR[query_type]
                / f"{stem}.txt",
                query_type,
            )
            in_truth = {
                qid: ranking for qid, ranking in rankings.items() if qid in gt
            }
            scored = retrieval_metrics.per_query_metrics(
                in_truth,
                {qid: gt[qid].relevant for qid in in_truth},
                METRICS,
            )
            out[query_type][method] = {
                m: {
                    "ours": round(
                        statistics.mean(s[m] for s in scored.values()), 4
                    ),
                    "paper": targets[method][m],
                }
                for m in METRICS
            }
    path = paths.REPRODUCTION_RESULTS_DIR / "acordar" / "faithfulness.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
