"""Per-query retrieval metrics via ir_measures, in trec_eval conventions."""

import ir_measures


def _measure(name: str) -> ir_measures.measures.Measure:
    """Returns the ir_measures measure for a name like ndcg@10 or mrr."""
    base, _, k = name.partition("@")
    measure = {
        "hit_rate": ir_measures.Success(rel=1, judged_only=False),
        "precision": ir_measures.P(rel=1, judged_only=False),
        "recall": ir_measures.R(rel=1, judged_only=False),
        "map": ir_measures.AP(rel=1, judged_only=False),
        "ndcg": ir_measures.nDCG(dcg="log2", judged_only=False),
        "mrr": ir_measures.RR(rel=1, judged_only=False),
    }[base]
    return measure @ int(k) if k else measure


def per_query_metrics(
    predictions: dict[str, list[str]],
    relevant: dict[str, dict[str, int]],
    metrics: list[str],
) -> dict[str, dict[str, float]]:
    """Returns each query's value per metric, e.g. {qid: {"ndcg@10": ...}}.

    A query with an empty prediction or no relevant candidate scores 0 on
    every metric.

    Args:
        predictions: Per query, a ranked list of candidate ids, best first.
        relevant: Per query, candidate id to grade. A grade above 0 is
            relevant.
        metrics: Metric names, e.g. ndcg@10 or mrr.
    """
    by_measure = {str(_measure(m)): m for m in metrics}
    # trec_eval ranks by score, so rank i of n gets score n - i.
    run = {
        qid: {str(c): float(len(pred) - i) for i, c in enumerate(pred)}
        for qid, pred in predictions.items()
    }
    qrels = {qid: relevant[qid] for qid in predictions}
    out: dict[str, dict[str, float]] = {qid: {} for qid in predictions}
    for value in ir_measures.iter_calc(
        [_measure(m) for m in metrics], qrels, run
    ):
        out[value.query_id][by_measure[str(value.measure)]] = value.value
    return out
