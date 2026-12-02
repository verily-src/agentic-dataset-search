"""The assessors' grades, from the sheets under results/assessments/.

They are read only once the assessment is complete: the main assessor has
graded every sampled pair and the second assessor every overlap pair.
"""

import pandas as pd

from agentic_dataset_search.assessment import store


def graded() -> pd.DataFrame:
    """Returns every sampled pair with its grades.

    A stats_methods pair table, one row per pair:

      query, weight  the pair's query and its draw weight
      stratum        the stratum it was drawn from, the key of pool_sizes()
      kind           flagged, filler, or control
      audit          the judge whose verdict it is, None for a control
      returner       who returned the pair, None for a control
      benchmark, scope, query_id, candidate_id
      judge_grade    the judge's grade, None for a control
      main_grade     the main assessor's grade
      overlap_grade  the second assessor's grade, None where they gave none

    Raises:
        FileNotFoundError: The sample has not been drawn.
        RuntimeError: The assessment is not complete.
    """
    sample = store.load_assessment_sample()
    missing = store.ungraded(sample)
    if missing:
        raise RuntimeError(
            f"the assessment under {store.ANSWERS_DIR} still lacks {missing} "
            "grades. Finish grading with the assessment app first."
        )
    rows = []
    for g in store.load_graded_items(sample):
        item, stratum = g.item, g.item.stratum
        # A flag's or filler's population is <scope>/<audit>.
        audit = (
            stratum.population.rsplit("/", 1)[-1]
            if stratum.kind != "control"
            else None
        )
        rows.append(
            {
                "query": item.query,
                "weight": g.sampled.draw_weight,
                "stratum": stratum.label,
                "kind": stratum.kind,
                "audit": audit,
                "returner": stratum.returner,
                "benchmark": item.benchmark,
                "scope": item.scope,
                "query_id": item.query_id,
                "candidate_id": item.candidate_id,
                "judge_grade": item.judge_grade,
                "main_grade": g.main_grade,
                "overlap_grade": g.overlap_grade,
            }
        )
    return pd.DataFrame(rows).astype(
        {"judge_grade": "Int64", "overlap_grade": "Int64"}
    )


def pool_sizes() -> dict[str, int]:
    """Returns each stratum's eligible pairs at draw time, by its label."""
    return store.load_assessment_sample().pool_sizes
