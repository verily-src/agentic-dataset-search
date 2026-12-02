"""The label-error audits and the pairs behind their rates.

An audit is a judge regrading the labels it can dispute:

  missing   flags a returned pair the labels do not credit, graded relevant
  spurious  flags a positive label, graded irrelevant

audited_pairs and calibration_pairs return stats_methods pair tables: one row
per (query, candidate) pair with query and weight columns, plus benchmark,
scope, and query_type columns to group by.
"""

from collections.abc import Callable
from collections.abc import Iterable
import dataclasses

import pandas as pd

from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as judge_labels
from agentic_dataset_search.judges import verdicts
from agentic_dataset_search.scoring import experiment_design
from agentic_dataset_search.scoring import runs as runs_lib

Audit = str  # missing | spurious, a judge's NAME


@dataclasses.dataclass(frozen=True)
class AuditSpec:
    """One label-error audit: its judge and the grade that flags a label."""

    judge: type[judge_lib.Judge]
    flagged: Callable[[int], bool]


AUDITS: dict[Audit, AuditSpec] = {
    judge_lib.MissingJudge.NAME: AuditSpec(
        judge_lib.MissingJudge, lambda g: g > 0
    ),
    judge_lib.SpuriousJudge.NAME: AuditSpec(
        judge_lib.SpuriousJudge, lambda g: g == 0
    ),
}
# The measure each calibration role gives: the judge's rate of relevant
# grades on trusted labels of that role.
CALIBRATION_MEASURE: dict[judge_labels.CalibrationRole, str] = {
    "negative": "fp_rate",
    "positive": "sensitivity",
    "partial": "partial_sensitivity",
}


def applies(scope: scopes.Scope, audit: Audit) -> bool:
    """Returns whether the audit has pairs to judge in the scope.

    The spurious audit has none where every label is trusted.
    """
    labels = judge_labels.ScopeLabels.from_scope(scope)
    return bool(AUDITS[audit].judge.pairs(labels))


def audit_grades(run: runs_lib.Run, audit: Audit) -> ids.Grades:
    """Returns the audit's grades on this run.

    missing   on the pairs the run returned
    spurious  on the labels of the run's queries
    """
    judge = AUDITS[audit].judge
    labels = judge_labels.ScopeLabels.from_scope(run.scope)
    audited = judge.pairs(labels)
    match judge:
        case judge_lib.MissingJudge:
            audited &= judge_labels.returned_by([run.run_id])
        case judge_lib.SpuriousJudge:
            queries = {q["query_id"] for q in run.results()}
            audited = frozenset(p for p in audited if p.query_id in queries)
        case _:
            raise NotImplementedError(
                f"no run filter for the {judge.NAME} judge"
            )
    return verdicts.stored_grades(run.scope, judge).restricted(audited)


# The columns that say where a pair is from.
_WHERE = ["benchmark", "scope", "query_type"]


def _where(scope: scopes.Scope) -> dict[str, str]:
    return {
        "benchmark": scope.benchmark,
        "scope": scope.label(),
        "query_type": experiment_design.benchmark_query_type(scope),
    }


def audited_pairs(runs: Iterable[runs_lib.Run], audit: Audit) -> pd.DataFrame:
    """Returns the runs' audited pairs where the audit applies to the scope.

    flagged  whether the audit flags the pair's label as wrong
    refused  whether the judge refused the pair, which then has no grade
    """
    flagged = AUDITS[audit].flagged
    rows = []
    for run in runs:
        if not applies(run.scope, audit):
            continue
        grades = audit_grades(run, audit)
        where = _where(run.scope)
        rows += [
            {
                **where,
                "query": (where["scope"], pair.query_id),
                "weight": 1.0,
                "flagged": flagged(grade),
                "refused": False,
            }
            for pair, grade in grades.by_pair.items()
        ]
        rows += [
            {
                **where,
                "query": (where["scope"], pair.query_id),
                "weight": 1.0,
                "flagged": False,
                "refused": True,
            }
            for pair in grades.refused
        ]
    return pd.DataFrame(
        rows, columns=[*_WHERE, "query", "weight", "flagged", "refused"]
    )


def calibration_pairs(
    audited: Iterable[scopes.Scope], audit: Audit
) -> pd.DataFrame:
    """Returns the judge's grades on the scopes' trusted labels.

    role      the label's calibration role: negative, partial, or positive
    relevant  whether the judge graded the pair relevant

    Empty where the scopes have no trusted labels.
    """
    rows = []
    for scope in audited:
        calibration = verdicts.Calibration.from_scope(
            scope, AUDITS[audit].judge
        )
        where = _where(scope)
        rows += [
            {
                **where,
                "query": (where["scope"], pair.query_id),
                "weight": 1.0,
                "role": role,
                "relevant": grade > 0,
            }
            for role in CALIBRATION_MEASURE
            for pair, grade in getattr(calibration, role).by_pair.items()
        ]
    return pd.DataFrame(
        rows, columns=[*_WHERE, "query", "weight", "role", "relevant"]
    )
