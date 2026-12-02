"""The judges' grades, read from the store."""

import dataclasses
from typing import Self

from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as labels_lib
from agentic_dataset_search.judges import stored
from agentic_dataset_search.shared import model_tasks


def stored_grades(
    scope: scopes.Scope, judge: type[judge_lib.Judge]
) -> ids.Grades:
    """Returns the judge's stored grades on the scope.

    Raises:
        RuntimeError: The scope was not judged on its current runs.
    """
    entries = model_tasks.load(stored.judge(scope, judge), scope.parts)
    by_pair = {}
    refused = set()
    for key, entry in entries.items():
        pair = ids.PairId.from_key(key)
        match entry:
            case model_tasks.Answered():
                by_pair[pair] = entry.answer["grade"]
            case model_tasks.Refused():
                refused.add(pair)
    return ids.Grades(by_pair, frozenset(refused))


@dataclasses.dataclass(frozen=True)
class Calibration:
    """A judge's grades on the calibration scope's trusted labels, by role."""

    negative: ids.Grades  # grade 0 (ACORDAR only)
    partial: ids.Grades  # the middle grade (ACORDAR only)
    # The top grade: ACORDAR grade 2, Pneuma content source tables.
    positive: ids.Grades

    @classmethod
    def from_scope(
        cls, scope: scopes.Scope, judge: type[judge_lib.Judge]
    ) -> Self:
        """Reads the judge's calibration on the scope's trusted labels.

        Empty where the scope has none.
        """
        labels = labels_lib.ScopeLabels.from_scope(scope)
        grades = stored_grades(scope, judge)
        by_role: dict[labels_lib.CalibrationRole, dict[ids.PairId, int]] = {
            "negative": {},
            "partial": {},
            "positive": {},
        }
        for pair in labels.trusted & grades.pairs:
            by_role[labels.calibration_role(pair)][pair] = grades.by_pair[pair]
        return cls(**{r: ids.Grades(g) for r, g in by_role.items()})


@dataclasses.dataclass(frozen=True)
class ScopeTruth:
    """What scoring reads: the benchmark's labels and the judged version."""

    raw: ids.Grades
    adjusted: ids.Grades
    raised: frozenset[ids.PairId]  # zeros the missing judge raised
    lowered: frozenset[ids.PairId]  # positives the spurious judge lowered

    @classmethod
    def from_scope(
        cls, scope: scopes.Scope, returned: frozenset[ids.PairId]
    ) -> Self:
        """Applies the judges' grades to the scope's labels.

        A judge's grades count only on the pairs it audits. The missing
        judge's count only on returned, the pairs the pool's runs returned,
        so judgments of other runs' returns cannot shift the pool's metrics.
        """
        labels = labels_lib.ScopeLabels.from_scope(scope)
        adjusted = labels.raw.by_pair
        raised = lowered = frozenset()
        for judge in judge_lib.JUDGES:
            audited = judge.pairs(labels)
            # Empty where the scope leaves the judge nothing to dispute, e.g.
            # the spurious judge on keyword, whose labels are all trusted.
            if not audited:
                continue
            grades = stored_grades(scope, judge)
            match judge:
                case judge_lib.MissingJudge:
                    adjusted, raised = judge.apply(
                        adjusted, grades.restricted(audited & returned)
                    )
                case judge_lib.SpuriousJudge:
                    adjusted, lowered = judge.apply(
                        adjusted, grades.restricted(audited)
                    )
                case _:
                    raise NotImplementedError(
                        f"no adjustment rule for the {judge.NAME} judge"
                    )
        return cls(labels.raw, ids.Grades(adjusted), raised, lowered)
