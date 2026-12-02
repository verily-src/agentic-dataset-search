"""Runs the judges on one scope.

    python -m agentic_dataset_search.judges scope=acordar/keyword

For each judge with pairs to audit in the scope:

  audited pairs --------------------+
                                    +--> judge --> the scope's stored file
  seeded sample of trusted labels --+
  (calibration)

Settings are in configs/judge.yaml.
"""

import concurrent.futures
import dataclasses
import logging
from typing import Any

from agentic_dataset_search.benchmarks import sampling
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import card as card_lib
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as labels_lib
from agentic_dataset_search.judges import quote_redaction
from agentic_dataset_search.shared import model_tasks
from agentic_dataset_search.shared.clients import llm

logger = logging.getLogger(__name__)


def judge_scope(
    scope: str,
    *,
    model: str,
    effort: str,
    calibration: dict[labels_lib.CalibrationRole, int | None],
    seed: int,
    card: dict[str, Any],
) -> None:
    """Judges the scope with every judge that has pairs to audit in it.

    A calibration size of None takes every trusted label of that role.
    """
    parsed = scopes.Scope.parse(scope)
    labels = labels_lib.ScopeLabels.from_scope(parsed)
    judge_card = card_lib.JudgeCard.from_config(card)
    # Gemini sets thinking through effort.
    settings = {"card": judge_card, "reasoning": llm.Reasoning(effort, None)}
    tasks = []
    for judge_type in judge_lib.JUDGES:
        audited = judge_type.pairs(labels)
        if not audited:
            logger.info(
                "%s: skipping the %s judge, its labels were assessed against "
                "this query text",
                parsed,
                judge_type.NAME,
            )
            continue
        known = calibration_sample(labels, calibration, seed)
        # Calibration draws trusted labels, which no judge audits.
        if overlap := audited & {p.id for p in known}:
            raise ValueError(
                f"{parsed}: the {judge_type.NAME} judge audits "
                f"{len(overlap)} calibration labels, e.g. {min(overlap)}"
            )
        logger.info(
            "%s: %s judge on %d pairs, calibrating on %d trusted labels",
            parsed,
            judge_type.NAME,
            len(audited),
            len(known),
        )
        tasks.append(
            _Task(
                judge=judge_type(
                    model,
                    parsed.benchmark,
                    candidates_dir=labels.candidates_dir,
                    **settings,
                ),
                pairs=labels.pairs(audited) + known,
            )
        )
    _judge_all(labels, tasks)


@dataclasses.dataclass(frozen=True)
class _Task:
    """One judge's work on the scope."""

    judge: judge_lib.Judge
    pairs: list[ids.Pair]  # the audited pairs, then the calibration labels


def _judge_all(labels: labels_lib.ScopeLabels, tasks: list[_Task]) -> None:
    """Runs every judge at once, since each mostly waits on its batches.

    Each writes its own files, so none waits on another.

    Raises:
        BaseExceptionGroup: Some judges failed, after the rest finished.
    """
    if not tasks:
        return
    with concurrent.futures.ThreadPoolExecutor(len(tasks)) as pool:
        futures = {
            t.judge.NAME: pool.submit(_judge, t.judge, labels.scope, t.pairs)
            for t in tasks
        }
    errors = [e for f in futures.values() if (e := f.exception()) is not None]
    if errors:
        raise BaseExceptionGroup(f"{labels.scope}: some judges failed", errors)
    for name, f in futures.items():
        outcomes = f.result()
        refused = sum(isinstance(e, model_tasks.Refused) for e in outcomes)
        logger.info(
            "%s: %s judge done, %d of %d requests refused",
            labels.scope,
            name,
            refused,
            len(outcomes),
        )


def calibration_sample(
    labels: labels_lib.ScopeLabels,
    sizes: dict[labels_lib.CalibrationRole, int | None],
    seed: int,
) -> list[ids.Pair]:
    """Returns a seeded sample of trusted labels per calibration role."""
    by_role: dict[labels_lib.CalibrationRole, list[ids.PairId]] = {
        "negative": [],
        "partial": [],
        "positive": [],
    }
    for pair in labels.trusted:
        by_role[labels.calibration_role(pair)].append(pair)
    chosen: list[ids.PairId] = []
    for calibration_role, pairs in by_role.items():
        chosen += sampling.sample(
            pairs, sizes[calibration_role], seed, key=lambda p: p.key
        )
    return labels.pairs(frozenset(chosen))


def _judge(
    judge: judge_lib.Judge, scope: scopes.Scope, pairs: list[ids.Pair]
) -> list[model_tasks.Entry]:
    """Returns the stored entry per pair, judging only pairs not yet stored.

    The scope's file then holds only these pairs, with the scope's run ids.
    """
    return model_tasks.load_or_compute(
        judge,
        scope.parts,
        pairs,
        meta={"run_ids": labels_lib.run_ids(scope)},
        stored_answer=quote_redaction.redacted_answer,
    )
