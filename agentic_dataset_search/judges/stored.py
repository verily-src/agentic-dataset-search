"""What a judge's stored file says about itself."""

import dataclasses

from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import card as card_lib
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as labels_lib
from agentic_dataset_search.shared import model_tasks
from agentic_dataset_search.shared.clients import llm


def judge(
    scope: scopes.Scope, judge_type: type[judge_lib.Judge]
) -> judge_lib.Judge:
    """Returns the judge that wrote the scope's file, built from its header.

    Raises:
        RuntimeError: The file is missing or was judged on other runs.
    """
    header = model_tasks.stored_header(
        f"{judge_type.group}/{judge_type.NAME}", scope.parts
    )
    # A file has no meta until every pair was judged.
    if (
        header is None
        or "meta" not in header
        or header["meta"]["run_ids"] != labels_lib.run_ids(scope)
    ):
        raise RuntimeError(
            f"{scope} was not judged on its current runs by the "
            f"{judge_type.NAME} judge. Run "
            f"`python -m agentic_dataset_search.judges scope={scope}`."
        )
    settings = header["settings"]
    return judge_type(
        header["model"],
        scope.benchmark,
        candidates_dir=labels_lib.ScopeLabels.from_scope(scope).candidates_dir,
        card=card_lib.JudgeCard.from_config(settings["card"]),
        reasoning=llm.Reasoning(**settings["reasoning"]),
    )


def entries(
    scope: scopes.Scope,
    judge_type: type[judge_lib.Judge],
    pairs: frozenset[ids.PairId],
) -> list[model_tasks.Entry]:
    """Returns the judge's stored requests behind these pairs."""
    stored = model_tasks.load(judge(scope, judge_type), scope.parts)
    return [stored[p.key] for p in sorted(pairs)]


def card(scope: scopes.Scope) -> card_lib.JudgeCard:
    """Returns the card limits the scope was judged with.

    Raises:
        RuntimeError: The scope's judge files used different cards.
    """
    labels = labels_lib.ScopeLabels.from_scope(scope)
    cards = {
        judge(scope, judge_type).card
        for judge_type in judge_lib.JUDGES
        if judge_type.pairs(labels)
    }
    match sorted(cards, key=dataclasses.astuple):
        case [only]:
            return only
        case _:
            raise RuntimeError(
                f"{scope} was judged with different cards: {cards}"
            )
