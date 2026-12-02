"""Loads a task's stored answers and asks the model about the missing items."""

from collections.abc import Callable
import concurrent.futures
import logging

import pydantic
import tenacity

from agentic_dataset_search.shared.clients import llm
from agentic_dataset_search.shared.model_tasks import entry
from agentic_dataset_search.shared.model_tasks import store
from agentic_dataset_search.shared.model_tasks import task as task_lib

logger = logging.getLogger(__name__)

_SAVE_EVERY = 100  # new answers, so a crash loses at most this many
# Attempts at an item with no result or an unparseable answer.
_ATTEMPTS = 3


class UnansweredItemsError(RuntimeError):
    """Some items got no result or an unparseable answer."""


@tenacity.retry(
    retry=tenacity.retry_if_exception_type(UnansweredItemsError),
    stop=tenacity.stop_after_attempt(_ATTEMPTS),
    before_sleep=tenacity.before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def load_or_compute(
    task: task_lib.ModelTask,
    scope: tuple[str, ...],
    items: list,
    meta: dict | None,
    stored_answer: Callable[[pydantic.BaseModel], dict],
) -> list[entry.Entry]:
    """Returns the stored entry per item, asking the model about missing ones.

      items --> in the store? --yes--------------------------+
                     |                                       +--> entries
                     no --> ask the model --> store answer --+
                                 |
                                 failed --> retry, then raise

    - Answers are saved as they arrive, in the form stored_answer gives.
    - The file ends up holding only these items, with meta once every item
      has an entry.
    - A stale file counts as empty.
    """
    try:
        stored = store.load(task, scope)
    except store.StaleOutputsError:
        stored = {}
    keys = [task.key(item) for item in items]
    missing = [item for item, key in zip(items, keys) if key not in stored]
    failed: list[str] = []
    if missing:
        logger.info(
            "%s %s: %d stored, asking about %d",
            task.path_name,
            "/".join(scope),
            len(items) - len(missing),
            len(missing),
        )
        failed = _compute(task, scope, missing, set(keys), stored_answer)
    store.put(task, scope, {}, set(keys), meta if not failed else None)
    if failed:
        raise UnansweredItemsError(
            f"{len(failed)} of {len(missing)} {task.path_name} items "
            "got no result or an unparseable answer, "
            f"e.g. {failed[:3]}. The rest are stored, so rerun to "
            "ask only about these."
        )
    stored = store.load(task, scope)
    return [stored[key] for key in keys]


class MissingOutputsError(RuntimeError):
    """Some items have no stored answer."""


def load_stored(
    task: task_lib.ModelTask, scope: tuple[str, ...], items: list
) -> list[entry.Entry]:
    """Returns the stored entry per item, without asking the model.

    Raises:
        StaleOutputsError: The file holds another version() of the task.
        MissingOutputsError: Some items have no stored entry.
    """
    stored = store.load(task, scope)
    keys = [task.key(item) for item in items]
    missing = [key for key in keys if key not in stored]
    if missing:
        raise MissingOutputsError(
            f"{task.path_name} {'/'.join(scope)} has no answer for "
            f"{len(missing)} of {len(keys)} items, e.g. {missing[:3]}."
        )
    return [stored[key] for key in keys]


def _compute(
    task: task_lib.ModelTask,
    scope: tuple[str, ...],
    items: list,
    keep: set[str],
    stored_answer: Callable[[pydantic.BaseModel], dict],
) -> list[str]:
    """Asks about the items, saving their answers as they arrive.

    Returns:
        The keys with no result or an unparseable answer.
    """
    with concurrent.futures.ProcessPoolExecutor() as pool:
        requests = dict(
            zip(
                (task.key(item) for item in items),
                pool.map(task.request, items),
                strict=True,
            )
        )
    new: dict[str, entry.Entry] = {}
    saved: set[str] = set()
    refused = []
    for key, result in llm.complete(task.model, requests):
        if result.refused:
            refused.append(key)
            new[key] = entry.Refused(result.usage)
        elif result.output is not None:
            new[key] = entry.Answered(
                stored_answer(result.output), result.usage
            )
        if len(new) >= _SAVE_EVERY:
            store.put(task, scope, new, keep, None)
            saved |= new.keys()
            new = {}
    store.put(task, scope, new, keep, None)
    saved |= new.keys()

    if refused:
        logger.warning(
            "%s: the model refused requests for %d items, e.g. %s",
            task.path_name,
            len(refused),
            refused[:3],
        )
    return [key for key in requests if key not in saved]
