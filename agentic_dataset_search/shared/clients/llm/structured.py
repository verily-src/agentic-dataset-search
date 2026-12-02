"""The request and result shapes every provider shares."""

import dataclasses
import logging

import pydantic

from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Reasoning:
    """How hard a model reasons on a request."""

    effort: str  # e.g. high. Also sets Gemini's thinking level.
    thinking: str | None  # Claude's thinking mode, e.g. adaptive. Else None.


@dataclasses.dataclass(frozen=True)
class Request[T: pydantic.BaseModel]:
    """One structured-output call."""

    system: str
    user: str
    output: type[T]  # the answer is parsed into this
    max_tokens: int
    reasoning: Reasoning


class UnreadableResponseError(ValueError):
    """A response that lacks what its result needs, such as its usage."""


@dataclasses.dataclass(frozen=True)
class Result[T: pydantic.BaseModel]:
    """A call's outcome."""

    output: T | None  # None when refused or the answer didn't parse
    refused: bool
    usage: token_usage.Usage


def parse[T: pydantic.BaseModel](output: type[T], text: str | None) -> T | None:
    """Returns text parsed into output, or None when absent or invalid."""
    if text is None:
        return None
    try:
        return output.model_validate_json(text)
    except ValueError as e:
        logger.warning(
            "%s answer did not parse: %s. Answer: %.500s",
            output.__name__,
            " ".join(str(e).split()),
            text,
        )
        return None
