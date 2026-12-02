"""What a search returns."""

import dataclasses
import time
from typing import Self

from agentic_dataset_search.shared.clients import token_usage


@dataclasses.dataclass(frozen=True)
class Span:
    """A stretch of wall-clock time, in Unix ms."""

    start_ms: int
    end_ms: int

    @classmethod
    def since(cls, start_ms: int) -> Self:
        """Returns the span from start_ms until now."""
        return cls(start_ms, now_ms())

    @property
    def ms(self) -> int:
        """Its length in ms."""
        return self.end_ms - self.start_ms


def now_ms() -> int:
    """Returns the wall clock in Unix ms."""
    return time.time_ns() // 1_000_000


@dataclasses.dataclass(frozen=True)
class ScoredCandidate:
    """A candidate and its search score."""

    candidate_id: str
    score: float


@dataclasses.dataclass(frozen=True)
class SearchOutcome:
    """A search's ranking and the tokens its models read."""

    ranked: list[ScoredCandidate]
    usage: token_usage.Usage
