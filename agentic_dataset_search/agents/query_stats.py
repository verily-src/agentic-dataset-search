"""A query's usage and timing, for the cost and tool-use tables.

What happened in the query is its transcript (agents/transcript.py).
"""

import collections
from collections.abc import Mapping
import dataclasses
from typing import Any
from typing import Self

from agentic_dataset_search.indexing import search_outcome
from agentic_dataset_search.shared.clients import token_usage


@dataclasses.dataclass(frozen=True)
class ToolCall:
    """One tool a step called."""

    name: str


@dataclasses.dataclass(frozen=True)
class Step:
    """One model request."""

    id: str
    model: str
    tokens: token_usage.Tokens
    tool_calls: tuple[ToolCall, ...]


@dataclasses.dataclass
class QueryStats:
    """A query's steps, usage, and timing.

    Everything but the fields is derived from them.
    """

    # One per model request.
    steps: list[Step] = dataclasses.field(default_factory=list, init=False)
    # The requests the harness made outside its log.
    background_usage: token_usage.Usage = dataclasses.field(
        default_factory=token_usage.Usage.empty, init=False
    )
    # The tokens the index models read for the query's searches.
    index_usage: token_usage.Usage = dataclasses.field(
        default_factory=token_usage.Usage.empty, init=False
    )
    # When each search ran.
    searches: list[search_outcome.Span] = dataclasses.field(
        default_factory=list, init=False
    )
    # The session's wall clock.
    latency_ms: int = dataclasses.field(default=0, init=False)

    def add_step(
        self,
        id: str,
        model: str,
        tokens: token_usage.Tokens,
        tool_names: list[str],
    ) -> None:
        """Records one model request and the tools it called."""
        self.steps.append(
            Step(
                id, model, tokens, tuple(ToolCall(name) for name in tool_names)
            )
        )

    def add_index_search(
        self,
        usage: token_usage.Usage,
        span: search_outcome.Span,
    ) -> None:
        """Records one index search's usage and when it ran."""
        self.index_usage += usage
        self.searches.append(span)

    @property
    def searching_ms(self) -> int:
        """How long at least one of the query's searches was running."""
        covered = 0
        end = None
        for span in sorted(self.searches, key=lambda s: s.start_ms):
            start = span.start_ms if end is None else max(span.start_ms, end)
            if span.end_ms > start:
                covered += span.end_ms - start
            end = span.end_ms if end is None else max(end, span.end_ms)
        return covered

    def finish(
        self,
        duration_ms: int,
        session_tokens: Mapping[str, token_usage.Tokens],
    ) -> None:
        """Records the session's latency and its background usage.

        Args:
            duration_ms: The session's wall clock.
            session_tokens: The harness's own per-model count for the
                session's model requests. What the steps miss is background
                usage.
        """
        self.latency_ms = duration_ms
        self.background_usage = token_usage.remainder(
            session_tokens, self.step_usage
        )

    @property
    def step_usage(self) -> token_usage.Usage:
        """The usage of the requests in the session's log."""
        return token_usage.Usage.sum(
            token_usage.Usage.of(s.model, s.tokens) for s in self.steps
        )

    @property
    def usage(self) -> token_usage.Usage:
        """The query's total usage."""
        return self.step_usage + self.background_usage + self.index_usage

    @property
    def num_steps(self) -> int:
        """How many model requests the query made."""
        return len(self.steps)

    @property
    def tool_call_counts(self) -> dict[str, int]:
        """How many times the query called each tool."""
        return dict(
            collections.Counter(
                c.name for s in self.steps for c in s.tool_calls
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Returns the stats as JSON."""
        return {
            "steps": [dataclasses.asdict(s) for s in self.steps],
            "background_usage": self.background_usage.to_dict(),
            "index_usage": self.index_usage.to_dict(),
            "searches": [[s.start_ms, s.end_ms] for s in self.searches],
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Returns the stats from their JSON, as to_dict writes it."""
        stats = cls()
        stats.steps = [
            Step(
                s["id"],
                s["model"],
                token_usage.Tokens.from_dict(s["tokens"]),
                tuple(ToolCall(**c) for c in s["tool_calls"]),
            )
            for s in d["steps"]
        ]
        stats.background_usage = token_usage.Usage.from_dict(
            d["background_usage"]
        )
        stats.index_usage = token_usage.Usage.from_dict(d["index_usage"])
        stats.searches = [search_outcome.Span(*s) for s in d["searches"]]
        stats.latency_ms = d["latency_ms"]
        return stats
