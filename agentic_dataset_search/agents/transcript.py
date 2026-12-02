"""A query's transcript, in one schema for every harness.

Each line of the stored JSONL is one event:

  system       our system prompt
  user         the query, or the harness's follow-up when a ranking is
               missing or invalid
  assistant    the model's text
  thinking     the model's thinking or reasoning summary
  tool_call    a tool call with its full input and the tools it uses
  tool_result  the call's result, in full for an index search, else redacted
               (see redact)
  budget       how much of the query's budget was left when the harness said so
  omitted      where the model saw the harness's own content, such as its
               prompts and context, which is left out
  notice       how to read the transcript

- Each harness builds these from its vendor's session log, copying only the
  fields named here. The log's other content (the vendor's prompts and tool
  definitions, account context, signatures) never reaches a transcript.
- Each harness lists what it leaves out in an Exclusions, one Omit or Skip
  per kind with its reason.
"""

import dataclasses
import enum
import json
from typing import Any
from typing import ClassVar

from agentic_dataset_search.agents import index_server

# The most of a redacted result's first line a transcript keeps.
SNIPPET_CHARS = 160


class RedactionReason(enum.StrEnum):
    """Why a tool result is redacted."""

    # A tool result other than an index search, which can hold corpus content.
    TOOL_OUTPUT = "tool_output"


@dataclasses.dataclass(frozen=True)
class System:
    """Our system prompt."""

    role: ClassVar[str] = "system"
    text: str


@dataclasses.dataclass(frozen=True)
class User:
    """The query, or the harness's follow-up."""

    role: ClassVar[str] = "user"
    text: str


@dataclasses.dataclass(frozen=True)
class Assistant:
    """The model's text."""

    role: ClassVar[str] = "assistant"
    text: str


@dataclasses.dataclass(frozen=True)
class Thinking:
    """The model's thinking or reasoning summary."""

    role: ClassVar[str] = "thinking"
    text: str


@dataclasses.dataclass(frozen=True)
class ToolCall:
    """A tool call with its full input."""

    role: ClassVar[str] = "tool_call"
    id: str
    name: str
    input: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ToolResult:
    """A tool call's result in full."""

    role: ClassVar[str] = "tool_result"
    tool_call_id: str
    text: str


@dataclasses.dataclass(frozen=True)
class RedactedToolResult:
    """A tool call's result, cut to its size and first line."""

    role: ClassVar[str] = "tool_result"
    tool_call_id: str
    chars: int
    snippet: str  # the first line
    reason: RedactionReason


@dataclasses.dataclass(frozen=True)
class Budget:
    """How much of the query's budget was left when the harness said so."""

    role: ClassVar[str] = "budget"
    remaining: float
    unit: str  # usd | tokens


@dataclasses.dataclass(frozen=True)
class Omitted:
    """Where the model saw the harness's own content, which is left out."""

    role: ClassVar[str] = "omitted"
    kind: str  # the vendor's name for what is left out
    reason: str


@dataclasses.dataclass(frozen=True)
class Notice:
    """How to read the transcript."""

    role: ClassVar[str] = "notice"
    text: str


Event = (
    System
    | User
    | Assistant
    | Thinking
    | ToolCall
    | ToolResult
    | RedactedToolResult
    | Budget
    | Omitted
    | Notice
)


@dataclasses.dataclass(frozen=True)
class Omit:
    """The model saw content the transcript doesn't show.

    An omitted event marks where.
    """

    kind: str
    reason: str


@dataclasses.dataclass(frozen=True)
class Skip:
    """The model didn't see it, or it repeats an event the transcript shows.

    Dropped.
    """

    kind: str
    reason: str


class Exclusions:
    """The kinds of log content a harness's translator leaves out, and why."""

    def __init__(self, harness: str, *rules: Omit | Skip) -> None:
        """Initializes the exclusions with one Omit or Skip per kind."""
        self._harness = harness
        self._rules = {rule.kind: rule for rule in rules}
        if len(self._rules) != len(rules):
            raise ValueError(f"{harness} exclusions list a kind more than once")

    def events(self, kind: str) -> list[Event]:
        """Returns an omitted event for an Omit, none for a Skip.

        Raises for a kind that isn't listed.
        """
        if kind not in self._rules:
            raise ValueError(
                f"{self._harness} log content {kind!r} is neither translated "
                "nor excluded"
            )
        rule = self._rules[kind]
        return [Omitted(kind, rule.reason)] if isinstance(rule, Omit) else []


def redact(events: list[Event]) -> list[Event]:
    """Redacts every tool result except an index search's.

    - An index search's result is our ids and scores.
    - Any other result can hold corpus content (table rows, RDF triples,
      dataset metadata) under the benchmarks' mixed third-party licenses, so
      it is cut to its size and first line. A CSV's first line is its header.
    """
    names = {e.id: e.name for e in events if isinstance(e, ToolCall)}
    return [
        _redact(e)
        if isinstance(e, ToolResult)
        and names[e.tool_call_id] != index_server.SEARCH_TOOL
        else e
        for e in events
    ]


def _redact(result: ToolResult) -> RedactedToolResult:
    # splitlines, since some corpus files end lines with a bare carriage return.
    first_line = next(
        (line for line in result.text.splitlines() if line.strip()), ""
    )
    return RedactedToolResult(
        result.tool_call_id,
        len(result.text),
        first_line[:SNIPPET_CHARS],
        RedactionReason.TOOL_OUTPUT,
    )


def to_jsonl(events: list[Event]) -> str:
    """Returns the events as JSONL, one event per line with its role."""
    return "".join(
        json.dumps({"role": e.role, **dataclasses.asdict(e)}) + "\n"
        for e in events
    )
