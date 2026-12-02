"""The records the assessment passes around.

    Item (pair + Stratum) --draw--> SampledItem --answer sheets--> GradedItem
                                        |
                                        +--> AssessmentSample (stored once)

Kinds of item:

  flagged  a judge verdict a lower bound rests on, whose confirmation the
           report measures
  filler   a verdict where the judge agreed with the benchmark, mixed in so
           an item is not always a changed label. It enters no label-error
           rate, only the test of whether the judge errs equally on every
           system
  control  an ACORDAR keyword label of known relevance, to compare the
           assessors with the benchmark's annotators
"""

import dataclasses
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import Self

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.judges import ids

Kind = Literal["flagged", "filler", "control"]
# Who returned the pair: an agent configuration, a system without an agent
# (hybrid_rerank or a published baseline), both, or neither.
Returner = Literal["agent", "non_agent", "both", "neither"]
Control = Literal["acordar_grade_0", "acordar_grade_1", "acordar_grade_2"]
# One judge's verdicts on one scope: <scope>/<audit>.
ScopeAudit = str
# 1..N, the order the app shows items in, and the answer sheets' item column.
ItemNumber = int


class ScopedQuery(NamedTuple):
    """A query with its scope, since query ids repeat between scopes."""

    scope: str
    query_id: ids.QueryId


class ScopedPair(NamedTuple):
    """A (query, candidate) pair with its scope."""

    scope: str
    query_id: ids.QueryId
    candidate_id: ids.CandidateId


@dataclasses.dataclass(frozen=True)
class Stratum:
    """The population a pair is drawn from."""

    kind: Kind
    # One judge's verdicts on one scope, or a control role's labels.
    population: ScopeAudit | Control
    returner: Returner | None  # flagged and filler only

    @property
    def label(self) -> str:
        """e.g. flagged acordar/keyword/missing [agent]."""
        return f"{self.kind} {self.population}" + (
            f" [{self.returner}]" if self.returner else ""
        )


@dataclasses.dataclass(frozen=True)
class Item:
    """One (query, candidate) pair and what we know about it.

    Each pair is in one stratum: flags, filler, and controls never share a
    pair.
    """

    scope: str  # e.g. acordar/keyword, pneuma/fetaqa/bc2
    query_id: ids.QueryId
    candidate_id: ids.CandidateId
    stratum: Stratum
    judge_grade: int | None  # None for controls

    @property
    def benchmark(self) -> data_loader.Benchmark:
        """The scope's benchmark, e.g. acordar."""
        return data_loader.parse_benchmark(self.scope.split("/")[0])

    @property
    def collection(self) -> str | None:
        """The scope's Pneuma collection, None for ACORDAR."""
        parts = self.scope.split("/")
        return parts[1] if len(parts) == 3 else None

    @property
    def pair(self) -> ScopedPair:
        """The pair with its scope."""
        return ScopedPair(self.scope, self.query_id, self.candidate_id)

    @property
    def query(self) -> ScopedQuery:
        """The query with its scope."""
        return ScopedQuery(self.scope, self.query_id)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Self:
        """Reads an item back from its dataclasses.asdict form."""
        return cls(
            scope=d["scope"],
            query_id=d["query_id"],
            candidate_id=d["candidate_id"],
            stratum=Stratum(**d["stratum"]),
            judge_grade=d["judge_grade"],
        )


@dataclasses.dataclass(frozen=True)
class SampledItem:
    """An Item drawn for grading, with its number."""

    number: ItemNumber
    overlap: bool  # the second assessor grades it too
    # The inverse of the item's chance of being drawn from its stratum.
    draw_weight: float
    item: Item


@dataclasses.dataclass(frozen=True)
class Assessors:
    """Who grades the sample."""

    main: str  # grades every item, and the report uses these grades
    overlap: str  # grades the overlap items, only to measure agreement


@dataclasses.dataclass(frozen=True)
class AssessmentSample:
    """The sampled items, who grades them, and the pools they came from."""

    assessors: Assessors
    items: list[SampledItem]
    # Each stratum's eligible pairs at draw time, by Stratum.label.
    pool_sizes: dict[str, int]

    def pool_size(self, stratum: Stratum) -> int:
        """Returns how many eligible pairs the stratum's draw came from."""
        return self.pool_sizes[stratum.label]

    def items_for(self, assessor: str) -> list[SampledItem]:
        """Returns the assessor's items.

        Every item for the main assessor, the overlap for the other.
        """
        if assessor == self.assessors.main:
            return self.items
        if assessor == self.assessors.overlap:
            return [s for s in self.items if s.overlap]
        raise ValueError(
            f"{assessor!r} is not an assessor: {self.assessors.main} or "
            f"{self.assessors.overlap}"
        )

    def to_json(self) -> dict[str, Any]:
        """Returns the sample as JSON-ready dicts."""
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Self:
        """Reads a sample back from its to_json form."""
        items = [
            SampledItem(
                s["number"],
                s["overlap"],
                s["draw_weight"],
                Item.from_json(s["item"]),
            )
            for s in d["items"]
        ]
        return cls(Assessors(**d["assessors"]), items, d["pool_sizes"])


@dataclasses.dataclass(frozen=True)
class GradedItem:
    """A SampledItem joined with the answer sheets."""

    sampled: SampledItem
    main_grade: int | None  # None until the main assessor grades it
    # None outside the overlap or until the second assessor grades it.
    overlap_grade: int | None

    @property
    def item(self) -> Item:
        """The sampled item."""
        return self.sampled.item
