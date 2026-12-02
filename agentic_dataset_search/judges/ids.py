"""The ids and records the judges pass around."""

import dataclasses
from typing import Self

# 1040 (ACORDAR keyword), 1040_q0 (ACORDAR question), fetaqa_148 (Pneuma)
QueryId = str
# 76707 (an ACORDAR dataset), table_5789 (a Pneuma table)
CandidateId = str
# How a judge's file keys a pair: "<query id>::<candidate id>"
PairKey = str


@dataclasses.dataclass(frozen=True, order=True)
class PairId:
    """One (query, candidate) pair."""

    query_id: QueryId
    candidate_id: CandidateId

    @property
    def key(self) -> PairKey:
        """The pair's key in a judge's file."""
        return f"{self.query_id}::{self.candidate_id}"

    @classmethod
    def from_key(cls, key: PairKey) -> Self:
        """Parses a key back into its pair."""
        query_id, candidate_id = key.split("::", 1)
        return cls(query_id, candidate_id)


@dataclasses.dataclass(frozen=True)
class Pair:
    """A pair to judge, with what the request needs."""

    id: PairId
    query_text: str
    # The datasheet answer the query was written from, which the card then
    # shows. None for a query not written from one.
    datasheet_tag: str | None


@dataclasses.dataclass(frozen=True)
class Grades:
    """A grade per pair: benchmark labels, adjusted labels, or judge grades."""

    by_pair: dict[PairId, int]
    # Pairs a judge refused. The store keeps them with refused: true and no
    # grade, rates leave them out, and tables count them. Empty for labels.
    refused: frozenset[PairId] = frozenset()

    @property
    def pairs(self) -> frozenset[PairId]:
        """The graded pairs."""
        return frozenset(self.by_pair)

    def restricted(self, pairs: frozenset[PairId]) -> Self:
        """Returns the grades and refusals on these pairs only."""
        return type(self)(
            {p: g for p, g in self.by_pair.items() if p in pairs},
            self.refused & pairs,
        )

    def by_query(self) -> dict[QueryId, dict[CandidateId, int]]:
        """Returns the grades grouped by query, the shape ir_measures reads."""
        grouped: dict[QueryId, dict[CandidateId, int]] = {}
        for pair, grade in self.by_pair.items():
            grouped.setdefault(pair.query_id, {})[pair.candidate_id] = grade
        return grouped
