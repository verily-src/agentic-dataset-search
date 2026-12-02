"""The card the relevance judge reads for one (query, candidate) pair.

Built only from the benchmark's own files, in the shared card format
(benchmarks/card_format.py):

  <candidate id="...">
    metadata         metadata.json fields, or the Pneuma datasheet answers in
                     datasheet_tags plus the one the query was written from
    fields           CSV columns or RDF properties
    matching_fields  fields sharing a word stem with the query
    instances        a match count, then up to max_instances_shown rows or
                     RDF entities: best matches first, then a random sample
  </candidate>
"""

from collections.abc import Mapping
import dataclasses
import pathlib
import re
from typing import Any
from typing import Self

from agentic_dataset_search.benchmarks import card_format
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import extract_candidate_text


@dataclasses.dataclass(frozen=True)
class JudgeCard:
    """How much of a candidate the judge's card shows, at most."""

    max_instances_shown: int
    max_fields_per_instance: int
    max_chars_per_value: int
    # The Pneuma datasheet answers on every card, by their tag in
    # PNEUMA_DATASHEET_QUESTIONS. None shows all of them.
    datasheet_tags: tuple[str, ...] | None

    @classmethod
    def from_config(cls, card: Mapping[str, Any]) -> Self:
        """Builds it from configs/judge.yaml's or a stored file's settings."""
        tags = card["datasheet_tags"]
        return cls(
            max_instances_shown=card["max_instances_shown"],
            max_fields_per_instance=card["max_fields_per_instance"],
            max_chars_per_value=card["max_chars_per_value"],
            datasheet_tags=None if tags is None else tuple(tags),
        )


_METADATA = card_format.METADATA | {
    "pneuma": (
        "part of its datasheet, answers to questions about the candidate's "
        "provenance, each tagged by topic"
    ),
}

_NOT_EVERYTHING = (
    "The card gives you a sense of what the candidate holds. It does not "
    "show everything, so the candidate may hold more than you see here."
)


def card_guide(benchmark: data_loader.Benchmark, card: JudgeCard) -> str:
    """Returns the judge's system-prompt guide to reading the card."""
    guide = card_format.guide(
        root="candidate",
        sections=[
            ("metadata", _METADATA[benchmark]),
            ("fields", card_format.FIELDS[benchmark]),
            (
                "matching_fields",
                "the fields that share a word stem with the query",
            ),
            (
                "instances",
                (
                    f"some of {card_format.INSTANCES[benchmark]}. Those that "
                    "share a word stem with the query come first, with a cut "
                    "value shown around its match, then a random sample of "
                    "the others. The first line says how many match. "
                    "Matching misses synonyms, so no match is not evidence "
                    "against relevance"
                ),
            ),
        ],
        benchmark=benchmark,
        max_chars_per_value=card.max_chars_per_value,
    )
    return f"{guide}\n{_NOT_EVERYTHING}"


_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _field_stems(field: str) -> set[str]:
    """Returns a field name's stems, split on camelCase first."""
    return {
        word.stem
        for word in extract_candidate_text.stemmed_words(
            _CAMEL_RE.sub(" ", field)
        )
    }


def _metadata_lines(
    candidate_dir: pathlib.Path, card: JudgeCard, datasheet_tag: str | None
) -> list[str]:
    """Returns the metadata.json fields and, for Pneuma, datasheet answers.

    The answer named by datasheet_tag sits in its place among the others, so
    nothing marks it out.
    """
    lines = card_format.metadata_lines(candidate_dir)
    if (candidate_dir / "context.jsonl").exists():
        shown = (
            None
            if card.datasheet_tags is None
            else {*card.datasheet_tags, datasheet_tag}
        )
        # Tags only, without the questions, to keep the card short.
        lines += extract_candidate_text.tagged_lines(
            {
                e.question.tag: e.answer
                for e in extract_candidate_text.read_datasheet(candidate_dir)
                if shown is None or e.question.tag in shown
            }
        )
    return lines


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _instance_lines(
    data: extract_candidate_text.FieldsMatchesAndSample, card: JudgeCard
) -> list[str]:
    """Returns the instances section: matches, then a random sample."""
    matching, sample = data.matching, data.sample
    instances = matching.instances + sample
    if not instances:
        return []
    if not matching.instances:
        summary = "None match the query. These are a random sample."
    elif not sample:
        summary = (
            f"{_count(matching.total, 'matches', 'match')} the query. "
            f"These are {_count(len(matching.instances), 'match', 'matches')}."
        )
    else:
        shown = len(matching.instances)
        summary = (
            f"{_count(matching.total, 'matches', 'match')} the query. "
            f"The first {shown} below "
            f"{'is the match' if shown == 1 else 'are the matches'}, the "
            f"other {_count(len(sample), 'is', 'are')} a random sample."
        )
    return [summary] + card_format.instance_lines(
        instances, card.max_chars_per_value, card.max_fields_per_instance
    )


def read_candidate_card(
    candidates_dir: pathlib.Path,
    candidate_id: str,
    query_text: str,
    card: JudgeCard,
    datasheet_tag: str | None,
) -> str:
    """Returns the card for the candidate at candidates_dir / candidate_id.

    datasheet_tag names the datasheet answer the query was written from, or
    None. The card shows that answer beside its own.
    """
    candidate_dir = candidates_dir / candidate_id
    if not candidate_dir.is_dir():
        raise FileNotFoundError(
            f"No candidate dir {candidate_dir}, so the judge would grade an "
            "empty card."
        )
    data = extract_candidate_text.read_fields_matches_and_sample(
        candidate_dir,
        query_text,
        card.max_instances_shown,
        card.max_chars_per_value,
    )
    fields = card_format.field_lines(data.fields)
    query_stems = {
        word.stem for word in extract_candidate_text.stemmed_words(query_text)
    }
    overlaps = {
        field: len(query_stems & _field_stems(field)) for field in fields
    }
    matching_fields = sorted(
        (field for field in fields if overlaps[field]),
        key=lambda field: -overlaps[field],
    )

    sections = [
        card_format.section(
            "metadata", _metadata_lines(candidate_dir, card, datasheet_tag)
        ),
        card_format.section("fields", fields),
        card_format.section("matching_fields", matching_fields),
        card_format.section("instances", _instance_lines(data, card)),
    ]
    return "\n".join(
        [f'<candidate id="{candidate_id}">', *sections, "</candidate>"]
    )
