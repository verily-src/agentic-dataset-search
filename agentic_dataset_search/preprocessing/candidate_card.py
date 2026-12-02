"""The candidate card the preprocessors read, and how much of it they see.

It is the shared card format (benchmarks/card_format.py) under a <dataset>
tag, with Pneuma's datasheet trimmed to the answers a searcher cares about.
"""

from collections.abc import Mapping
import dataclasses
import pathlib
from typing import Any
from typing import Self

from agentic_dataset_search.benchmarks import card_format
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import extract_candidate_text


@dataclasses.dataclass(frozen=True)
class PreprocessingCard:
    """Which benchmark's card it is, and how much of a candidate it shows."""

    benchmark: data_loader.Benchmark
    max_instances_shown: int
    max_fields_per_instance: int
    max_chars_per_value: int
    # The datasheet answers on the card, by their tag in
    # PNEUMA_DATASHEET_QUESTIONS. None for a benchmark without datasheets.
    datasheet_tags: tuple[str, ...] | None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Builds it from a config composed by Hydra or stored in run.json."""
        card = config["preprocessing"]["card"]
        return cls(
            benchmark=config["benchmark"]["name"],
            max_instances_shown=card["max_instances_shown"],
            max_fields_per_instance=card["max_fields_per_instance"],
            max_chars_per_value=card["max_chars_per_value"],
            datasheet_tags=tuple(card["datasheet_tags"])
            if "datasheet_tags" in card
            else None,
        )


# The preprocessors are told who wrote the datasheet and see the questions,
# since they describe the table rather than judge it against a query.
_METADATA = card_format.METADATA | {
    "pneuma": (
        "its datasheet, answers a language model wrote in the role of the "
        "table's creator to questions about its provenance, each tagged by "
        "topic and shown with its question"
    ),
}


def card_guide(card: PreprocessingCard) -> str:
    """Returns a preprocessor's system-prompt guide to reading the card."""
    return card_format.guide(
        root="dataset",
        sections=[
            ("metadata", _METADATA[card.benchmark]),
            ("fields", card_format.FIELDS[card.benchmark]),
            (
                "instances",
                (
                    f"some of {card_format.INSTANCES[card.benchmark]}, a "
                    "random sample"
                ),
            ),
        ],
        benchmark=card.benchmark,
        max_chars_per_value=card.max_chars_per_value,
    )


def read_candidate_card(
    candidate_dir: pathlib.Path, card: PreprocessingCard
) -> str:
    """Returns the tagged card the preprocessors read.

    <dataset>
    <metadata>
    Pneuma: one tag per datasheet answer (<purpose>, <creator>, ...),
            holding its <question> and <answer>
    ACORDAR: <title>, <description>, <author>, <tags>, where non-blank
    </metadata>
    <fields>                       Pneuma columns, ACORDAR RDF properties,
    a                              one per line
    b
    </fields>
    <instances>                    sampled rows or RDF entities, one a line
    a: x | b: y
    </instances>
    </dataset>
    """
    data = extract_candidate_text.read_fields_and_sample(
        candidate_dir, card.max_instances_shown
    )
    sections = [
        card_format.section(
            "metadata", _metadata_lines(candidate_dir, card.datasheet_tags)
        ),
        card_format.section("fields", card_format.field_lines(data.fields)),
        card_format.section(
            "instances",
            card_format.instance_lines(
                data.sample,
                card.max_chars_per_value,
                card.max_fields_per_instance,
            ),
        ),
    ]
    # The tag says dataset, not candidate. See Terminology in the README.
    return "\n".join(["<dataset>", *sections, "</dataset>"])


def _metadata_lines(
    candidate_dir: pathlib.Path, datasheet_tags: tuple[str, ...] | None
) -> list[str]:
    """Returns the metadata.json fields, plus Pneuma's datasheet answers."""
    lines = card_format.metadata_lines(candidate_dir)
    if datasheet_tags is not None:
        entries = {
            e.question.tag: e
            for e in extract_candidate_text.read_datasheet(candidate_dir)
        }
        lines += extract_candidate_text.datasheet_lines(
            [entries[tag] for tag in datasheet_tags]
        )
    return lines
