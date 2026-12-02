"""The card format the judges and the preprocessors show a candidate in.

Both cards share one notation, so a model reads a candidate the same way
everywhere:

  <metadata>   <key>value</key> lines from metadata.json, then each card's
               own datasheet lines for Pneuma
  <fields>     CSV columns or RDF properties, one per line
  <instances>  rows or RDF entities, one `field: value | field: value` each

An empty section is still shown, so what a candidate lacks is explicit.
"""

import pathlib

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import extract_candidate_text

# What each section holds, per benchmark, for the guides.
METADATA: dict[data_loader.Benchmark, str] = {
    "acordar": "its title, description, author, and tags, where given",
    "pneuma": (
        "its datasheet, answers to questions about the candidate's provenance, "
        "each tagged by topic"
    ),
}
FIELDS: dict[data_loader.Benchmark, str] = {
    "acordar": "its RDF property names",
    "pneuma": "its column names",
}
INSTANCES: dict[data_loader.Benchmark, str] = {
    "acordar": "its RDF subjects, each with its properties",
    "pneuma": "its rows",
}


def section(tag: str, lines: list[str]) -> str:
    """Returns the lines inside <tag>, or <tag></tag> when there are none."""
    if not lines:
        return f"<{tag}></{tag}>"
    return f"<{tag}>\n" + "\n".join(lines) + f"\n</{tag}>"


def field_lines(fields: list[str]) -> list[str]:
    """Returns the fields, blank names dropped."""
    return [field for field in fields if field.strip()]


def instance_lines(
    instances: list[extract_candidate_text.Instance],
    max_chars_per_value: int,
    max_fields_per_instance: int,
) -> list[str]:
    """Returns one line per instance."""
    return [
        instance.sampled_line(max_chars_per_value, max_fields_per_instance)
        for instance in instances
    ]


def metadata_lines(candidate_dir: pathlib.Path) -> list[str]:
    """Returns the metadata.json fields as <key>value</key> lines."""
    return extract_candidate_text.tagged_lines(
        extract_candidate_text.read_metadata(candidate_dir)
    )


def guide(
    *,
    root: str,
    sections: list[tuple[str, str]],
    benchmark: data_loader.Benchmark,
    max_chars_per_value: int,
) -> str:
    """Returns how to read the card, for a system prompt.

    Args:
        root: What the prompt calls the card's subject: candidate or dataset.
        sections: Each section's tag and what it holds, in card order.
        benchmark: Only ACORDAR's RDF lines carry a subject.
        max_chars_per_value: The length a value is cut at.
    """
    bullets = "\n".join(f"- <{tag}>: {held}." for tag, held in sections)
    subject = (
        " An RDF subject's line starts with `subject:`."
        if benchmark == "acordar"
        else ""
    )
    return (
        f"The {root} is shown as a card with these sections:\n{bullets}\n"
        "Each instance is one line of `field: value | field: value`. A value "
        f"longer than {max_chars_per_value} characters is cut and ends with "
        f"an ellipsis.{subject} A line ending in `+N more fields` has fields "
        "not shown."
    )
