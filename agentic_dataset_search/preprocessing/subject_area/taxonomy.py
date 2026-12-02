"""The OpenAlex subfield taxonomy, read from the committed snapshot.

OpenAlex data is CC0, so the snapshot is committed and everyone classifies
with the same one.
"""

import dataclasses
import functools
import itertools
import json
import pathlib
import re

TAXONOMY_PATH = pathlib.Path(__file__).parent / "openalex_taxonomy.json"
FETCH_COMMAND = (
    "python -m agentic_dataset_search.preprocessing.subject_area.fetch_taxonomy"
)


@dataclasses.dataclass(frozen=True)
class Subfield:
    """One OpenAlex subfield, with the field and domain it sits under."""

    name: str
    description: str
    field: str
    domain: str

    @property
    def path(self) -> str:
        """The subfield's folder path, <field slug>/<subfield slug>."""
        return f"{slugify(self.field)}/{slugify(self.name)}"


def slugify(name: str) -> str:
    """Returns the name lowercased, with other characters as underscores."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@functools.cache
def load_subfields() -> dict[str, Subfield]:
    """Returns the OpenAlex subfields keyed by folder path."""
    if not TAXONOMY_PATH.exists():
        raise FileNotFoundError(
            f"No OpenAlex taxonomy at {TAXONOMY_PATH}. Fetch it with "
            f"{FETCH_COMMAND}."
        )
    entries = json.loads(TAXONOMY_PATH.read_text())["subfields"]
    subfields = {}
    for e in entries:
        subfield = Subfield(
            e["name"], e["description"], e["field"]["name"], e["domain"]["name"]
        )
        if subfield.path in subfields:
            raise ValueError(f"Duplicate taxonomy path: {subfield.path}")
        subfields[subfield.path] = subfield
    return subfields


def render_prompt_listing() -> str:
    """Returns the taxonomy as prompt text, grouped by field."""
    blocks = []
    for field, group in itertools.groupby(
        load_subfields().values(), key=lambda s: s.field
    ):
        lines = [f'<field name="{field}">']
        lines += [
            f'<subfield path="{s.path}">{s.description}</subfield>'
            for s in group
        ]
        lines.append("</field>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
