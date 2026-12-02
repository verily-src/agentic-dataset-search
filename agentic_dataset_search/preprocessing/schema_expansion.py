"""The preprocessor that expands a table's abbreviated column names."""

import json
import pathlib
from typing import override

import pydantic

from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.preprocessing import preprocessor
from agentic_dataset_search.shared.clients import llm

# About 21 output tokens/column were measured. The per-column budget leaves
# headroom for verbose expansions, and the base budget leaves room for thinking.
_TOKENS_PER_COLUMN = 120
_BASE_TOKENS = 16384


class ColumnExpansion(pydantic.BaseModel):
    """One column's name and its expanded form."""

    original: str = pydantic.Field(description="The original column name.")
    expanded: str = pydantic.Field(
        description=(
            "Its expanded form, one to five words. The original name itself "
            "if it is already clear."
        )
    )


class SchemaExpansion(pydantic.BaseModel):
    """The expanded form of each distinct column name."""

    columns: list[ColumnExpansion] = pydantic.Field(
        description="One entry for each distinct column name."
    )


TASK_PROMPT = (
    "Expand any abbreviated or shortened column names in <fields> into their "
    "full, descriptive forms, using the rest of the card to tell what the "
    "table is about. Several columns may share a name. Give such a group one "
    "expansion that fits all of them."
)


class SchemaExpander(
    preprocessor.CardPreprocessor[SchemaExpansion],
    preprocessor.FilePreprocessor[SchemaExpansion],
):
    """Writes schema_expanded.json, each column's expanded name."""

    name = "schema_expansion"
    source_files = (__file__, *preprocessor.CARD_SOURCE_FILES)
    output_file = "schema_expanded.json"
    task_prompt = TASK_PROMPT
    output_model = SchemaExpansion

    @override
    def request(self, item: pathlib.Path) -> llm.Request[SchemaExpansion]:
        columns = _columns(item)
        card = candidate_card.read_candidate_card(item, self.card)
        return llm.Request(
            self.system_prompt(),
            card,
            SchemaExpansion,
            max_tokens=_BASE_TOKENS + _TOKENS_PER_COLUMN * len(columns),
            reasoning=self.reasoning,
        )

    @override
    def render(
        self, candidate_dir: pathlib.Path, answer: SchemaExpansion
    ) -> str:
        """Returns each column's expanded name, or its own where none came.

        Columns that share a name get the first expansion the model gave.
        """
        answered: dict[str, str] = {}
        for c in answer.columns:
            answered.setdefault(c.original.strip(), c.expanded.strip())
        return json.dumps(
            {
                name: answered.get(name.strip()) or name
                for name in _columns(candidate_dir)
            },
            indent=2,
        )


def _columns(candidate_dir: pathlib.Path) -> list[str]:
    return [
        name
        for name in extract_candidate_text.read_csv_header(
            candidate_dir / extract_candidate_text.TABLE_FILE
        )
        if name
    ]
