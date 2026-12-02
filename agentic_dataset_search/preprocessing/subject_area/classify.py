"""The preprocessor that classifies a candidate into one OpenAlex subfield."""

import json
import pathlib
from typing import Annotated
from typing import override

import pydantic

from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.preprocessing import preprocessor
from agentic_dataset_search.preprocessing.subject_area import taxonomy


def _known_path(path: str) -> str:
    if path not in taxonomy.load_subfields():
        raise ValueError(f"{path!r} is not a taxonomy path")
    return path


class SubfieldClassification(pydantic.BaseModel):
    """The dataset's subfield in the taxonomy."""

    subfield: Annotated[
        str,
        pydantic.AfterValidator(_known_path),
        pydantic.WithJsonSchema(
            {
                "description": (
                    "The path of the chosen subfield, copied exactly."
                ),
                "enum": list(taxonomy.load_subfields()),
                "type": "string",
            }
        ),
    ]


TASK_PROMPT = (
    "Classify the dataset into the single best-fitting subfield, based on its "
    "subject matter.\n"
    "\n"
    "<taxonomy>\n"
    f"{taxonomy.render_prompt_listing()}\n"
    "</taxonomy>"
)


class SubjectAreaClassifier(
    preprocessor.CardPreprocessor[SubfieldClassification],
    preprocessor.FilePreprocessor[SubfieldClassification],
):
    """Writes subject_area.json, the subfield with its field and domain."""

    name = "subject_area"
    output_file = extract_candidate_text.SUBJECT_AREA_FILE
    source_files = (
        __file__,
        taxonomy.__file__,
        taxonomy.TAXONOMY_PATH,
        *preprocessor.CARD_SOURCE_FILES,
    )
    task_prompt = TASK_PROMPT
    output_model = SubfieldClassification

    @override
    def render(
        self, candidate_dir: pathlib.Path, answer: SubfieldClassification
    ) -> str:
        subfield = taxonomy.load_subfields()[answer.subfield]
        return json.dumps(
            {
                "domain": subfield.domain,
                "field": subfield.field,
                "subfield": subfield.name,
            }
        )
