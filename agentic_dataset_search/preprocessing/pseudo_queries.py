"""The preprocessor that writes queries a user might type to find a dataset."""

import json
import pathlib
from typing import Annotated
from typing import override

import pydantic

from agentic_dataset_search.preprocessing import preprocessor


class PseudoQueries(pydantic.BaseModel):
    """Search queries a user might type to find the dataset."""

    # Claude's structured outputs cannot enforce the length, so the answer
    # keeps the first 5 when the model writes more.
    queries: Annotated[
        list[str], pydantic.BeforeValidator(lambda queries: queries[:5])
    ] = pydantic.Field(
        min_length=5,
        max_length=5,
        description="Exactly 5 search queries, one of each shape, in order.",
    )


TASK_PROMPT = """\
Write 5 search queries a user might type into a dataset search engine to find
this dataset, one of each shape:
1. a short keyword query of two or three words naming the subject and/or
   topic
2. a keyword query of four to six words adding a place, period, or population
3. a question asking whether a dataset like this exists
4. a question that a single record answers, naming a value in the data and
   asking for another field's value in that record
5. a question about the dataset itself, such as its purpose, who made it, what
   one record is, how many records it has, or the period it covers
Use the words a searcher would know, not the dataset's own labels, and vary
the subject's wording across the five.

<examples>
For a made-up dataset of lighthouses with the fields Name, Coast, Year built
and Height m:
1. Lighthouses
2. Baltic coast lighthouses by year built
3. Is there a dataset listing lighthouses with their heights?
4. What year was the Varja lighthouse built?
5. Which dataset was compiled by a maritime authority with one record per
   lighthouse?
</examples>"""


class PseudoQueryGenerator(
    preprocessor.CardPreprocessor[PseudoQueries],
    preprocessor.FilePreprocessor[PseudoQueries],
):
    """Writes pseudo_queries.json, a JSON list of the queries."""

    name = "pseudo_queries"
    output_file = "pseudo_queries.json"
    task_prompt = TASK_PROMPT
    output_model = PseudoQueries
    source_files = (__file__, *preprocessor.CARD_SOURCE_FILES)

    @override
    def render(self, candidate_dir: pathlib.Path, answer: PseudoQueries) -> str:
        return json.dumps(answer.queries, indent=2)
