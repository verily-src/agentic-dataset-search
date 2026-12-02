"""The preprocessor that writes a short plain-language summary of a dataset."""

import pathlib
from typing import override

import pydantic

from agentic_dataset_search.preprocessing import preprocessor


class CandidateSummary(pydantic.BaseModel):
    """A plain-language summary of the dataset."""

    summary: str = pydantic.Field(description="Two or three sentences.")


TASK_PROMPT = (
    "Summarize this dataset in two or three sentences for someone deciding "
    "whether it holds what they are searching for. Say what its records are "
    "about, which entities, places and periods they cover, and what fields a "
    "record holds. Use the words a searcher would type, and keep names of "
    "places and organizations as written. Describe the dataset itself: do not "
    "mention the card, the sample, or how reliable the metadata is."
)


class MetadataSummarizer(
    preprocessor.CardPreprocessor[CandidateSummary],
    preprocessor.FilePreprocessor[CandidateSummary],
):
    """Writes summary.txt, the summary as plain text."""

    name = "summarize_metadata"
    output_file = "summary.txt"
    task_prompt = TASK_PROMPT
    output_model = CandidateSummary
    source_files = (__file__, *preprocessor.CARD_SOURCE_FILES)

    @override
    def render(
        self, candidate_dir: pathlib.Path, answer: CandidateSummary
    ) -> str:
        return answer.summary
