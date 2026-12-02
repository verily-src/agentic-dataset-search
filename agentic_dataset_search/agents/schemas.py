"""The JSON schema of the answer an agent submits."""

from typing import Literal

import pydantic

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import relevance

_CANDIDATE_ID_FORMAT = "the leaf directory name, not the full path"


def prediction_schema(
    result_count: int, benchmark: data_loader.Benchmark
) -> dict:
    """Returns the JSON schema of the agent's answer on a benchmark.

    The agent grades every candidate it opened in the benchmark's grades,
    reasons about the order of those it ranks, then ranks result_count of
    them.
    """
    definition = relevance.RELEVANCE[benchmark]

    class Assessment(pydantic.BaseModel):
        """Your judgment of one candidate you opened."""

        model_config = pydantic.ConfigDict(extra="forbid")

        candidate_id: str = pydantic.Field(
            description=f"The candidate ID ({_CANDIDATE_ID_FORMAT})."
        )
        judgment: Literal[definition.grades] = pydantic.Field(  # ty: ignore[invalid-type-form] the benchmark's grades, known at runtime
            description=definition.definition
        )
        evidence: str = pydantic.Field(
            description=(
                "Which of the query's concepts its records hold and which "
                "they lack, where you saw that, and how it sets the grade."
            )
        )

    class Prediction(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="forbid")

        # A list, not a set: OpenAI's structured outputs reject uniqueItems.
        # ranking_feedback rejects a candidate assessed twice.
        assessments: list[Assessment] = pydantic.Field(
            description=(
                "Every candidate you graded "
                + " or ".join(definition.grades[1:])
                + ", and every candidate you gave a deeper read, whatever "
                "its grade, each once, in any order."
            )
        )
        ordering_reasoning: str = pydantic.Field(
            description=(
                "Which ranked candidates go above which, and why. Higher "
                "grades first. Within a grade, candidates whose records hold "
                "more of the query's concepts go above those holding fewer, "
                "and more matching rows above fewer when the kind of "
                "candidate is also the same."
            )
        )
        ranked_candidates: list[str] = pydantic.Field(
            min_length=1,
            max_length=result_count,
            description=(
                f"The {result_count} candidates you judge most relevant "
                f"(candidate IDs, {_CANDIDATE_ID_FORMAT}), most relevant "
                "first. Each must have an assessment."
            ),
        )

    return Prediction.model_json_schema()
