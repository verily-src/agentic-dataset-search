"""How a judge's quotes are stored.

Quotes copy card lines exactly, so they can hold corpus content under the
benchmarks' mixed third-party licenses, up to a whole small table. Each quote
is stored as REDACTED, which keeps the count. The reasoning and grade are
stored in full.

Storage only, so not part of the judges' source hash.
"""

import pydantic

REDACTED = "<redacted>"


def redacted_answer(output: pydantic.BaseModel) -> dict:
    """Returns the verdict as JSON, with each quote redacted."""
    answer = output.model_dump(mode="json")
    return {**answer, "quotes": [REDACTED for _ in answer["quotes"]]}
