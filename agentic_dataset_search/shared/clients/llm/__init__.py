"""Structured-output model calls, through Vertex AI batch prediction.

Claude and Gemini share one request shape and one result shape.
"""

from collections.abc import Hashable
from collections.abc import Iterator

import pydantic

from agentic_dataset_search.shared.clients.llm import structured
from agentic_dataset_search.shared.clients.llm import vertex_batch

Reasoning = structured.Reasoning
Request = structured.Request
Result = structured.Result


def complete[K: Hashable, T: pydantic.BaseModel](
    model: str, requests: dict[K, Request[T]]
) -> Iterator[tuple[K, Result[T]]]:
    """Yields each request's result, all at once when the batch ends.

    A request whose call failed yields nothing.
    """
    if requests:
        yield from vertex_batch.complete(model, requests).items()
