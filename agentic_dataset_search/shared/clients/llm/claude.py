"""Claude's batch rows: how a request is written and its response read."""

import logging

import anthropic
import pydantic

from agentic_dataset_search.shared.clients import token_usage
from agentic_dataset_search.shared.clients.llm import structured

logger = logging.getLogger(__name__)

PUBLISHER = "anthropic"
LOCATION = "us-east5"

_ANTHROPIC_VERSION = "vertex-2023-10-16"


def body(request: structured.Request) -> dict:
    """Returns the Messages API request."""
    thinking = request.reasoning.thinking
    if thinking is None:
        raise ValueError(
            f"Claude needs a thinking mode, got {request.reasoning}"
        )
    return {
        "thinking": {"type": thinking},
        "anthropic_version": _ANTHROPIC_VERSION,
        "max_tokens": request.max_tokens,
        "system": [
            {
                "type": "text",
                "text": request.system,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": request.user}],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": anthropic.transform_schema(request.output),
            },
            "effort": request.reasoning.effort,
        },
    }


def row(row_id: str, request_body: dict) -> dict:
    """Returns one line of the batch's input."""
    return {"custom_id": row_id, "request": request_body}


def row_id(output_row: dict) -> str:
    """Returns the id of the request an output line answers."""
    return output_row["custom_id"]


def continuation(response: dict) -> str | None:
    """Returns None, since Claude finishes in one request."""
    return None


def result[T: pydantic.BaseModel](
    model: str, request: structured.Request[T], response: dict
) -> structured.Result[T]:
    """Returns the parsed answer, a refusal, or no output if it didn't parse."""
    usage = token_usage.Usage.of(
        model, token_usage.Tokens.from_anthropic(response["usage"])
    )
    if response["stop_reason"] == "refusal":
        return structured.Result(None, True, usage)
    text = next(
        (b["text"] for b in response["content"] if b["type"] == "text"), None
    )
    return structured.Result(
        structured.parse(request.output, text), False, usage
    )
