"""Gemini's batch rows: how a request is written and its response read."""

import pydantic

from agentic_dataset_search.shared.clients import token_usage
from agentic_dataset_search.shared.clients.llm import structured

PUBLISHER = "google"
LOCATION = "global"

# The finish reasons Google gives when its filters block the answer.
_BLOCKED = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "RECITATION",
    "MODEL_ARMOR",
}


def body(request: structured.Request) -> dict:
    """Returns the generateContent request, with thinking set by effort."""
    if request.reasoning.thinking is not None:
        raise ValueError(
            f"Gemini sets thinking through effort, got {request.reasoning}"
        )
    return {
        "systemInstruction": {"parts": [{"text": request.system}]},
        "contents": [{"role": "user", "parts": [{"text": request.user}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": request.output.model_json_schema(),
            "maxOutputTokens": request.max_tokens,
            "thinkingConfig": {
                "thinkingLevel": request.reasoning.effort.upper()
            },
        },
    }


def row(row_id: str, request_body: dict) -> dict:
    """Returns one line of the batch's input."""
    return {"key": row_id, "request": request_body}


def row_id(output_row: dict) -> str:
    """Returns the id of the request an output line answers."""
    return output_row["key"]


def continuation(response: dict) -> str | None:
    """Returns the token that resumes a cut-off response, else None.

    Gemini stops at a per-request limit on thinking, below maxOutputTokens,
    with finish reason CONTINUATION. Resending the request with the token
    resumes it, and maxOutputTokens counts across the requests.
    """
    candidate = (response.get("candidates") or [{}])[0]
    if candidate.get("finishReason") != "CONTINUATION":
        return None
    return candidate.get("continuationToken")


def result[T: pydantic.BaseModel](
    model: str, request: structured.Request[T], response: dict
) -> structured.Result[T]:
    """Returns the parsed answer, or a refusal when Google blocked the request.

    A blocked prompt reports no token counts, so its refusal has no usage.

    Raises:
        structured.UnreadableResponseError: A response that was not blocked
            has no prompt token count, so its usage cannot be priced.
    """
    if "blockReason" in response.get("promptFeedback", {}):
        return structured.Result(None, True, token_usage.Usage.empty())
    metadata = response.get("usageMetadata", {})
    if "promptTokenCount" not in metadata:
        raise structured.UnreadableResponseError(
            f"no promptTokenCount in its usageMetadata {metadata}"
        )
    usage = token_usage.Usage.of(
        model, token_usage.Tokens.from_gemini(metadata)
    )
    candidate = (response.get("candidates") or [{}])[0]
    if candidate.get("finishReason") in _BLOCKED:
        return structured.Result(None, True, usage)
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts)
    return structured.Result(
        structured.parse(request.output, text or None), False, usage
    )
