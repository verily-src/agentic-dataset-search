"""Reads Claude Code's session log into steps and a transcript."""

import collections
import re

from agentic_dataset_search.agents import index_server
from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.agents import transcript
from agentic_dataset_search.shared.clients import token_usage

# Each tool's kind, so tool use compares across harnesses whose tools differ.
# Any other tool counts as other.
TOOL_CATEGORIES = {
    index_server.SEARCH_TOOL: "search",
    "Bash": "shell",
    "Read": "file_read",
    "Write": "file_write",
    "Edit": "file_write",
}


def _request_id(entry: dict) -> str | None:
    """Returns the message id of an entry from a model request, else None.

    <synthetic> placeholders, for API errors and interruptions, aren't requests.
    """
    if (
        entry["type"] == "assistant"
        and entry["message"]["model"] != "<synthetic>"
    ):
        return entry["message"]["id"]
    return None


def record_steps(stats: stats_lib.QueryStats, log: list[dict]) -> None:
    """Records one step per model request in Claude Code's session log.

    The log writes an entry per content block, all sharing the request's
    message id.
    """
    # Each request's last entry, which has its final usage.
    last: dict[str, dict] = {}
    tool_names: collections.defaultdict[str, list[str]] = (
        collections.defaultdict(list)
    )
    for e in log:
        if message_id := _request_id(e):
            last[message_id] = e
            tool_names[message_id].extend(
                b["name"]
                for b in e["message"]["content"]
                if b["type"] == "tool_use"
            )
    for message_id, e in last.items():
        stats.add_step(
            message_id,
            token_usage.model_name(e["message"]["model"]),
            token_usage.Tokens.from_anthropic(e["message"]["usage"]),
            tool_names[message_id],
        )


_EXCLUDED = transcript.Exclusions(
    "Claude Code",
    transcript.Omit(
        "system_prompt",
        (
            "Claude Code's tool definitions. The system prompt is the "
            "transcript's first event"
        ),
    ),
    transcript.Omit("message:meta", "Claude Code's nudge"),
    transcript.Omit(
        "attachment:agent_listing_delta", "Claude Code's subagent list"
    ),
    transcript.Omit("attachment:date", "Claude Code's context"),
    transcript.Omit(
        "attachment:edited_text_file",
        "Claude Code's notice that a file the agent read has changed, with "
        "its changed lines",
    ),
    transcript.Omit(
        "attachment:deferred_tools_delta", "Claude Code's tool list"
    ),
    transcript.Omit(
        "attachment:deferred_tools_record",
        "Claude Code's tool definitions",
    ),
    transcript.Omit("attachment:environment", "Claude Code's context"),
    transcript.Omit("attachment:model", "Claude Code's context"),
    transcript.Omit(
        "attachment:queued_command",
        "Claude Code's notice that a background command finished",
    ),
    transcript.Omit(
        "attachment:remote_session_change", "Claude Code's settings"
    ),
    transcript.Omit("attachment:sandbox_instructions", "Claude Code's prompt"),
    transcript.Omit(
        "attachment:session_context",
        "Claude Code's context, including the account's email",
    ),
    transcript.Omit("attachment:silent_turn_reminder", "Claude Code's prompt"),
    transcript.Omit("attachment:skill_listing", "Claude Code's skill list"),
    transcript.Skip(
        "attachment:credential_org",
        "the credential's organization id, which no request to the model holds",
    ),
    transcript.Skip("attachment:prompt_snapshot", "repeats our system prompt"),
    transcript.Skip(
        "attachment:structured_output",
        "repeats the ranking, kept from its StructuredOutput tool call",
    ),
    transcript.Skip("entry:ai-title", "Claude Code's title for the session"),
    transcript.Skip(
        "entry:api-request",
        "a request's settings, its messages being the conversation's",
    ),
    transcript.Skip(
        "entry:api-request-blob",
        "a message of a request, which repeats the conversation",
    ),
    transcript.Skip(
        "entry:api-request-shape",
        "a request's system prompt and tools, which system_prompt marks",
    ),
    transcript.Skip("entry:atis-latch", "Claude Code's internal state"),
    transcript.Skip(
        "entry:cost-state",
        "running cost totals, which the query's stats take from the SDK",
    ),
    transcript.Skip("entry:last-prompt", "repeats the query"),
    transcript.Skip("entry:queue-operation", "repeats the query"),
    transcript.Skip(
        "entry:system",
        (
            "repeats the Stop hook's feedback, kept from its "
            "hook_blocking_error attachment"
        ),
    ),
)


def translate(log: list[dict]) -> list[transcript.Event]:
    """Returns the query's transcript from Claude Code's session log."""
    return [
        *_EXCLUDED.events("system_prompt"),
        *(event for entry in log for event in _entry_events(entry)),
    ]


def _entry_events(entry: dict) -> list[transcript.Event]:
    match entry["type"]:
        case "assistant":
            return [
                event
                for block in entry["message"]["content"]
                for event in _assistant_events(block)
            ]
        case "user" if isinstance(entry["message"]["content"], str):
            # The Stop hook's feedback is an attachment.
            if entry.get("isMeta"):
                return _EXCLUDED.events("message:meta")
            return [transcript.User(entry["message"]["content"])]
        case "user":
            return [
                _tool_result(block) for block in entry["message"]["content"]
            ]
        case "attachment":
            return _attachment_events(entry["attachment"])
        case kind:
            return _EXCLUDED.events(f"entry:{kind}")


def _assistant_events(block: dict) -> list[transcript.Event]:
    match block["type"]:
        case "text":
            return [transcript.Assistant(block["text"])]
        case "thinking":
            return (
                [transcript.Thinking(block["thinking"])]
                if block["thinking"]
                else []
            )
        case "tool_use":
            return [
                transcript.ToolCall(block["id"], block["name"], block["input"])
            ]
        case kind:
            raise ValueError(f"unknown Claude Code assistant block {kind!r}")


def _tool_result(block: dict) -> transcript.ToolResult:
    if block["type"] != "tool_result":
        raise ValueError(f"unknown Claude Code user block {block['type']!r}")
    return transcript.ToolResult(
        block["tool_use_id"], _result_text(block["content"])
    )


def _attachment_events(attachment: dict) -> list[transcript.Event]:
    match attachment["type"]:
        case "budget_usd":
            return [transcript.Budget(attachment["remaining"], "usd")]
        case "total_tokens_reminder":
            tokens_left = re.search(r"(\d+) tokens left", attachment["text"])
            if tokens_left is None:
                raise ValueError(
                    f"no token count in reminder {attachment['text']!r}"
                )
            return [transcript.Budget(int(tokens_left[1]), "tokens")]
        case "hook_blocking_error":
            return [
                transcript.User(attachment["blockingError"]["blockingError"])
            ]
        case "read_truncation_notice":
            return [transcript.User(attachment["banner"])]
        case kind:
            return _EXCLUDED.events(f"attachment:{kind}")


def _result_text(content: str | list[dict]) -> str:
    """Returns a tool result's text.

    A list holds text blocks, or ToolSearch's references to the tools it loaded.
    """
    if isinstance(content, str):
        return content
    return "\n".join(
        b["text"] if b["type"] == "text" else b["tool_name"] for b in content
    )
