"""Reads Codex's session log (its rollout) into steps and a transcript."""

import json
import re

from agentic_dataset_search.agents import index_server
from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.agents import transcript
from agentic_dataset_search.shared.clients import token_usage

# A call is logged under the tool's bare name, so the search tool needs its
# full name back.
_TOOL_NAMES = {
    "exec_command": "shell",
    "write_stdin": "shell",
    index_server.TOOL_NAME: index_server.SEARCH_TOOL,
}

# Each tool's kind, so tool use compares across harnesses. Any other tool counts
# as other.
TOOL_CATEGORIES = {
    index_server.SEARCH_TOOL: "search",
    "shell": "shell",
    "view_image": "file_read",
    "apply_patch": "file_write",
}


def _tool_name(payload: dict) -> str:
    return _TOOL_NAMES.get(payload["name"], payload["name"])


def record_steps(
    stats: stats_lib.QueryStats, model_id: str, rollout: list[dict]
) -> dict[str, token_usage.Tokens]:
    """Records one step per model response in Codex's session log.

    The log writes a token_usage_record as each response finishes, after its
    tool calls. Each completed MCP call's result _meta carries what the index
    models read for a search.

    Returns:
        The session's per-model total, from the running count Codex logs after
        each response.
    """
    tool_names: list[str] = []
    total_tokens = token_usage.Tokens.zero()
    for e in rollout:
        payload = e["payload"]
        if e["type"] == "response_item" and payload["type"] in (
            "function_call",
            "custom_tool_call",
        ):
            tool_names.append(_tool_name(payload))
        elif e["type"] == "event_msg" and payload["type"] == "item_completed":
            item = payload["item"]
            if item["type"] == "McpToolCall" and index_server.is_search_result(
                item.get("result")
            ):
                result = item["result"]
                stats.add_index_search(
                    index_server.search_usage(result),
                    index_server.search_span(result),
                )
        elif e["type"] == "token_usage_record":
            total_tokens = token_usage.Tokens.from_codex(
                payload["thread_token_usage"]
            )
            stats.add_step(
                payload["response_id"],
                model_id,
                token_usage.Tokens.from_codex(payload["usage"]),
                tool_names,
            )
            tool_names = []
    if tool_names:
        raise ValueError(
            f"Codex logged tool calls {tool_names} after its last response's "
            "token_usage_record"
        )
    return {model_id: total_tokens}


_EXCLUDED = transcript.Exclusions(
    "Codex",
    transcript.Omit(
        "entry:session_meta",
        "Codex's system prompt (base_instructions) and session settings",
    ),
    transcript.Omit(
        "entry:compacted",
        "Codex's summary of the conversation so far, which replaces the "
        "earlier turns in its context",
    ),
    transcript.Omit("message:developer", "Codex's instructions"),
    transcript.Omit("message:environment_context", "Codex's context"),
    transcript.Skip(
        "message:user",
        (
            "repeats the query, which the transcript takes from the completed "
            "UserMessage"
        ),
    ),
    transcript.Skip(
        "entry:token_usage_record",
        "a response's usage, which the query's stats take",
    ),
    transcript.Skip("entry:turn_context", "Codex's turn settings"),
    transcript.Skip("entry:world_state", "Codex's config state"),
    transcript.Skip(
        "event:task_complete",
        "the turn's end, whose answer repeats the last assistant message",
    ),
    transcript.Skip("event:task_started", "the turn's start"),
    transcript.Skip("event:thread_settings_applied", "Codex's thread settings"),
    transcript.Skip(
        "event:token_count",
        "running usage totals, which the query's stats take",
    ),
    transcript.Skip(
        "item:AgentMessage", "repeats the assistant message response item"
    ),
    transcript.Skip("item:Reasoning", "repeats the reasoning response item"),
    transcript.Skip(
        "item:tool", "a completed tool call, which repeats its response items"
    ),
    transcript.Omit(
        "item:Extension",
        "a Codex extension item, which Codex's protocol does not document",
    ),
)


_LOGGED_BEFORE_LIMIT = transcript.Notice(
    "Codex logs each tool result before cutting it to its tool output limit, "
    "so a result longer than the limit shows more here than the model saw."
)


def translate(rollout: list[dict]) -> list[transcript.Event]:
    """Returns the query's transcript from Codex's session log."""
    events: list[transcript.Event] = [_LOGGED_BEFORE_LIMIT]
    for entry in rollout:
        events.extend(_entry_events(entry))
    return events


def _entry_events(entry: dict) -> list[transcript.Event]:
    payload = entry["payload"]
    match entry["type"]:
        case "response_item":
            return _response_item_events(payload)
        case "event_msg" if payload["type"] == "item_completed":
            return _completed_item_events(payload["item"])
        case "event_msg":
            return _EXCLUDED.events(f"event:{payload['type']}")
        case kind:
            return _EXCLUDED.events(f"entry:{kind}")


def _completed_item_events(item: dict) -> list[transcript.Event]:
    match item["type"]:
        # The query and follow-ups, without the context Codex adds to its user
        # message.
        case "UserMessage":
            return [
                transcript.User("".join(c["text"] for c in item["content"]))
            ]
        case "McpToolCall" | "CommandExecution" | "FileChange":
            return _EXCLUDED.events("item:tool")
        case kind:
            return _EXCLUDED.events(f"item:{kind}")


def _response_item_events(item: dict) -> list[transcript.Event]:
    match item["type"]:
        case "message":
            return _message_events(item)
        case "reasoning":
            return (
                [
                    transcript.Thinking(
                        "\n".join(s["text"] for s in item["summary"])
                    )
                ]
                if item["summary"]
                else []
            )
        case "function_call":
            return [
                transcript.ToolCall(
                    item["call_id"],
                    _tool_name(item),
                    json.loads(item["arguments"]),
                )
            ]
        case "function_call_output" | "custom_tool_call_output":
            return [transcript.ToolResult(item["call_id"], item["output"])]
        case "custom_tool_call":
            return [
                transcript.ToolCall(
                    item["call_id"], _tool_name(item), {"input": item["input"]}
                )
            ]
        case kind:
            raise ValueError(f"unknown Codex response item {kind!r}")


def _message_events(message: dict) -> list[transcript.Event]:
    match message["role"]:
        case "assistant":
            return [
                transcript.Assistant(
                    "".join(c["text"] for c in message["content"])
                )
            ]
        # Our system prompt is the first developer message's first part, and
        # the budget notes are their own.
        case "developer":
            budget = re.search(
                r"You have (\d+) weighted tokens left",
                message["content"][0]["text"],
            )
            if budget:
                return [transcript.Budget(int(budget[1]), "tokens")]
            return _EXCLUDED.events("message:developer")
        case "user" if message["content"][0]["text"].startswith(
            "<environment_context>"
        ):
            return _EXCLUDED.events("message:environment_context")
        case role:
            return _EXCLUDED.events(f"message:{role}")
