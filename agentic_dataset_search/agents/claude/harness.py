"""Claude Code as an agent harness, through claude-agent-sdk."""

from collections.abc import Generator
import contextlib
import dataclasses
import json
import logging
import os
import pathlib
import secrets
import time

import claude_agent_sdk

from agentic_dataset_search.agents import harness
from agentic_dataset_search.agents import index_server
from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.agents import sandbox as sandbox_lib
from agentic_dataset_search.agents import schemas
from agentic_dataset_search.agents.claude import backend
from agentic_dataset_search.agents.claude import log
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)

_USER_CONFIG_DIR = pathlib.Path(
    os.environ.get("CLAUDE_CONFIG_DIR", pathlib.Path.home() / ".claude")
)

# High enough that no agent is cut off, bounded to stop a runaway query.
_MAX_BUDGET_USD = 5.0

_STRUCTURED_OUTPUT_TOOL = "StructuredOutput"
_FILE_WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}

# Bash's output limit is in characters, at about 4 per token.
_CHARS_PER_TOKEN = 4
# Read's allow_large lifts its output limit to what fits in the context.
_ALLOW_LARGE_DENIED = (
    "allow_large isn't available here. Read the file in parts."
)

_CAPABILITY_TOOLS = {
    harness.Capability.FILESYSTEM: [
        "Bash",
        "Read",
        "Write",
        "Edit",
    ],
    harness.Capability.READ: ["Read"],
    harness.Capability.SEARCH: [index_server.SEARCH_TOOL],
}


@dataclasses.dataclass
class _RankingState:
    """What a query's hooks track across its turns."""

    # Set once a ranking is submitted. PostToolUse fires only on success.
    emitted: bool
    retries: int
    rejection: str | None
    # The path of Claude Code's session log, which the hooks receive.
    session_log: pathlib.Path | None


def _permission_settings(sandbox: sandbox_lib.Sandbox) -> dict:
    """Allows writes in the sandbox except corpus/, and reads only in it.

    Covers both the file tools and Bash.
    """
    root = sandbox.path.resolve()
    return {
        "permissions": {
            "allow": [f"Edit(/{root}/**)"],
            "deny": [f"Edit(/{root}/corpus/**)"],
            "blockReadsOutsideWorkingDirectories": True,
        }
    }


@contextlib.contextmanager
def _short_link(target: pathlib.Path) -> Generator[pathlib.Path]:
    """Yields a short /tmp symlink to target, removed on exit.

    Sandboxed Bash only honors a CLAUDE_CODE_TMPDIR under about 32 characters,
    and the sandbox's tmp/ is longer.
    """
    while True:
        link = pathlib.Path("/tmp") / f"adsq_{secrets.token_hex(4)}"
        try:
            link.symlink_to(target)
            break
        except FileExistsError:
            continue
    try:
        yield link
    finally:
        link.unlink(missing_ok=True)


def _allowed_tools(capabilities: frozenset[harness.Capability]) -> list[str]:
    # Sorted, since set order varies across processes.
    return list(
        dict.fromkeys(
            t for c in sorted(capabilities) for t in _CAPABILITY_TOOLS[c]
        )
    )


def _agent_result(
    result: claude_agent_sdk.ResultMessage,
    candidate_ids: frozenset[str],
    last_rejection: str | None,
) -> harness.AgentResult:
    """Returns the ranking in Claude Code's result, or why it has none."""
    try:
        feedback = harness.ranking_feedback(
            result.structured_output, candidate_ids
        )
    except TypeError, KeyError:
        return harness.AgentResult(
            prediction=[],
            error=(
                f"No structured output (subtype={result.subtype}, "
                f"errors={result.errors}, last rejection={last_rejection})"
            ),
        )
    if feedback is not None:
        return harness.AgentResult(
            prediction=[],
            error=(
                "Invalid structured output after "
                f"{harness.MAX_RANKING_RETRIES} retries: {feedback}"
            ),
        )
    return harness.AgentResult(
        prediction=harness.parse_ranking(result.structured_output), error=None
    )


class ClaudeHarness:
    """Claude Code through claude-agent-sdk."""

    def __init__(
        self,
        *,
        model_id: str,
        capabilities: frozenset[harness.Capability],
        result_count: int,
        benchmark: data_loader.Benchmark,
        effort: claude_agent_sdk.types.EffortLevel,
        thinking: str,
        tool_output_token_limit: int,
        index_server_config: claude_agent_sdk.McpSdkServerConfig | None,
    ) -> None:
        """Initializes the harness.

        Args:
            model_id: The Claude model the agent runs on.
            capabilities: What the arm lets the agent do.
            result_count: The most candidates a ranking can hold.
            benchmark: The benchmark whose grades the agent judges in.
            effort: How hard the model reasons.
            thinking: The thinking mode, adaptive or disabled.
            tool_output_token_limit: The most of one tool result the model
                sees. Claude Code saves a longer Bash result to a file.
            index_server_config: The run's in-process index search tool,
                shared by every query, or None for an arm without one.
        """
        self._model_id = model_id
        self._prediction_schema = schemas.prediction_schema(
            result_count, benchmark
        )
        self._allowed_tools = _allowed_tools(capabilities)
        self._effort = effort
        self._thinking: claude_agent_sdk.types.ThinkingConfig
        match thinking:
            case "adaptive":
                self._thinking = {"type": "adaptive"}
            case "disabled":
                self._thinking = {"type": "disabled"}
            case _:
                raise ValueError(
                    f"thinking must be adaptive or disabled, got {thinking!r}"
                )
        self._tool_output_token_limit = tool_output_token_limit
        self._mcp_servers: dict[str, claude_agent_sdk.McpServerConfig] = (
            {index_server.SERVER_NAME: index_server_config}
            if index_server_config
            else {}
        )

    async def run(
        self,
        query_text: str,
        sandbox: sandbox_lib.Sandbox,
        system_prompt: str,
        stats: stats_lib.QueryStats,
    ) -> harness.AgentRun:
        """Runs Claude Code on query_text and records its usage in stats."""
        with (
            _short_link(sandbox.tmp_dir) as tmp_dir,
            harness.home("claude", sandbox.query_id) as config_dir,
        ):
            start = time.monotonic()
            # The user's claude.ai login, linked so a token refresh updates it.
            credentials = _USER_CONFIG_DIR / ".credentials.json"
            if credentials.exists():
                (config_dir / ".credentials.json").symlink_to(credentials)
            state = _RankingState(
                emitted=False, retries=0, rejection=None, session_log=None
            )

            async def _mark_ranking_emitted(
                hook_input: claude_agent_sdk.HookInput,
                tool_use_id: str | None,
                context: claude_agent_sdk.HookContext,
            ) -> claude_agent_sdk.HookJSONOutput:
                if (
                    hook_input["hook_event_name"] == "PostToolUse"
                    and hook_input["tool_name"] == _STRUCTURED_OUTPUT_TOOL
                ):
                    state.emitted = True
                return {}

            async def _reject_invalid_ranking(
                hook_input: claude_agent_sdk.HookInput,
                tool_use_id: str | None,
                context: claude_agent_sdk.HookContext,
            ) -> claude_agent_sdk.HookJSONOutput:
                # Deny an invalid ranking so the model resubmits.
                if (
                    hook_input["hook_event_name"] != "PreToolUse"
                    or hook_input["tool_name"] != _STRUCTURED_OUTPUT_TOOL
                ):
                    return {}
                try:
                    feedback = harness.ranking_feedback(
                        hook_input["tool_input"], sandbox.candidate_ids
                    )
                except TypeError, KeyError:
                    # Malformed output, which Claude Code's schema validation
                    # reports.
                    feedback = None
                if (
                    feedback is None
                    or state.retries == harness.MAX_RANKING_RETRIES
                ):
                    return {}
                state.retries += 1
                state.rejection = feedback
                logger.info("[%s] %s", sandbox.query_id, feedback)
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": feedback,
                    }
                }

            async def _deny_allow_large(
                hook_input: claude_agent_sdk.HookInput,
                tool_use_id: str | None,
                context: claude_agent_sdk.HookContext,
            ) -> claude_agent_sdk.HookJSONOutput:
                if (
                    hook_input["hook_event_name"] != "PreToolUse"
                    or hook_input["tool_name"] != "Read"
                    or not hook_input["tool_input"].get("allow_large")
                ):
                    return {}
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": _ALLOW_LARGE_DENIED,
                    }
                }

            async def _record_session_log(
                hook_input: claude_agent_sdk.HookInput,
                tool_use_id: str | None,
                context: claude_agent_sdk.HookContext,
            ) -> claude_agent_sdk.HookJSONOutput:
                state.session_log = pathlib.Path(hook_input["transcript_path"])
                return {}

            async def _block_stop_without_ranking(
                hook_input: claude_agent_sdk.HookInput,
                tool_use_id: str | None,
                context: claude_agent_sdk.HookContext,
            ) -> claude_agent_sdk.HookJSONOutput:
                # Block the first finish that emitted no ranking.
                # stop_hook_active guards the loop.
                if (
                    hook_input["hook_event_name"] != "Stop"
                    or state.emitted
                    or hook_input["stop_hook_active"]
                ):
                    return {}
                logger.info(
                    "[%s] blocking stop: no ranking emitted yet",
                    sandbox.query_id,
                )
                return {
                    "decision": "block",
                    "reason": harness.REQUIRE_RANKING_REASON,
                }

            builtin_tools = [
                t for t in self._allowed_tools if not t.startswith("mcp__")
            ]

            options = claude_agent_sdk.ClaudeAgentOptions(
                model=self._model_id,
                cwd=str(sandbox.path),
                # How tool permissions fit together:
                # - tools: which built-in tools exist.
                # - allowed_tools: which calls run without asking. dontAsk
                #   denies the rest. File-write tools are left out, since a
                #   bare entry approves any path.
                # - settings: an Edit allow rule approves writes inside the
                #   sandbox, and an Edit deny rule blocks corpus/. Deny wins.
                #   Edit rules cover every file-write tool and also confine
                #   Bash through the OS sandbox.
                tools=builtin_tools,
                allowed_tools=[
                    t for t in self._allowed_tools if t not in _FILE_WRITE_TOOLS
                ],
                permission_mode="dontAsk",
                setting_sources=[],
                settings=json.dumps(
                    {
                        **_permission_settings(sandbox),
                        "bashOutputMaxChars": (
                            self._tool_output_token_limit * _CHARS_PER_TOKEN
                        ),
                    }
                ),
                # Runs Bash without prompting, confined to writing cwd minus
                # corpus/. allowUnsandboxedCommands=False blocks a bypass.
                sandbox={
                    "enabled": True,
                    "autoAllowBashIfSandboxed": True,
                    "allowUnsandboxedCommands": False,
                },
                effort=self._effort,
                thinking=self._thinking,
                max_budget_usd=_MAX_BUDGET_USD,
                system_prompt=system_prompt,
                mcp_servers=self._mcp_servers,
                env={
                    **backend.agent_env(),
                    "CLAUDE_CODE_TMPDIR": str(tmp_dir),
                    "CLAUDE_CONFIG_DIR": str(config_dir),
                    "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS": str(
                        self._tool_output_token_limit
                    ),
                    "MAX_MCP_OUTPUT_TOKENS": str(self._tool_output_token_limit),
                },
                hooks={
                    "PreToolUse": [
                        claude_agent_sdk.HookMatcher(
                            hooks=[
                                _reject_invalid_ranking,
                                _deny_allow_large,
                                _record_session_log,
                            ]
                        )
                    ],
                    "PostToolUse": [
                        claude_agent_sdk.HookMatcher(
                            hooks=[_mark_ranking_emitted]
                        )
                    ],
                    "Stop": [
                        claude_agent_sdk.HookMatcher(
                            hooks=[
                                _record_session_log,
                                _block_stop_without_ranking,
                            ]
                        )
                    ],
                },
                output_format={
                    "type": "json_schema",
                    "schema": self._prediction_schema,
                },
            )

            result = None
            received = False
            try:
                async with claude_agent_sdk.ClaudeSDKClient(options) as client:
                    await client.query(query_text)
                    async for message in client.receive_response():
                        received = True
                        tool_result = (
                            message.tool_use_result
                            if isinstance(message, claude_agent_sdk.UserMessage)
                            else None
                        )
                        if (
                            tool_result is not None
                            and index_server.is_search_result(tool_result)
                        ):
                            stats.add_index_search(
                                index_server.search_usage(tool_result),
                                index_server.search_span(tool_result),
                            )
                        if isinstance(message, claude_agent_sdk.ResultMessage):
                            result = message
            except (
                claude_agent_sdk.ProcessError,
                claude_agent_sdk.CLIConnectionError,
            ) as e:
                if not received:
                    raise harness.StartFailedError(
                        f"[{sandbox.query_id}] {e}"
                    ) from e
                raise
            if result is None:
                raise RuntimeError(
                    f"[{sandbox.query_id}] Claude Code returned no result"
                )
            outcome = _agent_result(
                result, sandbox.candidate_ids, state.rejection
            )

            if not state.session_log:
                raise RuntimeError(
                    f"[{sandbox.query_id}] Claude Code reached no hook, so its "
                    "session log is unknown"
                )
            entries = [
                json.loads(line)
                for line in state.session_log.read_text().splitlines()
            ]
            log.record_steps(stats, entries)
            if result.model_usage is None:
                raise RuntimeError(
                    f"[{sandbox.query_id}] Claude Code's result has no model "
                    "usage"
                )
            # model_usage also counts requests the session log doesn't show.
            session_tokens = {
                token_usage.model_name(m): (
                    token_usage.Tokens.from_claude_code(u)
                )
                for m, u in result.model_usage.items()
            }
            stats.finish(int((time.monotonic() - start) * 1000), session_tokens)
            return harness.AgentRun(
                outcome,
                log.translate(entries),
            )
