"""OpenAI's Codex as an agent harness, through the openai-codex SDK."""

from collections.abc import AsyncGenerator
from collections.abc import Mapping
import contextlib
import json
import logging
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import codex_cli_bin
import openai_codex
import openai_codex.types

from agentic_dataset_search.agents import harness
from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.agents import sandbox as sandbox_lib
from agentic_dataset_search.agents import schemas
from agentic_dataset_search.agents.codex import log
from agentic_dataset_search.benchmarks import data_loader

logger = logging.getLogger(__name__)

# High enough that no agent is cut off, bounded to stop a runaway query.
# Codex reminds the model of what is left at each threshold.
_MAX_BUDGET_TOKENS = 750_000
_BUDGET_REMINDERS_AT = (375_000, 150_000, 50_000)

# These settings match the Claude harness's sandbox and tools.
_BASE_OVERRIDES = (
    # The permission profile that confines the agent (agents/sandbox.py).
    'default_permissions="corpus_read_only"',
    'permissions.corpus_read_only.extends=":workspace"',
    (
        "permissions.corpus_read_only.filesystem={"
        '":root"="deny",":minimal"="read",":slash_tmp"="deny",'
        # The venv (sys.prefix) holds Codex's own binary, and the Python it was
        # made from (sys.base_prefix) runs the agent's python3.
        f'{json.dumps(sys.prefix)}="read",'
        f'{json.dumps(sys.base_prefix)}="read",'
        '":workspace_roots"={"corpus"="read"}}'
    ),
    'shell_environment_policy.inherit="none"',
    "allow_login_shell=false",
    'web_search="disabled"',
    "features.multi_agent=false",
    "features.memories=false",
    "features.remote_plugin=false",
    "features.tool_suggest=false",
    "features.apps=false",
    "features.plugins=false",
    "project_doc_max_bytes=0",
    'history.persistence="none"',
)


def _model_catalog(model_id: str) -> str:
    """Returns Codex's bundled model catalog with the model's code mode off.

      code mode    (the catalog's default for GPT-6.1) each tool call is a
                   program, its result cut by the catalog's own 10,000 token
                   policy, which bypasses tool_output_token_limit
      direct call  a shell call's result is cut to tool_output_token_limit

    See
    https://community.openai.com/t/codex-desktop-windows-10m-tokens-in-45-minutes-confirmed-tool-output-bypass-in-code-mode-context-estimation-blind-to-tool-results/1405885
    and https://github.com/openai/codex/issues/33402.
    """
    # A home of its own keeps the export from touching the user's ~/.codex.
    with tempfile.TemporaryDirectory() as home:
        exported = subprocess.run(
            [
                codex_cli_bin.bundled_codex_path(),
                "debug",
                "models",
                "--bundled",
            ],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "CODEX_HOME": home},
        )
    catalog = json.loads(exported.stdout)
    entries = [m for m in catalog["models"] if m["slug"] == model_id]
    # The field is undocumented, so fail when a Codex release moves it.
    if len(entries) != 1 or "tool_mode" not in entries[0]:
        raise ValueError(
            f"Codex's model catalog has {len(entries)} entries for {model_id}"
            + (
                ", without a tool_mode field"
                if entries and "tool_mode" not in entries[0]
                else ""
            )
        )
    entries[0]["tool_mode"] = None
    return json.dumps(catalog)


class CodexHarness:
    """OpenAI's Codex through the openai-codex SDK, one app server per query."""

    def __init__(
        self,
        *,
        model_id: str,
        capabilities: frozenset[harness.Capability],
        result_count: int,
        benchmark: data_loader.Benchmark,
        effort: str,
        tool_output_token_limit: int,
        index_server_overrides: tuple[str, ...],
    ) -> None:
        """Initializes the harness.

        Args:
            model_id: The OpenAI model the agent runs on.
            capabilities: What the arm lets the agent do.
            result_count: The most candidates a ranking can hold.
            benchmark: The benchmark whose grades the agent judges in.
            effort: How hard the model reasons.
            tool_output_token_limit: The most of one tool result the model
                sees, for every tool. Codex drops the middle of a longer one.
            index_server_overrides: The Codex config overrides that connect it
                to the run's index search tool, shared by every query. Empty
                for an arm without one.
        """
        # Codex reads files through its shell, so it has no arm without one.
        if harness.Capability.FILESYSTEM not in capabilities:
            raise ValueError(
                "The codex harness needs the "
                f"{harness.Capability.FILESYSTEM.value} capability, got "
                f"{sorted(c.value for c in capabilities)}"
            )
        self._api_key, base_url = (
            os.environ["OPENAI_API_KEY"],
            os.environ["OPENAI_BASE_URL"],
        )
        self._model_id = model_id
        self._effort = openai_codex.types.ReasoningEffort(effort)
        self._prediction_schema = schemas.prediction_schema(
            result_count, benchmark
        )
        budget = (
            f"{{enabled=true,limit_tokens={_MAX_BUDGET_TOKENS},"
            f"reminder_at_remaining_tokens={list(_BUDGET_REMINDERS_AT)}}}"
        )
        self._overrides = _BASE_OVERRIDES + (
            f'openai_base_url="{base_url}"',
            # The PATH Claude Code's Bash inherits, so both agents find the same
            # tools.
            (
                "shell_environment_policy.set.PATH="
                f"{json.dumps(os.environ['PATH'])}"
            ),
            f"features.rollout_budget={budget}",
            f"tool_output_token_limit={tool_output_token_limit}",
        )
        self._overrides += index_server_overrides
        self._model_catalog = _model_catalog(model_id)

    async def run(
        self,
        query_text: str,
        sandbox: sandbox_lib.Sandbox,
        system_prompt: str,
        stats: stats_lib.QueryStats,
    ) -> harness.AgentRun:
        """Runs Codex on query_text and records its usage in stats."""
        with harness.home("codex", sandbox.query_id) as codex_home:
            start = time.monotonic()
            async with self._codex(codex_home, sandbox) as codex:
                thread = await codex.thread_start(
                    model=self._model_id,
                    cwd=str(sandbox.path),
                    base_instructions=system_prompt,
                    approval_mode=openai_codex.ApprovalMode.deny_all,
                )
                result = await self._run_turns(thread, query_text, sandbox)
            # Codex's session log, which holds every tool result in full.
            rollout_path = next(
                codex_home.glob(f"sessions/**/rollout-*{thread.id}.jsonl")
            )
            rollout = [
                json.loads(line)
                for line in rollout_path.read_text().splitlines()
            ]
            session_tokens = log.record_steps(stats, self._model_id, rollout)
            stats.finish(int((time.monotonic() - start) * 1000), session_tokens)
            return harness.AgentRun(result, log.translate(rollout))

    @contextlib.asynccontextmanager
    async def _codex(
        self, codex_home: pathlib.Path, sandbox: sandbox_lib.Sandbox
    ) -> AsyncGenerator[openai_codex.AsyncCodex]:
        """Yields a logged-in Codex app server for one query."""
        # The permission profile's workspace root is the app server's cwd, so
        # start it in the sandbox.
        tmp_dir = str(sandbox.tmp_dir)
        catalog_path = codex_home / "model_catalog.json"
        catalog_path.write_text(self._model_catalog)
        config = openai_codex.CodexConfig(
            cwd=str(sandbox.path),
            env={"CODEX_HOME": str(codex_home), "TMPDIR": tmp_dir},
            config_overrides=self._overrides
            + (
                f"shell_environment_policy.set.TMPDIR={json.dumps(tmp_dir)}",
                f"model_catalog_json={json.dumps(str(catalog_path))}",
            ),
        )
        async with openai_codex.AsyncCodex(config) as codex:
            await codex.login_api_key(self._api_key)
            yield codex

    async def _run_turns(
        self,
        thread: openai_codex.AsyncThread,
        query_text: str,
        sandbox: sandbox_lib.Sandbox,
    ) -> harness.AgentResult:
        asked_for_ranking = False
        retries = 0
        prompt = query_text
        while True:
            try:
                turn = await thread.run(
                    prompt,
                    effort=self._effort,
                    output_schema=self._prediction_schema,
                )
            except RuntimeError as e:
                # A failed turn, such as an exhausted budget.
                return harness.AgentResult(
                    prediction=[], error=f"Turn failed: {e}"
                )
            if turn.status != openai_codex.types.TurnStatus.completed:
                error = f"Turn did not complete (status={turn.status.value})"
                return harness.AgentResult(prediction=[], error=error)

            try:
                output = _structured_output(turn.final_response)
            except ValueError:
                # One follow-up when a turn ends without a ranking.
                if asked_for_ranking:
                    return harness.AgentResult(
                        prediction=[],
                        error=(
                            "No structured output "
                            f"(final_response={turn.final_response!r:.200})"
                        ),
                    )
                asked_for_ranking = True
                logger.info(
                    "[%s] no ranking emitted yet, asking for it",
                    sandbox.query_id,
                )
                prompt = harness.REQUIRE_RANKING_REASON
                continue

            # Retry an invalid ranking.
            feedback = harness.ranking_feedback(output, sandbox.candidate_ids)
            if feedback is None:
                return harness.AgentResult(
                    prediction=harness.parse_ranking(output), error=None
                )
            if retries == harness.MAX_RANKING_RETRIES:
                return harness.AgentResult(
                    prediction=[],
                    error=(
                        f"Invalid structured output after {retries} retries: "
                        f"{feedback}"
                    ),
                )
            retries += 1
            logger.info("[%s] %s", sandbox.query_id, feedback)
            prompt = feedback


def _structured_output(final_response: str | None) -> Mapping[str, Any]:
    """Returns a turn's structured output, parsed from its final response.

    Raises ValueError for a turn that ended without one.
    """
    if final_response is None:
        raise ValueError("the turn ended without a final response")
    return json.loads(final_response)
