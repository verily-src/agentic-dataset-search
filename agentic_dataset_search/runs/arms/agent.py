"""Runs an agent arm's queries, each in its own sandbox."""

import logging
import pathlib

import tenacity

from agentic_dataset_search.agents import harness as harness_lib
from agentic_dataset_search.agents import prompts
from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.agents import sandbox as sandbox_lib
from agentic_dataset_search.agents import transcript
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.runs import portable_paths
from agentic_dataset_search.runs import runner as runs_runner
from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)

# A query reruns from scratch, in a fresh sandbox with fresh stats, when:
# - the harness fails transiently on startup, before its first message
# - its logged requests exceed the session's tokens. The harness's session
#   totals occasionally miss a request, usually one near the session's end.
_RETRIED_ERRORS = (
    harness_lib.StartFailedError,
    token_usage.LoggedUsageExceedsSessionError,
)
_ATTEMPTS = 3
_RETRY_SECONDS = 10


class AgentQueryRunner:
    """Runs one agent harness on each query of a run."""

    def __init__(
        self,
        harness: harness_lib.AgentHarness,
        system_prompt: prompts.SystemPrompt,
        corpus_dir: pathlib.Path,
        candidate_ids: frozenset[str],
    ) -> None:
        """Initializes the runner.

        Args:
            harness: The agent harness every query runs on.
            system_prompt: The arm's system prompt, rendered per query with
                its sandbox's paths.
            corpus_dir: The materialized corpus every sandbox links.
            candidate_ids: The benchmark's candidate IDs.
        """
        self._harness = harness
        self._system_prompt = system_prompt
        self._corpus_dir = corpus_dir
        self._candidate_ids = candidate_ids
        self._corpus_snapshot: sandbox_lib.CorpusSnapshot = (
            sandbox_lib.snapshot_corpus(corpus_dir)
        )

    @tenacity.retry(
        retry=tenacity.retry_if_exception_type(_RETRIED_ERRORS),
        stop=tenacity.stop_after_attempt(_ATTEMPTS),
        wait=tenacity.wait_random_exponential(multiplier=_RETRY_SECONDS),
        before_sleep=tenacity.before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def run_query(
        self, query: data_loader.Query, run_id: str
    ) -> runs_runner.QueryResult:
        """Runs the agent on one query and checks it left the corpus intact."""
        with sandbox_lib.Sandbox.create(
            query.query_id, self._corpus_dir, self._candidate_ids
        ) as sandbox:
            stats = stats_lib.QueryStats()
            system_prompt = self._system_prompt.render(sandbox.path)
            agent_run = await self._harness.run(
                prompts.user_prompt(query.text), sandbox, system_prompt, stats
            )
            sandbox.verify_corpus(self._corpus_snapshot)
            events = [transcript.System(system_prompt), *agent_run.transcript]
            query_transcript = portable_paths.make_portable(
                transcript.to_jsonl(transcript.redact(events)),
                sandbox.path_roots,
            )

        return runs_runner.QueryResult(
            query_id=query.query_id,
            prediction=agent_run.result.prediction,
            stats=stats,
            error=agent_run.result.error,
            transcript=query_transcript,
        )
