"""Builds the arm's query runner.

The runner is an agent harness in a sandbox, or the index alone.
"""

from collections.abc import AsyncGenerator
import contextlib
import pathlib

import omegaconf

from agentic_dataset_search.agents import harness
from agentic_dataset_search.agents import index_server
from agentic_dataset_search.agents import prompts
from agentic_dataset_search.agents.claude import harness as claude_harness
from agentic_dataset_search.agents.codex import harness as codex_harness
from agentic_dataset_search.indexing import hybrid_rerank_index
from agentic_dataset_search.runs import corpus
from agentic_dataset_search.runs import runner as runs_runner
from agentic_dataset_search.runs.arms import agent as agents_runner
from agentic_dataset_search.runs.arms import hybrid_rerank as indexing_runner


@contextlib.asynccontextmanager
async def create_runner(
    cfg: omegaconf.DictConfig,
    index: hybrid_rerank_index.HybridRerankIndex | None,
    corpus_dir: pathlib.Path,
    candidate_ids: frozenset[str],
) -> AsyncGenerator[runs_runner.QueryRunner]:
    """Yields the arm's runner.

    index is None for an agent arm without the search capability.
    """
    if not cfg.arm.agent:
        if index is None:
            raise ValueError(f"arm {cfg.arm.name} is the index, so needs one")
        yield indexing_runner.HybridRerankQueryRunner(
            index, cfg.result_count, cfg.fusion.depth, cfg.rerank.pool
        )
        return
    preprocessors = corpus.written_preprocessors(
        corpus.corpus_preprocessors(
            cfg.preprocessing.steps, cfg.preprocessing_on
        )
    )
    system_prompt = prompts.SystemPrompt(
        arm=cfg.arm.name,
        benchmark=cfg.benchmark.name,
        preprocessors=preprocessors,
        result_count=cfg.result_count,
        sampled_rows=cfg.documents.max_sample_instances,
    )
    capabilities = frozenset(
        harness.Capability(name) for name in cfg.arm.capabilities
    )
    server = None
    if harness.Capability.SEARCH in capabilities:
        if index is None:
            raise ValueError(f"arm {cfg.arm.name} searches, so needs an index")
        server = index_server.IndexServer(
            index,
            labels=index_server.CandidateLabels.from_corpus(corpus_dir),
            indexed_files=prompts.indexed_files(
                cfg.benchmark.name, preprocessors
            ),
            sampled_rows=cfg.documents.max_sample_instances,
            default_search_top_k=cfg.default_search_top_k,
            fusion_depth=cfg.fusion.depth,
            rerank_pool=cfg.rerank.pool,
        )
    if cfg.agent.harness == "claude":
        # Claude Code may only use managed MCP servers, so its search tool runs
        # in-process.
        agent = claude_harness.ClaudeHarness(
            model_id=cfg.agent.model_id,
            capabilities=capabilities,
            result_count=cfg.result_count,
            benchmark=cfg.benchmark.name,
            effort=cfg.agent.effort,
            thinking=cfg.agent.thinking,
            tool_output_token_limit=cfg.agent.tool_output_token_limit,
            index_server_config=server.sdk_server() if server else None,
        )
        yield agents_runner.AgentQueryRunner(
            agent, system_prompt, corpus_dir, candidate_ids
        )
    elif cfg.agent.harness == "codex":
        async with (
            server.http_server()
            if server
            else contextlib.nullcontext(()) as index_server_overrides
        ):
            agent = codex_harness.CodexHarness(
                model_id=cfg.agent.model_id,
                capabilities=capabilities,
                result_count=cfg.result_count,
                benchmark=cfg.benchmark.name,
                effort=cfg.agent.effort,
                tool_output_token_limit=cfg.agent.tool_output_token_limit,
                index_server_overrides=index_server_overrides,
            )
            yield agents_runner.AgentQueryRunner(
                agent, system_prompt, corpus_dir, candidate_ids
            )
    else:
        raise ValueError(f"Unknown agent harness: {cfg.agent.harness}")
