"""Runs a benchmark's queries through an arm and stores the run."""

import asyncio
from collections.abc import Coroutine
import concurrent.futures
import contextlib
import dataclasses
import logging
import pathlib
from typing import Any
from typing import Protocol

import omegaconf

from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.runs import run_store
from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class QueryResult:
    """One query's ranking, stats, and transcript, or its error."""

    query_id: str
    prediction: list[str]
    stats: stats_lib.QueryStats
    error: str | None
    transcript: str | None


async def _run_in_own_loop[T](
    coro: Coroutine[Any, Any, T], executor: concurrent.futures.Executor
) -> T:
    """Runs coro on its own event loop in its own thread.

    - No other query's work can stall its agent's tool calls and inflate its
      latency.
    - Cancelling the caller cancels coro, and the caller waits for it to stop.
    """
    loop = asyncio.new_event_loop()
    task = loop.create_task(coro)

    def run() -> T:
        try:
            return loop.run_until_complete(task)
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(loop.shutdown_default_executor())
            loop.close()

    future = asyncio.get_running_loop().run_in_executor(executor, run)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        loop.call_soon_threadsafe(task.cancel)
        # An error from coro's shutdown doesn't matter now.
        with contextlib.suppress(Exception):
            await future
        raise


class QueryRunner(Protocol):
    """Runs an arm on one query."""

    async def run_query(
        self, query: data_loader.Query, run_id: str
    ) -> QueryResult:
        """Runs the arm on query, as part of the run run_id."""


@dataclasses.dataclass
class RunResult:
    """A finished run's query results and total usage."""

    run_id: str
    query_results: list[QueryResult]
    usage: token_usage.Usage
    num_errors: int


def _build_query_results_artifact(
    query_results: list[QueryResult],
) -> list[dict]:
    """Returns the run's raw outputs per query.

    Scores are computed by the report against the adjudicated labels.
    """
    return [
        {
            "query_id": qr.query_id,
            "prediction": qr.prediction,
            "error": qr.error,
            "stats": qr.stats.to_dict(),
        }
        for qr in query_results
    ]


async def run_benchmark(
    queries: list[data_loader.Query],
    cfg: omegaconf.DictConfig,
    *,
    runner: QueryRunner,
    index_build_usage: token_usage.Usage,
    agent_name: str | None,
    experiment: str,
    runs_dir: pathlib.Path,
) -> RunResult:
    """Runs every query through runner and stores the run under runs_dir.

    Runs at most cfg.max_concurrent queries at once. agent_name names the
    run of an agent arm and is None for an arm without an agent.
    """
    pp = "on" if cfg.preprocessing_on else "off"
    collection = cfg.benchmark.collection
    name_parts = [cfg.benchmark.name]
    if collection is not None:
        name_parts.append(collection)
    name_parts.append(cfg.arm.name)
    if cfg.arm.agent:
        if agent_name is None:
            raise ValueError(f"agent arm {cfg.arm.name} needs an agent name")
        name_parts.append(agent_name)
    name_parts += [cfg.benchmark.query_type, f"pp_{pp}"]
    if cfg.repeat is not None:
        name_parts.append(f"rep{cfg.repeat}")
    run_name = "-".join(name_parts)

    config = omegaconf.OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config, dict):
        raise TypeError(f"run config resolved to {type(config).__name__}")
    with run_store.start_run(experiment, run_name, config, runs_dir) as run:
        run_id = run.run_id

        logger.info(
            "Starting run %s with %d queries (max_concurrent=%d)",
            run_id,
            len(queries),
            cfg.max_concurrent,
        )

        semaphore = asyncio.Semaphore(cfg.max_concurrent)
        executor = concurrent.futures.ThreadPoolExecutor(cfg.max_concurrent)
        completed = 0

        async def process_query(q: data_loader.Query) -> QueryResult:
            nonlocal completed
            async with semaphore:
                logger.info("[%s] Starting query: %.80s...", q.query_id, q.text)
                result = await _run_in_own_loop(
                    runner.run_query(q, run_id), executor
                )
                if result.transcript is not None:
                    run.save_transcript(q.query_id, result.transcript)
                completed += 1
                logger.info(
                    "[%s] Done (%d/%d)", q.query_id, completed, len(queries)
                )
                return result

        try:
            query_results = list(
                await asyncio.gather(*[process_query(q) for q in queries])
            )
        finally:
            await asyncio.to_thread(executor.shutdown)

        usage = token_usage.Usage.sum(r.stats.usage for r in query_results)
        num_errors = sum(1 for r in query_results if r.error)

        run.log_artifact(
            _build_query_results_artifact(query_results), "query_results.json"
        )
        run.log_artifact(index_build_usage.to_dict(), "index_build_usage.json")

        logger.info(
            "Run %s complete: %d queries, %s, %d errors",
            run_id,
            len(query_results),
            usage,
            num_errors,
        )

    return RunResult(
        run_id=run_id,
        query_results=query_results,
        usage=usage,
        num_errors=num_errors,
    )
