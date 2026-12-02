"""Hydra entry point: runs one arm over one benchmark's sampled queries."""

import asyncio
import contextlib
import logging

import hydra
from hydra.core import hydra_config
import omegaconf

from agentic_dataset_search import paths
from agentic_dataset_search.agents import harness
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.indexing import hybrid_rerank_index
from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.runs import arms
from agentic_dataset_search.runs import corpus
from agentic_dataset_search.runs import runner as runs_runner
from agentic_dataset_search.shared.clients import llm
from agentic_dataset_search.shared.clients import token_usage

logger = logging.getLogger(__name__)


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="config")
def main(cfg: omegaconf.DictConfig) -> None:
    """Runs the configured arm and logs a summary of the result."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Config:\n%s", omegaconf.OmegaConf.to_yaml(cfg))

    agent_name = hydra_config.HydraConfig.get().runtime.choices["agent"]
    if cfg.arm.agent and agent_name is None:
        raise ValueError(
            f"arm={cfg.arm.name} runs an agent, so set agent "
            "(e.g. agent=claude_sonnet)"
        )

    all_queries = data_loader.load_queries(
        benchmark_name=data_loader.parse_benchmark(cfg.benchmark.name),
        data_dir=paths.ROOT / cfg.benchmark.data_dir,
        query_type=cfg.benchmark.query_type,
        collections=[
            data_loader.parse_pneuma_collection(cfg.benchmark.collection)
        ]
        if cfg.benchmark.collection is not None
        else None,
    )
    queries = data_loader.sample_queries(
        all_queries,
        data_loader.scope_query_sample(
            cfg.query_sample, cfg.benchmark.query_type
        ),
        cfg.seed,
        cfg.max_relevant_per_query,
    ).queries

    if not queries:
        logger.warning("No queries to run")
        return

    candidate_ids = data_loader.get_candidate_ids(
        paths.ROOT / cfg.benchmark.candidates_dir
    )

    experiment = hydra_config.HydraConfig.get().runtime.choices["experiment"]

    scope = scopes.Scope.from_benchmark_config(cfg.benchmark)
    preprocessing_reasoning = llm.Reasoning(
        cfg.preprocessing.effort, cfg.preprocessing.thinking
    )
    card = candidate_card.PreprocessingCard.from_config(cfg)
    corpus_dir = corpus.materialize(
        scope,
        paths.ROOT / cfg.benchmark.candidates_dir,
        candidate_ids=frozenset(candidate_ids),
        steps=cfg.preprocessing.steps,
        preprocessing_on=cfg.preprocessing_on,
        preprocessing_model=cfg.preprocessing.model,
        preprocessing_reasoning=preprocessing_reasoning,
        card=card,
    )

    # hybrid_rerank is the index, and an agent with the search capability
    # searches it. Any other arm builds and serves none.
    uses_index = not cfg.arm.agent or (
        harness.Capability.SEARCH.value in cfg.arm.capabilities
    )

    async def run() -> runs_runner.RunResult:
        async with (
            hybrid_rerank_index.HybridRerankIndex.serve(
                corpus_dir,
                bm25_max_field_values=cfg.bm25.max_field_values,
                max_sample_instances=cfg.documents.max_sample_instances,
                embedding_model=cfg.dense.model,
                reranker_model=cfg.rerank.model,
                bm25_data_weight=cfg.bm25.data_weight,
                rrf_k=cfg.fusion.rrf_k,
                rerank_metadata_documents=(
                    cfg.rerank.metadata_documents_per_candidate
                ),
            )
            if uses_index
            else contextlib.nullcontext(None) as index,
            arms.create_runner(
                cfg, index, corpus_dir, frozenset(candidate_ids)
            ) as runner,
        ):
            return await runs_runner.run_benchmark(
                queries,
                cfg,
                runner=runner,
                index_build_usage=(
                    index.index_build_usage
                    if index is not None
                    else token_usage.Usage.empty()
                ),
                agent_name=agent_name,
                experiment=experiment,
                runs_dir=paths.RUNS_DIR,
            )

    result = asyncio.run(run())

    logger.info(
        "Completed %d queries, %s, %d errors",
        len(result.query_results),
        result.usage,
        result.num_errors,
    )


if __name__ == "__main__":
    main()
