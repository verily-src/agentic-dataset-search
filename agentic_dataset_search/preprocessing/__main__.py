"""Runs every preprocessor a benchmark's runs need, storing their answers.

Runs only read these answers, so this runs before them.

python -m agentic_dataset_search.preprocessing benchmark=acordar
python -m agentic_dataset_search.preprocessing benchmark=pneuma \
    benchmark.collection=fetaqa
"""

import logging

import hydra
import omegaconf

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.preprocessing import preprocessor
from agentic_dataset_search.preprocessing import registry
from agentic_dataset_search.shared.clients import llm


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="preprocess")
def main(cfg: omegaconf.DictConfig) -> None:
    """Runs the benchmark's preprocessors over its whole corpus."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    candidates_dir = paths.ROOT / cfg.benchmark.candidates_dir
    available = registry.preprocessors(
        cfg.preprocessing.model,
        candidate_card.PreprocessingCard.from_config(cfg),
        llm.Reasoning(cfg.preprocessing.effort, cfg.preprocessing.thinking),
    )
    preprocessor.preprocess(
        [available[name] for name in cfg.preprocessing.steps],
        tuple(p for p in (cfg.benchmark.name, cfg.benchmark.collection) if p),
        [
            candidates_dir / candidate_id
            for candidate_id in sorted(
                data_loader.get_candidate_ids(candidates_dir)
            )
        ],
    )


if __name__ == "__main__":
    main()
