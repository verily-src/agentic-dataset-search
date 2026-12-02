"""Draws the assessment sample from configs/assessment/draw.yaml.

Usage: python -m agentic_dataset_search.assessment
"""

import logging

import hydra
import omegaconf

from agentic_dataset_search import paths


@hydra.main(
    config_path=str(paths.CONFIGS_DIR),
    config_name="assessment/draw",
    execution_whitelist="agentic_dataset_search.assessment.draw.build",
)
def main(cfg: omegaconf.DictConfig) -> None:
    """Runs the configured draw."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    hydra.utils.call(cfg.draw)


if __name__ == "__main__":
    main()
