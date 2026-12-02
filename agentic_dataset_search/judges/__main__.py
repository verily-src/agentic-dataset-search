"""Runs the judges on one scope, with the settings in configs/judge.yaml.

python -m agentic_dataset_search.judges scope=pneuma/fetaqa/bc2
"""

import logging

import hydra
import omegaconf

from agentic_dataset_search import paths


@hydra.main(
    config_path=str(paths.CONFIGS_DIR),
    config_name="judge",
    execution_whitelist="agentic_dataset_search.judges.judge_scope.judge_scope",
)
def main(cfg: omegaconf.DictConfig) -> None:
    """Runs the judges."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    hydra.utils.call(cfg.judge)


if __name__ == "__main__":
    main()
