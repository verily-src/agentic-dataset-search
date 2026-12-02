"""Every directory the project reads or writes."""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"

RESULTS_DIR = ROOT / "results"
# Stored model answers: preprocessing and judges.
MODEL_OUTPUTS_DIR = RESULTS_DIR / "model_outputs"
RUNS_DIR = RESULTS_DIR / "runs"
ASSESSMENTS_DIR = RESULTS_DIR / "assessments"
# The published baselines' checks and rankings.
REPRODUCTION_RESULTS_DIR = RESULTS_DIR / "reproduction"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# What runs build and delete as they go. Outside the repo, on data/'s
# filesystem so sandboxes can hard-link it.
STATE_DIR = pathlib.Path.home() / ".local" / "state" / "agentic_dataset_search"
INDEX_CACHE_DIR = STATE_DIR / "index_cache"  # kept across runs
# Each run's corpus, with its preprocessing outputs.
MATERIALIZED_DIR = STATE_DIR / "materialized"
SANDBOXES_DIR = STATE_DIR / "sandboxes"  # each query's working directory


def harness_homes_dir(harness: str) -> pathlib.Path:
    """Returns where each query's CLAUDE_CONFIG_DIR or CODEX_HOME is made."""
    return STATE_DIR / f"{harness}_homes"
