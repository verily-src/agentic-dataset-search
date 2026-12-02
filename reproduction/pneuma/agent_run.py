"""The agent run whose queries the Pneuma baseline ranks.

Shared by sampled_baseline.py and log_baseline_runs.py.
"""

import os
import pathlib

from agentic_dataset_search import paths
from agentic_dataset_search.runs import run_store


def agent_experiment(collection: str) -> str:
    """Returns the agent experiment whose queries the baseline ranks.

    AGENT_EXPERIMENT, else the one with the collection's headline run.
    """
    return os.environ.get(
        "AGENT_EXPERIMENT",
        "pneuma" if collection == "fetaqa" else "characteristics_pneuma",
    )


def baseline_out_dir(experiment: str, collection: str) -> pathlib.Path:
    """Returns the default dir for sampled_baseline.py's rankings.

    Per experiment and collection, so none resumes from another's rankings.
    """
    return (
        paths.REPRODUCTION_RESULTS_DIR
        / "pneuma"
        / "baseline_out"
        / experiment
        / collection
    )


def find_agent_run(
    experiment: str, collection: str, query_type: str, runs_dir: pathlib.Path
) -> run_store.Run:
    """Returns the experiment's headline run.

    The search_filesystem arm with preprocessing on.
    """
    # One experiment only, so another's same-config run is not picked up.
    runs = [
        r
        for r in run_store.find_runs(
            experiment,
            runs_dir,
            where=lambda c: (
                c["benchmark"]["collection"] == collection
                and c["benchmark"]["query_type"] == query_type
                and c["arm"]["name"] == "search_filesystem"
                and c["preprocessing_on"]
            ),
        )
        if r.info()["status"] == "FINISHED"
    ]
    if not runs:
        raise RuntimeError(
            f"no agent run for experiment={experiment} "
            f"collection={collection} query_type={query_type} "
            "(run the agent first)"
        )
    return runs[0]
