"""Replays sampled_baseline.py's rankings as baseline runs in the run store.

- Source: the rankings files, one per (query type, retriever).
- Output: one run each, shaped like the agent runs. Its config reuses the
  matching agent run's:
    benchmark block  so union adjudication lines up
    pilot flag       so a pilot's baselines are scored only by the power
                     analysis
- Env: runs in the agentic_dataset_search env. PNEUMA_COLLECTION and
  AGENT_EXPERIMENT pick the rankings and the agent runs they ranked.
  BASELINE_OUT and BASELINE_RUNS_DIR point a smoke run at throwaway dirs.
"""

import json
import os
import pathlib

from agentic_dataset_search import paths
from agentic_dataset_search.runs import run_store
from reproduction.pneuma import agent_run


def log_run(
    payload: dict,
    *,
    experiment: str,
    agent_experiment: str,
    runs_dir: pathlib.Path,
) -> run_store.Run:
    """Logs one rankings file from sampled_baseline.py as a baseline run."""
    query_type, retriever = payload["query_type"], payload["retriever"]
    agent_config = agent_run.find_agent_run(
        agent_experiment, payload["collection"], query_type, runs_dir
    ).config
    config = {
        "arm": {"name": f"baseline_{retriever}"},
        "benchmark": agent_config["benchmark"],
        "query_type": query_type,
        "query_sample": len(payload["query_results"]),
        "seed": agent_config["seed"],
        "retriever": retriever,
        "pilot": agent_config["pilot"],
        # A baseline is deterministic, so it is never repeated.
        "repeat": None,
    }
    run_name = (
        f"baseline-pneuma-{payload['collection']}-{query_type}-{retriever}"
    )
    with run_store.start_run(experiment, run_name, config, runs_dir) as run:
        run.log_artifact(payload["query_results"], "query_results.json")
    return run


def main() -> None:
    """Logs every rankings file for the collection."""
    collection = os.environ.get("PNEUMA_COLLECTION")
    if not collection:
        raise SystemExit(
            "set PNEUMA_COLLECTION (fetaqa|chembl|chicago|adventure|public)"
        )
    agent_experiment = agent_run.agent_experiment(collection)
    out_dir = pathlib.Path(
        os.environ.get(
            "BASELINE_OUT",
            agent_run.baseline_out_dir(agent_experiment, collection),
        )
    )
    runs_dir = pathlib.Path(os.environ.get("BASELINE_RUNS_DIR", paths.RUNS_DIR))
    experiment = os.environ.get("BASELINE_EXPERIMENT", "baseline_pneuma")
    files = sorted(out_dir.glob("*__*.json"))
    if not files:
        raise SystemExit(
            f"No rankings files in {out_dir}. Run sampled_baseline.py first."
        )
    for f in files:
        run = log_run(
            json.loads(f.read_text()),
            experiment=experiment,
            agent_experiment=agent_experiment,
            runs_dir=runs_dir,
        )
        print(f"{run.info()['run_name']:38} -> {run.run_id}")


if __name__ == "__main__":
    main()
