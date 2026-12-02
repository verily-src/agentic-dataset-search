"""Replays ACORDAR 2.0's published TREC run files as baseline runs.

    vendored run files --restrict to the agent's queries--> run store

- Source: the authors' run files, vendored at commit d8f0600. Their
  Lucene/MySQL stack is not rerun.
- Output: one run per method and query type, shaped like the agent runs.
- Env: AGENT_EXPERIMENT (default acordar, or e.g. pilot_acordar) names the
  agent experiment whose queries are ranked. Its pilot flag carries over.

Usage: PYTHONPATH=. python reproduction/acordar/baseline_runs.py
"""

import collections
import os
import pathlib

from agentic_dataset_search import paths
from agentic_dataset_search.runs import run_store

VENDOR = paths.ROOT / "reproduction" / "vendor" / "acordar"


def _find_agent_run(
    agent_experiment: str, query_type: str, runs_dir: pathlib.Path
) -> run_store.Run:
    """Returns the agent run whose sampled queries the baseline reuses.

    The headline run: the search_filesystem arm with preprocessing on.
    """
    # One experiment only, so another's same-config run is not picked up.
    runs = [
        r
        for r in run_store.find_runs(
            agent_experiment,
            runs_dir,
            where=lambda c: (
                c["benchmark"]["query_type"] == query_type
                and c["arm"]["name"] == "search_filesystem"
                and c["preprocessing_on"]
            ),
        )
        if r.info()["status"] == "FINISHED"
    ]
    if not runs:
        raise RuntimeError(
            f"no acordar agent run for experiment={agent_experiment} "
            f"query_type={query_type}"
        )
    return runs[0]


# Retriever key to run-file stem, for the default metadata+data variants.
METHODS = {
    "tfidf": "TFIDF",
    "bm25": "BM25",
    "lmd": "LMD",
    "fsdm": "FSDM",
    "dpr": "DPR",
    "colbert": "ColBERT",
}
QT_DIR = {"keyword": "keyword queries", "question": "question-style queries"}


def _question_qid(run_qid: str) -> str:
    """Maps a run-file question qid "N-M" to the agent's "N_q(M-1)".

    The run file's variant M is 1-based, the agent's 0-based.
    """
    kw, m = run_qid.split("-")
    return f"{kw}_q{int(m) - 1}"


def parse_run_file(path: pathlib.Path, query_type: str) -> dict[str, list[str]]:
    """Parses a run file into {query_id: candidate_ids by descending score}.

    Lines are TREC `qid Q0 cid rank score tag`, and the tag can contain a
    space, so only the first five fields are read.
    """
    ranked: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        qid, _q0, cid, _rank, score, *_tag = line.split()
        our_qid = qid if query_type == "keyword" else _question_qid(qid)
        ranked[our_qid].append((float(score), cid))
    return {
        q: [d for _s, d in sorted(v, key=lambda x: -x[0])]
        for q, v in ranked.items()
    }


def _log_run(
    agent_config: dict,
    query_type: str,
    method: str,
    query_results: list[dict],
    *,
    experiment: str,
    runs_dir: pathlib.Path,
) -> str:
    benchmark = agent_config["benchmark"]
    config = {
        "arm": {"name": f"baseline_{method}"},
        "benchmark": benchmark,
        "query_type": query_type,
        "query_sample": len(query_results),
        "seed": agent_config["seed"],
        "retriever": method,
        "pilot": agent_config["pilot"],
        # A baseline is deterministic, so it is never repeated.
        "repeat": None,
    }
    run_name = f"baseline-acordar-{query_type}-{method}"
    with run_store.start_run(experiment, run_name, config, runs_dir) as run:
        run.log_artifact(query_results, "query_results.json")
    return run_name


def log_baseline_runs(
    experiment: str, agent_experiment: str, runs_dir: pathlib.Path
) -> None:
    """Logs one baseline run per method and query type.

    - Restricts each run file to the sampled queries.
    - Cuts each ranking to as many candidates as the agent's arms return.
    """
    print("\n===== Logging baseline runs over the agent's queries =====")
    for query_type in ["keyword", "question"]:
        agent_run = _find_agent_run(agent_experiment, query_type, runs_dir)
        agent_qr = agent_run.load_artifact("query_results.json")
        query_ids = [r["query_id"] for r in agent_qr]
        result_count = agent_run.config["result_count"]

        for method, stem in METHODS.items():
            rankings = parse_run_file(
                VENDOR / "Baselines" / QT_DIR[query_type] / f"{stem}.txt",
                query_type,
            )
            predictions = {qid: rankings[qid] for qid in query_ids}
            query_results = [
                {
                    "query_id": qid,
                    "prediction": predictions[qid][:result_count],
                    "error": None,
                    "stats": {},
                }
                for qid in query_ids
            ]
            run_name = _log_run(
                agent_run.config,
                query_type,
                method,
                query_results,
                experiment=experiment,
                runs_dir=runs_dir,
            )
            print(f"  {run_name:34}")


def main() -> None:
    """Logs the baseline runs."""
    log_baseline_runs(
        experiment=os.environ.get("BASELINE_EXPERIMENT", "baseline_acordar"),
        agent_experiment=os.environ.get("AGENT_EXPERIMENT", "acordar"),
        runs_dir=pathlib.Path(
            os.environ.get("BASELINE_RUNS_DIR", paths.RUNS_DIR)
        ),
    )


if __name__ == "__main__":
    main()
