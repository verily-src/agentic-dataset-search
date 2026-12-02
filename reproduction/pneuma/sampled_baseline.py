"""Ranks the corpus with Pneuma's full system over the queries the agent saw.

- Source: pneuma_full, the system Pneuma's paper reports: hybrid search with
  the LLM Judge, from pneuma_search.py.
- Output: one rankings file per query type, in the agent's query_results
  schema.
- Env: runs in Pneuma's retriever venv (run_repro.sh). AGENT_EXPERIMENT
  names the agent experiment whose queries it ranks.
"""

from collections.abc import Callable
import dataclasses
import importlib.util
import json
import os
import pathlib
import types

import numpy as np
import transformers

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import data_loader
from reproduction.pneuma import agent_run
from reproduction.pneuma import pneuma_search

PNEUMA_ROOT = paths.ROOT / "reproduction/vendor/pneuma"
QWEN_DIR = PNEUMA_ROOT / "experiments" / "models" / "qwen"
RETRIEVER = "pneuma_full"

# Query type to Pneuma's get_question_key args: benchmark_type, use_rephrased.
QUERY_TYPE_SPEC = {
    "bc1": ("content", False),
    "bc2": ("content", True),
    "bx1": ("context", False),
    "bx2": ("context", True),
}
# Pneuma's k counts documents, and a table has several. 60 docs give about 20
# tables, the agent's ranking length.
K = 60


def _import_pneuma(
    retriever_dir: pathlib.Path, name: str, filename: str
) -> types.ModuleType:
    """Loads one of Pneuma's hyphen-named retrieval scripts as a module."""
    spec = importlib.util.spec_from_file_location(
        name, retriever_dir / filename
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {retriever_dir / filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclasses.dataclass(frozen=True)
class _Settings:
    """The run's settings from the environment, and what they determine.

    collection        Pneuma's short name (e.g. chembl), which context dirs
                      and indices use
    content_name      the full corpus name (e.g. chembl_10K), which content
                      benchmark files use
    query_types       the query types to rank
    agent_experiment  the agent experiment whose queries are ranked
    out_dir           where the rankings go
    runs_dir          where the agent runs are
    smoke_limit       queries per query type for a smoke test, 0 for all
    bench_file        benchmark_type -> Pneuma's benchmark file
    retriever_dir     Pneuma's retriever dir, whose embeddings/ holds the
                      question embeddings run_repro.sh produced
    get_question_key  Pneuma's own question-field mapping
    """

    collection: str
    content_name: str
    query_types: list[str]
    agent_experiment: str
    out_dir: pathlib.Path
    runs_dir: pathlib.Path
    smoke_limit: int
    bench_file: dict[str, pathlib.Path]
    retriever_dir: pathlib.Path
    get_question_key: Callable[[str, bool], tuple[str, object]]


def _read_settings() -> _Settings:
    """Reads the settings from the environment."""
    retriever_dir = pathlib.Path(
        os.environ.get(
            "PNEUMA_RETRIEVER", PNEUMA_ROOT / "experiments/pneuma_retriever"
        )
    )
    keyword_search = _import_pneuma(
        retriever_dir, "pneuma_keyword_search", "keyword-search.py"
    )
    collection = os.environ.get("PNEUMA_COLLECTION")
    if not collection:
        raise SystemExit(
            "set PNEUMA_COLLECTION (fetaqa|chembl|chicago|adventure|public)"
        )
    query_types = [
        qt
        for qt in os.environ.get("PNEUMA_QUERY_TYPES", "bc2,bx2").split(",")
        if qt
    ]
    content_name = data_loader.pneuma_collection_from_short_name(collection)
    agent_experiment = agent_run.agent_experiment(content_name)
    bench_dir = paths.DATA_DIR / "pneuma" / "benchmarks"
    return _Settings(
        collection=collection,
        content_name=content_name,
        query_types=query_types,
        agent_experiment=agent_experiment,
        out_dir=pathlib.Path(
            os.environ.get(
                "BASELINE_OUT",
                agent_run.baseline_out_dir(agent_experiment, collection),
            )
        ),
        runs_dir=pathlib.Path(
            os.environ.get("BASELINE_RUNS_DIR", paths.RUNS_DIR)
        ),
        smoke_limit=int(os.environ.get("BASELINE_SMOKE_LIMIT", "0")),
        bench_file={
            "content": bench_dir / f"content/{content_name}.jsonl",
            "context": bench_dir
            / f"context/{collection}/bx_{collection}.jsonl",
        },
        retriever_dir=retriever_dir,
        get_question_key=keyword_search.get_question_key,
    )


def query_results_schema(
    queries: list[dict], predictions: dict[str, list[str]]
) -> list[dict]:
    """Returns the rankings in the agent's query_results schema."""
    return [
        {
            "query_id": q["query_id"],
            "prediction": predictions[q["query_id"]],
            "error": None,
            "stats": {},
        }
        for q in queries
    ]


@dataclasses.dataclass(frozen=True)
class _QueryType:
    """One query type's agent queries and the ranking length.

    rows   each query's row in Pneuma's benchmark file
    texts  each query's question text from that row
    """

    query_type: str
    queries: list[dict]
    rows: list[int]
    texts: list[str]
    result_count: int


def _query_type(query_type: str, settings: _Settings) -> _QueryType:
    """Loads the agent run's queries with Pneuma's question text."""
    run = agent_run.find_agent_run(
        settings.agent_experiment,
        settings.content_name,
        query_type,
        settings.runs_dir,
    )
    queries = run.load_artifact("query_results.json")
    if not isinstance(queries, list):
        raise TypeError(f"{run.run_id} query_results.json is not a list")
    if settings.smoke_limit:
        queries = queries[: settings.smoke_limit]
    # A query_id is f"{collection}_{row}", its row in Pneuma's benchmark.
    qkey, _ = settings.get_question_key(*QUERY_TYPE_SPEC[query_type])
    bench_lines = (
        settings.bench_file[QUERY_TYPE_SPEC[query_type][0]]
        .read_text()
        .splitlines()
    )
    rows = [int(q["query_id"].rsplit("_", 1)[1]) for q in queries]
    return _QueryType(
        query_type=query_type,
        queries=queries,
        rows=rows,
        texts=[json.loads(bench_lines[row])[qkey] for row in rows],
        # Rankings as long as the agent's.
        result_count=run.config["result_count"],
    )


def _out_file(qt: _QueryType, settings: _Settings) -> pathlib.Path:
    return settings.out_dir / f"{qt.query_type}__{RETRIEVER}.json"


def _is_current(qt: _QueryType, settings: _Settings) -> bool:
    """Returns whether the saved rankings are of exactly the agent's queries."""
    out = _out_file(qt, settings)
    if not out.exists():
        return False
    saved = json.loads(out.read_text())["query_results"]
    return [q["query_id"] for q in saved] == [q["query_id"] for q in qt.queries]


def _emit(
    qt: _QueryType, ranking: Callable[[int], list[str]], settings: _Settings
) -> None:
    """Writes pneuma_full's rankings for the query type."""
    payload = {
        "retriever": RETRIEVER,
        "collection": settings.content_name,
        "query_type": qt.query_type,
        "query_results": query_results_schema(
            qt.queries,
            {q["query_id"]: ranking(i) for i, q in enumerate(qt.queries)},
        ),
    }
    out = _out_file(qt, settings)
    out.write_text(json.dumps(payload, indent=2))
    print(f"{qt.query_type:4} {RETRIEVER} -> {out.name}")


def _pneuma_full(
    qt: _QueryType,
    *,
    settings: _Settings,
    index: pneuma_search.Index,
    hybrid_retriever: object,
    search_settings: pneuma_search.Settings,
) -> list[list[str]]:
    """Ranks each query's tables by Pneuma's hybrid search with its judge."""
    benchmark_type, use_rephrased = QUERY_TYPE_SPEC[qt.query_type]
    embed_questions = np.loadtxt(
        settings.retriever_dir
        / f"embeddings/embed-{settings.collection}-questions-"
        f"{benchmark_type}-{use_rephrased}.txt"
    )
    return [
        pneuma_search.search(
            question,
            embed_questions[row].tolist(),
            index=index,
            hybrid_retriever=hybrid_retriever,
            k=K,
            settings=search_settings,
        )[: qt.result_count]
        for row, question in zip(qt.rows, qt.texts, strict=True)
    ]


def main() -> None:
    """Writes every ranking not yet saved for the agent run's queries."""
    settings = _read_settings()
    search_settings = pneuma_search.read_settings(settings.retriever_dir)
    transformers.set_seed(
        search_settings.seed, deterministic=search_settings.deterministic
    )
    settings.out_dir.mkdir(parents=True, exist_ok=True)
    # Only query types without current rankings are computed.
    missing = [
        qt
        for qt in (_query_type(t, settings) for t in settings.query_types)
        if not _is_current(qt, settings)
    ]
    if not missing:
        print("all query types have rankings of the agent's queries, skipping")
        return
    index = pneuma_search.open_index(
        settings.retriever_dir, settings.collection
    )
    hybrid_retriever = pneuma_search.retriever(QWEN_DIR)
    for qt in missing:
        ranks = _pneuma_full(
            qt,
            settings=settings,
            index=index,
            hybrid_retriever=hybrid_retriever,
            search_settings=search_settings,
        )
        _emit(qt, ranks.__getitem__, settings)


if __name__ == "__main__":
    main()
