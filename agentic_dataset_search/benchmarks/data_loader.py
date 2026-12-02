"""Benchmark queries and ground truth for Pneuma and ACORDAR 2.0."""

import collections
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
import pathlib
import typing

from agentic_dataset_search.benchmarks import pneuma_datasheet
from agentic_dataset_search.benchmarks import sampling

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Query:
    """A benchmark query.

    parent_id groups queries that ask one need, so a sample keeps one:

      ACORDAR keyword   its own id
      ACORDAR question  the keyword query it rephrases, whose labels it shares
      Pneuma            its collection and question text, since Pneuma repeats
                        some questions verbatim, at times with different labels
    """

    query_id: str
    text: str
    parent_id: str


Benchmark = typing.Literal["acordar", "pneuma"]
BENCHMARKS: tuple[Benchmark, ...] = typing.get_args(Benchmark)

# Smallest to largest, the order tables list them in.
PneumaCollection = typing.Literal[
    "chembl_10K",
    "adventure_works",
    "public_bi",
    "chicago_10K",
    "fetaqa",
]
PNEUMA_COLLECTIONS: tuple[PneumaCollection, ...] = typing.get_args(
    PneumaCollection
)


def parse_benchmark(name: str) -> Benchmark:
    """Returns name as a Benchmark, or raises ValueError."""
    for benchmark in BENCHMARKS:
        if benchmark == name:
            return benchmark
    raise ValueError(
        f"Unknown benchmark {name!r}, expected one of {BENCHMARKS}"
    )


def parse_pneuma_collection(name: str) -> PneumaCollection:
    """Returns name as a PneumaCollection, or raises ValueError."""
    for collection in PNEUMA_COLLECTIONS:
        if collection == name:
            return collection
    raise ValueError(
        f"Unknown Pneuma collection {name!r}, expected one of "
        f"{PNEUMA_COLLECTIONS}"
    )


# The names Pneuma's published benchmark files use.
PNEUMA_COLLECTION_SHORT_NAMES: dict[PneumaCollection, str] = {
    "chicago_10K": "chicago",
    "public_bi": "public",
    "chembl_10K": "chembl",
    "fetaqa": "fetaqa",
    "adventure_works": "adventure",
}


def pneuma_collection_from_short_name(short_name: str) -> PneumaCollection:
    """Returns the collection for Pneuma's short name, e.g. chembl_10K."""
    full_names = {
        short: full for full, short in PNEUMA_COLLECTION_SHORT_NAMES.items()
    }
    if short_name not in full_names:
        raise ValueError(
            f"Unknown Pneuma collection {short_name!r}, expected one of "
            f"{sorted(full_names)}"
        )
    return full_names[short_name]


@dataclasses.dataclass
class GroundTruth:
    """A query's relevance labels, keyed by candidate id."""

    query_id: str
    relevant: dict[str, int]
    # Pneuma: the table the question was built from, if it is among the
    # labels. Empty for ACORDAR.
    source_tables: set[str]
    # Pneuma context questions: the tag of the datasheet question whose
    # answer the query was written from. None for every other query.
    source_datasheet_tag: str | None


@dataclasses.dataclass(frozen=True)
class QuerySet:
    """Queries and their ground truth, keyed by query_id."""

    queries: list[Query]
    ground_truth: dict[str, GroundTruth]


def _filter_by_max_relevant(query_set: QuerySet, max_relevant: int) -> QuerySet:
    """Drops queries with more than max_relevant labels of grade > 0."""
    kept_ids = {
        q.query_id
        for q in query_set.queries
        if sum(
            grade > 0
            for grade in query_set.ground_truth[q.query_id].relevant.values()
        )
        <= max_relevant
    }
    dropped = len(query_set.queries) - len(kept_ids)
    if dropped:
        logger.info(
            "Filtered out %d queries with >%d relevant candidates",
            dropped,
            max_relevant,
        )
    return QuerySet(
        queries=[q for q in query_set.queries if q.query_id in kept_ids],
        ground_truth={
            k: v for k, v in query_set.ground_truth.items() if k in kept_ids
        },
    )


# query_type -> (benchmark directory, question field). BX asks about a
# table's context, BC its content. 2 is the harder rephrasing of 1.
PNEUMA_QUERY_TYPES = {
    "bx1": ("context", "question_bx1"),
    "bx2": ("context", "question_bx2"),
    "bc1": ("content", "question_from_sql_1"),
    "bc2": ("content", "question"),
}


def load_pneuma_queries(
    data_dir: pathlib.Path,
    collections: Sequence[PneumaCollection] | None,
    query_type: str,
) -> QuerySet:
    """Loads every Pneuma query of the query type with its ground truth.

    Args:
        data_dir: The directory holding pneuma/benchmarks/.
        collections: Which collections to load, or None for all of them.
        query_type: A key of PNEUMA_QUERY_TYPES.
    """
    if collections is None:
        collections = PNEUMA_COLLECTIONS

    if query_type not in PNEUMA_QUERY_TYPES:
        raise ValueError(
            f"Unknown Pneuma query_type {query_type!r}, expected one of "
            f"{tuple(PNEUMA_QUERY_TYPES)}."
        )
    kind, question_key = PNEUMA_QUERY_TYPES[query_type]

    benchmark_dir = data_dir / "pneuma" / "benchmarks" / kind
    if not benchmark_dir.exists():
        raise FileNotFoundError(
            f"Benchmark directory not found: {benchmark_dir}"
        )

    queries: list[Query] = []
    ground_truth: dict[str, GroundTruth] = {}

    for collection in collections:
        short_name = PNEUMA_COLLECTION_SHORT_NAMES[collection]
        if kind == "context":
            jsonl_path = benchmark_dir / short_name / f"bx_{short_name}.jsonl"
        else:
            jsonl_path = benchmark_dir / f"{collection}.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Benchmark file not found: {jsonl_path}")

        with jsonl_path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                record = json.loads(line)
                question_text = record[question_key]
                answer_tables = record["answer_tables"]
                if not question_text or not answer_tables:
                    raise ValueError(
                        f"{jsonl_path} line {idx + 1} has an empty "
                        f"{question_key} or answer_tables"
                    )

                # The table the question was built from:
                #   content  the SQL's source table
                #   context  the table whose datasheet it was written from
                source_datasheet_tag = None
                if kind == "content":
                    source_table = record["meta"]["table_id"]
                else:
                    # e.g. table_6438_SEP_contexts-34: the table, then the
                    # datasheet question's index.
                    source_table, context = record["context_id"].split("_SEP_")
                    source_datasheet_tag = (
                        pneuma_datasheet.PNEUMA_DATASHEET_QUESTIONS[
                            int(context.removeprefix("contexts-"))
                        ].tag
                    )
                source_tables = (
                    {source_table} if source_table in answer_tables else set()
                )

                query_id = f"{collection}_{idx}"
                queries.append(
                    Query(
                        query_id=query_id,
                        text=question_text,
                        parent_id=f"{collection}/{question_text.strip()}",
                    )
                )
                ground_truth[query_id] = GroundTruth(
                    query_id=query_id,
                    relevant=dict.fromkeys(answer_tables, 1),
                    source_tables=source_tables,
                    source_datasheet_tag=source_datasheet_tag,
                )

        logger.info(
            "Loaded %d queries from %s",
            len([q for q in queries if q.query_id.startswith(collection)]),
            collection,
        )

    logger.info("Total Pneuma queries loaded: %d", len(queries))
    return QuerySet(queries=queries, ground_truth=ground_truth)


def _load_acordar_qrels(qrels_path: pathlib.Path) -> dict[str, dict[str, int]]:
    """Parses a TREC qrels file into {query_id: {candidate_id: grade}}."""
    qrels: dict[str, dict[str, int]] = collections.defaultdict(dict)
    with qrels_path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(
                    f"{qrels_path} line {number} is not a TREC qrel: {line!r}"
                )
            query_id, _, candidate_id, relevance = parts
            qrels[query_id][candidate_id] = int(relevance)
    return dict(qrels)


def load_acordar_queries(data_dir: pathlib.Path, query_type: str) -> QuerySet:
    """Loads every ACORDAR 2.0 query of the query type with its ground truth.

    Args:
        data_dir: The directory holding acordar/benchmarks/.
        query_type: "keyword" or "question".
    """
    benchmark_dir = data_dir / "acordar" / "benchmarks"
    if not benchmark_dir.exists():
        raise FileNotFoundError(
            f"Benchmark directory not found: {benchmark_dir}"
        )

    qrels_path = benchmark_dir / "qrels.txt"
    if not qrels_path.exists():
        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")
    qrels = _load_acordar_qrels(qrels_path)

    queries: list[Query] = []
    ground_truth: dict[str, GroundTruth] = {}

    if query_type == "keyword":
        queries_path = benchmark_dir / "all_queries.txt"
        if not queries_path.exists():
            raise FileNotFoundError(f"Queries file not found: {queries_path}")

        with queries_path.open(encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) != 2:
                    raise ValueError(
                        f"{queries_path} line {number} is not a "
                        f"tab-separated query: {line!r}"
                    )
                query_id, query_text = parts
                queries.append(
                    Query(
                        query_id=query_id,
                        text=query_text.strip(),
                        parent_id=query_id,
                    )
                )
                ground_truth[query_id] = GroundTruth(
                    query_id=query_id,
                    relevant=qrels[query_id],
                    source_tables=set(),
                    source_datasheet_tag=None,
                )

    elif query_type == "question":
        questions_path = benchmark_dir / "question_queries.json"
        if not questions_path.exists():
            raise FileNotFoundError(
                f"Question queries not found: {questions_path}"
            )

        with questions_path.open(encoding="utf-8") as f:
            question_data = json.load(f)

        for record in question_data:
            parent_qid = str(record["query_id"])
            questions = record["questions"]
            parent_qrels = qrels[parent_qid]

            for q_idx, question_text in enumerate(questions):
                qid = f"{parent_qid}_q{q_idx}"
                queries.append(
                    Query(
                        query_id=qid, text=question_text, parent_id=parent_qid
                    )
                )
                # A copy, so labels added to one question never reach its
                # siblings.
                ground_truth[qid] = GroundTruth(
                    query_id=qid,
                    relevant=dict(parent_qrels),
                    source_tables=set(),
                    source_datasheet_tag=None,
                )

    else:
        raise ValueError(
            f"Unknown ACORDAR query_type {query_type!r}, expected 'keyword' "
            "or 'question'."
        )

    logger.info("Loaded %d ACORDAR %s queries", len(queries), query_type)
    return QuerySet(queries=queries, ground_truth=ground_truth)


def scope_query_sample(
    query_sample: int | Mapping[str, int] | None, query_type: str
) -> int | None:
    """Returns the sample size for a query type.

    query_sample is one size for every query type, or a size per query type.
    """
    if isinstance(query_sample, Mapping):
        return query_sample[query_type]
    return query_sample


def sample_queries(
    query_set: QuerySet,
    sample_n: int | None,
    seed: int,
    max_relevant_per_query: int | None,
) -> QuerySet:
    """Returns the queries a run evaluates.

      query_set
        -> keep queries with <= max_relevant_per_query relevant candidates
        -> seeded shuffle, at most one query per parent_id
        -> first sample_n

    A step is skipped when its value is None. Queries asking one need are
    not independent, hence one per parent. A smaller sample_n under the same
    seed is a prefix of a larger one.
    """
    if max_relevant_per_query is not None:
        query_set = _filter_by_max_relevant(query_set, max_relevant_per_query)
    sampled = sampling.sample_one_per_group(
        query_set.queries,
        sample_n,
        seed,
        key=lambda q: q.query_id,
        group=lambda q: q.parent_id,
    )
    sampled_ids = {q.query_id for q in sampled}
    return QuerySet(
        queries=sampled,
        ground_truth={
            k: v for k, v in query_set.ground_truth.items() if k in sampled_ids
        },
    )


def load_queries(
    benchmark_name: Benchmark,
    data_dir: pathlib.Path,
    query_type: str,
    collections: Sequence[PneumaCollection] | None,
) -> QuerySet:
    """Loads every query of the benchmark's query type with its ground truth.

    collections applies to Pneuma only, and None loads all of them.
    """
    data_dir = pathlib.Path(data_dir)
    if benchmark_name == "pneuma":
        return load_pneuma_queries(
            data_dir, collections=collections, query_type=query_type
        )
    if benchmark_name == "acordar":
        return load_acordar_queries(data_dir, query_type=query_type)
    raise ValueError(f"Unknown benchmark: {benchmark_name}")


def get_candidate_ids(candidates_dir: pathlib.Path) -> list[str]:
    """Returns the sorted candidate ids in a candidates directory."""
    candidates_dir = pathlib.Path(candidates_dir)
    if not candidates_dir.exists():
        raise FileNotFoundError(
            f"Candidates directory not found: {candidates_dir}"
        )
    return sorted(d.name for d in candidates_dir.iterdir() if d.is_dir())
