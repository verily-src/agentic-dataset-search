"""Pneuma's hybrid search, as its hybrid_search.py runs it.

Shared by faithfulness.py and sampled_baseline.py, so matching the paper
vouches for the baseline. Runs in Pneuma's retriever venv (run_repro.sh).
"""

import ast
import dataclasses
import pathlib

from benchmark_generator.context.utils import pipeline_initializer  # ty: ignore[unresolved-import] only in Pneuma's retriever venv
import bm25s
import chromadb  # ty: ignore[unresolved-import] only in Pneuma's retriever venv
from hybrid_retriever import HybridRetriever  # ty: ignore[unresolved-import] only in Pneuma's retriever venv
from hybrid_retriever import RerankingMode  # ty: ignore[unresolved-import] only in Pneuma's retriever venv
import Stemmer  # ty: ignore[unresolved-import] only in Pneuma's retriever venv
import torch

# hybrid_search.py's stemmer.
STEMMER = Stemmer.Stemmer("english")
_INDEX_NAME = "benchmark"


@dataclasses.dataclass(frozen=True)
class Settings:
    """hybrid_search.py's settings.

    n              how many times k docs each search returns
    alpha          the BM25 vs. vector weight in the fusion
    seed           the seed it passes to transformers.set_seed
    deterministic  whether it asks for deterministic CUDA there
    """

    n: int
    alpha: float
    seed: int
    deterministic: bool


def read_settings(retriever_dir: pathlib.Path) -> Settings:
    """Reads hybrid_search.py's settings from its source.

    Importing it would run its top-level code, which sets CUDA_VISIBLE_DEVICES.
    """
    tree = ast.parse((retriever_dir / "hybrid_search.py").read_text())
    values = {
        target.id: ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in ("ns", "alphas")
    }
    (set_seed,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "set_seed"
    ]
    ((n,), (alpha,)) = values["ns"], values["alphas"]
    keywords = {k.arg: ast.literal_eval(k.value) for k in set_seed.keywords}
    return Settings(
        n=n,
        alpha=alpha,
        seed=ast.literal_eval(set_seed.args[0]),
        deterministic=keywords.get("deterministic", False),
    )


@dataclasses.dataclass(frozen=True)
class Index:
    """The BM25 index and Chroma collection run_repro.sh built."""

    fts: bm25s.BM25
    collection: chromadb.Collection
    dictionary_id_bm25: dict[str, int]


def open_index(retriever_dir: pathlib.Path, collection: str) -> Index:
    """Opens the collection's indices, as their indexing scripts name them."""
    suffix = f"{collection}-schema_narrations-sample_rows-context"
    fts = bm25s.BM25.load(
        str(retriever_dir / f"indices/fulltext-index-{suffix}"),
        load_corpus=True,
    )
    return Index(
        fts=fts,
        collection=chromadb.PersistentClient(
            str(retriever_dir / f"indices/vector-index-{suffix}")
        ).get_collection(_INDEX_NAME),
        dictionary_id_bm25={
            datum["metadata"]["table"]: datum_idx
            for datum_idx, datum in enumerate(fts.corpus)
        },
    )


def retriever(judge_dir: pathlib.Path | None) -> HybridRetriever:
    """Returns a HybridRetriever with the LLM Judge, or without it for None."""
    if judge_dir is None:
        return HybridRetriever(None, RerankingMode.NONE)
    judge = pipeline_initializer.initialize_pipeline(
        str(judge_dir), torch.bfloat16
    )
    judge.tokenizer.pad_token_id = judge.model.config.eos_token_id
    judge.tokenizer.padding_side = "left"
    return HybridRetriever(judge, RerankingMode.LLM)


def search(
    question: str,
    question_embedding: list[float],
    *,
    index: Index,
    hybrid_retriever: HybridRetriever,
    k: int,
    settings: Settings,
) -> list[str]:
    """Returns the tables of the question's top k documents, in rank order.

    As Pneuma's own QueryProcessor.query returns them.
    """
    increased_k = k * settings.n
    query_tokens = bm25s.tokenize(
        question, stemmer=STEMMER, show_progress=False
    )
    bm25_res = index.fts.retrieve(
        query_tokens, k=increased_k, show_progress=False
    )
    vec_res = index.collection.query(
        query_embeddings=[question_embedding], n_results=increased_k
    )
    all_nodes = hybrid_retriever.retrieve(
        index.fts,
        index.collection,
        bm25_res,
        vec_res,
        increased_k,
        question,
        settings.alpha,
        query_tokens,
        question_embedding,
        index.dictionary_id_bm25,
    )
    return list(
        dict.fromkeys(table.split("_SEP_")[0] for table, _, _ in all_nodes[:k])
    )
