"""The prompt text that varies by benchmark and arm."""

from collections.abc import Sequence
import dataclasses

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.preprocessing import pseudo_queries
from agentic_dataset_search.preprocessing import schema_expansion
from agentic_dataset_search.preprocessing import summarize_metadata
from agentic_dataset_search.preprocessing.subject_area import classify


@dataclasses.dataclass(frozen=True)
class BenchmarkText:
    """The prompt text that depends on the benchmark.

    files and metadata_files name the candidate's own files. The
    preprocessors' files are added at render time.
    """

    candidate: str
    corpus: str | None
    files: tuple[str, ...]
    metadata_files: tuple[str, ...]
    content_file: str
    batch_line: str  # what a batch command prints per candidate
    content_reads: str  # the deeper reads of the content file
    ranked: str


BENCHMARKS: dict[data_loader.Benchmark, BenchmarkText] = {
    "acordar": BenchmarkText(
        candidate=(
            "Each candidate is an RDF dataset from an open data portal."
        ),
        corpus=(
            "The candidates come from diverse open data portals covering "
            "domains such as government, health, education, environment, "
            "science, and economics."
        ),
        files=(
            "metadata.json: title, description, author, tags",
            "data.nt: the content, in RDF N-Triples",
        ),
        metadata_files=("metadata.json",),
        content_file="data.nt",
        batch_line=(
            "the title from metadata.json and a count of the query's terms "
            "in data.nt"
        ),
        content_reads=(
            "its head, its predicates, a grep and count for the query's "
            "terms, or a script that tallies a field"
        ),
        ranked=(
            "ranked_candidates: {result_count} candidates, most relevant "
            "first, drawn from those you graded {positive_grades}. A "
            "relevant candidate earns more the higher it sits and counts for "
            "nothing if left out, so keep searching while plausible "
            "candidates remain."
        ),
    ),
    "pneuma": BenchmarkText(
        candidate="Each candidate is a table, with a datasheet describing it.",
        corpus=None,
        files=(
            "data.csv: the content, its rows",
            "schema.json: its column names",
            "context.jsonl: its datasheet, as question and answer pairs",
        ),
        metadata_files=("schema.json", "context.jsonl"),
        content_file="data.csv",
        batch_line=(
            "the column names from schema.json and a count of the query's "
            "terms in data.csv"
        ),
        content_reads=(
            "its header and first rows, a grep and count for the query's "
            "terms, or a script that tallies a column"
        ),
        ranked=(
            "ranked_candidates: {result_count} candidates, the one most "
            "likely to answer the question first, drawn from those you "
            "graded {positive_grades}. A relevant candidate counts only if "
            "it sits at or near the top, so keep searching while plausible "
            "candidates remain."
        ),
    ),
}


# How candidates sit in the corpus, ending in "holding:".
CORPUS_INTRO = (
    "Each candidate is a subdirectory of the corpus named by its candidate "
    "ID, holding:"
)

# The search tool's bullet, with {indexed_files} and {sampled_rows}.
SEARCH_TOOL = (
    "search: lexical and semantic retrieval, fused and reranked. The lexical "
    "side indexes each candidate's {indexed_files} and its content in full. "
    "The semantic side and the reranker see the same files and a sample of "
    "about {sampled_rows} rows of its content. It scores the query as a "
    "whole, so two phrasings of one idea return nearly the same list. A "
    "candidate whose only match is a rare value deep in its content can "
    "surface, but ranks low."
)


@dataclasses.dataclass(frozen=True)
class ArmText:
    """The prompt text that depends on the arm: what tools the agent has."""

    with_search: bool
    with_shell: bool
    first_call: str  # the tool a round starts with
    corpus_access: str  # with {corpus_dir} and {work_dir}
    read_tool: str
    discover: str  # what one round does for a concept
    triage: str  # how a round's new IDs are triaged
    # With {batch_line}, {metadata_files}, {content_file} and {content_reads}.
    batch_read: str


_SHELL_ACCESS = (
    "Read-only, at {corpus_dir}. Use absolute paths in commands. Write "
    "intermediate files to {work_dir}."
)
_SHELL_READ = (
    "Read, cat: open a candidate's file. Read can take a range of lines."
)
_SHELL_BATCH_READ = (
    "One command over the batch prints a line or two per candidate from its "
    "files, such as {batch_line}, and that settles most grades. A candidate "
    "whose grade is still undecided gets a bounded, deeper read of the files "
    "that leave it undecided: for {content_file}, {content_reads}. When a "
    "batch leaves many candidates undecided, widen the batch line, with a "
    "second count or a sample row for all of them, rather than reading them "
    "one at a time. Grade each one you open by the Relevance section."
)
_SEARCH_TRIAGE = (
    "Triage the IDs it surfaced that you have not opened. Judge each by its "
    "label in the search result, or by its metadata read in one batch where "
    "the label is not enough. Drop only those whose label shows they are "
    "about something else: a plain label can hide a relevant candidate."
)

ARMS = {
    "search_filesystem": ArmText(
        with_search=True,
        with_shell=True,
        first_call="search",
        corpus_access=_SHELL_ACCESS,
        read_tool=_SHELL_READ,
        discover=(
            "Search at top_k 30 to 50, and grep the metadata files for its "
            "exact terms. Vary the concepts and entities between searches, "
            "not the wording."
        ),
        triage=_SEARCH_TRIAGE,
        batch_read=_SHELL_BATCH_READ,
    ),
    "filesystem": ArmText(
        with_search=False,
        with_shell=True,
        first_call="grep",
        corpus_access=_SHELL_ACCESS,
        read_tool=_SHELL_READ,
        discover=(
            "Grep the metadata files for its exact terms, its synonyms, and "
            "its other spellings and forms. List the matching IDs with -l, "
            "or count matches per candidate with -c, so a common term does "
            "not flood the output."
        ),
        triage=(
            "Triage the IDs it surfaced that you have not opened. Judge each "
            "by its metadata read in one batch. Drop only those whose "
            "metadata shows they are about something else: a plain "
            "description can hide a relevant candidate."
        ),
        batch_read=_SHELL_BATCH_READ,
    ),
    "search": ArmText(
        with_search=True,
        with_shell=False,
        first_call="search",
        corpus_access="Read-only, at {corpus_dir}.",
        read_tool="Read: open a candidate's file, in full or a range of lines.",
        discover=(
            "Search at top_k 30 to 50. Vary the concepts and entities "
            "between searches, not the wording."
        ),
        triage=_SEARCH_TRIAGE,
        batch_read=(
            "Read {metadata_files} of each, which settles most grades. A "
            "candidate whose grade is still undecided gets a bounded, deeper "
            "read of the files that leave it undecided, such as a range of "
            "lines of {content_file}. When a batch leaves many candidates "
            "undecided, widen what you Read of each rather than reading them "
            "one at a time. Grade each one you open by the Relevance section."
        ),
    ),
}


@dataclasses.dataclass(frozen=True)
class GeneratedFile:
    """A preprocessor's output file and what it holds."""

    name: str
    holds: str

    def line(self) -> str:
        """Returns the file's line in the corpus section."""
        return f"{self.name}: {self.holds}"


GENERATED_FILES = {
    summarize_metadata.MetadataSummarizer.name: GeneratedFile(
        summarize_metadata.MetadataSummarizer.output_file,
        "a short plain-language summary",
    ),
    pseudo_queries.PseudoQueryGenerator.name: GeneratedFile(
        pseudo_queries.PseudoQueryGenerator.output_file,
        "search queries a user might type to find it",
    ),
    schema_expansion.SchemaExpander.name: GeneratedFile(
        schema_expansion.SchemaExpander.output_file,
        "each column name with its unabbreviated form",
    ),
    classify.SubjectAreaClassifier.name: GeneratedFile(
        classify.SubjectAreaClassifier.output_file,
        "its OpenAlex domain, field, and subfield",
    ),
}

# The preprocessors whose files the index reads, as indexing/bm25_index.py
# and indexing/candidate_documents.py do.
INDEXED_PREPROCESSORS = (
    summarize_metadata.MetadataSummarizer.name,
    pseudo_queries.PseudoQueryGenerator.name,
    schema_expansion.SchemaExpander.name,
    classify.SubjectAreaClassifier.name,
)


def indexed_files(
    benchmark: data_loader.Benchmark, preprocessors: Sequence[str]
) -> tuple[str, ...]:
    """Returns the candidate files the search index reads, for this corpus.

    The candidate's metadata files, then the files of the preprocessors that
    ran and that the index reads.
    """
    return BENCHMARKS[benchmark].metadata_files + tuple(
        GENERATED_FILES[name].name
        for name in preprocessors
        if name in INDEXED_PREPROCESSORS
    )
