"""Each benchmark's own definition of relevance, for the agent and the judge.

The text is the benchmark authors' wording, so the agent's grades, the
judges' grades, and the benchmark's labels mean the same thing.
"""

import dataclasses

from agentic_dataset_search.benchmarks import data_loader


@dataclasses.dataclass(frozen=True)
class Relevance:
    """How a benchmark defines and scores relevance.

    Attributes:
        quoted: The authors' definition and scale, in their words. The
            judges and the assessors read this.
        definition: What the agent reads: quoted, plus for Pneuma our
            sentence on what answers a question.
        grades: The grade names in ascending order of relevance.
        scoring: How the benchmark's metric credits a ranking.
        recall: Why finding every relevant candidate matters here.
    """

    quoted: str
    definition: str
    grades: tuple[str, ...]
    scoring: str
    recall: str


# ACORDAR's annotators got this definition, adopted from TREC, and a 0-2
# scale, to apply "after comprehensively browsing both the metadata and data
# of the dataset". Both papers give the same sentence and scale and nothing
# more, so nothing more is added.
#
# Sources:
# - Lin et al., "ACORDAR: A Test Collection for Ad Hoc Content-Based (RDF)
#   Dataset Retrieval", SIGIR 2022, section 3.4, doi:10.1145/3477495.3531729
# - Chen et al., "ACORDAR 2.0: A Test Collection for Ad Hoc Dataset Retrieval
#   with Densely Pooled Datasets and Question-Style Queries", SIGIR 2024,
#   section 2.3.1, doi:10.1145/3626772.3657866
#
# Labeling: two annotators per pair, a third broke disagreements, and a
# three-way split became 1. Krippendorff's alpha was 0.59 (1.0) and 0.61
# (2.0). The papers' nDCG keeps the grades.
_ACORDAR_QUOTED = (
    "The benchmark's annotators judged each candidate by this "
    'definition: "If you were writing a report or developing an '
    "application on the subject of the topic and would use the "
    "information contained in the dataset in the report or application, "
    'then the dataset is relevant." They graded on a scale where 0 means '
    "irrelevant, 1 means partially relevant, and 2 means highly relevant, "
    "after reading both the metadata and the data."
)
_ACORDAR = Relevance(
    quoted=_ACORDAR_QUOTED,
    definition=_ACORDAR_QUOTED,
    grades=("irrelevant", "partially_relevant", "highly_relevant"),
    scoring=(
        "The ranking is scored like a search engine's with graded labels: a "
        "highly relevant candidate earns more than a partially relevant one "
        "at the same rank, credit shrinks the lower a candidate sits, a "
        "relevant candidate left out earns nothing, and a relevant candidate "
        "placed below irrelevant ones earns less than it would above them."
    ),
    recall=(
        "Most queries have several relevant candidates, many only partially "
        "relevant. Finding all of them matters more than finding one exact "
        "match."
    ),
)

# Pneuma's labels are binary: the tables that can answer the question.
#
# Source: Balaka et al., "Pneuma: Leveraging LLMs for Tabular Data
# Representation and Retrieval in an End-to-End System", SIGMOD 2025,
# arXiv:2504.09207
#
# - The two quoted sentences are from its sections 6 and 7.1.
# - The sentence on what answers a question paraphrases how the paper found
#   its labels: a table that "contains all the columns and values referenced
#   in the corresponding SQL query of the question" (6.1.3), or whose context
#   is "capable of answering a given question" (6.2.3). The agent sees
#   neither the SQL nor the paper's LLM check, so only the agent reads the
#   paraphrase. The judges grade by the quoted sentences.
# - The agent is not told whether a query asks about content or context.
#   Neither are Pneuma's own system and the hybrid baseline.
_PNEUMA_QUOTED = (
    'The benchmark defines relevance this way: "Each benchmark maps a '
    "question to a list of tables, where each individual table within "
    'the list can answer the question." and "while a question may have '
    "multiple relevant tables, any one of these tables is sufficient to "
    'answer the question fully."'
)
_PNEUMA = Relevance(
    quoted=_PNEUMA_QUOTED,
    definition=(
        f"{_PNEUMA_QUOTED} A candidate answers a question when its "
        "rows hold the columns and values the question refers to, or when "
        "its datasheet answers what the question asks about the candidate."
    ),
    grades=("irrelevant", "relevant"),
    scoring=(
        "The ranking is scored on whether a candidate that answers the "
        "question "
        "is at or near the top, so the candidate most likely to answer goes "
        "first and the rest are fallbacks."
    ),
    recall=(
        "Several candidates may answer a question, and any one of them "
        "suffices."
    ),
)

RELEVANCE: dict[data_loader.Benchmark, Relevance] = {
    "acordar": _ACORDAR,
    "pneuma": _PNEUMA,
}
