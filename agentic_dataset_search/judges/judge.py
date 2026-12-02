"""The relevance judges: one model request per (query, candidate) pair.

A benchmark's labels do not always match its own definition of relevance.
The judges grade by the definition to find where the labels fall short:

                 audits                     open case   effect on labels
  MissingJudge   returns the labels deny    grade down  fills a missing label
                                                        or raises a 0
  SpuriousJudge  untrusted positive labels  grade up    lowers a label to 0

Each grades in one direction only, so each audit's rate is a lower bound.
Judge holds what both share: card, definition, grading rules, prompt layout,
verdict schema, model, and store.

Part of the judges' source hash, so keep only grading code here.
"""

import abc
import dataclasses
import pathlib
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import override

import pydantic

from agentic_dataset_search.benchmarks import card_format
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.benchmarks import pneuma_datasheet
from agentic_dataset_search.benchmarks import relevance
from agentic_dataset_search.benchmarks import stopwords
from agentic_dataset_search.judges import card as card_lib
from agentic_dataset_search.judges import examples as examples_lib
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import labels as labels_lib
from agentic_dataset_search.shared import model_tasks
from agentic_dataset_search.shared.clients import llm

MAX_OUTPUT_TOKENS = 100000

CANDIDATE_KINDS: dict[data_loader.Benchmark, str] = {
    "acordar": "Each candidate is an RDF dataset.",
    "pneuma": "Each candidate is a table.",
}


def grade_labels(benchmark: data_loader.Benchmark) -> dict[int, str]:
    """Returns each grade's name, e.g. 1: partially relevant."""
    grades = relevance.RELEVANCE[benchmark].grades
    return {i: name.replace("_", " ") for i, name in enumerate(grades)}


def scale(benchmark: data_loader.Benchmark) -> str:
    """Returns the grade scale the verdict schema and the assessors see."""
    labels = ", ".join(
        f"{g} {name}" for g, name in grade_labels(benchmark).items()
    )
    return f"{labels}, as the Relevance section defines them."


# How to grade under the benchmark's definition. These rules are ours, shared
# by both judges and shown to the assessors.
GRADING: dict[data_loader.Benchmark, str] = {
    "acordar": (
        "- The topic is the query. Grade 2 when the dataset is about that "
        "topic. Grade 1 when it holds information on the topic but is about "
        "something broader, narrower or adjacent. Grade 0 when a report or "
        "application on the topic would use nothing in it.\n"
        "- A shared word is not relevance when it is used in another sense. "
        "A dataset can be relevant without sharing a word with the query.\n"
        "- Where the metadata and the data disagree, the data decides."
    ),
    "pneuma": (
        "- A table can answer the question when it holds the information "
        "the question asks for. The question is worded as a user would ask "
        "it, so the table's column names and spellings may differ from the "
        "question's words.\n"
        "- When the question asks about the table's provenance, the "
        "datasheet as written is what answers it.\n"
        "- A table answers the question only when it supplies what the "
        "question asks for."
    ),
}

_ROLE = (
    "You are a relevance assessor auditing the labels of a dataset-search "
    "benchmark."
)
_TASK = (
    "You grade one candidate for one query by the benchmark's own definition "
    "of relevance."
)

_QUOTE_FIRST = (
    "Quote the card lines that decide the grade, copied exactly, then give "
    "your reasoning, then the grade."
)
_QUOTES = (
    "Up to five lines of the card, copied exactly, that decide the grade. "
    "Empty when nothing in the card bears on the query."
)
_REASONING = (
    "In two or three sentences, why the grade follows from the quoted lines "
    "under the Relevance definition."
)


# quotes and reasoning come first so the judge grounds its grade in them.
class AcordarVerdict(pydantic.BaseModel):
    """Your relevance assessment of the candidate for the query."""

    quotes: list[str] = pydantic.Field(description=_QUOTES)
    reasoning: str = pydantic.Field(description=_REASONING)
    grade: Literal[0, 1, 2] = pydantic.Field(description=scale("acordar"))


class PneumaVerdict(pydantic.BaseModel):
    """Your relevance assessment of the candidate for the query."""

    quotes: list[str] = pydantic.Field(description=_QUOTES)
    reasoning: str = pydantic.Field(description=_REASONING)
    grade: Literal[0, 1] = pydantic.Field(description=scale("pneuma"))


Verdict = AcordarVerdict | PneumaVerdict
_VERDICT_MODELS: dict[data_loader.Benchmark, type[Verdict]] = {
    "acordar": AcordarVerdict,
    "pneuma": PneumaVerdict,
}


class Judge(model_tasks.ModelTask[ids.Pair, Verdict], abc.ABC):
    """A relevance judge that grades each pair with one request."""

    group = "judges"
    NAME: ClassVar[str]  # the judge's name and store directory
    PURPOSE: ClassVar[str]  # what the judge's audit looks for
    # How the judge settles a case the definition leaves open, per benchmark.
    STANCE: ClassVar[dict[data_loader.Benchmark, str]]
    source_files = (
        __file__,
        relevance.__file__,
        card_lib.__file__,
        examples_lib.__file__,
        card_format.__file__,
        extract_candidate_text.__file__,
        pneuma_datasheet.__file__,
        stopwords.__file__,
        stopwords.STOPWORDS_PATH,
    )

    def __init__(
        self,
        model: str,
        benchmark: data_loader.Benchmark,
        *,
        candidates_dir: pathlib.Path,
        card: card_lib.JudgeCard,
        reasoning: llm.Reasoning,
    ) -> None:
        """Initializes the judge. benchmark sets its definition and scale."""
        self.model = model
        self.benchmark = benchmark
        self.name = self.NAME
        self.candidates_dir = candidates_dir
        self.card = card
        self.reasoning = reasoning

    @classmethod
    @abc.abstractmethod
    def pairs(cls, labels: labels_lib.ScopeLabels) -> frozenset[ids.PairId]:
        """Returns the pairs this judge audits in the scope."""

    @classmethod
    @abc.abstractmethod
    def apply(
        cls, labels: dict[ids.PairId, int], grades: ids.Grades
    ) -> tuple[dict[ids.PairId, int], frozenset[ids.PairId]]:
        """Applies the judge's grades to the labels.

        Returns:
            The new labels, and the pairs whose label was raised or lowered.
        """

    @override
    def key(self, item: ids.Pair) -> str:
        return item.id.key

    @override
    def settings(self) -> dict[str, Any]:
        return {
            "card": dataclasses.asdict(self.card),
            "reasoning": dataclasses.asdict(self.reasoning),
        }

    def system_prompt(self) -> str:
        """Returns the purpose, definition, card guide, grading and examples."""
        examples = examples_lib.examples(self.benchmark, self.NAME)
        return (
            f"{_ROLE} {CANDIDATE_KINDS[self.benchmark]} {self.PURPOSE} "
            f"{_TASK}\n\n"
            f"## Relevance\n{relevance.RELEVANCE[self.benchmark].quoted}\n\n"
            f"## Card\n{card_lib.card_guide(self.benchmark, self.card)}\n\n"
            f"## Grading\n{GRADING[self.benchmark]}\n\n"
            f"{self.STANCE[self.benchmark]} {_QUOTE_FIRST}\n\n"
            f"## Examples\n{examples}"
        )

    @override
    def request(self, item: ids.Pair) -> llm.Request[Verdict]:
        card = card_lib.read_candidate_card(
            self.candidates_dir,
            item.id.candidate_id,
            item.query_text,
            self.card,
            item.datasheet_tag,
        )
        user = f"{card}\n\nQuery: {item.query_text}"
        return llm.Request(
            self.system_prompt(),
            user,
            _VERDICT_MODELS[self.benchmark],
            MAX_OUTPUT_TOKENS,
            self.reasoning,
        )


class MissingJudge(Judge):
    """Finds relevant candidates the labels miss or deny."""

    NAME = "missing"
    PURPOSE = (
        "The benchmark's labels miss some relevant candidates, and this "
        "audit looks for them."
    )
    _OPEN_CASE = (
        "The count of missed candidates must be a lower bound. Where the "
        "definition leaves a case open, grade down."
    )
    _UNSURE = "When unsure between two grades, give the lower one."
    STANCE: ClassVar[dict[data_loader.Benchmark, str]] = {
        "acordar": (
            f"{_OPEN_CASE} A dataset must fit the whole query to be "
            f"relevant, not only its subject. {_UNSURE}"
        ),
        "pneuma": (
            f"{_OPEN_CASE} The table must answer every part of the question. "
            f"{_UNSURE}"
        ),
    }

    @classmethod
    @override
    def pairs(cls, labels: labels_lib.ScopeLabels) -> frozenset[ids.PairId]:
        """Returns the returns the labels deny: unlabelled or an untrusted 0."""
        return labels.unlabelled_returns | (
            labels.zero_returns - labels.trusted
        )

    @classmethod
    @override
    def apply(
        cls, labels: dict[ids.PairId, int], grades: ids.Grades
    ) -> tuple[dict[ids.PairId, int], frozenset[ids.PairId]]:
        """Fills a missing label, or raises a 0 to the judged grade."""
        applied = dict(labels)
        raised = set()
        for pair, grade in grades.by_pair.items():
            if pair not in applied:
                applied[pair] = grade
            elif applied[pair] == 0 and grade > 0:
                applied[pair] = grade
                raised.add(pair)
        return applied, frozenset(raised)


class SpuriousJudge(Judge):
    """Finds labels that credit an irrelevant candidate."""

    NAME = "spurious"
    PURPOSE = (
        "The benchmark's labels credit some candidates that are not "
        "relevant, and this audit looks for them."
    )
    _OPEN_CASE = (
        "The count of wrongly credited candidates must be a lower bound. "
        "Where the definition leaves a case open, grade up."
    )
    _UNSURE = "When unsure between two grades, give the higher one."
    STANCE: ClassVar[dict[data_loader.Benchmark, str]] = {
        "acordar": (
            f"{_OPEN_CASE} A dataset that fits the query's subject is "
            f"relevant, even when it does not fit the whole query. {_UNSURE}"
        ),
        "pneuma": (
            f"{_OPEN_CASE} A table that answers most of the question is "
            f"relevant. {_UNSURE}"
        ),
    }

    @classmethod
    @override
    def pairs(cls, labels: labels_lib.ScopeLabels) -> frozenset[ids.PairId]:
        """Returns the positive labels that are not trusted."""
        return labels.positive_labels - labels.trusted

    @classmethod
    @override
    def apply(
        cls, labels: dict[ids.PairId, int], grades: ids.Grades
    ) -> tuple[dict[ids.PairId, int], frozenset[ids.PairId]]:
        """Lowers a positive label to 0 where the judge graded 0."""
        applied = dict(labels)
        lowered = set()
        for pair, grade in grades.by_pair.items():
            if grade == 0 and applied.get(pair, 0) > 0:
                applied[pair] = 0
                lowered.add(pair)
        return applied, frozenset(lowered)


JUDGES: tuple[type[Judge], ...] = (MissingJudge, SpuriousJudge)
