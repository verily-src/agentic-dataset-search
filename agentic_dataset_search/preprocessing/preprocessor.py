"""The preprocessor tasks, which ask a model about each candidate dir.

Preprocessor            one question per candidate dir
  +-- CardPreprocessor  the question is the candidate card
  +-- FilePreprocessor  the answer is a file in the corpus
"""

import abc
import collections
import concurrent.futures
import dataclasses
import pathlib
from typing import Any
from typing import ClassVar
from typing import override

import pydantic

from agentic_dataset_search.benchmarks import card_format
from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.benchmarks import pneuma_datasheet
from agentic_dataset_search.preprocessing import candidate_card
from agentic_dataset_search.shared import model_tasks
from agentic_dataset_search.shared.clients import llm


class Preprocessor[T: pydantic.BaseModel](
    model_tasks.ModelTask[pathlib.Path, T]
):
    """Asks the model about one candidate dir."""

    group = "preprocessing"
    name: str
    output_model: type[T]

    def __init__(self, model: str) -> None:
        """Initializes the preprocessor."""
        self.model = model

    @override
    def key(self, item: pathlib.Path) -> str:
        return item.name

    def stored_entries(
        self, corpus_parts: tuple[str, ...], candidate_dirs: list[pathlib.Path]
    ) -> list[model_tasks.Entry]:
        """Returns the stored entry per candidate dir.

        Raises:
            RuntimeError: The answers are missing or stale.
        """
        try:
            return model_tasks.load_stored(self, corpus_parts, candidate_dirs)
        except (
            model_tasks.MissingOutputsError,
            model_tasks.StaleOutputsError,
        ) as e:
            benchmark, *collection = corpus_parts
            command = (
                "python -m agentic_dataset_search.preprocessing "
                f"benchmark={benchmark}"
                + "".join(f" benchmark.collection={c}" for c in collection)
            )
            raise RuntimeError(f"{e} Run `{command}`.") from e


MAX_OUTPUT_TOKENS = 24000

# The files besides a card preprocessor's own whose contents change its answers.
CARD_SOURCE_FILES = (
    __file__,
    candidate_card.__file__,
    card_format.__file__,
    extract_candidate_text.__file__,
    pneuma_datasheet.__file__,
)


class CardPreprocessor[T: pydantic.BaseModel](Preprocessor[T]):
    """Asks one question about the candidate card.

    Subclasses set task_prompt and add CARD_SOURCE_FILES to their
    source_files.
    """

    task_prompt: ClassVar[str]

    def __init__(
        self,
        model: str,
        card: candidate_card.PreprocessingCard,
        reasoning: llm.Reasoning,
    ) -> None:
        """Initializes the preprocessor."""
        super().__init__(model)
        self.card = card
        self.reasoning = reasoning

    @override
    def settings(self) -> dict[str, Any]:
        return {
            "card": dataclasses.asdict(self.card),
            "reasoning": dataclasses.asdict(self.reasoning),
        }

    def system_prompt(self) -> str:
        """Returns the role, then the card guide and task under headings."""
        return (
            "You describe one dataset from the corpus of a dataset search "
            "engine.\n\n"
            f"## Card\n{candidate_card.card_guide(self.card)}\n\n"
            f"## Task\n{self.task_prompt}"
        )

    @override
    def request(self, item: pathlib.Path) -> llm.Request[T]:
        card = candidate_card.read_candidate_card(item, self.card)
        return llm.Request(
            self.system_prompt(),
            card,
            self.output_model,
            max_tokens=MAX_OUTPUT_TOKENS,
            reasoning=self.reasoning,
        )


class FilePreprocessor[T: pydantic.BaseModel](Preprocessor[T]):
    """A preprocessor whose answer is rendered as output_file."""

    output_file: ClassVar[str]

    @abc.abstractmethod
    def render(self, candidate_dir: pathlib.Path, answer: T) -> str:
        """Returns the text of output_file."""

    def stored_outputs(
        self, corpus_parts: tuple[str, ...], candidate_dirs: list[pathlib.Path]
    ) -> dict[str, str]:
        """Returns {candidate id: output_file text} from the stored answers.

        A refused candidate has no file.
        """
        entries = self.stored_entries(corpus_parts, candidate_dirs)
        return {
            candidate_dir.name: self.render(
                candidate_dir, self.output_model.model_validate(entry.answer)
            )
            for candidate_dir, entry in zip(
                candidate_dirs, entries, strict=True
            )
            if isinstance(entry, model_tasks.Answered)
        }


def preprocess(
    preprocessors: list[Preprocessor],
    corpus_parts: tuple[str, ...],
    candidate_dirs: list[pathlib.Path],
) -> None:
    """Stores every preprocessor's answers, asking only about the missing.

    They run at once, since each mostly waits on its batch.

    Raises:
        BaseExceptionGroup: Some preprocessors failed, after the rest finished.
    """
    with concurrent.futures.ThreadPoolExecutor(len(preprocessors)) as pool:
        futures = [
            pool.submit(
                model_tasks.load_or_compute,
                p,
                corpus_parts,
                candidate_dirs,
                meta=None,
                stored_answer=model_tasks.full_answer,
            )
            for p in preprocessors
        ]
    errors = [e for f in futures if (e := f.exception()) is not None]
    if errors:
        raise BaseExceptionGroup("some preprocessors failed", errors)


def stored_outputs(
    preprocessors: list[FilePreprocessor],
    corpus_parts: tuple[str, ...],
    candidate_dirs: list[pathlib.Path],
) -> dict[str, dict[str, str]]:
    """Returns {candidate id: {output file: text}} from the stored answers.

    Raises:
        RuntimeError: A preprocessor's answers are missing or stale.
    """
    files: collections.defaultdict[str, dict[str, str]] = (
        collections.defaultdict(dict)
    )
    for p in preprocessors:
        for candidate_id, text in p.stored_outputs(
            corpus_parts, candidate_dirs
        ).items():
            files[candidate_id][p.output_file] = text
    return dict(files)
