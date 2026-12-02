"""The prompts an agent arm runs with.

  system.md      the template, with $slots for what varies -----+
  text.py        the benchmark's and the arm's phrases ---------+--> render
  examples/*.md  the benchmark's and the arm's worked example --+

- The system prompt is rendered per query, since it gives the query's
  sandbox paths.
- The user prompt is the query, labeled as one.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
import string

from agentic_dataset_search.agents.prompts import examples
from agentic_dataset_search.agents.prompts import text
from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import relevance
from agentic_dataset_search.preprocessing.subject_area import classify

_TEMPLATE = string.Template(
    pathlib.Path(__file__).with_name("system.md").read_text()
)


@dataclasses.dataclass(frozen=True)
class SystemPrompt:
    """An arm's system prompt on a benchmark's corpus.

    Raises:
        ValueError: The arm runs no agent.
    """

    arm: str
    benchmark: data_loader.Benchmark
    preprocessors: tuple[str, ...]
    result_count: int
    sampled_rows: int

    def __post_init__(self) -> None:
        if self.arm not in text.ARMS:
            raise ValueError(f"arm {self.arm} runs no agent")

    def render(self, sandbox_dir: pathlib.Path) -> str:
        """Returns the system prompt for the query in sandbox_dir."""
        bm = text.BENCHMARKS[self.benchmark]
        arm = text.ARMS[self.arm]
        definition = relevance.RELEVANCE[self.benchmark]
        generated = [text.GENERATED_FILES[name] for name in self.preprocessors]
        subject_area = text.GENERATED_FILES[classify.SubjectAreaClassifier.name]
        positive_grades = " or ".join(definition.grades[1:])
        return _TEMPLATE.substitute(
            candidate=bm.candidate,
            scoring=definition.scoring,
            recall=definition.recall,
            definition=definition.definition,
            grades=_grade_list(definition.grades),
            positive_grades=positive_grades,
            corpus_access=arm.corpus_access.format(
                corpus_dir=sandbox_dir / "corpus", work_dir=sandbox_dir
            ),
            corpus_about=" ".join(
                p for p in (bm.corpus, text.CORPUS_INTRO) if p is not None
            ),
            files=_bullets([*bm.files, *(g.line() for g in generated)]),
            search_tool=(
                _bullets(
                    [
                        text.SEARCH_TOOL.format(
                            indexed_files=_join(
                                text.indexed_files(
                                    self.benchmark, self.preprocessors
                                )
                            ),
                            sampled_rows=self.sampled_rows,
                        )
                    ]
                )
                + "\n"
                if arm.with_search
                else ""
            ),
            grep_tools=(
                self._grep_tools(generated, sandbox_dir / "corpus")
                if arm.with_shell
                else ""
            ),
            read_tool=arm.read_tool,
            first_call=arm.first_call,
            discover=arm.discover,
            triage=arm.triage,
            batch_read=arm.batch_read.format(
                batch_line=bm.batch_line,
                metadata_files=_join(bm.metadata_files),
                content_file=bm.content_file,
                content_reads=bm.content_reads,
            ),
            ranked=bm.ranked.format(
                result_count=self.result_count,
                positive_grades=positive_grades,
            ),
            carried_terms=(
                "a publisher, vocabulary, identifier, or a relevant "
                f"candidate's subfield in {subject_area.name}"
                if subject_area in generated
                else "a publisher, vocabulary, or identifier"
            ),
            example=examples.example(self.benchmark, self.arm),
        )

    def _grep_tools(
        self, generated: list[text.GeneratedFile], corpus_dir: pathlib.Path
    ) -> str:
        """Returns the grep bullets a shell gives, ending in a newline."""
        bm = text.BENCHMARKS[self.benchmark]
        files = _brace_glob([*bm.metadata_files, *(g.name for g in generated)])
        bullets = [
            (
                f"grep -r --include={files} over {corpus_dir}: exact terms, "
                "acronyms, codes, place names, non-English words."
            ),
            (
                f"grep over <id>/{bm.content_file}: whether a value actually "
                "appears in the content, and how often."
            ),
        ]
        return _bullets(bullets) + "\n"


def user_prompt(query_text: str) -> str:
    """Returns the first user turn: the benchmark query, labeled as one."""
    return f"Query: {query_text}"


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _brace_glob(files: Sequence[str]) -> str:
    """Formats the files as one shell pattern: "a" alone, else "{a,b}"."""
    if len(files) == 1:
        return files[0]
    return f"{{{','.join(files)}}}"


def _grade_list(grades: Sequence[str]) -> str:
    """Formats grades as a choice: "a or b", "a, b, or c"."""
    if len(grades) == 2:
        return f"{grades[0]} or {grades[1]}"
    return f"{', '.join(grades[:-1])}, or {grades[-1]}"


def _join(items: Sequence[str]) -> str:
    """Formats items as prose: "a", "a and b", "a, b and c"."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"
