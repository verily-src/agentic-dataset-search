"""The interface every agent harness implements, and the ranking it submits."""

from collections.abc import Generator
from collections.abc import Mapping
import contextlib
import dataclasses
import enum
import pathlib
import shutil
import tempfile
from typing import Any
from typing import Protocol

from agentic_dataset_search import paths
from agentic_dataset_search.agents import query_stats as stats_lib
from agentic_dataset_search.agents import sandbox as sandbox_lib
from agentic_dataset_search.agents import transcript


class StartFailedError(Exception):
    """The harness exited before its first message, so the query never began."""


@contextlib.contextmanager
def home(harness: str, query_id: str) -> Generator[pathlib.Path]:
    """Yields an empty per-query home for the harness's state, deleted on exit.

    Keeps the user's config, plugins, memory and other sessions out of the
    query.
    """
    base = paths.harness_homes_dir(harness)
    base.mkdir(parents=True, exist_ok=True)
    home_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"{query_id}_", dir=base))
    try:
        yield home_dir
    finally:
        shutil.rmtree(home_dir, ignore_errors=True)


REQUIRE_RANKING_REASON = (
    "Submit your ranked candidates as structured output before finishing."
)
# Follow-up turns for a ranking that fails validation.
MAX_RANKING_RETRIES = 5


class Capability(enum.StrEnum):
    """What an arm lets the agent do.

    Each harness maps these onto its own tools.
    """

    # Explore the corpus and write scratch files.
    FILESYSTEM = "filesystem"
    READ = "read"
    SEARCH = "search"


@dataclasses.dataclass
class AgentResult:
    """The ranking an agent submitted, or why it submitted none."""

    prediction: list[str]
    error: str | None


@dataclasses.dataclass(frozen=True)
class AgentRun:
    """One query's agent result and its redacted transcript."""

    result: AgentResult
    transcript: list[transcript.Event]


class AgentHarness(Protocol):
    """Runs one agent on one query inside a sandbox."""

    async def run(
        self,
        query_text: str,
        sandbox: sandbox_lib.Sandbox,
        system_prompt: str,
        stats: stats_lib.QueryStats,
    ) -> AgentRun:
        """Runs the agent on query_text and records its usage in stats."""


def parse_ranking(structured_output: Mapping[str, Any]) -> list[str]:
    """Returns the candidate IDs in the agent's structured output.

    Keeps only the last component of a path.
    """
    return [
        pathlib.Path(item).name
        for item in structured_output["ranked_candidates"]
    ]


def ranking_feedback(
    structured_output: Mapping[str, Any], candidate_ids: frozenset[str]
) -> str | None:
    """Returns feedback on an invalid answer, else None.

    Invalid, after trimming paths, when:

    - a candidate is assessed twice
    - a ranked candidate repeats, is not in the corpus, or has no assessment
    """
    ranking = parse_ranking(structured_output)
    assessed = [
        pathlib.Path(a["candidate_id"]).name
        for a in structured_output["assessments"]
    ]
    problems = []
    reassessed = sorted({c for c in assessed if assessed.count(c) > 1})
    if reassessed:
        problems.append(
            "assessments must list each candidate once. Assessed more than "
            f"once: {', '.join(reassessed)}"
        )
    duplicates = sorted({c for c in ranking if ranking.count(c) > 1})
    if duplicates:
        problems.append(
            "ranked_candidates must not contain duplicate candidates. "
            f"Duplicated: {', '.join(duplicates)}"
        )
    unknown = sorted({c for c in ranking if c not in candidate_ids})
    if unknown:
        problems.append(
            "ranked_candidates must contain only candidate IDs from the "
            f"corpus. Not in the corpus: {', '.join(unknown)}"
        )
    unassessed = sorted(set(ranking) - set(assessed))
    if unassessed:
        problems.append(
            "Every ranked candidate must have an assessment. Not assessed: "
            f"{', '.join(unassessed)}"
        )
    return "\n".join(problems) or None
