"""The assessment files, under results/assessments/.

assessment_sample.json  the AssessmentSample, written once by
                        python -m agentic_dataset_search.assessment, committed
answers/<assessor>.csv  the assessor's grades, written by the app as they
                        grade, committed

An answer sheet has one row per graded item, with SHEET_COLUMNS.
"""

import csv
import json
import pathlib

from agentic_dataset_search import paths
from agentic_dataset_search.assessment import records

SAMPLE_PATH = paths.ASSESSMENTS_DIR / "assessment_sample.json"
ANSWERS_DIR = paths.ASSESSMENTS_DIR / "answers"
SHEET_COLUMNS = [
    "item",
    "benchmark",
    "scope",
    "query_id",
    "candidate_id",
    "grade",
    "note",
]


def write_assessment_sample(sample: records.AssessmentSample) -> None:
    """Writes the sample to SAMPLE_PATH."""
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_PATH.write_text(json.dumps(sample.to_json(), indent=1) + "\n")


def load_assessment_sample() -> records.AssessmentSample:
    """Loads the sample at SAMPLE_PATH."""
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(
            f"{SAMPLE_PATH} does not exist. "
            "Run `python -m agentic_dataset_search.assessment`."
        )
    return records.AssessmentSample.from_json(
        json.loads(SAMPLE_PATH.read_text())
    )


def has_answers() -> bool:
    """Returns whether any assessor has an answer sheet."""
    return any(ANSWERS_DIR.glob("*.csv"))


def ungraded(sample: records.AssessmentSample) -> int:
    """Counts the grades the assessment still lacks.

    The main assessor owes one per item, the second one per overlap item.
    """
    return sum(
        (g.main_grade is None) + (g.sampled.overlap and g.overlap_grade is None)
        for g in load_graded_items(sample)
    )


def sheet_path(assessor: str) -> pathlib.Path:
    """Returns the path of the assessor's answer sheet."""
    return ANSWERS_DIR / f"{assessor}.csv"


def load_sheet(assessor: str) -> dict[records.ItemNumber, dict[str, str]]:
    """Loads the assessor's rows by item number, empty before any grade."""
    path = sheet_path(assessor)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {int(row["item"]): row for row in csv.DictReader(f)}


def write_grade(
    assessor: str, sampled: records.SampledItem, grade: int, note: str
) -> None:
    """Adds or replaces the item's row in the assessor's sheet."""
    rows = load_sheet(assessor)
    item = sampled.item
    rows[sampled.number] = {
        "item": str(sampled.number),
        "benchmark": item.benchmark,
        "scope": item.scope,
        "query_id": item.query_id,
        "candidate_id": item.candidate_id,
        "grade": str(grade),
        "note": note,
    }
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    with sheet_path(assessor).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows[n] for n in sorted(rows))


def load_graded_items(
    sample: records.AssessmentSample,
) -> list[records.GradedItem]:
    """Joins every sampled item with each assessor's grade.

    A grade is None where the item is not graded yet.
    """
    main = _grades(sample.assessors.main, sample)
    overlap = _grades(sample.assessors.overlap, sample)
    return [
        records.GradedItem(s, main.get(s.number), overlap.get(s.number))
        for s in sample.items
    ]


def _grades(
    assessor: str, sample: records.AssessmentSample
) -> dict[records.ItemNumber, int]:
    numbers = {s.number for s in sample.items_for(assessor)}
    grades = {}
    for number, row in load_sheet(assessor).items():
        if number not in numbers:
            raise ValueError(
                f"{sheet_path(assessor)} grades item {number}, which is not on "
                f"{assessor}'s list"
            )
        grades[number] = int(row["grade"])
    return grades
