"""The grading app, run locally by each assessor.

    uv run python -m streamlit run agentic_dataset_search/assessment/app.py -- \
        --assessor samuelpugh

One item per screen:

    query | grade buttons | judge's card | whole candidate
                 |
                 +--> results/assessments/answers/<assessor>.csv, next item

- Items are shown a query at a time, so the assessor reads each query once.
  Item numbers and the answer sheet keep the sample's order.
- It opens on the first ungraded item, or on the one in the URL (?item=37).
- It shows the stance and worked examples of the judge whose verdict the
  item checks, so the assessor settles an open case the same way. That
  reveals the item's audit. The sample's other tags stay hidden.
"""

import argparse
import itertools
import pathlib
import sys

import pandas as pd
import streamlit as st

from agentic_dataset_search.assessment import records
from agentic_dataset_search.assessment import store
from agentic_dataset_search.benchmarks import extract_candidate_text
from agentic_dataset_search.benchmarks import relevance
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import card as judge_card
from agentic_dataset_search.judges import examples as judge_examples
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as judge_labels
from agentic_dataset_search.judges import stored
from agentic_dataset_search.scoring import display_names

RDF_PAGE_LINES = 300
MAX_SEARCH_MATCHES = 200

TASK = "Grade this candidate's relevance to the query from the content shown."
# The judges' own text, so assessors and judges grade from the same wording.
INSTRUCTIONS = {
    benchmark: (
        f"{TASK} {judge_lib.CANDIDATE_KINDS[benchmark]}\n\n"
        f"Relevance\n{relevance.RELEVANCE[benchmark].quoted}\n\n"
        f"Grading\n{judge_lib.GRADING[benchmark]}\n\n"
        f"Grades\n{judge_lib.scale(benchmark)}"
    )
    for benchmark in judge_lib.CANDIDATE_KINDS
}


_JUDGES = {judge.NAME: judge for judge in judge_lib.JUDGES}


def _audit(item: records.Item) -> str | None:
    """Returns the audit whose verdict the item checks, None for a control."""
    if item.stratum.kind == "control":
        return None
    return item.stratum.population.rsplit("/", 1)[-1]


def _stance(item: records.Item) -> str | None:
    """Returns the stance of the judge whose verdict the item checks.

    None for a control, which checks no judge.
    """
    audit = _audit(item)
    if audit is None:
        return None
    return _JUDGES[audit].STANCE[item.benchmark]


def _assessor() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assessor", required=True)
    return parser.parse_args(sys.argv[1:]).assessor


@st.cache_data
def _line_count(path: pathlib.Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _show_data(sampled: records.SampledItem) -> None:
    item = sampled.item
    candidate_dir = (
        judge_labels.ScopeLabels.from_scope(
            scopes.Scope.parse(item.scope)
        ).candidates_dir
        / item.candidate_id
    )
    if item.benchmark == "pneuma":
        # The whole datasheet, where the judge's card shows only part of it.
        datasheet = extract_candidate_text.read_datasheet(candidate_dir)
        st.caption(f"Datasheet, {len(datasheet)} answers")
        st.dataframe(
            pd.DataFrame(
                {
                    "tag": [e.question.tag for e in datasheet],
                    "question": [e.question.text for e in datasheet],
                    "answer": [e.answer for e in datasheet],
                }
            ),
            width="stretch",
            hide_index=True,
        )
        csv_path = candidate_dir / extract_candidate_text.TABLE_FILE
        columns = extract_candidate_text.read_csv_header(csv_path)
        rows = [
            (row + [""] * len(columns))[: len(columns)]
            for row in extract_candidate_text.iter_csv_rows(csv_path)
        ]
        st.caption(f"{len(rows)} rows, {len(columns)} columns")
        st.dataframe(pd.DataFrame(rows, columns=columns), width="stretch")
    else:
        st.json(extract_candidate_text.read_metadata(candidate_dir))
        nt_path = candidate_dir / extract_candidate_text.RDF_FILE
        total = _line_count(nt_path)
        pages = max(1, -(-total // RDF_PAGE_LINES))
        page = st.number_input(
            f"Page (of {pages})",
            min_value=1,
            max_value=pages,
            step=1,
            key=f"page-{sampled.number}",
        )
        start = (page - 1) * RDF_PAGE_LINES
        with nt_path.open(encoding="utf-8") as f:
            lines = list(itertools.islice(f, start, start + RDF_PAGE_LINES))
        st.caption(
            f"Lines {start + 1} to {start + len(lines)} of {total} in "
            f"{nt_path} ({nt_path.stat().st_size / 1e6:.1f} MB)"
        )
        st.code("".join(lines), language=None)
        term = st.text_input(
            "Search the RDF (case-insensitive)",
            key=f"search-{sampled.number}",
        ).strip()
        if term:
            needle = term.lower()
            with nt_path.open(encoding="utf-8") as f:
                matches = list(
                    itertools.islice(
                        (line for line in f if needle in line.lower()),
                        MAX_SEARCH_MATCHES,
                    )
                )
            capped = len(matches) == MAX_SEARCH_MATCHES
            st.caption(
                f"{'First ' if capped else ''}{len(matches)} matching lines"
            )
            st.code("".join(matches), language=None)


def _by_query(items: list[records.SampledItem]) -> list[records.SampledItem]:
    """Groups the items by query, each group in item-number order.

    Queries come in the order of their first item, so the order still
    follows the sample's shuffle.
    """
    first: dict[tuple[str, str], int] = {}
    for s in items:
        first.setdefault((s.item.scope, s.item.query_id), s.number)
    return sorted(
        items,
        key=lambda s: (first[(s.item.scope, s.item.query_id)], s.number),
    )


def main() -> None:
    """Shows the assessor's current item and records their grade."""
    st.set_page_config(page_title="Relevance assessment", layout="wide")
    assessor = _assessor()
    sample = store.load_assessment_sample()
    items = _by_query(sample.items_for(assessor))
    sheet = store.load_sheet(assessor)

    if "pos" not in st.session_state:
        # The item named in the URL, else the first ungraded one.
        numbers = [s.number for s in items]
        wanted = int(st.query_params.get("item", 0))
        ungraded = [i for i, s in enumerate(items) if s.number not in sheet]
        st.session_state.pos = (
            numbers.index(wanted)
            if wanted in numbers
            else ungraded[0]
            if ungraded
            else 0
        )
    pos = st.session_state.pos
    sampled = items[pos]
    item = sampled.item
    row = sheet.get(sampled.number)

    with st.sidebar:
        st.write(f"**{assessor}**: {len(sheet)} of {len(items)} graded")
        st.progress(len(sheet) / len(items))
        left, right = st.columns(2)
        if left.button("Previous", disabled=pos == 0):
            st.session_state.pos = pos - 1
            st.rerun()
        if right.button("Next", disabled=pos == len(items) - 1):
            st.session_state.pos = pos + 1
            st.rerun()
        with st.expander("Instructions"):
            st.text(INSTRUCTIONS[item.benchmark])

    stance = _stance(item)

    scope = scopes.Scope.parse(item.scope)
    labels = judge_labels.ScopeLabels.from_scope(scope)
    query_text = labels.text[item.query_id]
    scope_name = display_names.pretty_scope(item.scope)
    st.caption(
        f"{pos + 1} of {len(items)}  ·  item {sampled.number}  ·  "
        f"{scope_name} query {item.query_id}  ·  "
        f"candidate {item.candidate_id}"
    )
    st.subheader(query_text)
    if stance:
        st.info(stance)
    audit = _audit(item)
    if audit is not None:
        with st.expander("Worked examples"):
            st.code(
                judge_examples.examples(item.benchmark, audit), language=None
            )
    note = st.text_input(
        "Note (optional)",
        value=row["note"] if row else "",
        key=f"note-{sampled.number}",
    )
    scale = judge_lib.grade_labels(item.benchmark)
    columns = st.columns(len(scale) + 2)
    for column, (grade, label) in zip(columns, scale.items()):
        current = row is not None and int(row["grade"]) == grade
        if column.button(
            f"{grade}: {label}",
            key=f"grade-{sampled.number}-{grade}",
            type="primary" if current else "secondary",
            width="stretch",
        ):
            store.write_grade(assessor, sampled, grade, note)
            st.session_state.pos = min(pos + 1, len(items) - 1)
            st.rerun()

    with st.expander("Judge's card", expanded=True):
        st.code(
            judge_card.read_candidate_card(
                labels.candidates_dir,
                item.candidate_id,
                query_text,
                stored.card(scope),
                labels.datasheet_tag[item.query_id],
            ),
            language=None,
        )
    st.markdown("**Data**")
    _show_data(sampled)


main()
