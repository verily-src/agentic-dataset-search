"""Readers for a candidate's benchmark-native files.

The indexes, the preprocessing card and the judge card all read candidates
through these.

  metadata.json  (ACORDAR) --> read_metadata
  context.jsonl  (Pneuma)  --> read_datasheet

  data.csv  (Pneuma)  --+                      +--> fields
                        +--> FieldValue stream +--> sampled Instances
  data.nt   (ACORDAR) --+                      +--> Instances matching a query
"""

import collections
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Iterator
import concurrent.futures
import csv
import dataclasses
import functools
import hashlib
import heapq
import json
import pathlib
import re
import sys

from nltk import stem as nltk_stem

from agentic_dataset_search.benchmarks import pneuma_datasheet
from agentic_dataset_search.benchmarks import stopwords

_WORD_RE = re.compile(r"[^\W_]+")
# Porter stemming is slow and words repeat across a corpus. The cache is
# bounded, since an RDF file can hold millions of distinct words.
_porter = functools.lru_cache(maxsize=1 << 20)(nltk_stem.PorterStemmer().stem)


def _stem(word: str) -> str:
    # Porter leaves numbers alone and RDF has millions of distinct ones, so
    # they skip the cache.
    return word if word.isascii() and word.isdigit() else _porter(word)


# Each candidate directory holds its data in one of these.
TABLE_FILE = "data.csv"
RDF_FILE = "data.nt"
# The subject area preprocessor's file.
SUBJECT_AREA_FILE = "subject_area.json"


@dataclasses.dataclass(frozen=True)
class StemmedWord:
    """A stemmed word and its [start, end) span in the original text."""

    stem: str
    start: int
    end: int


@dataclasses.dataclass(frozen=True)
class DatasheetEntry:
    """A datasheet question and the candidate's answer to it."""

    question: pneuma_datasheet.DatasheetQuestion
    answer: str


@dataclasses.dataclass(frozen=True)
class FieldValue:
    """One value in a candidate's data.

               instance_key  field      value
    CSV        row index     column     cell
    N-Triples  subject       predicate  object
    """

    instance_key: str
    field: str
    value: str


@dataclasses.dataclass(frozen=True)
class Instance:
    """A CSV row, or an RDF entity: every statement about one subject.

    "Instance" is the word for a dataset's units in Datasheets for Datasets
    and for an entity of a class in RDF Schema, so it fits both benchmarks.
    """

    key: str
    values: dict[str, list[str]]  # each field's values, in file order
    subject: str | None = None  # RDF only
    shown_fields: frozenset[str] = frozenset()  # always on sampled_line

    def sampled_line(
        self, max_chars_per_value: int, max_fields_per_instance: int
    ) -> str:
        """Returns the instance as one `field: value | field: value` line.

        Shows up to max_fields_per_instance fields, in data order, chosen in
        this priority:

          1. shown_fields
          2. fields with a value, in a seeded random order
          3. empty fields, in a seeded random order
        """
        joined = {
            field: "; ".join(v for v in values if v)
            for field, values in self.values.items()
        }
        by_priority = sorted(
            joined,
            key=lambda field: (
                field not in self.shown_fields,
                not joined[field],
                _rank(self.key, field),
            ),
        )
        shown = set(by_priority[:max_fields_per_instance])
        parts = [
            f"{field}: {_cap(value, max_chars_per_value)}".rstrip()
            for field, value in joined.items()
            if field in shown
        ]
        if self.subject is not None:
            parts.insert(
                0, f"subject: {_cap(self.subject, max_chars_per_value)}"
            )
        hidden = len(joined) - len(shown)
        if hidden:
            parts.append(f"+{hidden} more field{'' if hidden == 1 else 's'}")
        return " | ".join(parts)


@dataclasses.dataclass(frozen=True)
class MatchingInstances:
    """The instances that best match a query, and how many matched in all."""

    instances: list[Instance]
    total: int


def stemmed_words(text: str) -> list[StemmedWord]:
    """Returns the stemmed words of text.

    Words are runs of letters and digits, lowercased. Stopwords and single
    characters are dropped.
    """
    words = []
    for match in _WORD_RE.finditer(text):
        word = match.group().lower()
        if len(word) > 1 and word not in stopwords.STOPWORDS:
            words.append(StemmedWord(_stem(word), match.start(), match.end()))
    return words


def read_metadata(candidate_dir: pathlib.Path) -> dict[str, str]:
    """Returns metadata.json's non-blank string fields, stripped.

    Every ACORDAR candidate has the file and no Pneuma candidate does.
    """
    metadata_path = candidate_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    return {
        key: value.strip()
        for key, value in json.loads(metadata_path.read_text()).items()
        if isinstance(value, str) and value.strip()
    }


@dataclasses.dataclass(frozen=True)
class SubjectArea:
    """A candidate's OpenAlex domain, field and subfield."""

    domain: str
    field: str
    subfield: str

    def line(self) -> str:
        """Returns all three, as Social Sciences / Economics, ... / Finance."""
        return f"{self.domain} / {self.field} / {self.subfield}"


def read_subject_area(candidate_dir: pathlib.Path) -> SubjectArea | None:
    """Reads subject_area.json, or returns None when it is absent."""
    path = candidate_dir / SUBJECT_AREA_FILE
    if not path.exists():
        return None
    area = json.loads(path.read_text())
    return SubjectArea(area["domain"], area["field"], area["subfield"])


@dataclasses.dataclass(frozen=True)
class PreprocessingOutputs:
    """What the preprocessors that ran wrote into a candidate directory."""

    summary: str | None
    related_queries: list[str]
    # Column to expanded name, only for the names the model changed.
    expanded_columns: dict[str, str]
    subject_area: SubjectArea | None


def read_preprocessing_outputs(
    candidate_dir: pathlib.Path,
) -> PreprocessingOutputs:
    """Reads each preprocessor's file, where present."""
    summary_path = candidate_dir / "summary.txt"
    queries_path = candidate_dir / "pseudo_queries.json"
    expanded_path = candidate_dir / "schema_expanded.json"
    expansions = (
        json.loads(expanded_path.read_text()) if expanded_path.exists() else {}
    )
    return PreprocessingOutputs(
        summary=summary_path.read_text().strip()
        if summary_path.exists()
        else None,
        related_queries=json.loads(queries_path.read_text())
        if queries_path.exists()
        else [],
        expanded_columns={
            name: expanded
            for name, expanded in expansions.items()
            if expanded != name
        },
        subject_area=read_subject_area(candidate_dir),
    )


def is_rdf(candidate_dir: pathlib.Path) -> bool:
    """Returns whether the candidate's data is N-Triples, as ACORDAR's is."""
    return (candidate_dir / RDF_FILE).exists()


def tagged_lines(fields: dict[str, str]) -> list[str]:
    """Returns one <key>value</key> line per field."""
    return [f"<{key}>{value}</{key}>" for key, value in fields.items()]


def datasheet_lines(entries: list[DatasheetEntry]) -> list[str]:
    """Returns one question and answer block per entry, tagged by topic."""
    return [
        f"<{e.question.tag}>\n<question>{e.question.text}</question>\n"
        f"<answer>{e.answer}</answer>\n</{e.question.tag}>"
        for e in entries
    ]


def _read_header(
    reader: Iterator[list[str]], csv_path: pathlib.Path
) -> list[str]:
    try:
        columns = next(reader, None)
    except csv.Error as e:
        raise ValueError(f"Unparseable CSV header in {csv_path}") from e
    if not columns:
        raise ValueError(f"Empty CSV header in {csv_path}")
    return columns


def read_csv_header(csv_path: pathlib.Path) -> list[str]:
    """Returns a CSV's field names.

    Raises on a missing or unparseable header, since a table without column
    names would silently drop out of every field-name match.
    """
    csv.field_size_limit(sys.maxsize)
    with csv_path.open(encoding="utf-8", newline="") as f:
        return _read_header(csv.reader(f), csv_path)


def iter_csv_rows(csv_path: pathlib.Path) -> Iterator[list[str]]:
    """Yields the rows below a CSV's header, in file order."""
    # A Pneuma cell can hold a whole document, and csv raises on a field past
    # its 128 KB cap.
    csv.field_size_limit(sys.maxsize)
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        _read_header(reader, csv_path)
        while True:
            try:
                yield next(reader)
            except StopIteration:
                return
            except csv.Error as e:
                raise ValueError(
                    f"Unparseable CSV row {reader.line_num} in {csv_path}"
                ) from e


# The N-Triples parser. A statement is `subject <predicate> object .`.
# ACORDAR's dumps bend the format in ways a standard parser rejects, so these
# patterns are loose where the dumps are.

# The subject can hold spaces, quotes or >, so the predicate is the first
# <...> without spaces that follows whitespace.
#   <http://x/EMS Internship> <http://x/fy2016> "11995" .
#   ->   subject <http://x/EMS Internship>, predicate http://x/fy2016
_HEAD_RE = re.compile(
    r"""
    (?P<subject>.+?) \s
    <(?P<predicate>[^>\s]*)> \s+
""",
    re.VERBOSE | re.DOTALL,
)

# The object and the closing period. The object is one of:
#   <URI>
#   blank node  _:id, or :_id in some dumps
#   literal     ends at its first unescaped quote, then an optional language
#               tag or datatype
#   "Say \"hi\""@en .   ->   literal Say \"hi\"
_OBJECT_RE = re.compile(
    r"""
    (?: <.*> | _:\S+ | :_\S+
      | "(?P<literal>(?:[^"\\]|\\.)*)" (?:@[A-Za-z0-9-]+ | \^\^<[^>]*>)? )
    \s* \.
""",
    re.VERBOSE | re.DOTALL,
)

# A literal its exporter escaped wrongly, read to its last quote instead.
#   "TERRENO\" .   ->   literal TERRENO\
_LAST_QUOTE_OBJECT_RE = re.compile(
    r"""
    "(?P<literal>.*)" (?:@[A-Za-z0-9-]+ | \^\^<[^>]*>)?
    \s* \.
""",
    re.VERBOSE | re.DOTALL,
)

# A statement starts with an absolute URI or a blank node. A line of HTML
# inside a literal never does.
_STARTS_STATEMENT_RE = re.compile(r"<[A-Za-z][A-Za-z0-9+.-]*://|_:|:_")

_LANG_TAG_RE = re.compile(r"@[a-zA-Z]{2,3}(-[a-zA-Z0-9]{1,8})*$")
_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}


def _literal_value(text: str) -> str:
    """Returns the text between a literal's quotes, cleaned."""
    value = _ESCAPE_RE.sub(lambda m: _ESCAPES.get(m.group(1), m.group(1)), text)
    # ACORDAR packs the datatype and language tag inside the quotes, as in
    # "0.31^^http://.../float" or "Brazil@en".
    datatype = value.find("^^")
    if datatype != -1:
        value = value[:datatype]
    value = _LANG_TAG_RE.sub("", value.strip())
    return value.strip()


def _parse(statement: str, object_re: re.Pattern[str]) -> FieldValue | None:
    """Returns the statement's FieldValue, or None when it does not parse."""
    head = _HEAD_RE.match(statement)
    if head is None:
        return None
    rest = statement[head.end() :].strip()
    obj = object_re.fullmatch(rest)
    if obj is None:
        return None
    if obj["literal"] is not None:
        value = _literal_value(obj["literal"])
    else:
        value = resource_short_name(rest.removesuffix(".").strip())
    return FieldValue(
        head["subject"].strip(),
        resource_short_name(f"<{head['predicate']}>"),
        value,
    )


def resource_short_name(term: str) -> str:
    """Returns an IRI's last segment, or a blank node as it is.

    <http://schema.org/Course>  ->  Course
    _:b7                        ->  _:b7
    """
    if not term.startswith("<"):
        return term
    iri = term.strip("<>").rstrip("/#")
    return iri.split("/")[-1].split("#")[-1] or iri


def _parse_last_quote(statement: str, nt_path: pathlib.Path) -> FieldValue:
    """Parses the statement reading its literal to the last quote, or raises."""
    field_value = _parse(statement, _LAST_QUOTE_OBJECT_RE)
    if field_value is None:
        raise ValueError(
            f"Malformed N-Triples statement in {nt_path}: {statement[:200]!r}"
        )
    return field_value


def _iter_nt_field_values(nt_path: pathlib.Path) -> Iterator[FieldValue]:
    r"""Yields each statement's FieldValue in file order, or raises.

    Lines are joined until they parse as one statement, so a literal can span
    lines. A wrongly escaped quote leaves a literal that never closes, so
    when the next statement starts, the pending one is read to its last
    quote:

        <http://x/r2> <http://x/name> "TERRENO\" .   \" never closes
        <http://x/r3> <http://x/name> "ok" .         r3 starts: r2 = TERRENO\
    """
    pending = ""  # the lines of a statement that has not parsed yet
    with nt_path.open(encoding="utf-8") as f:
        for line in f:
            # N-Triples allows blank lines and # comments between statements.
            # Inside a literal they are its text.
            if not pending and (
                not line.strip() or line.lstrip().startswith("#")
            ):
                continue
            if pending and _STARTS_STATEMENT_RE.match(line):
                yield _parse_last_quote(pending, nt_path)
                pending = ""
            pending += line
            field_value = _parse(pending, _OBJECT_RE)
            if field_value is not None:
                yield field_value
                pending = ""
    if pending:
        yield _parse_last_quote(pending, nt_path)


def _iter_csv_field_values(csv_path: pathlib.Path) -> Iterator[FieldValue]:
    fields = read_csv_header(csv_path)
    for row_index, row in enumerate(iter_csv_rows(csv_path)):
        for field, cell in zip(fields, row, strict=False):
            yield FieldValue(str(row_index), field, cell)


def iter_field_values(candidate_dir: pathlib.Path) -> Iterator[FieldValue]:
    """Yields every value in a candidate's data, in file order."""
    return (
        _iter_nt_field_values(candidate_dir / RDF_FILE)
        if is_rdf(candidate_dir)
        else _iter_csv_field_values(candidate_dir / TABLE_FILE)
    )


def map_candidates[T](
    fn: Callable[[pathlib.Path], T], corpus_dir: pathlib.Path
) -> dict[str, T]:
    """Returns fn of each candidate directory, by candidate id in sorted order.

    Reading candidates is CPU-bound, so they run in a process per core. fn
    must be picklable: a module-level function or a functools.partial of one.
    """
    candidate_dirs = sorted(p for p in corpus_dir.iterdir() if p.is_dir())
    with concurrent.futures.ProcessPoolExecutor() as pool:
        return dict(
            zip(
                (p.name for p in candidate_dirs),
                pool.map(fn, candidate_dirs),
                strict=True,
            )
        )


class _FieldCounter:
    """An N-Triples file's predicates by frequency, as values are added."""

    def __init__(self) -> None:
        self._counts: collections.Counter[str] = collections.Counter()

    def add(self, field_value: FieldValue) -> None:
        self._counts[field_value.field] += 1

    def fields(self) -> list[str]:
        return [field for field, _ in self._counts.most_common()]


def _cap(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip("…") + "…"


def _rank(namespace: str, key: str) -> int:
    """Returns a key's random number in a namespace, fixed across runs."""
    digest = hashlib.blake2b(
        f"{namespace}\0{key}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest)


class _SeededSample:
    """Bottom-k sampling: the k keys offered so far with the smallest _rank.

    - A uniform sample without replacement, the same on every run.
    - Holds k keys, and needs one pass: the cutoff only falls, so a key's
      place is settled the first time it is offered.
    - keys holds the sample in the order its keys were admitted.
    """

    def __init__(self, namespace: str, k: int) -> None:
        self._namespace = namespace
        self._k = k
        self._heap: list[tuple[int, str]] = []  # (-number, key)
        self.keys: dict[str, None] = {}

    def offer(self, key: str) -> str | None:
        """Admits key if it is among the k smallest. Returns any key evicted."""
        if self._k == 0 or key in self.keys:
            return None
        entry = (-_rank(self._namespace, key), key)
        if len(self._heap) < self._k:
            heapq.heappush(self._heap, entry)
            self.keys[key] = None
            return None
        if entry < self._heap[0]:
            return None
        evicted = heapq.heapreplace(self._heap, entry)[1]
        del self.keys[evicted]
        self.keys[key] = None
        return evicted


def _instance_value(field_value: FieldValue) -> str:
    return " ".join(field_value.value.split())


def _new_instance(key: str, rdf: bool) -> Instance:
    return Instance(
        key=key,
        values={},
        subject=resource_short_name(key) if rdf else None,
    )


def _read_instances(
    candidate_dir: pathlib.Path, keys: Collection[str]
) -> dict[str, Instance]:
    """Reads the instances with these keys in one pass over the file."""
    rdf = is_rdf(candidate_dir)
    instances = {key: _new_instance(key, rdf) for key in keys}
    for field_value in iter_field_values(candidate_dir):
        instance = instances.get(field_value.instance_key)
        if instance is not None:
            instance.values.setdefault(field_value.field, []).append(
                _instance_value(field_value)
            )
    return instances


def sample_field_values(
    candidate_dir: pathlib.Path, k: int
) -> list[FieldValue]:
    """Returns a seeded random sample of up to k field values, in file order."""
    sample = _SeededSample(candidate_dir.name, k)
    chosen: dict[str, FieldValue] = {}
    for position, field_value in enumerate(iter_field_values(candidate_dir)):
        key = str(position)
        evicted = sample.offer(key)
        if evicted is not None:
            del chosen[evicted]
        if key in sample.keys:
            chosen[key] = field_value
    return list(chosen.values())


class _InstanceSampler:
    """A seeded random sample of up to k instances, as values are added.

    Only instances in the sample so far collect values, so one pass reads
    them whole. instances holds them in file order.
    """

    def __init__(self, candidate_dir: pathlib.Path, k: int) -> None:
        self._rdf = is_rdf(candidate_dir)
        self._sample = _SeededSample(candidate_dir.name, k)
        self._previous_key: str | None = None
        self.instances: dict[str, Instance] = {}

    def add(self, field_value: FieldValue) -> None:
        key = field_value.instance_key
        if key != self._previous_key:
            evicted = self._sample.offer(key)
            if evicted is not None:
                del self.instances[evicted]
            if key in self._sample.keys and key not in self.instances:
                self.instances[key] = _new_instance(key, self._rdf)
        self._previous_key = key
        instance = self.instances.get(key)
        if instance is not None:
            instance.values.setdefault(field_value.field, []).append(
                _instance_value(field_value)
            )


def sample_instances(candidate_dir: pathlib.Path, k: int) -> list[Instance]:
    """Returns a seeded random sample of up to k instances, in file order."""
    sampler = _InstanceSampler(candidate_dir, k)
    for field_value in iter_field_values(candidate_dir):
        sampler.add(field_value)
    return list(sampler.instances.values())


def _match_window(value: str, query_stems: set[str], max_chars: int) -> str:
    """Returns the value, or max_chars of it centered on its first match."""
    if len(value) <= max_chars:
        return value
    for word in stemmed_words(value):
        if word.stem in query_stems:
            width = max_chars - 2
            center = (word.start + word.end) // 2
            start = max(0, min(center - width // 2, len(value) - width))
            end = start + width
            return (
                ("…" if start > 0 else "")
                + value[start:end]
                + ("…" if end < len(value) else "")
            )
    return _cap(value, max_chars)


class _MatchTally:
    """Each instance's query stems found in its values, as values are added."""

    def __init__(self, query: str) -> None:
        self.query_stems = {word.stem for word in stemmed_words(query)}
        self.matched: dict[str, set[str]] = {}

    def add(self, field_value: FieldValue) -> None:
        stems = self.query_stems & {
            word.stem for word in stemmed_words(field_value.value)
        }
        if stems:
            self.matched.setdefault(field_value.instance_key, set()).update(
                stems
            )

    def top(self, k: int) -> list[str]:
        """Returns the k instances with the most stems, ties in file order."""
        order = {key: i for i, key in enumerate(self.matched)}
        return sorted(
            self.matched, key=lambda key: (-len(self.matched[key]), order[key])
        )[:k]


def _matching(
    candidate_dir: pathlib.Path,
    tally: _MatchTally,
    k: int,
    max_chars_per_value: int,
) -> MatchingInstances:
    """Reads the tally's top k instances whole, in a second pass if any."""
    keys = tally.top(k)
    instances = _read_instances(candidate_dir, keys) if keys else {}
    ready = []
    for key in keys:
        values = instances[key].values
        matching = {
            field: [
                _match_window(v, tally.query_stems, max_chars_per_value)
                for v in vs
            ]
            for field, vs in values.items()
            if any(
                tally.query_stems & {w.stem for w in stemmed_words(v)}
                for v in vs
            )
        }
        ready.append(
            dataclasses.replace(
                instances[key],
                values=values | matching,
                shown_fields=frozenset(matching),
            )
        )
    return MatchingInstances(ready, len(tally.matched))


@dataclasses.dataclass(frozen=True)
class FieldsAndSample:
    """A candidate's fields and a sample of its instances."""

    # A CSV's columns, or an N-Triples file's predicates by frequency.
    fields: list[str]
    sample: list[Instance]  # seeded and random, in file order


def read_fields_and_sample(
    candidate_dir: pathlib.Path, k: int
) -> FieldsAndSample:
    """Reads the candidate's fields and a sample of k instances in one pass."""
    rdf = is_rdf(candidate_dir)
    counter = _FieldCounter()
    sampler = _InstanceSampler(candidate_dir, k)
    for field_value in iter_field_values(candidate_dir):
        if rdf:
            counter.add(field_value)
        sampler.add(field_value)
    fields = (
        counter.fields() if rdf else read_csv_header(candidate_dir / TABLE_FILE)
    )
    return FieldsAndSample(fields, list(sampler.instances.values()))


@dataclasses.dataclass(frozen=True)
class FieldsMatchesAndSample:
    """What a judge card shows of a candidate's data for a query.

    fields    a CSV's columns, or an N-Triples file's predicates by frequency
    matching  the k instances holding the most query words, ties in file
              order, and how many matched in all. Their matching fields are
              always shown, with long values windowed around the match.
    sample    a seeded random sample of the rest, so the two fill k
    """

    fields: list[str]
    matching: MatchingInstances
    sample: list[Instance]


def read_fields_matches_and_sample(
    candidate_dir: pathlib.Path, query: str, k: int, max_chars_per_value: int
) -> FieldsMatchesAndSample:
    """Reads the candidate's fields, matches and sample in at most two passes.

      pass 1  count fields, tally matches, sample k instances
      pass 2  read the top m matches whole

    The sample is the first k - m sampled instances that are not matches.
    Sampling k in pass 1 is enough, since at most m matches rank ahead.
    """
    rdf = is_rdf(candidate_dir)
    counter = _FieldCounter()
    tally = _MatchTally(query)
    sampler = _InstanceSampler(candidate_dir, k)
    for field_value in iter_field_values(candidate_dir):
        if rdf:
            counter.add(field_value)
        tally.add(field_value)
        sampler.add(field_value)
    matching = _matching(candidate_dir, tally, k, max_chars_per_value)
    shown = {instance.key for instance in matching.instances}
    rest = [i for i in sampler.instances.values() if i.key not in shown]
    kept = {
        i.key
        for i in sorted(rest, key=lambda i: _rank(candidate_dir.name, i.key))[
            : k - len(shown)
        ]
    }
    return FieldsMatchesAndSample(
        fields=counter.fields()
        if rdf
        else read_csv_header(candidate_dir / TABLE_FILE),
        matching=matching,
        sample=[i for i in rest if i.key in kept],
    )


def read_datasheet(candidate_dir: pathlib.Path) -> list[DatasheetEntry]:
    """Reads the datasheet, one entry per question, in questionnaire order.

    Raises unless every question is answered exactly once. Only Pneuma
    candidates have the file, so callers check it exists.
    """
    context_path = candidate_dir / "context.jsonl"
    with context_path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    entries = []
    for question in pneuma_datasheet.PNEUMA_DATASHEET_QUESTIONS:
        matches = [
            record["answer"].strip()
            for record in records
            if record["question"] == question.text
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {question.tag!r} datasheet question in "
                f"{context_path}, found {len(matches)}"
            )
        entries.append(DatasheetEntry(question, matches[0]))
    return entries
