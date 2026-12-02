"""The Scope of a query set."""

import dataclasses

from agentic_dataset_search.benchmarks import data_loader


@dataclasses.dataclass(frozen=True)
class Scope:
    """A query set: benchmark, collection (Pneuma only), and query type.

    Query ids are unique within one. Its corpus is the benchmark and
    collection alone, shared by every query type.
    """

    benchmark: data_loader.Benchmark
    collection: data_loader.PneumaCollection | None
    query_type: str

    @classmethod
    def from_benchmark_config(cls, b: dict) -> Scope:
        """Builds the scope from a benchmark config."""
        return cls(
            data_loader.parse_benchmark(b["name"]),
            _collection(b["collection"]),
            b["query_type"],
        )

    @classmethod
    def parse(cls, label: str) -> Scope:
        """Parses a label(), e.g. acordar/keyword or pneuma/fetaqa/bc2."""
        parts = label.split("/")
        if len(parts) == 2:
            return cls(data_loader.parse_benchmark(parts[0]), None, parts[1])
        if len(parts) == 3:
            return cls(
                data_loader.parse_benchmark(parts[0]),
                data_loader.parse_pneuma_collection(parts[1]),
                parts[2],
            )
        raise ValueError(
            f"scope {label!r} is not <benchmark>/<query_type> or "
            "<benchmark>/<collection>/<query_type>"
        )

    @property
    def parts(self) -> tuple[str, ...]:
        """The label's segments: corpus_parts, then the query type."""
        return (*self.corpus_parts, self.query_type)

    @property
    def corpus_parts(self) -> tuple[str, ...]:
        """The benchmark, then the collection if there is one."""
        return tuple(p for p in (self.benchmark, self.collection) if p)

    def label(self) -> str:
        """Returns the scope's id, e.g. pneuma/fetaqa/bc2 or acordar/keyword."""
        return "/".join(self.parts)

    def __str__(self) -> str:
        """Returns the label()."""
        return self.label()


def _collection(name: str | None) -> data_loader.PneumaCollection | None:
    return None if name is None else data_loader.parse_pneuma_collection(name)
