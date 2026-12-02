"""The worked examples, one <benchmark>_<arm>.md per benchmark and arm."""

import pathlib

from agentic_dataset_search.benchmarks import data_loader

_DIR = pathlib.Path(__file__).parent


def example(benchmark: data_loader.Benchmark, arm: str) -> str:
    """Returns the benchmark's example as the arm works it."""
    return (_DIR / f"{benchmark}_{arm}.md").read_text().rstrip("\n")
