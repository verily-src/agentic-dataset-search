"""An output module's figure or table, named after the module."""

from collections.abc import Callable
import functools
import sys

from agentic_dataset_search.analysis import figures
from agentic_dataset_search.analysis import tables


def renderer(
    render: Callable[[], figures.Figure | tables.Table],
) -> Callable[[], None]:
    """Returns a renderer that writes render's output under its module name."""
    # __spec__ rather than __module__, which is __main__ under python -m.
    spec = sys.modules[render.__module__].__spec__
    if spec is None:
        raise RuntimeError("Run output modules with python -m, not by path.")
    name = spec.name.rpartition(".")[-1]

    @functools.wraps(render)
    def wrapper() -> None:
        drawn = render()
        match drawn:
            case figures.Figure():
                figures.write_figure(drawn, name)
            case tables.Table():
                tables.write_table(drawn, name)

    return wrapper
