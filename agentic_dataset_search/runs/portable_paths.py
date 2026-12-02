"""Machine-independent paths in recorded run data.

Records read the same on every machine, and a path still says which tree it
was in.
"""

from collections.abc import Mapping
import pathlib

from agentic_dataset_search import paths


def make_portable(text: str, roots: Mapping[str, pathlib.Path]) -> str:
    """Replaces the machine-specific roots in text with placeholders.

    under a root     <name>/..., and the root itself <name>
    in the checkout  <repo>/...
    under home       ~/...
    """
    # A root can appear as given and resolved (macOS /var links to
    # /private/var). The longest prefix wins so a nested root is not cut
    # short by its parent.
    forms = {
        str(p): f"<{name}>"
        for name, root in roots.items()
        for p in (pathlib.Path(root), pathlib.Path(root).resolve())
    }
    forms[str(paths.ROOT)] = "<repo>"
    for root in sorted(forms, key=len, reverse=True):
        text = text.replace(root, forms[root])
    return text.replace(str(pathlib.Path.home()), "~")
