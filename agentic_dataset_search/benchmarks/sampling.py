"""Seeded sampling where a smaller n is a prefix of a larger one."""

from collections.abc import Callable
from collections.abc import Hashable
import dataclasses
import hashlib
import random
from typing import Any


def sample[T](
    items: list[T], n: int | None, seed: int, key: Callable[[T], Any]
) -> list[T]:
    """Returns n items from a seeded shuffle, or all of them if n is None.

    The items are sorted by key first, so their input order does not matter.
    """
    ordered = sorted(items, key=key)
    random.Random(seed).shuffle(ordered)
    return ordered if n is None else ordered[:n]


def sample_one_per_group[T](
    items: list[T],
    n: int | None,
    seed: int,
    key: Callable[[T], Any],
    group: Callable[[T], Any],
) -> list[T]:
    """Returns n items, one per group, with every group equally likely.

    Picking groups first, not items, keeps a group with many items from being
    likelier to appear. With every item in its own group, this returns the
    same items as sample.

    Args:
        items: The items to sample from.
        n: How many to keep, or None for one per group.
        seed: The shuffle seed.
        key: Fixes the order before the shuffle.
        group: An item's group. Its str seeds the pick within the group.
    """
    # Groups go in the order of their first item by key, so singleton groups
    # shuffle exactly as sample shuffles items.
    groups: dict[Any, list[T]] = {}
    for item in sorted(items, key=key):
        groups.setdefault(group(item), []).append(item)
    order = list(groups)
    random.Random(seed).shuffle(order)
    kept = [random.Random(f"{seed}/{g}").choice(groups[g]) for g in order]
    return kept if n is None else kept[:n]


@dataclasses.dataclass(frozen=True)
class Weighted[T]:
    """A drawn item and the number of pool items it stands for."""

    item: T
    weight: float


def spread_draw[T, Q: Hashable](
    pool: list[T],
    n: int,
    *,
    seed: int,
    query: Callable[[T], Q],
    item_key: Callable[[T], str],
    query_key: Callable[[Q], str],
) -> list[Weighted[T]]:
    """Draws n items, one per query per round until n are drawn.

    With queries A (3 items), B (1), C (2) and n = 5:

      round 0   A0  B0  C0     taken whole
      round 1   A1      C1     taken whole, n reached
      round 2   A2             not reached

    Items from one query tend to share a verdict, so items from many queries
    tell us more than the same number from a few. The spread over-draws small
    queries, so each item's weight undoes it:

      chance  E[items drawn from the query] / items in the query
      weight  1 / chance

    Items and queries are ordered by a seeded hash of their keys, so adding
    items to a pool leaves the rest in order. A pool of at most n is drawn
    whole, at weight 1.
    """
    if n >= len(pool):
        return [Weighted(i, 1.0) for i in pool]
    by_query: dict[Q, list[T]] = {}
    for item in pool:
        by_query.setdefault(query(item), []).append(item)
    for items in by_query.values():
        items.sort(key=lambda i: _rank(seed, item_key(i)))
    queries = sorted(by_query, key=lambda q: _rank(seed, query_key(q)))
    # Queries go in a random order, so when the last round is cut short,
    # which queries make the cut favors none.
    deepest = max(len(items) for items in by_query.values())
    rounds = [
        [by_query[q][r] for q in queries if r < len(by_query[q])]
        for r in range(deepest)
    ]
    drawn: list[T] = []
    last, last_share = 0, 0.0
    for last, items in enumerate(rounds):
        taken = min(len(items), n - len(drawn))
        drawn += items[:taken]
        if len(drawn) == n:
            last_share = taken / len(items)
            break

    def expected(q: Q) -> float:
        """Returns how many of the query's items a draw takes, on average.

        Its items in the full rounds, plus its last-round item times the
        share of that round that makes the cut.
        """
        size = len(by_query[q])
        return min(size, last) + (last_share if size > last else 0.0)

    return [
        Weighted(i, len(by_query[query(i)]) / expected(query(i))) for i in drawn
    ]


def _rank(seed: int, key: str) -> bytes:
    """Returns a key's place in the seeded hash order."""
    return hashlib.sha256(f"{seed}/{key}".encode()).digest()
