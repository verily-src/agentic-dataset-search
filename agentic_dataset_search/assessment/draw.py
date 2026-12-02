"""Draws the assessment sample.

Targets are in configs/assessment/draw.yaml.

    every run on every scope
      |  eligible_items   each pair tagged with its stratum
      v
    strata
      |  draw_items       targets split over scopes, seeded draw, draw weights
      v
    drawn pairs
      |  overlap_items    the second assessor's share
      |  numbered         shuffled into answer-sheet order
      v
    store.SAMPLE_PATH

Strata, per scope:

  flagged / filler  missing judge: returns the labels do not credit, flagged
                    when it graded them relevant
                    spurious judge: the labels it audits, flagged when it
                    rejected them
                    both split by who returned the pair (records.Returner)
  control           ACORDAR keyword's trusted labels, by annotator grade

A judge's target is divided evenly over the scopes, and a scope with fewer
pairs gives all it has:

  agent, non_agent  one division over the pairs both hold in a scope, so both
                    take the same number from each scope and a scope the judge
                    finds harder weighs the same on each
  both, neither     each divided over its own pairs
"""

import collections
import dataclasses
import random

import omegaconf
import pandas as pd
import pydantic

from agentic_dataset_search.assessment import records
from agentic_dataset_search.assessment import store
from agentic_dataset_search.benchmarks import sampling
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.judges import ids
from agentic_dataset_search.judges import judge as judge_lib
from agentic_dataset_search.judges import labels as judge_labels
from agentic_dataset_search.judges import verdicts
from agentic_dataset_search.scoring import audits
from agentic_dataset_search.scoring import runs as runs_lib


@dataclasses.dataclass(frozen=True)
class Plan:
    """Each judge's target per group over all scopes, and the overlap size."""

    seed: int
    overlap_n: int
    flagged: dict[audits.Audit, dict[records.Returner, int]]
    filler: dict[audits.Audit, dict[records.Returner, int]]
    controls: dict[records.Control, int]

    def __post_init__(self) -> None:
        for kind, targets in (
            ("flagged", self.flagged),
            ("filler", self.filler),
        ):
            for audit, by_returner in targets.items():
                if by_returner["agent"] != by_returner["non_agent"]:
                    raise ValueError(
                        f"the {audit} judge's {kind} targets for agent and "
                        f"non_agent differ: {by_returner}"
                    )


@dataclasses.dataclass(frozen=True)
class Target:
    """How many pairs to draw from a stratum."""

    stratum: records.Stratum
    n: int


@dataclasses.dataclass(frozen=True)
class StratumDraw:
    """One stratum's draw."""

    target: Target
    pool: int  # eligible pairs in the stratum
    # Each weighted by its inverse chance of being drawn.
    drawn: list[sampling.Weighted[records.Item]]

    @property
    def items(self) -> list[records.Item]:
        """The pairs drawn from the stratum."""
        return [d.item for d in self.drawn]


def eligible_items() -> list[records.Item]:
    """Returns every pair a stratum can draw from, tagged with its stratum."""
    runs = runs_lib.load()
    items = []
    for scope in sorted({r.scope for r in runs}, key=str):
        labels = judge_labels.ScopeLabels.from_scope(scope)
        returns = scope_returns([r for r in runs if r.scope == scope])
        items += _missing_judge_items(labels, returns)
        items += _spurious_judge_items(labels, returns)
        if (scope.benchmark, scope.query_type) == ("acordar", "keyword"):
            items += _controls(labels.raw.restricted(labels.trusted))
    return items


@dataclasses.dataclass(frozen=True)
class ScopeReturns:
    """What the agent configurations and the systems without one returned."""

    agent: frozenset[ids.PairId]
    non_agent: frozenset[ids.PairId]

    def returner(self, pair: ids.PairId) -> records.Returner:
        """Returns who returned the pair."""
        by_agent = pair in self.agent
        by_non_agent = pair in self.non_agent
        if by_agent and by_non_agent:
            return "both"
        if by_agent:
            return "agent"
        if by_non_agent:
            return "non_agent"
        return "neither"


def scope_returns(runs: list[runs_lib.Run]) -> ScopeReturns:
    """Splits what a scope's runs returned by whether the run has an agent."""
    return ScopeReturns(
        agent=judge_labels.returned_by(
            r.run_id for r in runs if r.runs_an_agent
        ),
        non_agent=judge_labels.returned_by(
            r.run_id for r in runs if not r.runs_an_agent
        ),
    )


def _scope_audit(scope: str, audit: audits.Audit) -> records.ScopeAudit:
    return f"{scope}/{audit}"


def _missing_judge_items(
    labels: judge_labels.ScopeLabels, returns: ScopeReturns
) -> list[records.Item]:
    """Returns the missing judge's pairs: returns the labels do not credit.

    Flagged when the judge graded them relevant.
    """
    judge = judge_lib.MissingJudge
    population = _scope_audit(labels.scope.label(), judge.NAME)
    grades = verdicts.stored_grades(labels.scope, judge)
    items = []
    for pair in sorted(judge.pairs(labels) & grades.pairs):
        who = returns.returner(pair)
        if who == "neither":
            raise ValueError(
                f"the missing judge graded {pair} on {labels.scope.label()}, "
                "which no run returned"
            )
        grade = grades.by_pair[pair]
        kind: records.Kind = "flagged" if grade > 0 else "filler"
        stratum = records.Stratum(kind, population, who)
        items.append(_item(labels.scope, pair, stratum, grade))
    return items


def _spurious_judge_items(
    labels: judge_labels.ScopeLabels, returns: ScopeReturns
) -> list[records.Item]:
    """Returns the spurious judge's pairs: the labels it audits.

    Flagged when the judge rejected them.
    """
    judge = judge_lib.SpuriousJudge
    audited = judge.pairs(labels)
    if not audited:
        return []
    population = _scope_audit(labels.scope.label(), judge.NAME)
    grades = verdicts.stored_grades(labels.scope, judge)
    items = []
    for pair in sorted(audited & grades.pairs):
        grade = grades.by_pair[pair]
        kind: records.Kind = "flagged" if grade == 0 else "filler"
        stratum = records.Stratum(kind, population, returns.returner(pair))
        items.append(_item(labels.scope, pair, stratum, grade))
    return items


_CONTROL_BY_GRADE: dict[int, records.Control] = {
    0: "acordar_grade_0",
    1: "acordar_grade_1",
    2: "acordar_grade_2",
}
_CONTROL_SCOPE = scopes.Scope.parse("acordar/keyword")


def _controls(trusted: ids.Grades) -> list[records.Item]:
    """Returns ACORDAR keyword's trusted labels, by annotator grade.

    The only scope whose labels people assessed against the query's own text
    at every grade. Pneuma's trusted labels are source tables, all relevant,
    so as controls they would be guessable.
    """
    return [
        _item(
            _CONTROL_SCOPE,
            pair,
            records.Stratum("control", _CONTROL_BY_GRADE[grade], None),
            None,
        )
        for pair, grade in sorted(trusted.by_pair.items())
    ]


def _item(
    scope: scopes.Scope,
    pair: ids.PairId,
    stratum: records.Stratum,
    judge_grade: int | None,
) -> records.Item:
    return records.Item(
        scope.label(), pair.query_id, pair.candidate_id, stratum, judge_grade
    )


# The strata the judge bias test compares. Both take the same number of pairs
# from each scope, and their pairs are drawn from as many queries as possible,
# since the test clusters pairs by query.
_SPREAD_RETURNERS: tuple[records.Returner, ...] = ("agent", "non_agent")


def _scope_shares(target: int, available: dict[str, int]) -> dict[str, int]:
    """Divides a target evenly over the scopes.

    A scope with fewer pairs than an even share gives all it has, and the
    rest is divided evenly over the others.

    E.g. a target of 9 over scopes holding 2, 5, and 5 pairs gives 2, 3, 4.
    """
    shares = {}
    left = min(target, sum(available.values()))
    # Smallest first, so a scope short of its share passes the rest on.
    by_size = sorted(available, key=lambda scope: (available[scope], scope))
    for i, scope in enumerate(by_size):
        shares[scope] = min(available[scope], left // (len(by_size) - i))
        left -= shares[scope]
    return shares


def _held(
    pools: dict[records.Stratum, list[records.Item]],
    kind: records.Kind,
    audit: audits.Audit,
    returner: records.Returner,
) -> dict[str, int]:
    """Counts the pairs each scope holds for one judge's group."""
    return {
        items[0].scope: len(items)
        for stratum, items in pools.items()
        if (stratum.kind, stratum.returner) == (kind, returner)
        and stratum.population == _scope_audit(items[0].scope, audit)
    }


def _judge_targets(
    kind: records.Kind,
    by_audit: dict[audits.Audit, dict[records.Returner, int]],
    pools: dict[records.Stratum, list[records.Item]],
) -> list[Target]:
    """Returns each stratum's share of its judge's flagged or filler targets."""
    targets = []
    for audit, by_returner in by_audit.items():
        held = {r: _held(pools, kind, audit, r) for r in by_returner}
        # The agent and non-agent groups divide the pairs both hold in a
        # scope, so both take the same number from it.
        in_both = {
            scope: min(n, held["non_agent"].get(scope, 0))
            for scope, n in held["agent"].items()
        }
        for returner, n in by_returner.items():
            shares = _scope_shares(
                n, in_both if returner in _SPREAD_RETURNERS else held[returner]
            )
            targets += [
                Target(
                    records.Stratum(kind, _scope_audit(scope, audit), returner),
                    share,
                )
                for scope, share in sorted(shares.items())
                if share
            ]
    return targets


def _targets(
    plan: Plan, pools: dict[records.Stratum, list[records.Item]]
) -> list[Target]:
    """Returns the targets in draw order: flagged, controls, filler."""
    return (
        _judge_targets("flagged", plan.flagged, pools)
        + [
            Target(records.Stratum("control", role, None), n)
            for role, n in plan.controls.items()
        ]
        + _judge_targets("filler", plan.filler, pools)
    )


def _by_stratum(
    items: list[records.Item],
) -> collections.defaultdict[records.Stratum, list[records.Item]]:
    """Groups the items by stratum, sorted by pair so seeded shuffles repeat."""
    groups: collections.defaultdict[records.Stratum, list[records.Item]] = (
        collections.defaultdict(list)
    )
    for item in sorted(items, key=lambda i: i.pair):
        groups[item.stratum].append(item)
    return groups


def _simple_draw(
    pool: list[records.Item], n: int, rng: random.Random
) -> list[sampling.Weighted[records.Item]]:
    """Draws n pairs at random, each with weight pool size / n."""
    drawn = rng.sample(pool, min(n, len(pool)))
    return [sampling.Weighted(i, len(pool) / len(drawn)) for i in drawn]


def _spread_draw(
    pool: list[records.Item], n: int, seed: int
) -> list[sampling.Weighted[records.Item]]:
    """Draws n pairs spread across queries, in a seeded hash order.

    The order hashes each pair and query alone, so adding pairs to the pool
    leaves the rest in order.
    """
    return sampling.spread_draw(
        pool,
        n,
        seed=seed,
        query=lambda i: i.query,
        item_key=lambda i: f"{i.scope}/{i.query_id}/{i.candidate_id}",
        query_key=lambda q: f"{q.scope}/{q.query_id}",
    )


def draw_items(plan: Plan, eligible: list[records.Item]) -> list[StratumDraw]:
    """Draws each stratum's pairs, in draw order.

    Agent and non-agent strata are drawn spread across queries, the others
    by simple random draw.
    """
    rng = random.Random(plan.seed)
    pools = _by_stratum(eligible)
    draws = []
    for target in _targets(plan, pools):
        pool = pools[target.stratum]
        drawn = (
            _spread_draw(pool, target.n, plan.seed)
            if target.stratum.returner in _SPREAD_RETURNERS
            else _simple_draw(pool, target.n, rng)
        )
        draws.append(StratumDraw(target, len(pool), drawn))
    return draws


def overlap_items(plan: Plan, items: list[records.Item]) -> set[records.Item]:
    """Picks the items the second assessor also grades.

    - overlap_n is split evenly between the benchmarks, so each benchmark's
      agreement is measured on as many items.
    - Every control is in, counting toward its benchmark's half.
    - The rest of a half goes to the benchmark's strata in proportion to
      their size in the sample.

    E.g. 400 items give each benchmark 200. ACORDAR's 60 controls leave it 140
    slots for its other items, and Pneuma gets all 200 for its own.
    """
    rng = random.Random(f"{plan.seed}/overlap")
    benchmarks = sorted({i.benchmark for i in items})
    # An even split, the leftover one each to the first benchmarks.
    base, leftover = divmod(plan.overlap_n, len(benchmarks))
    totals = [base + (i < leftover) for i in range(len(benchmarks))]
    chosen: set[records.Item] = set()
    for benchmark, total in zip(benchmarks, totals):
        in_benchmark = [i for i in items if i.benchmark == benchmark]
        controls = [i for i in in_benchmark if i.stratum.kind == "control"]
        groups = list(
            _by_stratum(
                [i for i in in_benchmark if i.stratum.kind != "control"]
            ).values()
        )
        shares = _proportional_shares(
            total - len(controls), [len(g) for g in groups]
        )
        chosen.update(controls)
        for group, share in zip(groups, shares):
            rng.shuffle(group)
            chosen.update(group[:share])
    return chosen


def _proportional_shares(total: int, sizes: list[int]) -> list[int]:
    """Splits total across groups in proportion to their sizes.

    Each group gets the floor of its share, and the leftover goes one each to
    the largest remainders, so the shares sum to total.
    """
    if not 0 <= total <= sum(sizes):
        raise ValueError(f"cannot draw {total} items from {sum(sizes)}")
    exact = [total * size / sum(sizes) for size in sizes]
    shares = [int(e) for e in exact]
    leftover = total - sum(shares)
    for i in sorted(
        range(len(sizes)), key=lambda i: exact[i] - shares[i], reverse=True
    )[:leftover]:
        shares[i] += 1
    return shares


def numbered(
    plan: Plan,
    items: list[records.Item],
    overlap: set[records.Item],
    weights: dict[records.Item, float],
) -> list[records.SampledItem]:
    """Shuffles and numbers the items, each with its draw weight.

    The app shows them a query at a time, with the queries in this order.
    """
    order = list(items)
    random.Random(f"{plan.seed}/order").shuffle(order)
    return [
        records.SampledItem(n, item in overlap, weights[item], item)
        for n, item in enumerate(order, start=1)
    ]


# The config's shapes, checked as they are read.
_JUDGE_TARGETS = pydantic.TypeAdapter(
    dict[audits.Audit, dict[records.Returner, int]]
)
_CONTROL_TARGETS = pydantic.TypeAdapter(dict[records.Control, int])
_ASSESSORS = pydantic.TypeAdapter(records.Assessors)


def _from_config[T](
    config: omegaconf.DictConfig, shape: pydantic.TypeAdapter[T]
) -> T:
    return shape.validate_python(omegaconf.OmegaConf.to_container(config))


def _print_draws(
    plan: Plan,
    draws: list[StratumDraw],
    items: list[records.Item],
    n_overlap: int,
) -> None:
    """Prints a row per stratum, then each judge's draw against its targets."""
    rows = []
    for d in draws:
        per_query = collections.Counter(i.query for i in d.items)
        rows.append(
            {
                "stratum": d.target.stratum.label,
                "pool": d.pool,
                "drawn": len(d.items),
                "queries": len(per_query),
                "max_per_query": max(per_query.values(), default=0),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    drawn = collections.Counter(
        (
            i.stratum.kind,
            i.stratum.population.rsplit("/", 1)[-1],
            i.stratum.returner,
        )
        for i in items
        if i.stratum.kind != "control"
    )
    totals = [
        {
            "kind": kind,
            "judge": audit,
            "group": returner,
            "target": n,
            "drawn": drawn[(kind, audit, returner)],
            "short": "short" if drawn[(kind, audit, returner)] < n else "",
        }
        for kind, by_audit in (
            ("flagged", plan.flagged),
            ("filler", plan.filler),
        )
        for audit, by_returner in by_audit.items()
        for returner, n in by_returner.items()
    ]
    print("\n" + pd.DataFrame(totals).to_string(index=False))
    print(
        f"\n{len(items)} pairs over {len({i.query for i in items})} queries, "
        f"{n_overlap} in the overlap"
    )


def build(
    *,
    seed: int,
    assessors: omegaconf.DictConfig,
    overlap_n: int,
    flagged: omegaconf.DictConfig,
    filler: omegaconf.DictConfig,
    controls: omegaconf.DictConfig,
) -> None:
    """Draws the sample and writes it to store.SAMPLE_PATH."""
    if store.has_answers():
        raise SystemExit(
            f"{store.ANSWERS_DIR} holds answer sheets, so the sample is not "
            "redrawn. "
            f"Delete them to start over."
        )
    plan = Plan(
        seed,
        overlap_n,
        _from_config(flagged, _JUDGE_TARGETS),
        _from_config(filler, _JUDGE_TARGETS),
        _from_config(controls, _CONTROL_TARGETS),
    )
    draws = draw_items(plan, eligible_items())
    items = [item for d in draws for item in d.items]
    weights = {w.item: w.weight for d in draws for w in d.drawn}
    overlap = overlap_items(plan, items)
    _print_draws(plan, draws, items, len(overlap))
    store.write_assessment_sample(
        records.AssessmentSample(
            _from_config(assessors, _ASSESSORS),
            numbered(plan, items, overlap, weights),
            {d.target.stratum.label: d.pool for d in draws},
        )
    )
    print(f"wrote {store.SAMPLE_PATH}")
