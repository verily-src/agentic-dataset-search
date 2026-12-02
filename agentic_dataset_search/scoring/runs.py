"""Every finished run, tagged by the role it plays in the analysis."""

import dataclasses
import enum
import json

from agentic_dataset_search import paths
from agentic_dataset_search.benchmarks import scopes
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import experiment_design


class Role(enum.StrEnum):
    """What a run contributes to the analysis."""

    HEADLINE_AGENT = "headline_agent"  # search_filesystem, preprocessing on
    BASELINE = "baseline"  # a published retrieval baseline
    ABLATION = "ablation"  # the agent's other configurations
    CROSS_VENDOR = "cross_vendor"  # headline configuration, another vendor
    REPEAT = "repeat"  # a rerun, for the rerun stability table only
    PILOT = "pilot"  # for the power and pilot-agreement tables


# Every agent arm of the ablation: the headline arm and the others.
ABLATION_ARMS = (Role.HEADLINE_AGENT, Role.ABLATION)
# The runs the main results rest on. Their returns build the adjudicated
# labels those results are scored on. Cross-vendor runs, repeats, and pilots
# are scored on their own labels, so they never change the main results.
REPORTED = (*ABLATION_ARMS, Role.BASELINE)
# Roles with at most one run per scope, which callers report or pair by scope.
_ONE_PER_SCOPE = (Role.HEADLINE_AGENT, Role.CROSS_VENDOR)


@dataclasses.dataclass(frozen=True)
class Run:
    """One finished run, tagged by role."""

    run_id: str
    experiment: str
    scope: scopes.Scope
    role: Role
    # The agent's harness, the arm for hybrid_rerank, or the baseline's
    # retriever.
    system: str
    # None for a baseline, which system names.
    configuration: experiment_design.Configuration | None
    repeat: int | None
    config: dict = dataclasses.field(compare=False, repr=False)

    def artifact(self, name: str) -> dict | list:
        """Returns the run's stored JSON artifact with this file name."""
        return json.loads((paths.RUNS_DIR / self.run_id / name).read_text())

    def results(self) -> list[dict]:
        """Returns each query's prediction and stats in query_results.json."""
        results = self.artifact("query_results.json")
        if not isinstance(results, list):
            raise TypeError(f"{self.run_id}: query_results.json is not a list")
        return results

    @property
    def runs_an_agent(self) -> bool:
        """Whether an agent answered the queries.

        hybrid_rerank and the published baselines run none.
        """
        return self.configuration is not None and self.config["arm"]["agent"]

    def agent_label(self) -> str:
        """Returns the run's harness and model, e.g. Codex (gpt-6.1-sol)."""
        agent = self.config["agent"]
        return display_names.agent_label(agent["harness"], agent["model_id"])


def _run(info: dict) -> Run:
    """Returns the run a run.json record describes, with its implied role."""
    config = info["config"]
    arm = config["arm"]["name"]
    if arm.startswith("baseline"):
        role = Role.PILOT if config["pilot"] else Role.BASELINE
        system, configuration = config["retriever"], None
    else:
        configuration = experiment_design.Configuration(
            arm, "on" if config["preprocessing_on"] else "off"
        )
        # hybrid_rerank runs no agent, so it has no harness and is named by
        # its arm.
        harness = config["agent"]["harness"] if config["arm"]["agent"] else None
        system = harness or arm
        if config["pilot"]:
            role = Role.PILOT
        elif config["repeat"] is not None:
            role = Role.REPEAT
        elif harness and harness != experiment_design.PRIMARY_HARNESS:
            role = Role.CROSS_VENDOR
        elif configuration == experiment_design.HEADLINE:
            role = Role.HEADLINE_AGENT
        else:
            role = Role.ABLATION
    return Run(
        run_id=info["run_id"],
        experiment=info["experiment"],
        scope=scopes.Scope.from_benchmark_config(config["benchmark"]),
        role=role,
        system=system,
        configuration=configuration,
        repeat=config["repeat"],
        config=config,
    )


def load(*roles: Role) -> list[Run]:
    """Returns the finished runs of these roles, or all of them for no roles.

    Raises:
        RuntimeError: Two runs differ only by id, or a scope has two runs
            of a role that has one per scope.
    """
    runs = [
        _run(info)
        for info in (
            json.loads(path.read_text())
            for path in sorted(paths.RUNS_DIR.glob("*/run.json"))
        )
        if info["status"] == "FINISHED"
    ]
    seen: dict[object, str] = {}
    for run in runs:
        keys: list[object] = [
            (run.role, run.system, run.configuration, run.scope, run.repeat)
        ]
        if run.role in _ONE_PER_SCOPE:
            keys.append((run.role, run.scope))
        for key in keys:
            if key in seen:
                raise RuntimeError(
                    f"duplicate runs {seen[key]} and {run.run_id}: {key}"
                )
            seen[key] = run.run_id
    return [run for run in runs if not roles or run.role in roles]


def ablation_scopes() -> frozenset[scopes.Scope]:
    """Returns the scopes where every configuration ran.

    The main results cover these: ACORDAR's query types and Pneuma's FeTaQA
    collection. The other Pneuma collections have only the headline agent
    and Pneuma's retriever.
    """
    return frozenset(run.scope for run in load(Role.ABLATION))
