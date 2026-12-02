"""Does each judge hold up against the main human assessor?

Writes results/tables/judge_vs_assessors.tex, one row per judge, with three
checks on the main assessor's grades:

  flags confirmed  the share of the judge's flags the assessor agrees with
  flags missed     the share of the labels the judge left unchanged that the
                   assessor would change
  bias             whether the judge's mistakes favor the agent

Confirmed and missed weight each pair back to the stratum it was drawn from.

Bias compares the judge's mistakes, not its verdicts, since an agent that
finds more relevant candidates rightly gets more relevant verdicts. A mistake
is a verdict the assessor disagrees with:

  mistake             favors the agent when more common on pairs that
  wrongly relevant    only an agent configuration returned
  wrongly irrelevant  only a system without an agent returned

Per kind of mistake, a one-sided test of

  rate(favoring pairs) - rate(other pairs) < BIAS_MARGIN

The judge counts as not biased only if both pass. That is an
intersection-union test, so neither needs a multiplicity correction.
"""

import pandas as pd

from agentic_dataset_search.analysis import artifact
from agentic_dataset_search.analysis import formatting
from agentic_dataset_search.analysis import tables
from agentic_dataset_search.analysis.judging import assessment_grades
from agentic_dataset_search.assessment import records
from agentic_dataset_search.scoring import audits
from agentic_dataset_search.scoring import display_names
from agentic_dataset_search.scoring import stats_methods

# The most a judge's mistakes may favor the agent and still count as not
# biased. Fixed before the assessment.
BIAS_MARGIN = 0.10
# Whether the judge calls an audit's flags and filler relevant. A flag
# changes the benchmark's label and filler agrees with it.
JUDGE_SAYS_RELEVANT: dict[tuple[audits.Audit, records.Kind], bool] = {
    ("missing", "flagged"): True,
    ("missing", "filler"): False,
    ("spurious", "flagged"): False,
    ("spurious", "filler"): True,
}
# The two kinds of mistake, by the verdict the judge gave.
MISTAKES = {"relevant": True, "irrelevant": False}


def _verdicts() -> pd.DataFrame:
    """Returns the graded flags and filler, with two columns added.

      judge_relevant  whether the judge graded the pair relevant
      flagged         whether the judge erred: the main assessor disagrees
                      with it on relevance

    Raises:
        ValueError: A pair's judge grade is not the verdict its group has.
    """
    graded = assessment_grades.graded()
    graded = graded[graded["kind"].isin(["flagged", "filler"])]
    judge_relevant = graded["judge_grade"] > 0
    expected = [
        JUDGE_SAYS_RELEVANT[key] for key in zip(graded["audit"], graded["kind"])
    ]
    if (judge_relevant != expected).any():
        raise ValueError(
            "some flags or filler have a judge grade that is not their "
            f"group's verdict:\n{graded[judge_relevant != expected]}"
        )
    return graded.assign(
        judge_relevant=judge_relevant,
        flagged=judge_relevant != (graded["main_grade"] > 0),
    )


def _confirmed(of_judge: pd.DataFrame) -> stats_methods.Estimate:
    """Returns the share of the judge's flags the main assessor agrees with.

    The assessor agrees when their grade would flag the label too: relevant
    for the missing judge, irrelevant for the spurious judge.
    """
    flags = of_judge[of_judge["kind"] == "flagged"]
    flags = flags.assign(confirmed=~flags["flagged"])
    return stats_methods.pooled_rate_ci(
        flags, "confirmed", assessment_grades.pool_sizes()
    )


def _missed(of_judge: pd.DataFrame) -> stats_methods.Estimate:
    """Returns the share of the labels the judge left unchanged that it missed.

    Filler is the judge's verdicts that agree with the benchmark. The
    assessor disagreeing with one is a flag the judge missed.
    """
    filler = of_judge[of_judge["kind"] == "filler"]
    return stats_methods.pooled_rate_ci(
        filler, "flagged", assessment_grades.pool_sizes()
    )


def _bias_test(
    of_judge: pd.DataFrame, *, says_relevant: bool
) -> tuple[stats_methods.RateNoninferiority, int, int]:
    """Tests how much one kind of the judge's mistakes favors the agent.

    Unweighted, since both groups are drawn the same way.

    Returns:
        The test, then how many agent-only and non-agent-only pairs it
        compares.
    """
    of_verdict = of_judge[of_judge["judge_relevant"] == says_relevant]
    agent = of_verdict[of_verdict["returner"] == "agent"]
    non_agent = of_verdict[of_verdict["returner"] == "non_agent"]
    # More mistakes on bias_side would favor the agent.
    bias_side, other_side = (
        (agent, non_agent) if says_relevant else (non_agent, agent)
    )
    test = stats_methods.rate_noninferiority(bias_side, other_side, BIAS_MARGIN)
    return test, len(agent), len(non_agent)


def table() -> pd.DataFrame:
    """Returns one row per judge: its flags confirmed and missed, and its bias.

    Each row carries, with <mistake> one of relevant and irrelevant,

      audit, flags              the judge's audit and its graded flags
      confirmed, lo, hi         the share of flags confirmed, and its CI
      unchanged                 the graded labels the judge left unchanged
      missed, missed_lo, _hi    the share of those the assessor would
                                change, and its CI
      <mistake>_favors, _upper  how much more common the mistake is where it
                                favors the agent, and the difference's
                                one-sided upper bound
      <mistake>_pairs           the agent-only / non-agent-only pair counts
      not_biased                whether both bounds stay below BIAS_MARGIN
    """
    verdicts = _verdicts()
    rows = []
    for audit in audits.AUDITS:
        of_judge = verdicts[verdicts["audit"] == audit]
        confirmed = _confirmed(of_judge)
        missed = _missed(of_judge)
        row = {
            "audit": audit,
            "flags": int((of_judge["kind"] == "flagged").sum()),
            "confirmed": confirmed.value,
            "lo": confirmed.lo,
            "hi": confirmed.hi,
            "unchanged": int((of_judge["kind"] == "filler").sum()),
            "missed": missed.value,
            "missed_lo": missed.lo,
            "missed_hi": missed.hi,
        }
        passes = []
        for mistake, says_relevant in MISTAKES.items():
            test, n_agent, n_non_agent = _bias_test(
                of_judge, says_relevant=says_relevant
            )
            row[f"{mistake}_favors"] = test.difference
            row[f"{mistake}_upper"] = test.upper
            row[f"{mistake}_pairs"] = f"{n_agent} / {n_non_agent}"
            passes.append(test.below_margin)
        row["not_biased"] = all(passes)
        rows.append(row)
    return pd.DataFrame(rows)


CAPTION = (
    r"\textbf{The main assessor confirms 92\% of the missing judge's label "
    r"changes and 81\% of the spurious judge's, and neither judge's mistakes "
    r"favor the agent.} Flags are the labels a judge changed. Confirmed is "
    r"the share of them the assessor agrees with. Missed is the share of "
    r"the labels the judge left unchanged that the assessor would change. "
    r"Both have Korn-Graubard 95\% CIs. Favors agent is how much more common "
    r"a mistake is where it helps the agent. For wrongly relevant verdicts, "
    r"that is pairs only an agent returned, and for wrongly irrelevant ones, "
    r"pairs only other systems returned. Pairs are the agent-only and "
    r"non-agent-only pairs compared. A judge counts as not biased toward the "
    r"agent if both one-sided 95\% upper bounds are below "
    rf"${BIAS_MARGIN:.2f}$."
)
PRETTY = {
    "audit": "Judge",
    "flags": "Flags",
    "confirmed": "Confirmed",
    "ci": "95% CI",
    "unchanged": "Unchanged",
    "missed": "Missed",
    "missed_ci": "95% CI",
    "relevant_favors": "Favors agent",
    "relevant_upper": "95% upper bound",
    "relevant_pairs": "Pairs",
    "irrelevant_favors": "Favors agent",
    "irrelevant_upper": "95% upper bound",
    "irrelevant_pairs": "Pairs",
    "not_biased": "Not biased toward agent",
}
GROUPS = {
    "Wrongly relevant": ["relevant_favors", "relevant_upper", "relevant_pairs"],
    "Wrongly irrelevant": [
        "irrelevant_favors",
        "irrelevant_upper",
        "irrelevant_pairs",
    ],
}


@artifact.renderer
def render_artifact() -> tables.Table:
    """Writes the judge against assessor table."""
    df = table()
    signed = [c for c in df.columns if c.endswith(("_favors", "_upper"))]
    shown = df.assign(
        audit=df["audit"].map(display_names.AUDIT_LABEL),
        confirmed=df["confirmed"].round(3),
        ci=formatting.ci_strings(df),
        missed=df["missed"].round(3),
        missed_ci=[
            formatting.ci_string(lo, hi)
            for lo, hi in zip(df["missed_lo"], df["missed_hi"])
        ],
        not_biased=df["not_biased"].map({True: "yes", False: "no"}),
        **{c: df[c].map("{:+.3f}".format) for c in signed},
    )[list(PRETTY)]
    return tables.Table(
        shown,
        caption=CAPTION,
        pretty=PRETTY,
        wide=True,
        column_groups=GROUPS,
    )


if __name__ == "__main__":
    render_artifact()
