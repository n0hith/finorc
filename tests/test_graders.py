"""Unit tests for the rule-based graders themselves (no models, no API).

The graders produce the numbers everything else trusts, so they get their own
tests on small hand-built inputs where the right answer is obvious.
"""

from __future__ import annotations

from finagent.evals import fixtures, graders
from finagent.evals.fixtures import ClaimCase, ExpectedTopic, LabeledClaim, PlanCase
from finagent.orchestration.context import AnalystOutput, Claim, CriticReview, DataSnippet, Issue, Plan, Task
from finagent.verification.groundedness import ClaimVerification


_DISTINCT_CLAIMS = [
    "Oil prices fell sharply in November.",
    "The central bank held interest rates steady.",
    "Chipmakers reported record quarterly revenue.",
    "Retail sales slowed during the holiday season.",
]


def _case(*labels: str) -> ClaimCase:
    labeled = [
        LabeledClaim(claim=Claim(text=_DISTINCT_CLAIMS[i], supporting_snippet_ids=["s"]), label=l, kind="k")
        for i, l in enumerate(labels)
    ]
    output = AnalystOutput(task_id="t", summary="", claims=[lc.claim for lc in labeled], snippets_used=[])
    return ClaimCase(id="t", task=Task(id="t", description=""), output=output, labeled_claims=labeled)


def _verification(flagged: bool) -> ClaimVerification:
    return ClaimVerification(claim_text="", verdict="neutral" if flagged else "entailment", score=0.9,
                             best_snippet_id="s", flagged=flagged)


def test_verifier_confusion_matrix() -> None:
    case = _case("unsupported", "unsupported", "supported", "supported")
    flags = [True, False, True, False]
    score = graders.grade_verifier([case], {"t": [_verification(f) for f in flags]})
    assert (score.tp, score.fn, score.fp, score.tn) == (1, 1, 1, 1)
    assert score.precision == 0.5 and score.recall == 0.5 and score.accuracy == 0.5
    assert len(score.errors) == 2


def test_empty_denominator_is_none_not_perfect() -> None:
    score = graders.grade_verifier([_case("supported")], {"t": [_verification(False)]})
    assert score.recall is None  # no unsupported claims existed, so recall is undefined


def test_issue_matching_tolerates_trimmed_quote_but_not_other_claims() -> None:
    claim = "Brent and WTI were on track to fall about 20% in November."
    assert graders.issue_targets_claim("Brent and WTI were on track to fall about 20%", claim)
    assert graders.issue_targets_claim("brent and wti were on track to fall ~20% in november", claim)
    assert not graders.issue_targets_claim("The United Arab Emirates left OPEC in May.", claim)


def test_issue_matching_does_not_cross_match_within_any_fixture_case() -> None:
    # Guards the fuzzy threshold: quoting one claim verbatim must never also
    # count as an issue on a *different* claim in the same real case.
    for case in fixtures.load_claim_cases():
        texts = [lc.claim.text for lc in case.labeled_claims]
        for i, a in enumerate(texts):
            for j, b in enumerate(texts):
                if i != j:
                    assert not graders.issue_targets_claim(a, b), f"{case.id}: {a!r} matches {b!r}"


def test_critic_catch_false_alarm_and_override() -> None:
    case = _case("unsupported", "supported", "supported")
    texts = [lc.claim.text for lc in case.labeled_claims]
    # Critic catches claim 0, wrongly complains about claim 1, leaves claim 2 alone.
    review = CriticReview(task_id="t", verdict="revise", notes="",
                          issues=[Issue(texts[0], "unsupported"), Issue(texts[1], "vague")])
    # Verifier flagged claims 0 and 2; claim 2 is a false flag the Critic correctly overrode.
    score = graders.grade_critic([case], {"t": review}, {"t": [True, False, True]})
    assert score.verdict_accuracy == 1.0
    assert score.catch_rate == 1.0
    assert score.false_alarm_rate == 0.5
    assert score.override_rate == 1.0


def test_critic_wrong_verdict_on_clean_case() -> None:
    case = _case("supported")
    review = CriticReview(task_id="t", verdict="revise", issues=[], notes="")
    score = graders.grade_critic([case], {"t": review}, {"t": [False]})
    assert score.verdict_accuracy == 0.0


def _snippet(sid: str, title: str) -> DataSnippet:
    return DataSnippet(id=sid, source="x", title=title, text="", published_at="", url="")


def test_plan_coverage_structure_and_answerability() -> None:
    corpus = [_snippet("1", "Oil prices fall as OPEC rifts emerge")]
    case = PlanCase(id="p", question="", expected_topics=[
        ExpectedTopic("opec", ["opec"]), ExpectedTopic("labor", ["labor"])])
    plan = Plan(tasks=[Task("a", "Explain OPEC production decisions"), Task("b", "What is the said impact on the")])
    score = graders.grade_plan([case], {"p": plan}, corpus)
    assert score.coverage == 0.5
    # Task b only overlaps the corpus via stopwords/substrings ("the", "ai" in "said"),
    # which production rank() counts but the answerability check deliberately doesn't.
    assert score.answerability == 0.5
    assert score.structural_failures == []


def test_plan_structural_failures() -> None:
    plan = Plan(tasks=[Task("a", "x")])
    score = graders.grade_plan([PlanCase("p", "", [])], {"p": plan}, [])
    assert score.structural_failures
