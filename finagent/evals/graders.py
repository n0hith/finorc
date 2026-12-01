"""Rule-based graders for the three Phase 6 evals.

Every grader here is a pure function: it takes fixtures plus a pipeline
output (live or recorded) and returns numbers. There is no LLM-as-judge. A
grade can always be traced back to a rule, and the same inputs give the same
score in CI, on a laptop, or in an interview demo.

- `grade_verifier`: NLI groundedness verifier vs. hand labels. A "positive"
  is an unsupported claim, so recall is how many hallucinations it catches
  and precision is how many of its flags were real.
- `grade_critic`: Critic review vs. hand labels. Catch rate counts
  unsupported claims the Critic raised an issue on. False-alarm rate counts
  supported claims it complained about anyway. Override rate counts verifier
  false flags the Critic correctly let through, which is the "NLI said
  neutral but the source obviously supports it" case from the README.
- `grade_plan`: Planner output vs. expected topics, plus whether each
  sub-task can actually be answered from the frozen corpus.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from finagent.data.rss_source import rank
from finagent.evals.fixtures import ClaimCase, PlanCase
from finagent.orchestration.context import CriticReview, DataSnippet, Plan
from finagent.verification.groundedness import ClaimVerification


def _ratio(numerator: int, denominator: int) -> float | None:
    """None rather than 0.0/1.0 when there's nothing to measure, so 'no data' never looks like a perfect score."""
    return numerator / denominator if denominator else None


# --- Groundedness verifier ---------------------------------------------------


@dataclass
class VerifierScore:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    by_kind: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    """kind -> [correct, total]."""
    errors: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def accuracy(self) -> float | None:
        return _ratio(self.tp + self.tn, self.tp + self.fp + self.fn + self.tn)


def grade_verifier(cases: list[ClaimCase], verifications: dict[str, list[ClaimVerification]]) -> VerifierScore:
    """`verifications` maps case id -> the verifier's per-claim results, in claim order."""
    score = VerifierScore()
    for case in cases:
        for labeled, result in zip(case.labeled_claims, verifications[case.id], strict=True):
            unsupported = labeled.label == "unsupported"
            correct = result.flagged == unsupported
            if unsupported and result.flagged:
                score.tp += 1
            elif unsupported:
                score.fn += 1
            elif result.flagged:
                score.fp += 1
            else:
                score.tn += 1
            score.by_kind[labeled.kind][0] += int(correct)
            score.by_kind[labeled.kind][1] += 1
            if not correct:
                score.errors.append(
                    f"{case.id}: [{labeled.kind}] label={labeled.label} verdict={result.verdict} "
                    f"({result.score:.2f}) :: {labeled.claim.text}"
                )
    return score


# --- Critic ------------------------------------------------------------------

_ISSUE_MATCH_THRESHOLD = 0.6


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def issue_targets_claim(issue_claim_text: str, claim_text: str) -> bool:
    """Does a Critic issue refer to this claim?

    The Critic is asked to quote `claim_text` in each issue, but it sometimes
    trims or rewords the quote, so an exact match would undercount. This uses
    containment or a fuzzy match on normalized text. The threshold is loose
    enough to survive light rewording and tight enough that two different
    claims in one case don't collide (the unit tests check both).
    """
    a, b = _normalize(issue_claim_text), _normalize(claim_text)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    return SequenceMatcher(None, a, b).ratio() >= _ISSUE_MATCH_THRESHOLD


@dataclass
class CriticScore:
    verdicts_correct: int = 0
    cases: int = 0
    caught: int = 0
    unsupported: int = 0
    false_alarms: int = 0
    supported: int = 0
    overrides: int = 0
    verifier_false_flags: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def verdict_accuracy(self) -> float | None:
        return _ratio(self.verdicts_correct, self.cases)

    @property
    def catch_rate(self) -> float | None:
        return _ratio(self.caught, self.unsupported)

    @property
    def false_alarm_rate(self) -> float | None:
        return _ratio(self.false_alarms, self.supported)

    @property
    def override_rate(self) -> float | None:
        return _ratio(self.overrides, self.verifier_false_flags)


def grade_critic(
    cases: list[ClaimCase],
    reviews: dict[str, CriticReview],
    verifier_flags: dict[str, list[bool]],
) -> CriticScore:
    """`verifier_flags` is what the Critic was shown (per claim, in order), so overrides are judged against that."""
    score = CriticScore()
    for case in cases:
        review = reviews[case.id]
        score.cases += 1
        if review.verdict == case.expected_verdict:
            score.verdicts_correct += 1
        else:
            score.errors.append(f"{case.id}: verdict {review.verdict}, expected {case.expected_verdict}")

        for labeled, was_flagged in zip(case.labeled_claims, verifier_flags[case.id], strict=True):
            raised = any(issue_targets_claim(i.claim_text, labeled.claim.text) for i in review.issues)
            if labeled.label == "unsupported":
                score.unsupported += 1
                score.caught += int(raised)
                if not raised:
                    score.errors.append(f"{case.id}: missed [{labeled.kind}] {labeled.claim.text}")
            else:
                score.supported += 1
                score.false_alarms += int(raised)
                if raised:
                    score.errors.append(f"{case.id}: false alarm [{labeled.kind}] {labeled.claim.text}")
                if was_flagged:
                    score.verifier_false_flags += 1
                    score.overrides += int(not raised)
    return score


# --- Planner -----------------------------------------------------------------

_STOPWORDS = frozenset(
    "what which with from that this these those their there about into over under have been were will "
    "would could should does main most more such than then them they your some also each other recent "
    "identify assess analyze analyse review summarize describe explain examine evaluate determine current "
    "impact affect affecting effect effects factors key".split()
)


def _content_terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4 and w not in _STOPWORDS}


def is_answerable(task_description: str, corpus: list[DataSnippet] | tuple[DataSnippet, ...]) -> bool:
    """Would the Analyst get at least one genuinely relevant snippet for this sub-task?

    This runs the production `rank()` over the frozen corpus. A result only
    counts if it shares a whole content word with the task, judged by this
    module's own word filter rather than rank()'s. Until 2026-12-01 rank()
    matched stopwords and substrings ("ai" in "said") and called almost every
    task answerable, so this check had to be stricter. rank() now matches
    whole content words too, but the filter stays separate so the grade
    can't agree with the ranking just by construction.
    """
    terms = _content_terms(task_description)
    for snippet in rank(list(corpus), task_description, limit=3):
        if terms & _content_terms(f"{snippet.title} {snippet.text}"):
            return True
    return False


@dataclass
class PlanScore:
    topics_covered: int = 0
    topics_expected: int = 0
    tasks_answerable: int = 0
    tasks_total: int = 0
    structural_failures: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float | None:
        return _ratio(self.topics_covered, self.topics_expected)

    @property
    def answerability(self) -> float | None:
        return _ratio(self.tasks_answerable, self.tasks_total)


def grade_plan(
    cases: list[PlanCase], plans: dict[str, Plan], corpus: list[DataSnippet] | tuple[DataSnippet, ...]
) -> PlanScore:
    score = PlanScore()
    for case in cases:
        plan = plans[case.id]
        ids = [t.id for t in plan.tasks]
        if not 2 <= len(plan.tasks) <= 5:
            score.structural_failures.append(f"{case.id}: {len(plan.tasks)} tasks (expected 2-5)")
        if len(set(ids)) != len(ids):
            score.structural_failures.append(f"{case.id}: duplicate task ids {ids}")

        descriptions = [t.description.lower() for t in plan.tasks]
        for topic in case.expected_topics:
            score.topics_expected += 1
            if any(kw in d for kw in topic.keywords for d in descriptions):
                score.topics_covered += 1
            else:
                score.errors.append(f"{case.id}: topic '{topic.name}' not covered")

        for task in plan.tasks:
            score.tasks_total += 1
            if is_answerable(task.description, corpus):
                score.tasks_answerable += 1
            else:
                score.errors.append(f"{case.id}: unanswerable from corpus: {task.description}")
    return score
