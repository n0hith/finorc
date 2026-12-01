"""Phase 6 regression gates: grade the pipeline on frozen fixtures and fail
if a metric drops below its floor.

- Verifier: runs the local NLI model live (no API key).
- Critic / Planner: re-grades the committed recordings, and fails if a
  recording is stale (its prompt/schema fingerprint or its model name no
  longer matches the code).

The floors are regression gates, not targets. Each one sits just under the
measured baseline, so a prompt or model change that makes things worse fails
CI. Raise a floor when the baseline improves.

For the full human-readable report use `python scripts/run_evals.py -v`.
"""

from __future__ import annotations

import os

import pytest

from finagent.evals import fixtures, graders, recordings
from finagent.verification.groundedness import verify

# Baseline 2026-11-30, after the title+body premise fix: precision 1.00 (10/10),
# recall 1.00 (10/10). Before the fix precision was 0.83 (see README, Phase 6).
# Deterministic (local NLI), but the floors still allow one miss so a model
# or tokenizer update doesn't need a same-day fix.
VERIFIER_MIN_RECALL = 0.9      # 9/10
VERIFIER_MIN_PRECISION = 0.9   # 10/11

# Baseline 2026-11-30, gemini-3.5-flash-lite: Critic verdicts 5/5, catch 10/10,
# false alarms 0/18, overrides 2/2. Planner coverage 9/9, answerability 5/8
# (7/8 since 2026-12-01, when rank() stopped matching stopwords/substrings;
# same recorded plans; answerability floor raised to match the new baseline).
# Re-recording is an LLM run and won't reproduce exactly, so each floor allows
# one miss beyond the baseline but not two.
CRITIC_MIN_VERDICT_ACCURACY = 0.8   # 4/5
CRITIC_MIN_CATCH_RATE = 0.9         # 9/10
CRITIC_MAX_FALSE_ALARM_RATE = 0.06  # 1/18
PLANNER_MIN_COVERAGE = 0.85         # 8/9
PLANNER_MIN_ANSWERABILITY = 0.75    # 6/8


def _require_recording(name: str) -> None:
    """Missing recordings fail in CI (GitHub Actions sets CI=true) but only skip locally,
    so you can work before your first record_evals.py run."""
    if (recordings.RECORDINGS_DIR / name).exists():
        return
    message = f"evals/recordings/{name} missing - run scripts/record_evals.py (needs GEMINI_API_KEY)"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


@pytest.mark.models
def test_verifier_accuracy() -> None:
    cases = fixtures.load_claim_cases()
    score = graders.grade_verifier(cases, {c.id: verify(c.output).claim_verifications for c in cases})
    detail = "\n".join(score.errors)
    assert score.recall >= VERIFIER_MIN_RECALL, f"recall {score.recall:.2f}\n{detail}"
    assert score.precision >= VERIFIER_MIN_PRECISION, f"precision {score.precision:.2f}\n{detail}"


def test_critic_recording_is_fresh() -> None:
    _require_recording("critic.json")
    meta, _, _ = recordings.load_critic()
    reasons = recordings.staleness(
        meta, recordings.critic_fingerprint(), "critic", current_verifier=recordings.verifier_fingerprint()
    )
    assert not reasons, "\n".join(reasons)


def test_critic_recording_covers_every_case() -> None:
    _require_recording("critic.json")
    _, reviews, _ = recordings.load_critic()
    assert set(reviews) == {c.id for c in fixtures.load_claim_cases()}, "re-record: fixture cases changed"


def test_critic_quality() -> None:
    _require_recording("critic.json")
    _, reviews, flags = recordings.load_critic()
    score = graders.grade_critic(fixtures.load_claim_cases(), reviews, flags)
    detail = "\n".join(score.errors)
    assert score.verdict_accuracy >= CRITIC_MIN_VERDICT_ACCURACY, f"verdict acc {score.verdict_accuracy:.2f}\n{detail}"
    assert score.catch_rate >= CRITIC_MIN_CATCH_RATE, f"catch rate {score.catch_rate:.2f}\n{detail}"
    assert score.false_alarm_rate <= CRITIC_MAX_FALSE_ALARM_RATE, f"false alarms {score.false_alarm_rate:.2f}\n{detail}"


def test_planner_recording_is_fresh() -> None:
    _require_recording("planner.json")
    meta, plans = recordings.load_planner()
    reasons = recordings.staleness(meta, recordings.planner_fingerprint(), "planner")
    assert not reasons, "\n".join(reasons)
    assert set(plans) == {c.id for c in fixtures.load_plan_cases()}, "re-record: fixture cases changed"


def test_planner_quality() -> None:
    _require_recording("planner.json")
    _, plans = recordings.load_planner()
    score = graders.grade_plan(fixtures.load_plan_cases(), plans, fixtures.load_corpus())
    detail = "\n".join(score.errors)
    assert not score.structural_failures, score.structural_failures
    assert score.coverage >= PLANNER_MIN_COVERAGE, f"coverage {score.coverage:.2f}\n{detail}"
    assert score.answerability >= PLANNER_MIN_ANSWERABILITY, f"answerability {score.answerability:.2f}\n{detail}"
