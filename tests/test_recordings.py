"""The staleness check is what stops CI from grading outputs of an agent that
no longer exists, so it gets a direct test (no models, no API)."""

from __future__ import annotations

from finagent.config import GEMINI_MODEL
from finagent.evals import recordings


def test_fresh_recording_has_no_reasons() -> None:
    fp = recordings.critic_fingerprint()
    assert recordings.staleness({"fingerprint": fp, "model": GEMINI_MODEL}, fp, "critic") == []


def test_model_change_requires_rerecord() -> None:
    fp = recordings.critic_fingerprint()
    reasons = recordings.staleness({"fingerprint": fp, "model": "gemini-flash-lite-latest"}, fp, "critic")
    assert len(reasons) == 1 and "re-record" in reasons[0] and "gemini-flash-lite-latest" in reasons[0]


def test_prompt_change_requires_rerecord() -> None:
    reasons = recordings.staleness({"fingerprint": "old", "model": GEMINI_MODEL}, recordings.critic_fingerprint(), "critic")
    assert len(reasons) == 1 and "re-record" in reasons[0]


def test_both_changes_reported() -> None:
    assert len(recordings.staleness({"fingerprint": "old", "model": "x"}, "new", "planner")) == 2
