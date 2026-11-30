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


# --- Verifier version (Critic only) ------------------------------------------

_VERIFIER_SRC = '''
"""Module docstring."""
THRESHOLD = 0.5

def premise(snippet):
    """Function docstring."""
    # a comment
    return f"{snippet.title}. {snippet.text}"
'''


def _fresh_critic_meta() -> dict:
    return {
        "fingerprint": recordings.critic_fingerprint(),
        "model": GEMINI_MODEL,
        "verifier_fingerprint": recordings.verifier_fingerprint(),
    }


def test_critic_fresh_when_verifier_unchanged() -> None:
    assert recordings.staleness(
        _fresh_critic_meta(), recordings.critic_fingerprint(), "critic",
        current_verifier=recordings.verifier_fingerprint(),
    ) == []


def test_verifier_change_requires_critic_rerecord() -> None:
    meta = {**_fresh_critic_meta(), "verifier_fingerprint": "from-old-verifier"}
    reasons = recordings.staleness(
        meta, recordings.critic_fingerprint(), "critic", current_verifier=recordings.verifier_fingerprint()
    )
    assert len(reasons) == 1
    assert "re-record the Critic" in reasons[0] and "record_evals.py critic" in reasons[0]


def test_recording_without_verifier_fingerprint_is_stale() -> None:
    meta = {k: v for k, v in _fresh_critic_meta().items() if k != "verifier_fingerprint"}
    reasons = recordings.staleness(
        meta, recordings.critic_fingerprint(), "critic", current_verifier=recordings.verifier_fingerprint()
    )
    assert any("re-record the Critic" in r for r in reasons)


def test_logic_fingerprint_ignores_docs_comments_and_formatting() -> None:
    reworded = (
        _VERIFIER_SRC.replace("Module docstring.", "Totally rewritten docs.")
        .replace("# a comment", "# a different comment")
        .replace("\n", "\r\n")
        .replace("THRESHOLD = 0.5", "THRESHOLD   =   0.5")
    )
    assert recordings.logic_fingerprint([reworded]) == recordings.logic_fingerprint([_VERIFIER_SRC])


def test_logic_fingerprint_changes_on_logic_change() -> None:
    body_only = _VERIFIER_SRC.replace('f"{snippet.title}. {snippet.text}"', "snippet.text")
    new_threshold = _VERIFIER_SRC.replace("0.5", "0.6")
    base = recordings.logic_fingerprint([_VERIFIER_SRC])
    assert recordings.logic_fingerprint([body_only]) != base
    assert recordings.logic_fingerprint([new_threshold]) != base
