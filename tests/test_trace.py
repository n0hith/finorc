"""The Trace format (finagent/api/trace.py), built from hand-made contexts.

No Gemini calls and no NLI model: groundedness reports are constructed
directly, so these tests check only how a finished run is turned into a trace.
"""

from __future__ import annotations

import pytest

from finagent.api.trace import Trace, build_trace
from finagent.orchestration.context import (
    AnalystOutput,
    Claim,
    CriticReview,
    DataSnippet,
    Issue,
    Plan,
    ResearchContext,
    SentimentScore,
    Task,
)
from finagent.orchestration.loop import ResearchResult
from finagent.verification.groundedness import ClaimVerification, GroundednessReport


def _snippet(sid: str, sentiment: SentimentScore | None = None) -> DataSnippet:
    return DataSnippet(
        id=sid,
        source="Example Wire",
        title=f"Headline {sid}",
        text=f"Body {sid}",
        published_at="2026-12-01",
        url=f"https://example.com/{sid}",
        sentiment=sentiment,
    )


def _check(text: str, *, flagged: bool, verdict: str = "entailment", best: str | None = "s1") -> ClaimVerification:
    return ClaimVerification(claim_text=text, verdict=verdict, score=0.9, best_snippet_id=best, flagged=flagged)


def _output(task_id: str, claims: list[Claim], snippets: list[DataSnippet], summary: str = "summary") -> AnalystOutput:
    return AnalystOutput(task_id=task_id, summary=summary, claims=claims, snippets_used=snippets)


def _two_task_context() -> ResearchContext:
    """t1 is approved first time; t2 is revised once, then accepted at the cap."""
    s1 = _snippet("s1", SentimentScore(label="positive", score=0.8))
    s2 = _snippet("s2")
    s3 = _snippet("s3")
    ctx = ResearchContext(question="Why?")
    ctx.plan = Plan(tasks=[Task(id="t1", description="first"), Task(id="t2", description="second")])

    t1_claims = [Claim("A is up", ["s1"]), Claim("B is down", ["s2"])]
    ctx.analyst_outputs.append(_output("t1", t1_claims, [s1, s2, s3]))
    ctx.groundedness_reports.append(
        GroundednessReport("t1", [_check("A is up", flagged=False), _check("B is down", flagged=True, verdict="neutral", best="s2")])
    )
    ctx.critic_reviews.append(CriticReview("t1", "approved", [], "fine"))

    ctx.analyst_outputs.append(_output("t2", [Claim("old claim", ["s1"])], [s1], summary="first draft"))
    ctx.groundedness_reports.append(GroundednessReport("t2", [_check("old claim", flagged=True)]))
    ctx.critic_reviews.append(CriticReview("t2", "revise", [Issue("old claim", "unsupported")], "fix it"))

    ctx.analyst_outputs.append(_output("t2", [Claim("new claim", [])], [s1], summary="second draft"))
    ctx.groundedness_reports.append(
        GroundednessReport("t2", [_check("new claim", flagged=True, verdict="uncited", best=None)])
    )
    ctx.critic_reviews.append(CriticReview("t2", "revise", [Issue("new claim", "no citation")], "still wrong"))
    ctx.revision_counts = {"t1": 0, "t2": 1}
    return ctx


def _trace(ctx: ResearchContext) -> Trace:
    return build_trace(ResearchResult(context=ctx, final_outputs=[]))


def test_plan_and_tasks_follow_plan_order() -> None:
    trace = _trace(_two_task_context())
    assert [p.id for p in trace.plan] == ["t1", "t2"]
    assert [t.id for t in trace.tasks] == ["t1", "t2"]
    assert trace.tasks[0].description == "first"


def test_claims_are_paired_with_their_checks() -> None:
    claims = _trace(_two_task_context()).tasks[0].claims
    assert [(c.text, c.status) for c in claims] == [("A is up", "supported"), ("B is down", "flagged")]
    assert claims[1].nli_verdict == "neutral"
    assert claims[1].best_source_id == "s2"
    assert claims[0].citations == ["s1"]


def test_sources_carry_metadata_and_cited_flag() -> None:
    sources = _trace(_two_task_context()).tasks[0].sources
    assert [(s.id, s.cited) for s in sources] == [("s1", True), ("s2", True), ("s3", False)]
    assert sources[0].sentiment == "positive"
    assert sources[1].sentiment is None
    assert sources[0].url == "https://example.com/s1"
    assert sources[0].outlet == "Example Wire"


def test_only_final_attempt_is_used() -> None:
    t2 = _trace(_two_task_context()).tasks[1]
    assert t2.summary == "second draft"
    assert [c.text for c in t2.claims] == ["new claim"]
    assert t2.claims[0].nli_verdict == "uncited"


def test_critic_verdict_and_revision_cap() -> None:
    t1, t2 = _trace(_two_task_context()).tasks
    assert (t1.critic.verdict, t1.critic.revisions, t1.critic.accepted_anyway) == ("approved", 0, False)
    assert (t2.critic.verdict, t2.critic.revisions, t2.critic.accepted_anyway) == ("revise", 1, True)
    assert t2.critic.issues[0].problem == "no citation"
    assert t2.critic.notes == "still wrong"


def test_overall_verdict() -> None:
    ctx = _two_task_context()
    assert _trace(ctx).overall_verdict == "partially_approved"
    ctx.critic_reviews.append(CriticReview("t2", "approved", [], "ok now"))
    assert _trace(ctx).overall_verdict == "approved"


def test_trace_round_trips_through_json() -> None:
    trace = _trace(_two_task_context())
    assert Trace.model_validate_json(trace.model_dump_json()) == trace


def test_missing_groundedness_report_is_rejected() -> None:
    ctx = _two_task_context()
    ctx.groundedness_reports.pop()
    with pytest.raises(ValueError, match="groundedness report"):
        _trace(ctx)


def test_misordered_verification_is_rejected() -> None:
    ctx = _two_task_context()
    ctx.groundedness_reports[0].claim_verifications.reverse()
    with pytest.raises(ValueError, match="out of order"):
        _trace(ctx)


# --- The SSE endpoint ------------------------------------------------------


def _stream(monkeypatch: pytest.MonkeyPatch, fake_run) -> list[dict]:
    """POSTs to /api/research with the agents and pipeline stubbed out; returns the parsed events."""
    import json
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from finagent.api import main

    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(max_revisions=1))
    for name in ("Planner", "Analyst", "Critic"):
        monkeypatch.setattr(main, name, lambda **_: None)
    monkeypatch.setattr(main, "run_research", fake_run)

    response = TestClient(main.app).post("/api/research", json={"question": "Why?"})
    assert response.status_code == 200
    return [json.loads(line[len("data: "):]) for line in response.text.split("\n\n") if line.startswith("data: ")]


def test_stream_ends_with_a_valid_trace_event(monkeypatch: pytest.MonkeyPatch) -> None:
    from finagent.orchestration.events import EventEmitter

    def fake_run(question, *, event_sink, **_):
        EventEmitter(sink=event_sink).emit("research_started", question=question)
        return ResearchResult(context=_two_task_context(), final_outputs=[])

    events = _stream(monkeypatch, fake_run)
    assert [e["type"] for e in events] == ["research_started", "trace"]
    trace = Trace.model_validate(events[-1]["data"])
    assert trace == _trace(_two_task_context())


def test_pipeline_failure_streams_research_error_and_no_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(question, **_):
        raise RuntimeError("feed down")

    events = _stream(monkeypatch, fake_run)
    assert [e["type"] for e in events] == ["research_error"]
    assert events[0]["data"]["message"] == "feed down"


def test_committed_demo_trace_matches_the_format() -> None:
    """The page's demo mode loads this file; it must stay a valid Trace."""
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "finagent" / "api" / "static" / "demo_trace.json"
    trace = Trace.model_validate_json(path.read_text(encoding="utf-8"))
    assert trace.tasks and all(t.claims for t in trace.tasks)


# --- No-source explanation ---------------------------------------------------


def test_task_without_sources_says_which_company_had_no_coverage() -> None:
    ctx = _two_task_context()
    ctx.question = "What is driving Tesla stock?"
    ctx.analyst_outputs[-1].snippets_used = []
    trace = _trace(ctx)
    assert trace.companies == ["Tesla (TSLA)"]
    assert trace.tasks[0].no_sources_reason is None
    assert trace.tasks[1].sources == []
    assert trace.tasks[1].no_sources_reason == "No recent articles mention Tesla (TSLA), so this sub-task has no sources."


def test_task_without_sources_and_no_company_gets_generic_reason() -> None:
    ctx = _two_task_context()
    ctx.analyst_outputs[-1].snippets_used = []
    trace = _trace(ctx)
    assert trace.companies == []
    assert "No recent articles matched" in trace.tasks[1].no_sources_reason
