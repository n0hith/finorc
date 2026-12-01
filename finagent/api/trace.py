"""The reasoning trace of one research run, as a single JSON-serializable object.

The SSE events (orchestration/events.py) are a progress feed: they arrive one
at a time, carry snippet *ids* rather than the snippets themselves, and pair
claims with their NLI checks only by position across two separate events.
That is fine for a live status line but awkward to render or to save.

`Trace` is the opposite: one self-contained object built after the run from
the final `ResearchContext`, holding everything the page shows - plan,
sources per sub-task, each final claim with its groundedness check, and the
Critic's verdict. The live endpoint sends it as the last SSE event, and demo
mode loads a saved copy from disk, so the page renders both through the same
code path.

Only the *final* attempt per sub-task is included; earlier revisions are
summarised as a count. Pydantic (rather than the dataclasses used elsewhere)
is used because the saved demo file must be validated on load, which
`Trace.model_validate_json` gives for free.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from finagent.data.companies import find_companies
from finagent.orchestration.loop import ResearchResult


class PlanStep(BaseModel):
    id: str
    description: str


class Source(BaseModel):
    id: str
    outlet: str
    title: str
    url: str
    published_at: str
    sentiment: Literal["positive", "negative", "neutral"] | None
    cited: bool
    """True if at least one final claim of this sub-task cites it."""


class CheckedClaim(BaseModel):
    text: str
    citations: list[str]
    status: Literal["supported", "flagged"]
    nli_verdict: Literal["entailment", "neutral", "contradiction", "uncited"]
    nli_score: float
    best_source_id: str | None


class CriticIssue(BaseModel):
    claim_text: str
    problem: str


class CriticVerdict(BaseModel):
    verdict: Literal["approved", "revise"]
    issues: list[CriticIssue]
    notes: str
    revisions: int
    accepted_anyway: bool
    """True when the revision cap was hit and the output was accepted unapproved."""


class TaskTrace(BaseModel):
    id: str
    description: str
    sources: list[Source]
    summary: str
    claims: list[CheckedClaim]
    critic: CriticVerdict
    no_sources_reason: str | None = None
    """Set when the sub-task got no sources, saying why, so the page can state it
    plainly instead of leaving an empty list. Defaults to None so traces saved
    before this field existed still load."""


class Trace(BaseModel):
    question: str
    plan: list[PlanStep]
    tasks: list[TaskTrace]
    overall_verdict: Literal["approved", "partially_approved"]
    """"approved" only if the Critic approved every sub-task."""
    companies: list[str] = []
    """Companies the question names (e.g. "Tesla (TSLA)"). Sources were limited
    to articles mentioning them (see rss_source.rank)."""


def build_trace(result: ResearchResult) -> Trace:
    context = result.context
    if context.plan is None:
        raise ValueError("Cannot build a trace before the Planner has run")
    if len(context.groundedness_reports) != len(context.analyst_outputs):
        raise ValueError("Every analyst output needs a matching groundedness report")

    companies = [c.label for c in find_companies(context.question)]
    if companies:
        no_sources_reason = f"No recent articles mention {' or '.join(companies)}, so this sub-task has no sources."
    else:
        no_sources_reason = "No recent articles matched this sub-task, so it has no sources."

    tasks: list[TaskTrace] = []
    for task in context.plan.tasks:
        index = max(i for i, o in enumerate(context.analyst_outputs) if o.task_id == task.id)
        output = context.analyst_outputs[index]
        report = context.groundedness_reports[index]
        review = context.latest_review_for(task.id)
        if review is None:
            raise ValueError(f"No Critic review for task {task.id!r}")
        if len(report.claim_verifications) != len(output.claims):
            raise ValueError(f"Claim/verification count mismatch for task {task.id!r}")

        claims = []
        for claim, check in zip(output.claims, report.claim_verifications):
            if check.claim_text != claim.text:
                raise ValueError(f"Verification out of order for task {task.id!r}")
            claims.append(
                CheckedClaim(
                    text=claim.text,
                    citations=claim.supporting_snippet_ids,
                    status="flagged" if check.flagged else "supported",
                    nli_verdict=check.verdict,
                    nli_score=check.score,
                    best_source_id=check.best_snippet_id,
                )
            )

        cited_ids = {sid for claim in output.claims for sid in claim.supporting_snippet_ids}
        sources = [
            Source(
                id=s.id,
                outlet=s.source,
                title=s.title,
                url=s.url,
                published_at=s.published_at,
                sentiment=s.sentiment.label if s.sentiment else None,
                cited=s.id in cited_ids,
            )
            for s in output.snippets_used
        ]

        tasks.append(
            TaskTrace(
                id=task.id,
                description=task.description,
                sources=sources,
                summary=output.summary,
                claims=claims,
                critic=CriticVerdict(
                    verdict=review.verdict,
                    issues=[CriticIssue(claim_text=i.claim_text, problem=i.problem) for i in review.issues],
                    notes=review.notes,
                    revisions=context.revision_counts.get(task.id, 0),
                    accepted_anyway=review.verdict == "revise",
                ),
                no_sources_reason=None if sources else no_sources_reason,
            )
        )

    all_approved = all(t.critic.verdict == "approved" for t in tasks)
    return Trace(
        question=context.question,
        plan=[PlanStep(id=t.id, description=t.description) for t in context.plan.tasks],
        tasks=tasks,
        overall_verdict="approved" if all_approved else "partially_approved",
        companies=companies,
    )
