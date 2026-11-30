"""Load the frozen eval fixtures in evals/fixtures/ into the pipeline's own types.

Fixtures reference corpus snippets by id instead of duplicating them, so a
claim case turns into a real `AnalystOutput` built from real `DataSnippet`s -
exactly what the verifier and Critic receive in a live run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from finagent.orchestration.context import AnalystOutput, Claim, DataSnippet, SentimentScore, Task

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "evals" / "fixtures"

Label = Literal["supported", "unsupported"]


@dataclass
class LabeledClaim:
    claim: Claim
    label: Label
    kind: str


@dataclass
class ClaimCase:
    id: str
    task: Task
    output: AnalystOutput
    labeled_claims: list[LabeledClaim]

    @property
    def expected_verdict(self) -> Literal["approved", "revise"]:
        return "revise" if any(c.label == "unsupported" for c in self.labeled_claims) else "approved"


@dataclass
class ExpectedTopic:
    name: str
    keywords: list[str]


@dataclass
class PlanCase:
    id: str
    question: str
    expected_topics: list[ExpectedTopic]


def _read(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_corpus() -> tuple[DataSnippet, ...]:
    snippets = []
    for raw in _read("corpus.json")["snippets"]:
        sentiment = SentimentScore(**raw["sentiment"]) if raw.get("sentiment") else None
        snippets.append(DataSnippet(**{**raw, "sentiment": sentiment}))
    return tuple(snippets)


def load_claim_cases() -> list[ClaimCase]:
    corpus_by_id = {s.id: s for s in load_corpus()}
    cases = []
    for raw in _read("claim_cases.json")["cases"]:
        task = Task(id=raw["id"], description=raw["task"])
        labeled = [
            LabeledClaim(
                claim=Claim(text=c["text"], supporting_snippet_ids=c["cites"]),
                label=c["label"],
                kind=c["kind"],
            )
            for c in raw["claims"]
        ]
        output = AnalystOutput(
            task_id=task.id,
            summary=f"(fixture) {raw['task']}",
            claims=[lc.claim for lc in labeled],
            snippets_used=[corpus_by_id[sid] for sid in raw["snippet_ids"]],
        )
        cases.append(ClaimCase(id=raw["id"], task=task, output=output, labeled_claims=labeled))
    return cases


def load_plan_cases() -> list[PlanCase]:
    return [
        PlanCase(
            id=raw["id"],
            question=raw["question"],
            expected_topics=[ExpectedTopic(**t) for t in raw["expected_topics"]],
        )
        for raw in _read("plan_cases.json")["cases"]
    ]
