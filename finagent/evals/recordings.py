"""Record/replay storage for the LLM-backed evals (Critic, Planner).

CI has no Gemini key, so `scripts/record_evals.py` runs the real agents
locally and commits their outputs here as JSON. CI then re-grades those
recordings with the same rule-based graders.

Each recording stores a fingerprint of the agent's system prompt and output
schema. If either one changes, the recording no longer describes the agent
that would actually run, and `tests/test_evals.py` fails with a "re-record"
message. The model name gets the same treatment: each recording stores the
model that produced it, and replay fails if that no longer matches
`config.GEMINI_MODEL`. Without these checks, CI would keep passing on stale
numbers.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from finagent.agents import critic as critic_module
from finagent.agents import planner as planner_module
from finagent.config import GEMINI_MODEL
from finagent.orchestration.context import CriticReview, Issue, Plan, Task

RECORDINGS_DIR = Path(__file__).resolve().parents[2] / "evals" / "recordings"


def _fingerprint(system_prompt: str, schema: dict) -> str:
    blob = system_prompt + "\n" + json.dumps(schema, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def critic_fingerprint() -> str:
    return _fingerprint(critic_module.Critic.system_prompt, critic_module._INPUT_SCHEMA)


def planner_fingerprint() -> str:
    return _fingerprint(planner_module.Planner.system_prompt, planner_module._INPUT_SCHEMA)


def _meta(fingerprint: str, model: str) -> dict:
    return {
        "fingerprint": fingerprint,
        "model": model,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def staleness(meta: dict, current_fingerprint: str, agent: str) -> list[str]:
    """Reasons a recording no longer describes the agent that would run now (empty = fresh).

    Two things invalidate a recording: the agent's prompt/schema changed, or
    `config.GEMINI_MODEL` changed. Either way the committed outputs came from
    a different agent than the code would run, so grading them would report
    numbers for something that no longer exists.
    """
    reasons = []
    if meta.get("fingerprint") != current_fingerprint:
        reasons.append(f"{agent} prompt/schema changed since recording - re-record: python scripts/record_evals.py {agent}")
    if meta.get("model") != GEMINI_MODEL:
        reasons.append(
            f"{agent} recording was made with model {meta.get('model')!r} but config.GEMINI_MODEL is "
            f"{GEMINI_MODEL!r} - re-record: python scripts/record_evals.py {agent}"
        )
    return reasons


def _write(name: str, payload: dict) -> Path:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = RECORDINGS_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _read(name: str) -> dict:
    return json.loads((RECORDINGS_DIR / name).read_text(encoding="utf-8"))


# --- Critic ------------------------------------------------------------------


def save_critic(model: str, results: dict[str, tuple[list[bool], list[str], CriticReview]]) -> Path:
    """`results`: case id -> (verifier flags shown to the Critic, verifier verdicts, review)."""
    cases = {
        case_id: {
            "verifier_flags": flags,
            "verifier_verdicts": verdicts,
            "review": {
                "verdict": review.verdict,
                "issues": [{"claim_text": i.claim_text, "problem": i.problem} for i in review.issues],
                "notes": review.notes,
            },
        }
        for case_id, (flags, verdicts, review) in results.items()
    }
    return _write("critic.json", {"meta": _meta(critic_fingerprint(), model), "cases": cases})


def load_critic() -> tuple[dict, dict[str, CriticReview], dict[str, list[bool]]]:
    """Returns (meta, reviews by case id, verifier flags by case id)."""
    raw = _read("critic.json")
    reviews, flags = {}, {}
    for case_id, entry in raw["cases"].items():
        r = entry["review"]
        reviews[case_id] = CriticReview(
            task_id=case_id,
            verdict=r["verdict"],
            issues=[Issue(**i) for i in r["issues"]],
            notes=r["notes"],
        )
        flags[case_id] = entry["verifier_flags"]
    return raw["meta"], reviews, flags


# --- Planner -----------------------------------------------------------------


def save_planner(model: str, plans: dict[str, Plan]) -> Path:
    cases = {
        case_id: {"tasks": [{"id": t.id, "description": t.description} for t in plan.tasks]}
        for case_id, plan in plans.items()
    }
    return _write("planner.json", {"meta": _meta(planner_fingerprint(), model), "cases": cases})


def load_planner() -> tuple[dict, dict[str, Plan]]:
    raw = _read("planner.json")
    plans = {
        case_id: Plan(tasks=[Task(**t) for t in entry["tasks"]]) for case_id, entry in raw["cases"].items()
    }
    return raw["meta"], plans
