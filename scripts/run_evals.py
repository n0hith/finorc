#!/usr/bin/env python
"""Grade the pipeline against the frozen eval fixtures and print a report.

- Verifier: runs the local NLI model live over the labeled claims (no API key).
- Critic / Planner: re-grades the committed recordings from record_evals.py.

Usage:
    python scripts/run_evals.py          # all three
    python scripts/run_evals.py -v       # also list every individual miss
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finagent.evals import fixtures, graders, recordings
from finagent.verification.groundedness import verify


def _pct(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.0%}"


def _errors(errors: list[str], verbose: bool) -> None:
    if verbose:
        for e in errors:
            print(f"      - {e}")


def main() -> None:
    verbose = "-v" in sys.argv
    cases = fixtures.load_claim_cases()

    print("Groundedness verifier (live NLI)")
    verifications = {c.id: verify(c.output).claim_verifications for c in cases}
    v = graders.grade_verifier(cases, verifications)
    print(f"  precision {_pct(v.precision)}   recall {_pct(v.recall)}   accuracy {_pct(v.accuracy)}")
    print(f"  tp={v.tp} fp={v.fp} fn={v.fn} tn={v.tn}")
    for kind, (correct, total) in sorted(v.by_kind.items()):
        print(f"    {kind:18s} {correct}/{total}")
    _errors(v.errors, verbose)

    if not (recordings.RECORDINGS_DIR / "critic.json").exists():
        print("\nCritic: no recording yet - run scripts/record_evals.py")
    else:
        _critic(cases, verbose)
    if not (recordings.RECORDINGS_DIR / "planner.json").exists():
        print("\nPlanner: no recording yet - run scripts/record_evals.py")
    else:
        _planner(verbose)


def _critic(cases, verbose: bool) -> None:
    meta, reviews, flags = recordings.load_critic()
    print(f"\nCritic (recorded {meta['recorded_at']}, {meta['model']})")
    for reason in recordings.staleness(
        meta, recordings.critic_fingerprint(), "critic", current_verifier=recordings.verifier_fingerprint()
    ):
        print(f"  STALE: {reason}")
    c = graders.grade_critic(cases, reviews, flags)
    print(f"  verdict accuracy {_pct(c.verdict_accuracy)}  ({c.verdicts_correct}/{c.cases})")
    print(f"  catch rate       {_pct(c.catch_rate)}  ({c.caught}/{c.unsupported} unsupported claims raised)")
    print(f"  false-alarm rate {_pct(c.false_alarm_rate)}  ({c.false_alarms}/{c.supported} supported claims raised)")
    print(f"  override rate    {_pct(c.override_rate)}  ({c.overrides}/{c.verifier_false_flags} verifier false flags let through)")
    _errors(c.errors, verbose)


def _planner(verbose: bool) -> None:
    meta, plans = recordings.load_planner()
    print(f"\nPlanner (recorded {meta['recorded_at']}, {meta['model']})")
    for reason in recordings.staleness(meta, recordings.planner_fingerprint(), "planner"):
        print(f"  STALE: {reason}")
    p = graders.grade_plan(fixtures.load_plan_cases(), plans, fixtures.load_corpus())
    print(f"  topic coverage   {_pct(p.coverage)}  ({p.topics_covered}/{p.topics_expected})")
    print(f"  answerability    {_pct(p.answerability)}  ({p.tasks_answerable}/{p.tasks_total} sub-tasks)")
    print(f"  structural       {'ok' if not p.structural_failures else p.structural_failures}")
    _errors(p.errors, verbose)


if __name__ == "__main__":
    main()
