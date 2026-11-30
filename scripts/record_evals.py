#!/usr/bin/env python
"""Run the real Critic and Planner over the eval fixtures and commit their outputs.

This is the only part of the eval harness that calls Gemini, so it needs
GEMINI_API_KEY and is run manually, never in CI. Re-run it whenever the Critic
or Planner prompt/schema changes, or config.GEMINI_MODEL changes. CI fails
with "re-record" on either kind of mismatch until you do.

Usage:
    python scripts/record_evals.py            # both
    python scripts/record_evals.py critic     # just one
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finagent.agents.critic import Critic
from finagent.agents.planner import Planner
from finagent.config import GEMINI_MODEL
from finagent.evals import fixtures, recordings
from finagent.verification.groundedness import verify


def record_critic() -> None:
    critic = Critic(model=GEMINI_MODEL)
    results = {}
    for case in fixtures.load_claim_cases():
        print(f"  critic <- {case.id}")
        # Same handoff as the live loop: real NLI verification first, then the Critic sees it.
        report = verify(case.output)
        review = critic.run(case.task, case.output, groundedness=report)
        results[case.id] = (
            [v.flagged for v in report.claim_verifications],
            [v.verdict for v in report.claim_verifications],
            review,
        )
    print(f"  wrote {recordings.save_critic(GEMINI_MODEL, results)}")


def record_planner() -> None:
    planner = Planner(model=GEMINI_MODEL)
    plans = {}
    for case in fixtures.load_plan_cases():
        print(f"  planner <- {case.id}")
        plans[case.id] = planner.run(case.question)
    print(f"  wrote {recordings.save_planner(GEMINI_MODEL, plans)}")


def main() -> None:
    which = set(sys.argv[1:]) or {"critic", "planner"}
    print(f"Recording with {GEMINI_MODEL} (stored in each recording; replay fails if it changes)")
    if "critic" in which:
        record_critic()
    if "planner" in which:
        record_planner()
    print("\nNow run: python scripts/run_evals.py")


if __name__ == "__main__":
    main()
