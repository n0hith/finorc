#!/usr/bin/env python
"""Run one real research question and save its Trace for the page's demo mode.

Needs GEMINI_API_KEY and live RSS feeds. The output is written exactly as the
pipeline produced it; the demo is meant to show a real run, so don't edit it.

Usage:
    python scripts/save_demo_trace.py "Why did Nvidia stock move this week?"
    python scripts/save_demo_trace.py --out scratch_out/try1.json "..."
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finagent.agents.analyst import Analyst
from finagent.agents.critic import Critic
from finagent.agents.planner import Planner
from finagent.api.trace import build_trace
from finagent.config import get_settings
from finagent.data import rss_source
from finagent.orchestration.events import print_sink
from finagent.orchestration.loop import run_research

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "finagent" / "api" / "static" / "demo_trace.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    settings = get_settings()
    result = run_research(
        args.question,
        planner=Planner(),
        analyst=Analyst(fetch=rss_source.fetcher_for(args.question)),
        critic=Critic(),
        max_revisions=settings.max_revisions,
        event_sink=print_sink,
    )
    trace = build_trace(result)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(trace.model_dump_json(indent=2) + "\n", encoding="utf-8")

    flagged = sum(c.status == "flagged" for t in trace.tasks for c in t.claims)
    total = sum(len(t.claims) for t in trace.tasks)
    print(f"\nSaved {args.out} - {len(trace.tasks)} tasks, {total} claims, {flagged} flagged, overall {trace.overall_verdict}")


if __name__ == "__main__":
    main()
