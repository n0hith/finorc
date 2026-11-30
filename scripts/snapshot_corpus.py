#!/usr/bin/env python
"""Freeze the current live RSS feeds into evals/fixtures/corpus.json.

The eval harness runs against this frozen snapshot, not live feeds, so CI is
deterministic and needs no network. Re-run this only when you deliberately
want a fresh corpus - doing so invalidates plan-case expectations and
recordings built against the old one.

Usage: python scripts/snapshot_corpus.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finagent.data import rss_source


def main() -> None:
    snippets = rss_source.fetch_all()
    if not snippets:
        sys.exit("No snippets fetched - every feed failed. Not overwriting the corpus.")
    out = ROOT / "evals" / "fixtures" / "corpus.json"
    payload = {"snapshot_date": date.today().isoformat(), "snippets": [asdict(s) for s in snippets]}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(snippets)} snippets to {out}")


if __name__ == "__main__":
    main()
