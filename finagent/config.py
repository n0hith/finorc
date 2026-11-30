"""Runtime configuration, loaded from environment variables (and .env in dev)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


GEMINI_MODEL = "gemini-3.5-flash-lite"
"""The one Gemini model every agent calls.

A pinned name, not a `-latest` alias and not an env override, because the eval
recordings (evals/recordings/) are only valid for the exact model that made
them. With an alias, Google could change the model underneath the recordings
and nobody would notice. Change the model here, then re-run
scripts/record_evals.py; CI fails with "re-record" until you do."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    max_revisions: int

    @classmethod
    def load(cls) -> "Settings":
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        return cls(
            gemini_api_key=api_key,
            max_revisions=int(os.environ.get("FINAGENT_MAX_REVISIONS", "2")),
        )


def get_settings() -> Settings:
    """Load settings lazily so importing this module never requires an API key."""
    return Settings.load()
