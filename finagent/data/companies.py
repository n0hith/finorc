"""Recognising which companies a research question is about.

A fixed table, not named-entity recognition. Keyword ranking over general
headline feeds can't tell "Tesla" from any other car maker. Once a question
names a company, the source layer only accepts articles that mention it
(see `rss_source.rank`). A table is explicit, deterministic and testable,
and a company missing from it just falls back to plain keyword ranking.
That limitation is accepted on purpose: adding a company is one line.

Matching rules:
- Names and aliases match case-insensitively as whole words or phrases, so
  "Tesla's" matches "tesla" but "Metaverse" doesn't match "meta".
- Names that are also ordinary words (`common_word=True`: Meta, Apple,
  Oracle, Amazon) must be capitalized, so "a meta analysis" doesn't match
  Meta. Capitalized uses ("the Amazon rainforest") still match; financial
  headlines rarely mean those, so that ambiguity is accepted.
- Tickers match only in upper case (optionally with a leading "$"), so the
  ticker "META" or "NOW" can't be triggered by the ordinary words "meta" or
  "now".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Company:
    name: str
    ticker: str
    aliases: tuple[str, ...] = ()
    common_word: bool = False
    """The name is also an everyday word, so it only matches capitalized."""
    _patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = (self.name, *self.aliases)
        flags = 0 if self.common_word else re.IGNORECASE
        patterns = [re.compile(rf"(?<![\w-]){re.escape(n)}(?![\w-])", flags) for n in names]
        patterns.append(re.compile(rf"(?<![\w.-])\$?{re.escape(self.ticker)}(?![\w-])"))
        object.__setattr__(self, "_patterns", tuple(patterns))

    @property
    def label(self) -> str:
        return f"{self.name} ({self.ticker})"

    def mentioned_in(self, text: str) -> bool:
        return any(p.search(text) for p in self._patterns)


COMPANIES: tuple[Company, ...] = (
    Company("Apple", "AAPL", common_word=True),
    Company("Microsoft", "MSFT"),
    Company("Nvidia", "NVDA"),
    Company("Tesla", "TSLA"),
    Company("Amazon", "AMZN", common_word=True),
    Company("Alphabet", "GOOGL", ("Google",)),
    Company("Meta", "META", ("Meta Platforms", "Facebook"), common_word=True),
    Company("Netflix", "NFLX"),
    Company("AMD", "AMD", ("Advanced Micro Devices",)),
    Company("Intel", "INTC"),
    Company("Broadcom", "AVGO"),
    Company("TSMC", "TSM", ("Taiwan Semiconductor",)),
    Company("Marvell", "MRVL"),
    Company("Oracle", "ORCL", common_word=True),
    Company("Salesforce", "CRM"),
    Company("Palantir", "PLTR"),
    Company("JPMorgan", "JPM", ("JPMorgan Chase", "JP Morgan")),
    Company("Goldman Sachs", "GS"),
    Company("Bank of America", "BAC"),
    Company("Berkshire Hathaway", "BRK.B", ("Berkshire",)),
    Company("Exxon Mobil", "XOM", ("Exxon", "ExxonMobil")),
    Company("Chevron", "CVX"),
    Company("Boeing", "BA"),
    Company("Walmart", "WMT"),
    Company("Disney", "DIS"),
    Company("Coca-Cola", "KO"),
)


def find_companies(text: str) -> list[Company]:
    """Companies from the table that `text` names, in table order."""
    return [c for c in COMPANIES if c.mentioned_in(text)]
