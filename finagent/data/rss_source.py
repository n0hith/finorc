"""Real financial news data source, backed by a fixed set of RSS feeds.

This is the Phase 3 replacement for `stub_source.py`. It implements the exact
same `fetch(query, limit) -> list[DataSnippet]` signature, so the Analyst and
orchestration loop don't change at all - only the import in
`scripts/run_research.py` / `finagent/api/main.py` points here instead.

Design notes:

- **Fixed feed list, not configurable.** The feeds below are hardcoded rather
  than pulled from env/config. These are general financial news sources (not
  per-ticker or per-topic feeds), so there's nothing a deployer would
  realistically need to override - keeping them in code matches the stub's
  self-contained style and avoids config surface this project doesn't need.
- **Ranking, not search.** None of these feeds support server-side query
  search; they're just "latest headlines" firehoses. So this pulls a batch of
  recent entries from each feed and ranks them against the query, then
  returns the top `limit`. Ranking counts shared *content words*: whole
  words only (so "ai" no longer matches "said"), with stopwords and
  research-instruction verbs ("analyze", "identify") ignored. It is still a
  heuristic, not semantic search.
- **Company focus.** If the research question names a company from
  `companies.COMPANIES`, only articles that mention that company are
  returned, even for a generic sub-task like "macro factors". If none do,
  the result is empty. The Analyst then has nothing to cite, and the trace
  says that no article mentioned the company, rather than answering from
  other companies' news (which is what happened before: a Tesla question was
  answered with Xpeng and Nvidia stories).
- **Fails open to an empty list, per feed and overall.** A dead/slow/malformed
  feed is skipped with a loud stderr warning rather than raising - one bad feed shouldn't
  break a research run. If every feed fails, or nothing overlaps the query,
  `fetch` returns `[]` rather than silently falling back to fake data: the
  Analyst then has to say "no relevant data" honestly instead of the pipeline
  pretending a live run succeeded when it didn't.
- **Short in-process cache per feed URL.** One research question fans out
  into several Analyst sub-tasks, each calling `fetch()` independently. Without
  caching that means re-downloading the same handful of feeds N times in a
  few seconds. A simple TTL cache keyed by feed URL avoids that without
  needing any external cache.
- **Sentiment scored here, at the source (Phase 4).** Each snippet is run
  through FinBERT once, right after parsing, and the result is cached
  alongside the snippet itself. The alternative - scoring lazily wherever a
  snippet is consumed - would mean the Analyst (or anything else reading
  `DataSnippet`s) needs to know sentiment scoring exists at all. Scoring at
  the source means `DataSnippet.sentiment` is just always there, and
  `stub_source.py` staying `sentiment=None` is a deliberate, visible
  consequence of being a non-live source rather than an oversight.
"""

from __future__ import annotations

import re
import sys
import time
import urllib.request
from html import unescape
from typing import Callable

import feedparser

from finagent.analysis import finbert
from finagent.data.companies import find_companies
from finagent.orchestration.context import DataSnippet

_FEEDS: list[tuple[str, str]] = [
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    # MarketWatch's own feeds.marketwatch.com URL started redirecting to an
    # HTTP 400 (found 2026-11-30); this is its official feed, hosted by Dow Jones.
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    # Yahoo retired its general news RSS (every /news/rss* URL returns 404 as of
    # 2026-11-30). Its headline feed still works per ticker. Scoped to ^GSPC
    # (S&P 500), it returns market-wide news rather than one company's.
    ("Yahoo Finance", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US"),
    ("Investing.com", "https://www.investing.com/rss/news.rss"),
]

_ENTRIES_PER_FEED = 20
"""How many recent items to pull from each feed before ranking."""

_FETCH_TIMEOUT_SECONDS = 8
_CACHE_TTL_SECONDS = 600
_USER_AGENT = "Mozilla/5.0 (compatible; FinAgentBot/1.0)"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its itself just me more most my no nor not now
    of off on once only or other our ours out over own same she should so some such than that the their
    theirs them then there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your yours lately recently recent current latest
    main key major primary amid also s t
    """.split()
)
"""English function words. Matching on these made every article look relevant."""

_INSTRUCTION_WORDS = frozenset(
    """
    analyze analyse assess describe determine evaluate examine explain explore identify investigate
    review summarize summarise outline discuss consider factors affecting impact impacts
    """.split()
)
"""Words the Planner uses to phrase a sub-task ("Analyze...", "Identify the
factors..."). They describe the task, not the topic, so they aren't matched."""

_feed_cache: dict[str, tuple[float, list[DataSnippet]]] = {}
"""feed_url -> (fetched_at_monotonic, snippets). Process-local, not persisted."""


def _strip_html(text: str) -> str:
    return unescape(_HTML_TAG_RE.sub("", text)).strip()


def _parse_published_at(entry) -> str:
    parsed = entry.get("published_parsed")
    if parsed is not None:
        return time.strftime("%Y-%m-%d", parsed)
    return entry.get("published", "")


def _warn_feed_failure(name: str, url: str, exc: Exception) -> None:
    """Print a feed failure to stderr where it can't be missed.

    This was a `logger.warning` before. With no logging config, that went to
    Python's last-resort handler, and under uvicorn it could be filtered out
    entirely, so two dead feeds went unnoticed until the Phase 6 corpus
    snapshot. Failing open is still the right behavior (one dead feed
    shouldn't kill a research run), but it has to be loud: a run that
    silently uses half its sources looks exactly like a healthy one.

    Failures aren't cached, so a feed that stays down warns on every fetch
    (once per Analyst sub-task). That repetition is deliberate.
    """
    print(
        f"WARNING: news feed '{name}' failed and was skipped ({type(exc).__name__}: {exc}). "
        f"Research results will be based on fewer sources. URL: {url}",
        file=sys.stderr,
        flush=True,
    )


def _fetch_one_feed(name: str, url: str) -> list[DataSnippet]:
    cached = _feed_cache.get(url)
    if cached is not None:
        fetched_at, snippets = cached
        if time.monotonic() - fetched_at < _CACHE_TTL_SECONDS:
            return snippets

    try:
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=_FETCH_TIMEOUT_SECONDS) as response:
            raw = response.read()
        parsed_feed = feedparser.parse(raw)
        feed_source = parsed_feed.feed.get("title") or name

        snippets: list[DataSnippet] = []
        for entry in parsed_feed.entries[:_ENTRIES_PER_FEED]:
            link = entry.get("link", "")
            entry_id = entry.get("id") or link
            if not entry_id:
                continue
            title = _strip_html(entry.get("title", ""))
            text = _strip_html(entry.get("summary", ""))
            snippets.append(
                DataSnippet(
                    id=entry_id,
                    source=feed_source,
                    title=title,
                    text=text,
                    published_at=_parse_published_at(entry),
                    url=link,
                    sentiment=finbert.classify(f"{title}. {text}" if text else title),
                )
            )
    except Exception as exc:
        _warn_feed_failure(name, url, exc)
        return []

    _feed_cache[url] = (time.monotonic(), snippets)
    return snippets


def fetch(query: str, limit: int = 3, *, focus: str = "") -> list[DataSnippet]:
    """Fetch recent articles across all configured feeds and rank by relevance to `query`.

    `focus` is the original research question, used only to detect which
    companies the run is about (see `rank`). Returns `[]` if every feed
    fails or nothing relevant is found.
    """
    return rank(fetch_all(), query, limit, focus=focus)


def fetcher_for(question: str) -> Callable[[str], list[DataSnippet]]:
    """A one-argument fetch for the Analyst, bound to the run's question.

    The Analyst only passes its sub-task description. Binding the question
    here keeps a company named in the question in focus for every sub-task,
    without the Analyst needing to know about it.
    """
    return lambda query: fetch(query, focus=question)


def fetch_all() -> list[DataSnippet]:
    """Every snippet currently available across all feeds, unranked (used to freeze eval corpora)."""
    all_snippets: list[DataSnippet] = []
    for name, url in _FEEDS:
        all_snippets.extend(_fetch_one_feed(name, url))
    return all_snippets


def content_terms(text: str) -> set[str]:
    """Lower-cased whole words of `text`, minus stopwords and instruction words."""
    return {
        w
        for w in _WORD_RE.findall(text.lower())
        if len(w) > 1 and w not in _STOPWORDS and w not in _INSTRUCTION_WORDS
    }


def rank(all_snippets: list[DataSnippet], query: str, limit: int = 3, *, focus: str = "") -> list[DataSnippet]:
    """Dedupe and rank `all_snippets` against `query` by shared content words.

    If `query` or `focus` names a known company, only snippets mentioning
    one of those companies are kept, ranked by content-word overlap. They are
    kept even with no other overlap, since an article about the company
    beats an on-topic article about someone else. Otherwise a snippet needs
    at least one shared content word to be returned.

    Pure function, split out from `fetch` so the Phase 6 eval harness can run
    the exact production ranking over a frozen corpus instead of live feeds.
    """
    query_terms = content_terms(query)
    companies = find_companies(f"{focus} {query}")
    seen_ids: set[str] = set()
    deduped: list[DataSnippet] = []
    for snippet in all_snippets:
        if snippet.id in seen_ids:
            continue
        seen_ids.add(snippet.id)
        deduped.append(snippet)

    def text(snippet: DataSnippet) -> str:
        return f"{snippet.title} {snippet.text}"

    if companies:
        deduped = [s for s in deduped if any(c.mentioned_in(text(s)) for c in companies)]

    scores = {s.id: len(query_terms & content_terms(text(s))) for s in deduped}
    ranked = sorted(deduped, key=lambda s: scores[s.id], reverse=True)
    relevant = ranked if companies else [s for s in ranked if scores[s.id] > 0]
    return relevant[:limit]
