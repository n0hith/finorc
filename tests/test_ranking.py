"""Source ranking (rss_source.rank) and company detection (companies.py).

Pure functions over hand-made snippets: no network, no API key, no models.
"""

from __future__ import annotations

from finagent.data import rss_source
from finagent.data.companies import find_companies
from finagent.data.rss_source import content_terms, rank
from finagent.orchestration.context import DataSnippet


def _s(sid: str, title: str, text: str = "") -> DataSnippet:
    return DataSnippet(id=sid, source="x", title=title, text=text, published_at="", url="")


def _ids(snippets: list[DataSnippet]) -> list[str]:
    return [s.id for s in snippets]


# --- 1. Stopwords are ignored ------------------------------------------------


def test_stopwords_alone_do_not_make_an_article_relevant() -> None:
    corpus = [_s("filler", "What the market is doing and why it is in the news"), _s("oil", "Oil slides on demand fears")]
    assert _ids(rank(corpus, "What is the outlook for oil?")) == ["oil"]


def test_planner_instruction_words_are_ignored() -> None:
    corpus = [_s("verb", "Regulators identify and analyze new rules"), _s("opec", "OPEC output cut extended")]
    assert _ids(rank(corpus, "Identify and analyze OPEC output decisions")) == ["opec"]


def test_content_terms_drop_stopwords_and_keep_short_topic_words() -> None:
    assert content_terms("What is the impact of AI on the U.S. labor market?") == {"ai", "labor", "market"}


# --- 2. Whole words only -----------------------------------------------------


def test_short_term_does_not_match_inside_longer_word() -> None:
    corpus = [_s("said", "Analysts said retail sales held up"), _s("ai", "AI chip demand lifts suppliers")]
    assert _ids(rank(corpus, "AI chips")) == ["ai"]


def test_no_substring_match_returns_nothing() -> None:
    assert rank([_s("1", "Rate cuts are coming")], "rat") == []


def test_more_shared_words_rank_higher() -> None:
    corpus = [_s("one", "Oil prices dip"), _s("two", "Oil prices fall as OPEC supply rises")]
    assert _ids(rank(corpus, "oil prices OPEC supply")) == ["two", "one"]


# --- 3. Company focus --------------------------------------------------------


def test_company_named_in_question_limits_sources_to_that_company() -> None:
    corpus = [
        _s("xpeng", "Xpeng chips power every EV it sells, rivals in robotaxi and EV pricing race"),
        _s("tesla", "Tesla shares slip after delivery miss"),
    ]
    # The sub-task never names Tesla and shares more words with the Xpeng
    # article, but the question is about Tesla.
    result = rank(corpus, "EV pricing and robotaxi competition", focus="What is driving Tesla's share price?")
    assert _ids(result) == ["tesla"]


def test_company_with_no_coverage_returns_no_sources() -> None:
    corpus = [_s("xpeng", "Xpeng expands EV chip sales"), _s("nvda", "Nvidia CEO meets lawmakers")]
    assert rank(corpus, "EV competition", focus="What is driving Tesla stock?") == []


def test_ticker_in_question_is_recognised() -> None:
    corpus = [_s("other", "EV demand cools"), _s("tsla", "Tesla recalls Model Y")]
    assert _ids(rank(corpus, "Why is TSLA down?")) == ["tsla"]


def test_any_named_company_counts() -> None:
    corpus = [_s("amd", "AMD wins data center deal"), _s("nvda", "Nvidia guidance beats"), _s("intel", "Intel delays fab")]
    assert set(_ids(rank(corpus, "Nvidia vs AMD in data center chips"))) == {"amd", "nvda"}


def test_company_detection_rules() -> None:
    assert [c.ticker for c in find_companies("Tesla's margins")] == ["TSLA"]
    assert [c.ticker for c in find_companies("watch $NVDA today")] == ["NVDA"]
    assert [c.ticker for c in find_companies("Google ad revenue")] == ["GOOGL"]
    # Lower-case words that happen to be tickers don't count.
    assert find_companies("meta analysis shows rates matter now") == []
    assert find_companies("the metaverse hype") == []


def test_without_a_company_ranking_is_unrestricted() -> None:
    corpus = [_s("1", "Oil prices fall"), _s("2", "Tesla oil exposure")]
    assert _ids(rank(corpus, "oil prices")) == ["1", "2"]


def test_fetcher_for_binds_the_question_as_focus(monkeypatch) -> None:
    corpus = [_s("xpeng", "Xpeng EV sales jump"), _s("tesla", "Tesla EV sales slow")]
    monkeypatch.setattr(rss_source, "fetch_all", lambda: corpus)
    fetch = rss_source.fetcher_for("How is Tesla doing?")
    assert _ids(fetch("EV sales")) == ["tesla"]


def test_common_word_names_only_match_capitalized() -> None:
    assert [c.ticker for c in find_companies("Apple and Meta report earnings")] == ["AAPL", "META"]
    assert find_companies("an apple a day; the oracle spoke") == []
