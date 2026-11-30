"""A dead feed must fail open (empty list, run continues) AND be loud about it.
No network: urlopen is patched to fail."""

from __future__ import annotations

from finagent.data import rss_source


def test_feed_failure_prints_warning_and_fails_open(monkeypatch, capsys) -> None:
    def boom(*args, **kwargs):
        raise OSError("HTTP Error 404: Not Found")

    monkeypatch.setattr(rss_source.urllib.request, "urlopen", boom)
    monkeypatch.setattr(rss_source, "_feed_cache", {})

    assert rss_source._fetch_one_feed("Example Feed", "https://example.invalid/rss") == []

    err = capsys.readouterr().err
    assert "WARNING" in err and "Example Feed" in err and "404" in err


def test_every_failing_feed_warns(monkeypatch, capsys) -> None:
    monkeypatch.setattr(rss_source.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(rss_source, "_feed_cache", {})

    assert rss_source.fetch("oil prices") == []
    assert capsys.readouterr().err.count("WARNING: news feed") == len(rss_source._FEEDS)
