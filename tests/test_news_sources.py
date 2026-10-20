from datetime import UTC, datetime

from data_manager.news.sec import SecFilingsClient
from data_manager.news.yahoo import _normalize_yahoo_article


def test_yahoo_nested_news_is_normalized() -> None:
    article = _normalize_yahoo_article(
        {
            "content": {
                "id": "story-1",
                "title": "Nvidia launches a new platform",
                "summary": "A product announcement.",
                "pubDate": "2026-09-02T12:30:00Z",
                "provider": {"displayName": "Reuters"},
                "canonicalUrl": {"url": "https://example.com/story-1"},
            }
        },
        "NVDA",
    )

    assert article is not None
    assert article.article_id == "story-1"
    assert article.source == "Reuters"
    assert article.symbols == ("NVDA",)
    assert article.created_at == datetime(2026, 9, 2, 12, 30, tzinfo=UTC)


def test_yahoo_legacy_search_result_preserves_publisher_and_tickers() -> None:
    article = _normalize_yahoo_article(
        {
            "uuid": "legacy-1",
            "title": "Broadcom earnings preview",
            "publisher": "Benzinga Prediction Markets",
            "link": "https://finance.yahoo.com/example",
            "providerPublishTime": 1_788_355_577,
            "relatedTickers": ["AVGO", "GOOG"],
        },
        "AVGO",
    )

    assert article is not None
    assert article.article_id == "legacy-1"
    assert article.source == "Benzinga Prediction Markets"
    assert article.url == "https://finance.yahoo.com/example"
    assert article.symbols == ("AVGO", "GOOG")


def test_yahoo_legacy_search_news_preserves_publisher_link_and_symbols() -> None:
    article = _normalize_yahoo_article(
        {
            "uuid": "legacy-1",
            "title": "Broadcom earnings preview",
            "publisher": "Benzinga Prediction Markets",
            "link": "https://finance.yahoo.com/legacy-1",
            "providerPublishTime": 1_788_355_577,
            "relatedTickers": ["AVGO", "GOOG"],
        },
        "AVGO",
    )

    assert article is not None
    assert article.article_id == "legacy-1"
    assert article.source == "Benzinga Prediction Markets"
    assert article.url == "https://finance.yahoo.com/legacy-1"
    assert article.symbols == ("AVGO", "GOOG")


def test_sec_recent_material_filing_is_normalized() -> None:
    class FakeSecClient(SecFilingsClient):
        def _get_json(self, url: str):
            if "company_tickers" in url:
                return {"0": {"ticker": "NVDA", "cik_str": 1045810, "title": "NVIDIA CORP"}}
            return {
                "filings": {
                    "recent": {
                        "form": ["8-K", "4"],
                        "filingDate": ["2026-09-02", "2026-09-02"],
                        "acceptanceDateTime": ["2026-09-02T12:31:10Z", "2026-09-02T12:32:00Z"],
                        "accessionNumber": ["0001045810-26-000001", "ignored"],
                        "primaryDocument": ["nvda-8k.htm", "ignored.htm"],
                        "primaryDocDescription": ["Current report", "Ownership report"],
                    }
                }
            }

    articles = FakeSecClient()._fetch_filings(
        ("NVDA",),
        datetime(2026, 9, 2, tzinfo=UTC),
        datetime(2026, 9, 3, tzinfo=UTC),
        ("8-K", "10-Q"),
    )

    assert len(articles) == 1
    assert articles[0].headline == "NVIDIA CORP filed 8-K"
    assert articles[0].source == "SEC EDGAR"
    assert articles[0].symbols == ("NVDA",)
    assert "/1045810/000104581026000001/nvda-8k.htm" in str(articles[0].url)
