from datetime import UTC

from data_manager.alpaca.client import _news


def test_alpaca_news_is_normalized() -> None:
    article = _news(
        {
            "id": 42,
            "headline": "  Company reports results  ",
            "summary": "  Quarterly update. ",
            "author": "Desk",
            "created_at": "2026-09-02T12:30:00Z",
            "updated_at": "2026-09-02T12:31:00Z",
            "url": "https://example.com/article",
            "symbols": ["nvda", "NVDA", " amd "],
            "source": "benzinga",
        }
    )

    assert article.article_id == "42"
    assert article.headline == "Company reports results"
    assert article.symbols == ("NVDA", "AMD")
    assert article.created_at.tzinfo == UTC
