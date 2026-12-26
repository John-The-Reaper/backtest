"""Best-effort Yahoo Finance news adapter for personal research use."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime
from typing import Any

from .models import NewsArticle


class YahooFinanceNewsClient:
    """Normalize yfinance news while keeping this unofficial source optional."""

    async def fetch_news(
        self,
        symbols: tuple[str, ...],
        *,
        limit_per_symbol: int = 10,
    ) -> tuple[NewsArticle, ...]:
        return await asyncio.to_thread(self._fetch_news, symbols, limit_per_symbol)

    def _fetch_news(
        self,
        symbols: tuple[str, ...],
        limit_per_symbol: int,
    ) -> tuple[NewsArticle, ...]:
        import yfinance as yf

        articles: dict[str, NewsArticle] = {}
        for symbol in dict.fromkeys(item.upper() for item in symbols):
            # Search is materially more ticker-specific than Ticker.get_news(),
            # which can append unrelated generic finance headlines.
            for row in yf.Search(symbol, max_results=0, news_count=limit_per_symbol).news:
                article = _normalize_yahoo_article(row, symbol)
                if article is not None:
                    existing = articles.get(article.article_id)
                    if existing is not None:
                        article = article.model_copy(
                            update={"symbols": tuple(dict.fromkeys((*existing.symbols, symbol)))}
                        )
                    articles[article.article_id] = article
        return tuple(sorted(articles.values(), key=lambda article: article.created_at, reverse=True))


def _normalize_yahoo_article(row: dict[str, Any], symbol: str) -> NewsArticle | None:
    content = row.get("content") if isinstance(row.get("content"), dict) else row
    headline = str(content.get("title") or "").strip()
    if not headline:
        return None
    article_id = str(
        content.get("id") or content.get("uuid") or row.get("id") or row.get("uuid") or ""
    ).strip()
    canonical = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
    url = canonical.get("url") if isinstance(canonical, dict) else canonical
    url = url or content.get("link")
    provider = content.get("provider") or {}
    source = provider.get("displayName") if isinstance(provider, dict) else provider
    source = source or content.get("publisher")
    summary = str(content.get("summary") or content.get("description") or "").strip()
    published = content.get("pubDate") or content.get("displayTime") or content.get("providerPublishTime")
    created_at = _yahoo_time(published)
    if not article_id:
        digest = hashlib.sha1(headline.encode(), usedforsecurity=False).hexdigest()[:16]
        article_id = f"{symbol}:{int(created_at.timestamp())}:{digest}"
    related = content.get("relatedTickers")
    symbols = tuple(related) if isinstance(related, list) and related else (symbol,)
    return NewsArticle(
        article_id=article_id,
        headline=headline,
        summary=summary,
        author=str(source or "Yahoo Finance"),
        created_at=created_at,
        updated_at=created_at,
        url=str(url) if url else None,
        symbols=symbols,
        source=str(source or "Yahoo Finance"),
    )


def _yahoo_time(value: Any) -> datetime:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=UTC)
    if isinstance(value, str) and value:
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return datetime.now(UTC)
