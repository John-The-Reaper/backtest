"""Normalized multi-source market-news acquisition."""

from .models import NewsArticle
from .sec import SecFilingsClient
from .yahoo import YahooFinanceNewsClient

__all__ = ["NewsArticle", "SecFilingsClient", "YahooFinanceNewsClient"]
