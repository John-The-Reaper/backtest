"""Normalized Alpaca stock microstructure acquisition."""

from ..news.models import NewsArticle
from ..ownership import BorrowAvailability
from .client import AlpacaMarketDataClient
from .models import EquityMarketEvent, EquityQuote, EquityTrade

__all__ = [
    "AlpacaMarketDataClient",
    "BorrowAvailability",
    "EquityMarketEvent",
    "EquityQuote",
    "EquityTrade",
    "NewsArticle",
]
