"""Best-effort delayed option-chain acquisition through yfinance."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from ..ibkr.models import OptionRight
from .models import (
    DataSource,
    ExternalOptionChainSnapshot,
    ExternalOptionQuote,
    optional_number,
)

logger = logging.getLogger(__name__)


class YFinanceOptionsError(RuntimeError):
    """Yahoo returned no usable option data."""


class YFinanceOptionsProvider:
    """Fetch delayed chains while keeping Yahoo-specific objects internal."""

    name = DataSource.YFINANCE

    def __init__(self, ticker_factory: Callable[[str], Any] | None = None) -> None:
        self._ticker_factory = ticker_factory

    def snapshot(
        self,
        symbol: str,
        *,
        expirations: Iterable[date] | None = None,
        max_expiries: int = 1,
    ) -> ExternalOptionChainSnapshot:
        ticker = self._ticker(symbol)
        fetched_at = datetime.now(UTC)
        available = tuple(_parse_expiry(value) for value in ticker.options)
        requested = self._select_expirations(available, expirations, max_expiries)
        if not requested:
            raise YFinanceOptionsError(f"Yahoo returned no usable expiration for {symbol}")

        quotes: list[ExternalOptionQuote] = []
        errors: list[str] = []
        for expiry in requested:
            try:
                chain = ticker.option_chain(expiry.isoformat())
                quotes.extend(_frame_to_quotes(symbol, expiry, OptionRight.CALL, chain.calls))
                quotes.extend(_frame_to_quotes(symbol, expiry, OptionRight.PUT, chain.puts))
            except Exception as exc:  # noqa: BLE001 - Yahoo client raises heterogeneous errors
                errors.append(f"{expiry.isoformat()}: {exc}")

        if not quotes:
            detail = f" ({'; '.join(errors)})" if errors else ""
            raise YFinanceOptionsError(f"Yahoo returned no option quote for {symbol}{detail}")

        return ExternalOptionChainSnapshot(
            symbol=symbol.strip().upper(),
            fetched_at=fetched_at,
            underlying_price=_underlying_price(ticker),
            quotes=tuple(quotes),
            source=DataSource.YFINANCE,
            errors=tuple(errors),
        )

    def _ticker(self, symbol: str) -> Any:
        if self._ticker_factory is not None:
            return self._ticker_factory(symbol.strip().upper())
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "Yahoo options support requires: pip install 'market-data-manager[yfinance]'"
            ) from exc
        return yf.Ticker(symbol.strip().upper())

    @staticmethod
    def _select_expirations(
        available: tuple[date, ...],
        requested: Iterable[date] | None,
        max_expiries: int,
    ) -> tuple[date, ...]:
        today = datetime.now(UTC).date()
        usable = tuple(sorted(expiry for expiry in available if expiry >= today))
        if requested is None:
            return usable[:max_expiries]
        targets = set(requested)
        return tuple(expiry for expiry in usable if expiry in targets)[:max_expiries]


def _frame_to_quotes(
    symbol: str,
    expiry: date,
    right: OptionRight,
    frame: pd.DataFrame,
) -> list[ExternalOptionQuote]:
    if frame is None or frame.empty:
        return []
    quotes: list[ExternalOptionQuote] = []
    for record in frame.to_dict(orient="records"):
        strike = optional_number(record.get("strike"))
        if strike is None or strike <= 0:
            continue
        bid = optional_number(record.get("bid"))
        ask = optional_number(record.get("ask"))
        if bid == 0 and ask == 0:
            bid = ask = None
        implied_volatility = optional_number(record.get("impliedVolatility"))
        # Yahoo regularly exposes placeholder IVs derived from stale last trades
        # when no current two-sided quote exists. Do not use those for Greeks.
        if bid is None or ask is None or implied_volatility is None or implied_volatility < 0.01:
            implied_volatility = None
        quotes.append(
            ExternalOptionQuote(
                contract_symbol=_text(record.get("contractSymbol")),
                symbol=symbol.strip().upper(),
                expiry=expiry,
                strike=strike,
                right=right,
                last_trade_at=_timestamp(record.get("lastTradeDate")),
                bid=bid,
                ask=ask,
                last=optional_number(record.get("lastPrice")),
                volume=optional_number(record.get("volume")),
                open_interest=optional_number(record.get("openInterest")),
                implied_volatility=implied_volatility,
                currency=_text(record.get("currency")),
                source=DataSource.YFINANCE,
            )
        )
    return quotes


def _underlying_price(ticker: Any) -> float | None:
    try:
        info = ticker.fast_info
        value = info.get("last_price") if hasattr(info, "get") else info.last_price
        price = optional_number(value)
        if price is not None:
            return price
    except Exception:  # fast_info behavior varies by yfinance version
        logger.debug("Yahoo fast_info price unavailable", exc_info=True)

    try:
        history = ticker.history(period="5d", interval="1d", auto_adjust=False)
        if history is not None and not history.empty:
            return optional_number(history["Close"].dropna().iloc[-1])
    except Exception:  # history is a best-effort fallback
        logger.debug("Yahoo price history unavailable", exc_info=True)
    return None


def _parse_expiry(value: Any) -> date:
    return date.fromisoformat(str(value))


def _timestamp(value: Any) -> datetime | None:
    if value is None or pd.isna(value):
        return None
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None
