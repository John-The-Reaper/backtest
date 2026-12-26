"""Build a provider-labelled option snapshot when IBKR is unavailable."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime

from ..ibkr.models import (
    Instrument,
    MarketDataType,
    OptionChainSnapshot,
    OptionContract,
    OptionSnapshot,
    UnderlyingQuote,
)
from .models import DataSource, ExternalOptionChainSnapshot

_OCC_SYMBOL = re.compile(r"^([A-Z0-9.]+)\d{6}[CP]\d{8}$")
_QUOTE_FIELDS = ("bid", "ask", "last", "volume", "open_interest", "implied_volatility")


def standalone_yfinance_chain(
    source: ExternalOptionChainSnapshot,
    *,
    strike_range_pct: float,
) -> OptionChainSnapshot:
    """Normalize a Yahoo chain without inventing market-data timestamps or IBKR IDs."""
    if source.source is not DataSource.YFINANCE:
        raise ValueError("Standalone conversion requires a Yahoo option chain")
    spot = source.underlying_price
    if spot is None or spot <= 0:
        raise ValueError(f"No usable underlying price for {source.symbol}")
    symbol = source.symbol.upper()
    fetched_at = source.fetched_at.astimezone(UTC)
    underlying_id = _local_id(f"underlying:{symbol}")
    instrument = Instrument(
        con_id=underlying_id,
        symbol=symbol,
        security_type="STK",
        exchange="YAHOO",
        currency="USD",
    )
    options: list[OptionSnapshot] = []
    seen: set[tuple[object, ...]] = set()
    for quote in source.quotes:
        if quote.symbol.upper() != symbol or quote.currency not in (None, "USD"):
            continue
        if not spot * (1 - strike_range_pct) <= quote.strike <= spot * (1 + strike_range_pct):
            continue
        if quote.contract_symbol:
            match = _OCC_SYMBOL.fullmatch(quote.contract_symbol)
            if match is None or match.group(1) != symbol:
                continue  # Exclude adjusted/non-standard option roots.
        if quote.key in seen:
            continue
        seen.add(quote.key)
        contract = OptionContract(
            con_id=_local_id(f"option:{symbol}:{quote.expiry}:{quote.strike:.8f}:{quote.right.value}"),
            underlying_con_id=underlying_id,
            symbol=symbol,
            local_symbol=quote.contract_symbol,
            expiry=quote.expiry,
            strike=quote.strike,
            right=quote.right,
            exchange="YAHOO",
            currency="USD",
            trading_class=symbol,
            multiplier=100,
        )
        sources = {
            field: DataSource.YFINANCE.value
            for field in _QUOTE_FIELDS if getattr(quote, field) is not None
        }
        options.append(OptionSnapshot(
            observed_at=fetched_at,
            contract=contract,
            underlying_price=spot,
            bid=quote.bid,
            ask=quote.ask,
            last=quote.last,
            volume=quote.volume,
            open_interest=quote.open_interest,
            implied_volatility=quote.implied_volatility,
            market_data_type=MarketDataType.DELAYED_FROZEN,
            field_sources=sources,
            field_observed_at={"last": quote.last_trade_at} if quote.last_trade_at else {},
        ))
    if not options:
        raise ValueError(f"No standard Yahoo options within ±{strike_range_pct:.0%} of {symbol}")
    return OptionChainSnapshot(
        symbol=symbol,
        started_at=fetched_at,
        completed_at=datetime.now(UTC),
        underlying=UnderlyingQuote(
            observed_at=fetched_at,
            instrument=instrument,
            last=spot,
            market_data_type=MarketDataType.DELAYED_FROZEN,
        ),
        options=tuple(options),
    )


def standalone_cboe_chain(
    source: ExternalOptionChainSnapshot,
    *,
    strike_range_pct: float,
) -> OptionChainSnapshot:
    """Normalize a CBOE chain without inventing market-data timestamps or IBKR IDs."""
    if source.source is not DataSource.CBOE:
        raise ValueError("Standalone conversion requires a CBOE option chain")
    spot = source.underlying_price
    if spot is None or spot <= 0:
        raise ValueError(f"No usable underlying price for {source.symbol}")
    symbol = source.symbol.upper()
    fetched_at = source.fetched_at.astimezone(UTC)
    underlying_id = _local_id(f"underlying:{symbol}")
    instrument = Instrument(
        con_id=underlying_id,
        symbol=symbol,
        security_type="STK",
        exchange="CBOE",
        currency="USD",
    )
    options: list[OptionSnapshot] = []
    seen: set[tuple[object, ...]] = set()
    for quote in source.quotes:
        if quote.symbol.upper() != symbol or quote.currency not in (None, "USD"):
            continue
        if not spot * (1 - strike_range_pct) <= quote.strike <= spot * (1 + strike_range_pct):
            continue
        if quote.key in seen:
            continue
        seen.add(quote.key)
        contract = OptionContract(
            con_id=_local_id(f"option:{symbol}:{quote.expiry}:{quote.strike:.8f}:{quote.right.value}"),
            underlying_con_id=underlying_id,
            symbol=symbol,
            local_symbol=quote.contract_symbol,
            expiry=quote.expiry,
            strike=quote.strike,
            right=quote.right,
            exchange="CBOE",
            currency="USD",
            trading_class=symbol,
            multiplier=100,
        )
        sources = {
            field: DataSource.CBOE.value
            for field in _QUOTE_FIELDS if getattr(quote, field) is not None
        }
        for greek in ("delta", "gamma", "theta", "vega"):
            if getattr(quote, greek) is not None:
                sources[greek] = DataSource.CBOE.value

        options.append(OptionSnapshot(
            observed_at=fetched_at,
            contract=contract,
            underlying_price=spot,
            bid=quote.bid,
            ask=quote.ask,
            last=quote.last,
            volume=quote.volume,
            open_interest=quote.open_interest,
            implied_volatility=quote.implied_volatility,
            delta=quote.delta,
            gamma=quote.gamma,
            theta=quote.theta,
            vega=quote.vega,
            market_data_type=MarketDataType.DELAYED_FROZEN,
            field_sources=sources,
            field_observed_at={"last": quote.last_trade_at} if quote.last_trade_at else {},
        ))
    if not options:
        raise ValueError(f"No standard CBOE options within ±{strike_range_pct:.0%} of {symbol}")
    return OptionChainSnapshot(
        symbol=symbol,
        started_at=fetched_at,
        completed_at=datetime.now(UTC),
        underlying=UnderlyingQuote(
            observed_at=fetched_at,
            instrument=instrument,
            last=spot,
            market_data_type=MarketDataType.DELAYED_FROZEN,
        ),
        options=tuple(options),
        provenance=dict(source.provenance),
    )


def _local_id(value: str) -> int:
    """Stable negative surrogate, disjoint from positive IBKR conIds."""
    digest = hashlib.blake2b(value.encode(), digest_size=8, person=b"ARGUSOPT").digest()
    return -1 - (int.from_bytes(digest, "big") & ((1 << 62) - 1))
