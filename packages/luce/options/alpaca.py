"""Read-only, bounded Alpaca indicative option-chain supplement."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..ibkr.models import OptionRight
from .models import optional_number

_OCC_SYMBOL = re.compile(r"^([A-Z0-9.]+)(\d{6})([CP])(\d{8})$")


class AlpacaOptionsError(RuntimeError):
    """No usable Alpaca option observations were returned."""


@dataclass(frozen=True, slots=True)
class AlpacaOptionObservation:
    symbol: str
    expiry: date
    strike: float
    right: OptionRight
    multiplier: int | None = None
    quote_at: datetime | None = None
    bid: float | None = None
    ask: float | None = None
    implied_volatility: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    open_interest: float | None = None
    open_interest_date: date | None = None

    @property
    def key(self) -> tuple[date, float, OptionRight]:
        return self.expiry, round(self.strike, 8), self.right


@dataclass(frozen=True, slots=True)
class AlpacaOptionChain:
    symbol: str
    fetched_at: datetime
    observations: tuple[AlpacaOptionObservation, ...]
    errors: tuple[str, ...] = ()


class AlpacaOptionsProvider:
    """Fetch indicative IV and dated OI without treating modified quotes as NBBO."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        *,
        request_json: Callable[[str], dict[str, Any]] | None = None,
        max_pages_per_expiry: int = 10,
    ) -> None:
        if not api_key.strip() or not secret_key.strip():
            raise ValueError("Alpaca API key and secret are required")
        self._api_key = api_key
        self._secret_key = secret_key
        self._request_json = request_json or self._get_json
        self.max_pages_per_expiry = max_pages_per_expiry

    def snapshot(
        self,
        symbol: str,
        *,
        expirations: Iterable[date],
        strike_min: float,
        strike_max: float,
    ) -> AlpacaOptionChain:
        ticker = symbol.strip().upper()
        rows: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        for expiry in sorted(set(expirations)):
            bounds = {
                "strike_price_gte": strike_min,
                "strike_price_lte": strike_max,
                "expiration_date": expiry.isoformat(),
                "root_symbol": ticker,
            }
            try:
                snapshots = self._pages(
                    f"https://data.alpaca.markets/v1beta1/options/snapshots/{ticker}",
                    {**bounds, "feed": "indicative", "limit": 1000},
                    field="snapshots",
                    token_field="next_page_token",
                )
                for option_symbol, payload in snapshots.items():
                    parsed = _parse_occ_symbol(option_symbol, ticker)
                    if parsed and parsed[0] == expiry and strike_min <= parsed[1] <= strike_max:
                        rows.setdefault(option_symbol, {}).update(_quote_fields(payload))
            except (HTTPError, URLError, TimeoutError, ValueError, AlpacaOptionsError) as exc:
                errors.append(f"{expiry}: indicative snapshots: {_safe_error(exc)}")

            try:
                contracts = self._contract_pages(ticker, {**bounds, "limit": 10000})
                for payload in contracts:
                    option_symbol = str(payload.get("symbol") or "")
                    parsed = _parse_occ_symbol(option_symbol, ticker)
                    if parsed and parsed[0] == expiry and strike_min <= parsed[1] <= strike_max:
                        rows.setdefault(option_symbol, {}).update(_oi_fields(payload))
            except (HTTPError, URLError, TimeoutError, ValueError, AlpacaOptionsError) as exc:
                errors.append(f"{expiry}: contracts: {_safe_error(exc)}")

        observations = tuple(
            AlpacaOptionObservation(ticker, *parsed, **fields)
            for option_symbol, fields in rows.items()
            if (parsed := _parse_occ_symbol(option_symbol, ticker)) is not None
        )
        if not observations:
            raise AlpacaOptionsError(f"Alpaca returned no usable option observation for {ticker}")
        return AlpacaOptionChain(
            symbol=ticker,
            fetched_at=datetime.now(UTC),
            observations=observations,
            errors=tuple(errors),
        )

    def _contract_pages(self, symbol: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        # Paper credentials are common for the free market-data plan. A live key
        # may instead require the live trading host.
        for host in ("paper-api.alpaca.markets", "api.alpaca.markets"):
            try:
                result = self._pages(
                    f"https://{host}/v2/options/contracts",
                    {**params, "underlying_symbols": symbol},
                    field="option_contracts",
                    token_field="page_token",
                )
                return list(result.values())
            except HTTPError as exc:
                if exc.code != 401 or host == "api.alpaca.markets":
                    raise
        return []

    def _pages(
        self,
        endpoint: str,
        params: dict[str, Any],
        *,
        field: str,
        token_field: str,
    ) -> dict[str, dict[str, Any]]:
        collected: dict[str, dict[str, Any]] = {}
        token: str | None = None
        seen_tokens: set[str] = set()
        for _ in range(self.max_pages_per_expiry):
            query = params | ({"page_token": token} if token else {})
            payload = self._request_json(f"{endpoint}?{urlencode(query)}")
            page = payload.get(field) or {}
            if isinstance(page, list):
                page = {str(row.get("symbol")): row for row in page if row.get("symbol")}
            if not isinstance(page, dict):
                raise AlpacaOptionsError(f"Unexpected {field} response")
            collected.update(page)
            token = payload.get(token_field)
            if not token:
                return collected
            if token in seen_tokens:
                raise AlpacaOptionsError("Repeated pagination token")
            seen_tokens.add(token)
        raise AlpacaOptionsError("Pagination limit reached; refusing a partial chain")

    def _get_json(self, url: str) -> dict[str, Any]:
        request = Request(
            url,
            headers={
                "APCA-API-KEY-ID": self._api_key,
                "APCA-API-SECRET-KEY": self._secret_key,
                "Accept": "application/json",
            },
        )
        with urlopen(request, timeout=20) as response:
            return json.load(response)


def _parse_occ_symbol(value: str, root: str) -> tuple[date, float, OptionRight] | None:
    match = _OCC_SYMBOL.fullmatch(value)
    if not match or match.group(1) != root:
        return None
    try:
        raw = match.group(2)
        expiry = date.fromisoformat(f"20{raw[:2]}-{raw[2:4]}-{raw[4:6]}")
    except ValueError:
        return None
    right = OptionRight.CALL if match.group(3) == "C" else OptionRight.PUT
    return expiry, int(match.group(4)) / 1000, right


def _quote_fields(payload: dict[str, Any]) -> dict[str, Any]:
    quote = payload.get("latestQuote") or {}
    greeks = payload.get("greeks") or {}
    bid = optional_number(quote.get("bp"))
    ask = optional_number(quote.get("ap"))
    two_sided = bid is not None and bid > 0 and ask is not None and ask >= bid
    iv = optional_number(payload.get("impliedVolatility"))
    return {
        "quote_at": _timestamp(quote.get("t")) if two_sided else None,
        "bid": bid if two_sided else None,
        "ask": ask if two_sided else None,
        "implied_volatility": iv if two_sided and iv is not None and 0.01 <= iv <= 5 else None,
        "delta": optional_number(greeks.get("delta"), nonnegative=False),
        "gamma": optional_number(greeks.get("gamma")),
        "theta": optional_number(greeks.get("theta"), nonnegative=False),
        "vega": optional_number(greeks.get("vega")),
    }


def _oi_fields(payload: dict[str, Any]) -> dict[str, Any]:
    multiplier = optional_number(payload.get("size"))
    raw_date = payload.get("open_interest_date")
    try:
        as_of = date.fromisoformat(str(raw_date)) if raw_date else None
    except ValueError:
        as_of = None
    return {
        "multiplier": int(multiplier) if multiplier and multiplier.is_integer() else None,
        "open_interest": optional_number(payload.get("open_interest")),
        "open_interest_date": as_of,
    }


def _timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _safe_error(exc: Exception) -> str:
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code}"
    return str(exc)[:200]
