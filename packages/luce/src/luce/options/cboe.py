"""Direct, unauthenticated delayed option-chain acquisition from CBOE."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..ibkr.models import OptionRight
from .models import (
    DataSource,
    ExternalOptionChainSnapshot,
    ExternalOptionQuote,
    optional_number,
)

logger = logging.getLogger(__name__)

_OCC_SYMBOL = re.compile(r"^([A-Z0-9._]+)(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
_INDEX_SYMBOLS = frozenset({"SPX", "NDX", "RUT", "VIX", "DJX", "OEX", "XSP", "MRUT", "NANOS"})


class CBOEOptionsError(RuntimeError):
    """CBOE returned no usable option data or request failed."""


def map_to_cboe_symbol(symbol: str) -> str:
    """Normalize a symbol to CBOE conventions (e.g. index tickers prefix with _)."""
    cleaned = symbol.strip().upper().removeprefix("^")
    if cleaned.startswith("_"):
        return cleaned
    if cleaned in _INDEX_SYMBOLS:
        return f"_{cleaned}"
    return cleaned


class CBOEOptionsProvider:
    """Fetch 15-minute delayed options chains directly from CBOE."""

    name = DataSource.CBOE

    def __init__(
        self,
        *,
        request_json: Callable[[str], dict[str, Any]] | None = None,
        timeout: float = 15.0,
        user_agent: str = _DEFAULT_USER_AGENT,
    ) -> None:
        self._request_json = request_json or self._default_fetcher
        self.timeout = timeout
        self.user_agent = user_agent

    def snapshot(
        self,
        symbol: str,
        *,
        expirations: Iterable[date] | None = None,
        max_expiries: int | None = None,
        strike_range_pct: float | None = None,
    ) -> ExternalOptionChainSnapshot:
        ticker = symbol.strip().upper()
        cboe_ticker = map_to_cboe_symbol(ticker)
        url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{cboe_ticker}.json"

        requested_at = datetime.now(UTC)
        try:
            payload = self._request_json(url)
        except Exception as exc:
            raise CBOEOptionsError(
                f"Failed to fetch CBOE options for {ticker} ({cboe_ticker}): {exc}"
            ) from exc

        # Receipt/completion, never the instant before a potentially slow request.
        fetched_at = datetime.now(UTC)

        data = payload.get("data")
        if not isinstance(data, dict):
            raise CBOEOptionsError(f"CBOE response missing 'data' object for {ticker}")

        spot = optional_number(data.get("current_price"))
        raw_options = data.get("options")
        if not isinstance(raw_options, list) or not raw_options:
            raise CBOEOptionsError(f"CBOE returned no options for {ticker}")

        # Parse and collect current or future expirations
        all_parsed: list[tuple[date, dict[str, Any], re.Match[str]]] = []
        available_expiries: set[date] = set()
        today = fetched_at.date()

        for item in raw_options:
            opt_symbol = item.get("option")
            if not isinstance(opt_symbol, str):
                continue
            match = _OCC_SYMBOL.match(opt_symbol)
            if not match:
                continue
            year = 2000 + int(match.group(2))
            month = int(match.group(3))
            day = int(match.group(4))
            try:
                expiry = date(year, month, day)
            except ValueError:
                continue
            if expiry < today:
                continue
            available_expiries.add(expiry)
            all_parsed.append((expiry, item, match))

        if not available_expiries:
            raise CBOEOptionsError(
                f"CBOE returned no current or future option expirations for {ticker}"
            )

        # Filter expirations
        sorted_expiries = sorted(available_expiries)
        if expirations is not None:
            requested = set(expirations)
            target_expiries = {exp for exp in sorted_expiries if exp in requested}
        else:
            target_expiries = set(sorted_expiries)

        if max_expiries is not None and max_expiries > 0:
            allowed_list = [exp for exp in sorted_expiries if exp in target_expiries][:max_expiries]
            target_expiries = set(allowed_list)

        strike_min = spot * (1 - strike_range_pct) if spot and strike_range_pct else None
        strike_max = spot * (1 + strike_range_pct) if spot and strike_range_pct else None

        quotes: list[ExternalOptionQuote] = []
        errors: list[str] = []

        for expiry, item, match in all_parsed:
            if expiry not in target_expiries:
                continue
            right = OptionRight.CALL if match.group(5) == "C" else OptionRight.PUT
            strike = int(match.group(6)) / 1000.0

            if strike_min is not None and strike < strike_min:
                continue
            if strike_max is not None and strike > strike_max:
                continue

            bid = optional_number(item.get("bid"))
            ask = optional_number(item.get("ask"))
            if bid == 0 and ask == 0:
                bid = ask = None

            iv = optional_number(item.get("iv"))
            if iv is not None and iv < 0.001:
                iv = None

            last_trade_time_str = item.get("last_trade_time")
            last_trade_at = None
            if isinstance(last_trade_time_str, str) and last_trade_time_str.strip():
                try:
                    last_trade_at = datetime.fromisoformat(last_trade_time_str.strip())
                    if last_trade_at.tzinfo is None:
                        last_trade_at = last_trade_at.replace(tzinfo=UTC)
                    else:
                        last_trade_at = last_trade_at.astimezone(UTC)
                except ValueError:
                    pass

            quotes.append(
                ExternalOptionQuote(
                    contract_symbol=item["option"],
                    symbol=ticker,
                    expiry=expiry,
                    strike=strike,
                    right=right,
                    last_trade_at=last_trade_at,
                    bid=bid,
                    ask=ask,
                    last=optional_number(item.get("last_trade_price")),
                    volume=optional_number(item.get("volume")),
                    open_interest=optional_number(item.get("open_interest")),
                    implied_volatility=iv,
                    delta=optional_number(item.get("delta"), nonnegative=False),
                    gamma=optional_number(item.get("gamma")),
                    theta=optional_number(item.get("theta"), nonnegative=False),
                    vega=optional_number(item.get("vega")),
                    currency="USD",
                    source=DataSource.CBOE,
                )
            )

        if not quotes:
            raise CBOEOptionsError(
                f"CBOE returned no matching quotes for {ticker} after filtering"
            )

        return ExternalOptionChainSnapshot(
            symbol=ticker,
            fetched_at=fetched_at,
            underlying_price=spot,
            quotes=tuple(quotes),
            source=DataSource.CBOE,
            errors=tuple(errors),
            provenance={
                "provider": "cboe",
                "response_timestamp_raw": payload.get("timestamp") if isinstance(payload.get("timestamp"), str) else None,
                "response_timestamp_semantics": "unqualified_global_timestamp",
                "response_received_at": fetched_at.isoformat(),
                "request_started_at": requested_at.isoformat(),
                "sequence": data.get("seqno") if isinstance(data.get("seqno"), int) and not isinstance(data.get("seqno"), bool) else None,
            },
        )

    def _default_fetcher(self, url: str) -> dict[str, Any]:
        req = Request(url, headers={"User-Agent": self.user_agent, "Accept": "application/json"})
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                data = resp.read().decode("utf-8")
                return json.loads(data)
        except HTTPError as exc:
            raise CBOEOptionsError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
        except URLError as exc:
            raise CBOEOptionsError(f"Network error fetching {url}: {exc.reason}") from exc
        except Exception as exc:
            raise CBOEOptionsError(f"Unexpected error fetching {url}: {exc}") from exc
