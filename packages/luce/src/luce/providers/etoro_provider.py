"""Read-only eToro Public API candles and raw bid/ask rate snapshots.

Reference: https://api-portal.etoro.com/api-reference/data/get-price-candles-for-an-instrument
Authentication requires an application key AND a user key; neither is a fallback
for the other. No trading endpoints or third-party SDK are used.
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

import pandas as pd

from ..cache import OHLCV_COLS
from .base import Provider

BASE_URL = "https://public-api.etoro.com/api/v1"
JsonTransport = Callable[[str, dict[str, str]], dict[str, Any]]


class EToroDataError(RuntimeError):
    """An eToro request failed or returned an unusable response."""


class _RequestGate:
    """Shared across provider copies, so get_many cannot multiply the quota."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.lock = threading.Lock()
        self.last_request = float("-inf")

    def wait(self) -> None:
        with self.lock:
            delay = self.last_request + self.interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last_request = time.monotonic()


class EToroProvider(Provider):
    """eToro bid/ask historical OHLCV and current REST rate snapshots.

    Keys default to ETORO_API_KEY and ETORO_USER_KEY in the process environment.
    With ETORO_PUBLIC_KEY present, it supplies the application key and
    ETORO_PRIVATE_KEY supplies the user key (ETORO_USER_KEY takes precedence).
    ETORO_API_KEY is also accepted as a user-key alias with ETORO_PUBLIC_KEY.
    .env loading, when needed, is the caller's responsibility. Missing volume is
    kept as NaN, never fabricated as zero. Bid and ask use separate cache keys.
    The optional transport is intended for offline tests and accepts URL/headers.
    """

    TIMEFRAMES = frozenset({"1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d", "1w"})

    def __init__(
        self,
        api_key: str | None = None,
        user_key: str | None = None,
        *,
        side: str = "bid",
        timeout: float = 15.0,
        page_size: int = 2000,
        min_request_interval: float = 0.6,
        max_retries: int = 3,
        max_pages: int = 10_000,
        transport: JsonTransport | None = None,
    ) -> None:
        public_key = os.getenv("ETORO_PUBLIC_KEY", "").strip()
        self._api_key = (
            api_key if api_key is not None else public_key or os.getenv("ETORO_API_KEY", "")
        ).strip()
        default_user_key = (
            os.getenv("ETORO_USER_KEY", "")
            or os.getenv("ETORO_PRIVATE_KEY", "")
            or (os.getenv("ETORO_API_KEY", "") if public_key else "")
        )
        self._user_key = (user_key if user_key is not None else default_user_key).strip()
        if not self._api_key or not self._user_key:
            raise ValueError(
                "eToro requires an application key and a user key: ETORO_API_KEY + "
                "ETORO_USER_KEY, or ETORO_PUBLIC_KEY + ETORO_PRIVATE_KEY. "
                "Pass both keys explicitly or export both environment variables."
            )
        if side not in {"bid", "ask"}:
            raise ValueError("side must be 'bid' or 'ask' for an OHLCV DataFrame")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not math.isfinite(min_request_interval) or min_request_interval < 0:
            raise ValueError("min_request_interval must be finite and nonnegative")
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= 2000
        ):
            raise ValueError("page_size must be an integer between 1 and 2000")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("max_pages must be a positive integer")
        self.side = side
        self.name = f"etoro_{side}"
        self.timeout = timeout
        self.page_size = page_size
        self.max_retries = max_retries
        self.max_pages = max_pages
        self._transport = transport
        self._instrument_ids: dict[str, int] = {}
        self._gate = _RequestGate(min_request_interval)

    def __deepcopy__(self, memo: dict) -> EToroProvider:
        # No sockets/sessions to copy. Share pacing, but isolate symbol caches.
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        clone.__dict__ = self.__dict__.copy()
        clone._instrument_ids = copy.deepcopy(self._instrument_ids, memo)
        return clone

    @staticmethod
    def _symbol(symbol: str) -> str:
        if not isinstance(symbol, str) or not symbol.strip() or any(c.isspace() for c in symbol):
            raise ValueError("eToro symbol must be a nonempty ticker without whitespace")
        return symbol.upper()

    def validate(self, symbol: str) -> None:
        self._resolve_instrument(symbol)

    def get_rates(self, symbols: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        """Read current bid/ask rates in one request, without orders or candle cache.

        Raw quotes include the source timestamp (date), but no tradable depth.
        Reference: /api-reference/market-data/get-instrument-market-rates
        """
        tickers = tuple(dict.fromkeys(self._symbol(symbol) for symbol in symbols))
        if not tickers:
            raise ValueError("At least one eToro symbol is required")
        instruments = {symbol: self._resolve_instrument(symbol) for symbol in tickers}
        payload = self._request(
            "/market-data/instruments/rates",
            {"instrumentIds": ",".join(str(value) for value in instruments.values())},
        )
        rows = payload.get("rates")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise EToroDataError("Invalid eToro market rates response")
        result = {}
        for symbol, instrument in instruments.items():
            matches = [
                row
                for row in rows
                if row.get("instrumentID", row.get("instrumentId")) == instrument
            ]
            if len(matches) != 1:
                raise EToroDataError(f"Missing or ambiguous eToro rate for {symbol}")
            result[symbol] = matches[0]
        return result

    def get_coverage(self, symbol: str) -> dict[str, Any]:
        """Return eToro's available history per interval, including load dates.

        No requested window is shifted to this coverage automatically. A stale
        dataset remains visible to the caller instead of masquerading as recent.
        """
        instrument_id = self._resolve_instrument(symbol)
        payload = self._request(f"/data/instruments/{instrument_id}/candles/coverage", {})
        intervals = payload.get("intervals")
        if (
            payload.get("instrumentId") != instrument_id
            or not isinstance(intervals, list)
            or not all(isinstance(row, dict) for row in intervals)
        ):
            raise EToroDataError("Invalid eToro historical coverage response")
        return payload

    def _resolve_instrument(self, symbol: str) -> int:
        ticker = self._symbol(symbol)
        if ticker in self._instrument_ids:
            return self._instrument_ids[ticker]
        matches: set[int] = set()
        for page in range(1, self.max_pages + 1):
            payload = self._request(
                "/market-data/search",
                {
                    "internalSymbolFull": ticker,
                    "page": page,
                    "pageSize": 100,
                },
            )
            items = payload.get("items")
            if not isinstance(items, list) or not all(isinstance(row, dict) for row in items):
                raise EToroDataError("Invalid eToro instrument search response")
            for row in items:
                if str(row.get("internalSymbolFull", "")).upper() == ticker:
                    instrument_id = row.get("instrumentId")
                    if (
                        isinstance(instrument_id, bool)
                        or not isinstance(instrument_id, int)
                        or instrument_id < 1
                    ):
                        raise EToroDataError("Invalid eToro instrument identifier")
                    matches.add(instrument_id)
            total = payload.get("totalItems")
            if isinstance(total, bool) or not isinstance(total, int) or total < 0:
                raise EToroDataError("Invalid eToro search pagination")
            if page * 100 >= total:
                break
            if not items:
                raise EToroDataError("eToro search stopped before all results were returned")
        else:
            raise EToroDataError("eToro instrument search exceeded max_pages")
        if not matches:
            raise ValueError(f"No exact eToro instrument found for {ticker}")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous eToro symbol: {ticker}")
        instrument_id = matches.pop()
        self._instrument_ids[ticker] = instrument_id
        return instrument_id

    @staticmethod
    def _iso(ms: int) -> str:
        return (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ms)).isoformat(
            timespec="milliseconds"
        )

    def fetch(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        if timeframe not in self.TIMEFRAMES:
            raise ValueError(
                f"Unsupported eToro timeframe: {timeframe}; use {sorted(self.TIMEFRAMES)}"
            )
        if start_ms > end_ms:
            raise ValueError("start_ms must be <= end_ms")
        instrument_id = self._resolve_instrument(symbol)
        params: dict[str, Any] = {
            "interval": timeframe,
            "from": self._iso(start_ms),
            # eToro's upper bound is exclusive; DataManager's window is inclusive.
            "to": self._iso(end_ms + 1),
            "limit": self.page_size,
            "side": self.side,
            "format": "verbose",
        }
        rows: list[dict[str, Any]] = []
        cursors: set[str] = set()
        for _ in range(self.max_pages):
            payload = self._request(f"/data/instruments/{instrument_id}/candles", params)
            if (
                payload.get("instrumentId") != instrument_id
                or payload.get("interval") != timeframe
                or payload.get("side") != self.side
            ):
                raise EToroDataError("eToro candle response does not match the requested series")
            results = payload.get("results")
            pagination = payload.get("pagination")
            if (
                not isinstance(results, list)
                or not all(isinstance(row, dict) for row in results)
                or not isinstance(pagination, dict)
                or not isinstance(pagination.get("hasNext"), bool)
            ):
                raise EToroDataError("Invalid eToro candle response or pagination")
            rows.extend(results)
            if not pagination["hasNext"]:
                break
            cursor = pagination.get("nextCursor")
            if not isinstance(cursor, str) or not cursor or cursor in cursors or not results:
                raise EToroDataError("eToro candle pagination did not advance")
            cursors.add(cursor)
            params["cursor"] = cursor
        else:
            # Never save a truncated response as complete historical data.
            raise EToroDataError("eToro candle history exceeded max_pages")
        return self._normalize(rows, start_ms, end_ms)

    @staticmethod
    def _normalize(rows: list[dict[str, Any]], start_ms: int, end_ms: int) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=OHLCV_COLS)
        frame = pd.DataFrame(rows)
        required = ["time", "open", "high", "low", "close"]
        if any(field not in frame for field in required):
            raise EToroDataError("eToro candles are missing timestamp or OHLC fields")
        try:
            stamps = pd.to_datetime(frame["time"], utc=True, format="ISO8601", errors="raise")
            if stamps.isna().any():
                raise ValueError("missing timestamp")
            frame["timestamp"] = stamps.map(lambda stamp: stamp.value // 1_000_000).astype("int64")
        except (ValueError, TypeError, OverflowError):
            raise EToroDataError("Invalid eToro candle timestamp") from None
        for field in OHLCV_COLS[1:]:
            values = frame[field] if field in frame else pd.Series(float("nan"), index=frame.index)
            frame[field] = pd.to_numeric(values, errors="coerce").astype("float64")
            frame.loc[~frame[field].map(math.isfinite), field] = float("nan")
        frame.loc[frame["volume"] < 0, "volume"] = float("nan")
        frame = frame.dropna(subset=["open", "high", "low", "close"])
        frame = frame[frame["timestamp"].between(start_ms, end_ms)]
        return (
            frame[OHLCV_COLS]
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    def _request(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = BASE_URL + path + "?" + urlencode(params)
        for attempt in range(self.max_retries + 1):
            self._gate.wait()
            headers = {
                "x-api-key": self._api_key,
                "x-user-key": self._user_key,
                "x-request-id": str(uuid4()),
                "Accept": "application/json",
                "User-Agent": "market-data-manager/0.1.0",
            }
            try:
                if self._transport is not None:
                    payload = self._transport(url, headers)
                else:
                    with urlopen(Request(url, headers=headers), timeout=self.timeout) as response:
                        payload = json.load(response)
            except HTTPError as exc:
                status = exc.code
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                exc.close()
                if status in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(self._retry_delay(retry_after, attempt))
                    continue
                if status in {401, 403}:
                    raise EToroDataError(
                        f"eToro HTTP {status}: check both API keys and market-data permissions"
                    ) from None
                raise EToroDataError(f"eToro request failed (HTTP {status})") from None
            except (URLError, TimeoutError, ConnectionError, OSError):
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(None, attempt))
                    continue
                raise EToroDataError("eToro network request failed") from None
            except (ValueError, TypeError):
                raise EToroDataError("Invalid JSON response from eToro") from None
            if not isinstance(payload, dict) or payload.get("success") is False:
                # Avoid exposing remote error text which might echo credentials.
                raise EToroDataError("eToro returned an invalid or unsuccessful response")
            return payload
        raise EToroDataError(
            "eToro retry budget exhausted"
        )  # defensive, loop always returns/raises

    @staticmethod
    def _retry_delay(retry_after: str | None, attempt: int) -> float:
        delay = min(8.0, 0.5 * 2**attempt)
        if retry_after:
            try:
                seconds = float(retry_after)
                if math.isfinite(seconds):
                    return max(delay, seconds)
            except ValueError:
                try:
                    stamp = parsedate_to_datetime(retry_after)
                    return max(delay, (stamp - datetime.now(UTC)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    pass
        return delay
