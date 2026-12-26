"""Massive US stock aggregates. No assumption that historical access implies live data."""

import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from typing import ClassVar
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pandas as pd

from .base import Provider

BASE = "https://api.massive.com"
_gates = {}
_gate_lock = threading.Lock()


class MassiveDataError(RuntimeError):
    """Sanitized provider failure; URLs, response bodies and credentials are excluded."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise MassiveDataError("Massive redirect refused; credentials not forwarded")


class MassiveProvider(Provider):
    intervals: ClassVar[dict] = {"1m": (1, "minute"), "15m": (15, "minute"), "1h": (1, "hour"), "1d": (1, "day")}

    def __init__(self, api_key=None, *, adjusted=False, min_request_interval=13,
                 max_pages=20, max_retries=2, timeout=20, transport=None):
        self._key = api_key or os.getenv("MASSIVE_API_KEY")
        if not self._key:
            raise ValueError("MASSIVE_API_KEY is required")
        if min_request_interval < 0 or max_pages < 1 or not 0 <= max_retries <= 3:
            raise ValueError("Invalid request limits")
        self.adjusted = bool(adjusted)
        self.name = "massive_us_split_adjusted" if adjusted else "massive_us_unadjusted"
        self.interval, self.max_pages, self.max_retries = min_request_interval, max_pages, max_retries
        self.timeout, self.transport = timeout, transport
        fingerprint = hashlib.sha256(self._key.encode()).hexdigest()
        with _gate_lock:
            self._gate = _gates.setdefault(fingerprint, {"lock": threading.Lock(), "next": 0.0})

    def __deepcopy__(self, memo):
        # get_many copies providers: preserve the same process-wide credential gate.
        result = copy.copy(self)
        memo[id(self)] = result
        return result

    def validate(self, symbol):
        if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,15}", symbol):
            raise ValueError("Expected a US stock ticker")

    def _request(self, url):
        for attempt in range(self.max_retries + 1):
            with self._gate["lock"]:
                time.sleep(max(0, self._gate["next"] - time.monotonic()))
                self._gate["next"] = time.monotonic() + self.interval
            try:
                headers = {"Authorization": "Bearer " + self._key}
                if self.transport:
                    return self.transport(url, headers)
                with build_opener(_NoRedirect()).open(Request(url, headers=headers), timeout=self.timeout) as response:
                    return json.load(response)
            except HTTPError as error:
                retry = error.code == 429 or 500 <= error.code < 600
                if not retry or attempt == self.max_retries:
                    raise MassiveDataError(f"Massive HTTP {error.code}") from None
                try:
                    delay = float(error.headers.get("Retry-After", "0"))
                except (ValueError, TypeError):
                    delay = 0
                if delay > 60:
                    raise MassiveDataError("Massive rate limit; retry later") from None
                with self._gate["lock"]:
                    self._gate["next"] = max(self._gate["next"], time.monotonic() + max(delay, 2 ** attempt))
            except (URLError, TimeoutError, ValueError):
                raise MassiveDataError("Massive transport or JSON failure") from None

    def fetch(self, symbol, timeframe, start_ms, end_ms):
        self.validate(symbol)
        if timeframe not in self.intervals or start_ms > end_ms:
            raise ValueError("Unsupported interval or reversed range; 4h must be session-aggregated")
        multiplier, span = self.intervals[timeframe]
        prefix = f"/v2/aggs/ticker/{quote(symbol, safe='')}/range/"
        url = BASE + prefix + f"{multiplier}/{span}/{start_ms}/{end_ms}?" + urlencode(
            {"adjusted": str(self.adjusted).lower(), "sort": "asc", "limit": 50000})
        seen, rows = set(), {}
        for _ in range(self.max_pages):
            if url in seen:
                raise MassiveDataError("Massive pagination loop")
            seen.add(url)
            data = self._request(url)
            if not isinstance(data, dict) or data.get("status") not in {"OK", "DELAYED"}:
                raise MassiveDataError("Massive unsuccessful response")
            if data.get("ticker", symbol) != symbol or data.get("adjusted") is not self.adjusted:
                raise MassiveDataError("Massive ticker or adjustment mismatch")
            results = data.get("results", [])
            if not isinstance(results, list):
                raise MassiveDataError("Massive malformed results")
            for item in results:
                try:
                    stamp = int(item["t"])
                    values = [float(item[k]) for k in ("o", "h", "l", "c", "v")]
                    o, h, low, c, volume = values
                    valid = all(math.isfinite(v) for v in values) and min(o, c, low) > 0 and volume >= 0
                    valid = valid and h >= max(o, c, low) and low <= min(o, c)
                except (KeyError, TypeError, ValueError, OverflowError):
                    raise MassiveDataError("Massive invalid aggregate") from None
                if not valid:
                    raise MassiveDataError("Massive invalid OHLCV")
                if start_ms <= stamp <= end_ms:
                    row = [stamp, *values]
                    if stamp in rows and rows[stamp] != row:
                        raise MassiveDataError("Massive conflicting duplicate aggregate")
                    rows[stamp] = row
            next_url = data.get("next_url")
            if not next_url:
                frame = pd.DataFrame([rows[k] for k in sorted(rows)], columns=["timestamp", "open", "high", "low", "close", "volume"])
                frame.attrs.update(source=self.name, adjusted=self.adjusted, original_interval=timeframe,
                                   market="US_consolidated", normalization_version=1)
                return frame
            parsed = urlparse(next_url)
            if parsed.scheme != "https" or parsed.netloc != "api.massive.com" or not parsed.path.startswith(prefix) or parsed.fragment or "apikey" in parsed.query.lower():
                raise MassiveDataError("Massive unsafe pagination URL")
            url = next_url
        raise MassiveDataError("Massive pagination limit reached; partial data not returned")
