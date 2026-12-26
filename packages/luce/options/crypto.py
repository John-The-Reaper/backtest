"""Read-only Deribit inverse BTC/ETH options POC, separate from equity chains.

Native venue Greeks are retained, not converted to dealer exposures. No cache,
retry loop, authentication, historical reconstruction or background collection.
"""

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from threading import Lock
from typing import Annotated, Any, Literal
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, computed_field, model_validator

from .models import optional_number

Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class CryptoOptionsError(RuntimeError):
    """Provider unavailable, malformed response, or unsupported instrument."""


class CryptoOptionContract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    provider: Literal["deribit"] = "deribit"
    instrument_name: str = Field(min_length=1)
    provider_instrument_id: int = Field(gt=0)
    base_currency: Literal["BTC", "ETH"]
    premium_currency: Literal["BTC", "ETH"]
    settlement_currency: Literal["BTC", "ETH"]
    strike_currency: Literal["USD"] = "USD"
    instrument_type: Literal["reversed"] = "reversed"
    expiry_at: AwareDatetime
    strike: Positive
    right: Literal["call", "put"]
    contract_size_base: Positive
    min_trade_amount_base: Positive
    price_index: str
    discovered_at: AwareDatetime

    @model_validator(mode="after")
    def validate_currencies(self):
        if (
            self.base_currency != self.premium_currency
            or self.base_currency != self.settlement_currency
        ):
            raise ValueError("Inverse premium and settlement must match the base currency")
        return self

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.provider_instrument_id}"


class CryptoOptionSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    contract: CryptoOptionContract
    market_at: AwareDatetime
    fetched_at: AwareDatetime
    endpoint: Literal["public/ticker", "ticker.agg2"] = "public/ticker"
    state: str
    bid: Nonnegative | None
    ask: Nonnegative | None
    mark: Nonnegative | None
    index_price_usd: Positive | None
    underlying_price_usd: Positive | None
    underlying_index: str | None
    open_interest_base: Nonnegative | None
    volume_24h_base: Nonnegative | None
    mark_iv: Nonnegative | None  # fraction: 60% -> 0.60
    greeks_native: dict[str, Finite | None]
    greeks_convention: Literal["deribit_native_bs_v1"] = "deribit_native_bs_v1"
    quality_issues: tuple[str, ...] = ()

    @computed_field
    @property
    def open_interest_contracts(self) -> float | None:
        if self.open_interest_base is None:
            return None
        return self.open_interest_base / self.contract.contract_size_base

    def freshness(self, *, now: datetime, max_age_seconds: float = 120) -> str:
        if now.tzinfo is None or max_age_seconds <= 0:
            raise ValueError("An aware clock and positive age limit are required")
        age = (now - self.market_at).total_seconds()
        if age < -5:
            return "clock_error"
        return "stale" if age > max_age_seconds else "current"


def _timestamp(value: Any) -> datetime:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError("Expected positive epoch milliseconds")
    return datetime.fromtimestamp(value / 1000, UTC)


class DeribitOptionsClient:
    """Public production-only HTTP client; bounded caller-selected tickers.

    Calls paced at <=1/s per client. No automatic retries; 429/RPC failures
    propagate explicitly. Multiple clients/processes need a shared scheduler.
    """

    def __init__(
        self,
        *,
        fetcher: Callable[[str], dict[str, Any]] | None = None,
        timeout: float = 15,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        self._fetcher = fetcher or self._http
        self._clock = clock
        self._lock = Lock()
        self._last_call: float | None = None

    def _http(self, url: str) -> dict[str, Any]:
        request = Request(url, headers={"User-Agent": "market-data-manager/crypto-options-poc"})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _request(self, method: str, **params: Any) -> Any:
        url = f"https://www.deribit.com/api/v2/public/{method}?{urlencode(params)}"
        with self._lock:
            if self._last_call is not None:
                time.sleep(max(0, 1 - (time.monotonic() - self._last_call)))
            self._last_call = time.monotonic()
            try:
                payload = self._fetcher(url)
            except Exception as exc:
                # No credentials in this public URL; avoid dumping response bodies.
                code = getattr(exc, "code", None)
                raise CryptoOptionsError(
                    f"Deribit {method}: {type(exc).__name__} status={code}"
                ) from exc
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            raise CryptoOptionsError(f"Deribit {method}: invalid RPC envelope")
        if "error" in payload or "result" not in payload:
            error = payload.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            raise CryptoOptionsError(f"Deribit {method}: RPC error {code}")
        return payload["result"]

    def discover(self, asset: str) -> tuple[CryptoOptionContract, ...]:
        asset = asset.strip().upper()
        if asset not in ("BTC", "ETH"):
            raise ValueError("POC supports inverse BTC/ETH options only")
        rows = self._request("get_instruments", currency=asset, kind="option", expired="false")
        if not isinstance(rows, list):
            raise CryptoOptionsError("Deribit discovery: expected a list")
        now = self._clock()
        contracts = []
        seen = set()
        try:
            for row in rows:
                if not isinstance(row, dict):
                    raise TypeError("Invalid discovery row")
                if row.get("is_active") is not True or row.get("state") != "open":
                    continue
                if not (
                    row.get("kind") == "option"
                    and row.get("instrument_type") == "reversed"
                    and row.get("base_currency") == asset
                    and row.get("quote_currency") == row.get("settlement_currency") == asset
                    and row.get("counter_currency") == "USD"
                ):
                    raise ValueError("Unsupported active contract convention")
                contract = CryptoOptionContract(
                    instrument_name=row["instrument_name"],
                    provider_instrument_id=row["instrument_id"],
                    base_currency=asset,
                    premium_currency=asset,
                    settlement_currency=asset,
                    expiry_at=_timestamp(row["expiration_timestamp"]),
                    strike=row["strike"],
                    right=row["option_type"],
                    contract_size_base=row["contract_size"],
                    min_trade_amount_base=row["min_trade_amount"],
                    price_index=row["price_index"],
                    discovered_at=now,
                )
                if contract.expiry_at <= now:
                    continue
                if contract.key in seen:
                    raise ValueError("Duplicate contract identity")
                seen.add(contract.key)
                contracts.append(contract)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CryptoOptionsError("Deribit discovery: invalid contract metadata") from exc
        if not contracts:
            raise CryptoOptionsError(f"Deribit: no active inverse {asset} options")
        return tuple(sorted(contracts, key=lambda c: (c.expiry_at, c.strike, c.right)))

    def index_price(self, asset: str) -> float:
        asset = asset.strip().upper()
        if asset not in ("BTC", "ETH"):
            raise ValueError("POC supports BTC/ETH only")
        row = self._request("get_index_price", index_name=f"{asset.lower()}_usd")
        value = optional_number(row.get("index_price")) if isinstance(row, dict) else None
        if value is None or value <= 0:
            raise CryptoOptionsError("Deribit index: invalid positive USD price")
        return value

    def snapshot(self, contract: CryptoOptionContract) -> CryptoOptionSnapshot:
        row = self._request("ticker", instrument_name=contract.instrument_name)
        return self.normalize_ticker(contract, row, fetched_at=self._clock())

    @staticmethod
    def normalize_ticker(
        contract: CryptoOptionContract, row: dict, *, fetched_at: datetime,
        endpoint: Literal["public/ticker", "ticker.agg2"] = "public/ticker",
    ) -> CryptoOptionSnapshot:
        """Same normalization for full REST and WS ticker payloads, never deltas."""
        if not isinstance(row, dict) or row.get("instrument_name") != contract.instrument_name:
            raise CryptoOptionsError("Deribit ticker: instrument mismatch")
        issues = []

        def number(
            key: str, data: dict = row, *, signed: bool = False, positive: bool = False
        ) -> float | None:
            raw = data.get(key)
            result = None if isinstance(raw, bool) else optional_number(raw, nonnegative=not signed)
            if positive and result == 0:
                result = None
            if result is None:
                issues.append(f"{key}:missing_or_invalid")
            return result

        try:
            timestamp = _timestamp(row.get("timestamp"))
            if not isinstance(row.get("state"), str):
                raise TypeError("Missing market state")
            greeks = row.get("greeks")
            greeks = greeks if isinstance(greeks, dict) else {}
            stats = row.get("stats")
            stats = stats if isinstance(stats, dict) else {}
            iv = number("mark_iv", positive=True)
            values = {
                "contract": contract,
                "market_at": timestamp,
                "fetched_at": fetched_at,
                "state": row["state"],
                "endpoint": endpoint,
                "bid": number("best_bid_price"),
                "ask": number("best_ask_price"),
                "mark": number("mark_price"),
                "index_price_usd": number("index_price", positive=True),
                "underlying_price_usd": number("underlying_price", positive=True),
                "underlying_index": row.get("underlying_index"),
                "open_interest_base": number("open_interest"),
                "volume_24h_base": number("volume", stats),
                "mark_iv": iv / 100 if iv else None,
                "greeks_native": {
                    key: number(key, greeks, signed=True)
                    for key in ("delta", "gamma", "vega", "theta", "rho")
                },
            }
            if (
                values["bid"] is not None
                and values["ask"] is not None
                and values["bid"] > values["ask"]
            ):
                issues.append("crossed_quote")
            if timestamp >= contract.expiry_at:
                issues.append("expired")
            if row["state"] != "open":
                issues.append("market_not_open")
            snapshot = CryptoOptionSnapshot(**values, quality_issues=tuple(issues))
            return snapshot
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CryptoOptionsError("Deribit ticker: invalid observation") from exc
