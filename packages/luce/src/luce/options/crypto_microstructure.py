"""Bounded read-only trades/book POC on inverse BTC/ETH option contracts."""

from datetime import timedelta
from math import isfinite
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .crypto import CryptoOptionContract, CryptoOptionsError, DeribitOptionsClient, _timestamp


class OptionTrade(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    instrument: str
    trade_id: str = Field(min_length=1)
    trade_seq: int = Field(ge=0)
    market_at: AwareDatetime
    fetched_at: AwareDatetime
    taker_direction: Literal["buy", "sell"]
    amount_base: float = Field(gt=0, allow_inf_nan=False)
    price_native: float = Field(ge=0, allow_inf_nan=False)
    index_usd: float = Field(gt=0, allow_inf_nan=False)
    premium_currency: Literal["BTC", "ETH"]
    iv: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    block_trade: bool
    combo_trade: bool
    raw: dict


def number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
        raise ValueError("Expected finite numeric field")
    if value < 0 or (positive and value == 0):
        raise ValueError("Invalid field sign")
    return float(value)


def normalize_trades(contract, result, *, fetched_at, count):
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("trades"), list)
        or not isinstance(result.get("has_more"), bool)
    ):
        raise CryptoOptionsError("Invalid trades envelope")
    if len(result["trades"]) > count:
        raise CryptoOptionsError("Trades exceed requested limit")
    by_id, sequences = {}, {}
    duplicates = 0
    try:
        for raw in result["trades"]:
            if raw["instrument_name"] != contract.instrument_name:
                raise ValueError("Unexpected trade instrument")
            if isinstance(raw["trade_seq"], bool) or not isinstance(raw["trade_seq"], int):
                raise TypeError("Invalid sequence")
            if not isinstance(raw["trade_id"], str):
                raise TypeError("Invalid trade id")
            iv = raw.get("iv")
            trade = OptionTrade(
                instrument=contract.instrument_name,
                trade_id=raw["trade_id"],
                trade_seq=raw["trade_seq"],
                market_at=_timestamp(raw["timestamp"]),
                fetched_at=fetched_at,
                taker_direction=raw["direction"],
                amount_base=number(raw["amount"], positive=True),
                price_native=number(raw["price"]),
                index_usd=number(raw["index_price"], positive=True),
                premium_currency=contract.premium_currency,
                iv=number(iv) / 100 if iv is not None else None,
                block_trade=bool(raw.get("block_trade_id")),
                combo_trade=bool(raw.get("combo_trade_id")),
                raw=raw,
            )
            if trade.market_at > fetched_at + timedelta(seconds=5):
                raise ValueError("Future trade timestamp")
            if trade.trade_id in by_id:
                if by_id[trade.trade_id] != trade:
                    raise ValueError("Conflicting duplicate trade id")
                duplicates += 1
                continue
            if trade.trade_seq in sequences:
                raise ValueError("Conflicting trade sequence")
            by_id[trade.trade_id], sequences[trade.trade_seq] = trade, trade.trade_id
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CryptoOptionsError("Invalid option trade payload") from exc
    trades = sorted(by_id.values(), key=lambda t: t.trade_seq)
    return {
        "instrument": contract.instrument_name,
        "fetched_at": fetched_at.isoformat(),
        "trades": [t.model_dump(mode="json") for t in trades],
        "has_more": result["has_more"],
        "duplicate_count": duplicates,
        "coverage": "bounded_recent_sample_not_complete_history",
        "gex_order_flow": None,
        "gex_flow_reason": "No contemporaneous qualified Greek and dealer-side inventory per trade",
    }


def normalize_book(contract, raw, *, fetched_at, depth):
    try:
        if raw["instrument_name"] != contract.instrument_name:
            raise ValueError("Unexpected book instrument")
        market_at = _timestamp(raw["timestamp"])
        change_id = raw.get("change_id")
        if change_id is not None and (
            isinstance(change_id, bool) or not isinstance(change_id, int) or change_id < 0
        ):
            raise ValueError("Invalid change id")
        levels = {}
        for side in ("bids", "asks"):
            source = raw[side]
            if not isinstance(source, list) or len(source) > depth:
                raise ValueError("Invalid book depth")
            pairs = []
            for level in source:
                if not isinstance(level, list) or len(level) != 2:
                    raise ValueError("Invalid level")
                pairs.append([number(level[0]), number(level[1], positive=True)])
            prices = [p[0] for p in pairs]
            if len(set(prices)) != len(prices) or prices != sorted(prices, reverse=side == "bids"):
                raise ValueError("Unsorted/duplicate book levels")
            levels[side] = pairs
        age = (fetched_at - market_at).total_seconds()
        quality = "clock_error" if age < -5 else "stale" if age > 120 else "current"
        if levels["bids"] and levels["asks"] and levels["bids"][0][0] > levels["asks"][0][0]:
            quality = "crossed"
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CryptoOptionsError("Invalid option book payload") from exc
    return {
        "instrument": contract.instrument_name,
        "market_at": market_at.isoformat(),
        "fetched_at": fetched_at.isoformat(),
        "change_id": change_id,
        "quality": quality,
        "depth_requested": depth,
        "price_currency": contract.premium_currency,
        "amount_unit": contract.base_currency,
        "snapshot_only": True,
        **levels,
        "raw": raw,
    }


class DeribitOptionsMicrostructureClient(DeribitOptionsClient):
    """Reuses paced transport; no auth, order methods, retries or pagination loop."""

    def trades(self, contract: CryptoOptionContract, *, count=100):
        if (
            not isinstance(contract, CryptoOptionContract)
            or type(count) is not int
            or not 1 <= count <= 1000
        ):
            raise ValueError("Qualified inverse contract and count 1..1000 required")
        raw = self._request(
            "get_last_trades_by_instrument",
            instrument_name=contract.instrument_name,
            count=count,
            sorting="desc",
        )
        return normalize_trades(contract, raw, fetched_at=self._clock(), count=count)

    def book(self, contract: CryptoOptionContract, *, depth=10):
        if (
            not isinstance(contract, CryptoOptionContract)
            or type(depth) is not int
            or depth not in {1, 5, 10, 20}
        ):
            raise ValueError("Qualified inverse contract and bounded depth required")
        raw = self._request("get_order_book", instrument_name=contract.instrument_name, depth=depth)
        return normalize_book(contract, raw, fetched_at=self._clock(), depth=depth)
