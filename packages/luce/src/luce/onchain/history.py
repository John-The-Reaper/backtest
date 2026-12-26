"""Dated rows for backtests: every value carries the instant it could first be known."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

import pandas as pd

from .models import OnchainPoint

# Delay between a point's `ts` (start of the UTC day it describes) and the moment its value can be
# used. Measured on 30 raw captures taken every 6 h from 2026-11-29 to 2026-12-07:
# - CoinMetrics: published between 24 and 30 h, unchanged afterwards;
# - stablecoins, TVL: move during the day, within 0.1 % of the later value from 30 h on;
# - DEX volume: still 9 % off at 30 h, 0.7 % at 48 h;
# - Fear & Greed: published within 20 minutes.
# Delays add a margin. A series that is not listed has not been measured, so it is refused.
AVAILABLE_AFTER = {
    "CapMVRVCur": timedelta(hours=36),
    "SplyExNtv": timedelta(hours=36),
    "AdrActCnt": timedelta(hours=36),
    "TxCnt": timedelta(hours=36),
    "stablecoins.peggedUSD": timedelta(hours=36),
    "tvl.total": timedelta(hours=36),
    "dex.volume": timedelta(hours=48),
    "fng.value": timedelta(hours=6),
}


def dated_rows(points: Iterable[OnchainPoint]) -> dict[str, pd.DataFrame]:
    """`series -> DataFrame(timestamp, available_at, value)`, sorted by date.

    Values fetched before their delay has elapsed are still provisional and are left out.
    The history is the one the source publishes today: past values it has since corrected
    (exchange reserves, TVL) are not the ones readable at the time.
    """
    series: dict[str, list[dict]] = {}
    for point in points:
        # "btc.CapMVRVCur" -> "CapMVRVCur"; the other names are listed in full
        delay = AVAILABLE_AFTER.get(point.series) or AVAILABLE_AFTER.get(
            point.series.partition(".")[2]
        )
        if delay is None:
            raise ValueError(f"No measured publication delay for {point.series}")
        available_at = point.ts + delay
        rows = series.setdefault(point.series, [])
        if available_at <= point.fetched_at:
            rows.append({"timestamp": point.ts, "available_at": available_at, "value": point.value})
    columns = ["timestamp", "available_at", "value"]
    return {
        name: pd.DataFrame(rows, columns=columns).sort_values("timestamp", ignore_index=True)
        for name, rows in series.items()
    }
