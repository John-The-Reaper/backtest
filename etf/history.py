"""Dated ETF flow rows for backtests."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, time, timedelta

import pandas as pd

from .models import ETFFlowDay

# A US session's table fills up during the evening and the following morning. 15:00 UTC the next
# day is an assumption with margin, not a measurement: Farside gives no publication time.
AVAILABLE_AFTER = timedelta(hours=39)


def dated_flows(flows: Iterable[ETFFlowDay]) -> pd.DataFrame:
    """`DataFrame(timestamp, available_at, value)`: total daily net flow, in millions of USD.

    `timestamp` is midnight UTC of the session date. Days fetched before their delay has
    elapsed may still miss funds and are left out.
    """
    rows = []
    for flow in sorted(flows, key=lambda item: item.flow_date):
        day = datetime.combine(flow.flow_date, time(), UTC)
        available_at = day + AVAILABLE_AFTER
        if available_at <= flow.fetched_at:
            rows.append(
                {
                    "timestamp": day,
                    "available_at": available_at,
                    "value": float(flow.total_usd_millions),
                }
            )
    return pd.DataFrame(rows, columns=["timestamp", "available_at", "value"])
