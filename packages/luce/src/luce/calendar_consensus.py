"""Public Forex Factory weekly forecasts; preserve reported strings and units."""

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from math import isfinite
from urllib.request import Request, urlopen

FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
SOURCE_URL = "https://www.forexfactory.com/calendar"


def parse_week(payload: object, *, fetched_at: datetime) -> list[dict]:
    if fetched_at.tzinfo is None:
        raise ValueError("Timezone-aware retrieval required")
    if not isinstance(payload, list) or not payload:
        raise ValueError("Invalid weekly economic calendar payload")
    rows = []
    for item in payload:
        if not isinstance(item, dict) or item.get("country") != "USD" or item.get("impact") not in {"High", "Medium"}:
            continue
        try:
            stamp = datetime.fromisoformat(item["date"])
            title = item["title"].strip()
            if stamp.tzinfo is None or not title:
                raise ValueError("Schedule timezone/name missing")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid US release in weekly feed") from error
        stamp = stamp.astimezone(UTC)

        def value(key, item=item):
            raw = item.get(key)
            if isinstance(raw, bool) or isinstance(raw, (int, float)) and not isfinite(raw):
                return None
            text = str(raw).strip() if raw is not None else ""
            return text if text and text.lower() not in {"nan", "n/a", "null", "none", "—", "-"} else None

        key = hashlib.sha256(f"USD|{title}|{stamp.isoformat()}".encode()).hexdigest()[:24]
        rows.append({"key": f"ff:{key}", "name": title, "release_at": stamp, "date": stamp.date(),
                     "country": "USD", "impact": item["impact"], "consensus": value("forecast"),
                     "previous": value("previous"), "actual": value("actual") if stamp <= fetched_at else None, "fetched_at": fetched_at,
                     "source": "Forex Factory weekly", "source_url": SOURCE_URL})
    return sorted({row["key"]: row for row in rows}.values(), key=lambda row: (row["release_at"], row["name"]))


def _fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1", "Accept": "application/json"}), timeout=15) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Weekly calendar exceeds expected size")
    return json.loads(raw)


class WeeklyConsensusClient:
    def __init__(self, *, transport=_fetch):
        self.transport = transport

    async def fetch(self):
        payload = await asyncio.to_thread(self.transport, FEED_URL)
        return parse_week(payload, fetched_at=datetime.now(UTC))
