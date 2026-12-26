"""Keyless public on-chain sources: CoinMetrics community, DefiLlama, alternative.me.

One method per source call; each returns `OnchainPoint`s in the source's own unit. Errors propagate:
the caller records the failure (a missing series must never look like an empty one).
"""

import asyncio
import json
import math
from collections.abc import Callable
from datetime import UTC, date, datetime
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import OnchainPoint

COINMETRICS_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
COINMETRICS_METRICS = ("CapMVRVCur", "SplyExNtv", "AdrActCnt", "TxCnt")
STABLECOINS_URL = "https://stablecoins.llama.fi/stablecoincharts/all"
TVL_URL = "https://api.llama.fi/v2/historicalChainTvl"
DEX_URL = "https://api.llama.fi/overview/dexs"
FEAR_GREED_URL = "https://api.alternative.me/fng/"
MAX_COINMETRICS_PAGES = 20


class OnchainClient:
    def __init__(
        self,
        *,
        transport: Callable[[str], object] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._transport = transport or _fetch_json
        self._clock = clock or (lambda: datetime.now(UTC))

    async def _get(self, url: str):
        return await asyncio.to_thread(self._transport, url)

    async def coinmetrics(self, asset: str, *, start: date | None = None) -> list[OnchainPoint]:
        """Daily metrics of one asset in one paged request; `start=None` = full history."""
        asset = asset.lower()
        parameters = {
            "assets": asset,
            "metrics": ",".join(COINMETRICS_METRICS),
            "frequency": "1d",
            "page_size": 10000,
        }
        if start is not None:
            parameters["start_time"] = start.isoformat()
        url = f"{COINMETRICS_URL}?{urlencode(parameters)}"
        fetched_at = self._clock()
        points = []
        for _ in range(MAX_COINMETRICS_PAGES):
            payload = await self._get(url)
            for row in payload.get("data", []):
                ts = _parse_iso(row["time"])
                for metric in COINMETRICS_METRICS:
                    value = _number(row.get(metric))
                    if value is None:
                        continue
                    points.append(
                        OnchainPoint(
                            source="coinmetrics",
                            series=f"{asset}.{metric}",
                            ts=ts,
                            value=value,
                            status=row.get(f"{metric}-status"),
                            fetched_at=fetched_at,
                        )
                    )
            url = payload.get("next_page_url")
            if not url:
                return points
        raise RuntimeError("CoinMetrics pagination did not end")

    async def defillama(self) -> list[OnchainPoint]:
        """Stablecoins (USD-pegged, in USD), DeFi TVL and DEX daily volume, full history each."""
        fetched_at = self._clock()
        today = fetched_at.date()
        stable = await self._get(STABLECOINS_URL)
        tvl = await self._get(TVL_URL)
        dex = await self._get(
            f"{DEX_URL}?{urlencode({'excludeTotalDataChartBreakdown': 'true', 'excludeTotalDataChart': 'false'})}"
        )
        rows = [
            (
                "stablecoins.peggedUSD",
                int(item["date"]),
                (item.get("totalCirculatingUSD") or {}).get("peggedUSD"),
            )
            for item in stable
        ]
        rows += [("tvl.total", int(item["date"]), item.get("tvl")) for item in tvl]
        rows += [("dex.volume", int(ts), value) for ts, value in dex.get("totalDataChart", [])]
        points = []
        for series, epoch, raw in rows:
            value = _number(raw)
            if value is None:
                continue
            ts = datetime.fromtimestamp(epoch, UTC)
            points.append(
                OnchainPoint(
                    source="defillama",
                    series=series,
                    ts=ts,
                    value=value,
                    status="partial" if ts.date() >= today else None,
                    fetched_at=fetched_at,
                )
            )
        missing = {"stablecoins.peggedUSD", "tvl.total", "dex.volume"} - {p.series for p in points}
        if missing:
            raise ValueError(f"DefiLlama returned no data for {sorted(missing)}")
        return points

    async def fear_greed(self, *, limit: int = 10) -> list[OnchainPoint]:
        """alternative.me index, one value per UTC day with its classification; `limit=0` = all."""
        fetched_at = self._clock()
        payload = await self._get(f"{FEAR_GREED_URL}?{urlencode({'limit': limit})}")
        error = (payload.get("metadata") or {}).get("error")
        if error:
            raise ValueError("alternative.me returned an error")
        points = []
        for item in payload.get("data", []):
            value = _number(item.get("value"))
            if value is None:
                continue
            points.append(
                OnchainPoint(
                    source="alternative_me",
                    series="fng.value",
                    ts=datetime.fromtimestamp(int(item["timestamp"]), UTC),
                    value=value,
                    label=item.get("value_classification"),
                    fetched_at=fetched_at,
                )
            )
        return points


def _number(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _parse_iso(text: str) -> datetime:
    # CoinMetrics sends nanoseconds ("2026-11-24T00:00:00.000000000Z"); keep the second.
    return datetime.fromisoformat(text[:19]).replace(tzinfo=UTC)


def _fetch_json(url: str):
    request = Request(url, headers={"User-Agent": "data-client/1.0", "Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))
