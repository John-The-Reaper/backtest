"""Small asynchronous client for FRED series observations."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import FredObservation

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_SERIES_URL = "https://fred.stlouisfed.org/series/{series_id}"

SERIES_METADATA = {
    "WALCL": ("Millions of U.S. Dollars", "Weekly, As of Wednesday"),
    "RRPONTSYD": ("Billions of U.S. Dollars", "Daily"),
    "WTREGEN": ("Millions of U.S. Dollars", "Weekly, Ending Wednesday"),
    "DFF": ("Percent", "Daily, 7-Day"),
    "DGS2": ("Percent", "Daily"),
    "DGS10": ("Percent", "Daily"),
    "CPIAUCSL": ("Index 1982-1984=100, Seasonally Adjusted", "Monthly"),
    "PCEPI": ("Index 2017=100, Seasonally Adjusted", "Monthly"),
    "UNRATE": ("Percent, Seasonally Adjusted", "Monthly"),
    "GDPC1": ("Billions of Chained 2017 Dollars (SAAR)", "Quarterly"),
}


class FredClient:
    """Fetch selected economic series using a caller-owned API key."""

    def __init__(
        self,
        api_key: str,
        *,
        transport: Callable[[str], dict] | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("FRED API key is required")
        self._api_key = api_key.strip()
        self._transport = transport or _fetch_json

    async def fetch_series(
        self,
        series_id: str,
        *,
        observation_start: date | None = None,
        observation_end: date | None = None,
    ) -> list[FredObservation]:
        identifier = series_id.strip().upper()
        parameters = {
            "series_id": identifier,
            "api_key": self._api_key,
            "file_type": "json",
            "sort_order": "asc",
        }
        if observation_start:
            parameters["observation_start"] = observation_start.isoformat()
        if observation_end:
            parameters["observation_end"] = observation_end.isoformat()
        payload = await asyncio.to_thread(
            self._transport,
            f"{FRED_OBSERVATIONS_URL}?{urlencode(parameters)}",
        )
        units, frequency = SERIES_METADATA.get(identifier, ("Unknown", "Unknown"))
        fetched_at = datetime.now(UTC)
        rows = []
        for item in payload.get("observations", []):
            try:
                value = Decimal(str(item["value"]))
                observed = date.fromisoformat(item["date"])
            except (InvalidOperation, KeyError, TypeError, ValueError):
                continue
            if not value.is_finite():
                continue
            rows.append(
                FredObservation(
                    series_id=identifier,
                    observation_date=observed,
                    value=value,
                    units=units,
                    frequency=frequency,
                    source_url=FRED_SERIES_URL.format(series_id=identifier),
                    fetched_at=fetched_at,
                )
            )
        return rows

    async def fetch_many(
        self,
        series_ids: Iterable[str],
        *,
        observation_start: date | None = None,
        observation_end: date | None = None,
    ) -> list[FredObservation]:
        batches = await asyncio.gather(
            *(
                self.fetch_series(
                    series_id,
                    observation_start=observation_start,
                    observation_end=observation_end,
                )
                for series_id in series_ids
            )
        )
        return sorted(
            (row for batch in batches for row in batch),
            key=lambda row: (row.observation_date, row.series_id),
        )

    async def fetch_release_calendar(self, series_ids: Iterable[str], *, start: date, end: date) -> list[dict]:
        """Published release dates, including upcoming dates; no times or consensus inferred."""
        if end < start:
            raise ValueError("Invalid calendar window")
        async def read(endpoint: str, **parameters):
            parameters.update(api_key=self._api_key, file_type="json")
            return await asyncio.to_thread(self._transport, f"https://api.stlouisfed.org/fred/{endpoint}?{urlencode(parameters)}")
        releases = {}
        for series_id in dict.fromkeys(series_ids):
            metadata = await read("series/release", series_id=series_id)
            if not metadata.get("releases"):
                raise ValueError(f"Missing FRED release metadata for {series_id}")
            for release in metadata.get("releases", []):
                releases[int(release["id"])] = release
        result = []
        for release_id, release in releases.items():
            payload = await read("release/dates", release_id=release_id, sort_order="desc", limit=100,
                                 include_release_dates_with_no_data="true")
            for row in payload.get("release_dates", []):
                try:
                    release_date = date.fromisoformat(row["date"])
                except (KeyError, TypeError, ValueError):
                    continue
                if start <= release_date <= end:
                    result.append({"release_id": release_id, "date": release_date,
                                   "name": release["name"], "source_url": f"https://fred.stlouisfed.org/releases/calendar?rid={release_id}",
                                   "fetched_at": datetime.now(UTC)})
        return sorted(result, key=lambda row: (row["date"], row["release_id"]))


def _fetch_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))
