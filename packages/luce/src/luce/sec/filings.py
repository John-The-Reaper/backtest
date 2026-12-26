"""Index des dépôts EDGAR d'une société, avec l'heure d'acceptation exacte (UTC).

Source : https://data.sec.gov/submissions/CIK##########.json et ses fichiers de pagination
(`filings.files`). Sans clé ; la SEC exige un User-Agent déclaré et ≤ 10 requêtes/s.

    client = SecFilingsClient()
    rows = client.filings("JPM", forms={"8-K"}, since=date(2018, 1, 1))
    # [{"symbol", "cik", "form", "accession", "filing_date", "accepted_at", "items"}, ...]

`accepted_at` est un datetime UTC (EDGAR le publie avec le suffixe Z). C'est l'heure
d'acceptation du dépôt, pas forcément celle du communiqué de presse correspondant.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from urllib.request import Request, urlopen

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_PAGE_URL = "https://data.sec.gov/submissions/{name}"


class SecFilingsError(RuntimeError):
    pass


class SecFilingsClient:
    def __init__(
        self,
        user_agent: str = "Argus personal dashboard contact@example.com",
        *,
        transport: Callable[[str], object] | None = None,
        min_interval: float = 0.15,
    ) -> None:
        self.user_agent = user_agent
        self._transport = transport or self._get_json
        self._min_interval = min_interval if transport is None else 0.0
        self._last = 0.0
        self._ciks: dict[str, int] | None = None

    def cik(self, symbol: str) -> int | None:
        if self._ciks is None:
            payload = self._call(_TICKERS_URL)
            if not isinstance(payload, dict):
                raise SecFilingsError("réponse inattendue pour company_tickers.json")
            self._ciks = {
                str(r["ticker"]).upper(): int(r["cik_str"])
                for r in payload.values()
                if isinstance(r, dict) and r.get("ticker") and r.get("cik_str")
            }
        return self._ciks.get(symbol.strip().upper().replace(".", "-"))

    def filings(
        self, symbol: str, *, forms: Iterable[str] | None = None, since: date | None = None
    ) -> list[dict]:
        """Dépôts de la société, du plus récent au plus ancien, filtrés par forme et date."""
        cik = self.cik(symbol)
        if cik is None:
            raise SecFilingsError(f"CIK inconnu pour {symbol}")
        wanted = set(forms) if forms else None
        root = self._call(_SUBMISSIONS_URL.format(cik=f"{cik:010d}"))
        if not isinstance(root, dict) or "filings" not in root:
            raise SecFilingsError(f"réponse submissions inattendue pour {symbol}")
        pages = [root["filings"]["recent"]]
        for f in root["filings"].get("files", []):
            # Les pages sont triées du plus récent au plus ancien : on s'arrête avant `since`.
            if since and f.get("filingTo") and date.fromisoformat(f["filingTo"]) < since:
                continue
            page = self._call(_PAGE_URL.format(name=f["name"]))
            if not isinstance(page, dict):
                raise SecFilingsError(f"page {f['name']} inattendue pour {symbol}")
            pages.append(page)
        out = []
        for p in pages:
            for i in range(len(p.get("form", []))):
                fd = date.fromisoformat(p["filingDate"][i])
                if (wanted and p["form"][i] not in wanted) or (since and fd < since):
                    continue
                out.append({
                    "symbol": symbol.upper(),
                    "cik": cik,
                    "form": p["form"][i],
                    "accession": p["accessionNumber"][i],
                    "filing_date": fd,
                    "accepted_at": _parse_accepted(p["acceptanceDateTime"][i]),
                    "items": [x for x in str(p.get("items", [""] * (i + 1))[i]).split(",") if x],
                })
        seen, uniq = set(), []
        for r in sorted(out, key=lambda r: r["accepted_at"], reverse=True):
            if r["accession"] not in seen:
                seen.add(r["accession"])
                uniq.append(r)
        return uniq

    def _call(self, url: str) -> object:
        wait = self._min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        return self._transport(url)

    def _get_json(self, url: str) -> object:
        req = Request(url, headers={"User-Agent": self.user_agent, "Accept": "application/json"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=45) as resp:
                    return json.load(resp)
            except (TimeoutError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise SecFilingsError("boucle de reprise terminée sans réponse")


def _parse_accepted(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
