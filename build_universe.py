"""
Construit tickers_universe.json : un gros univers d'actions US pour etudes de
cointegration, avec secteur, industrie, taille de capitalisation et annee d'IPO.

Sources:
  - S&P 500 (large), S&P 400 (mid), S&P 600 (small) : Wikipedia (secteurs GICS)
  - le reste de la cote US (dont micro caps) : dataset US-Stock-Symbols
    (screener Nasdaq NYSE/NASDAQ/AMEX, mis a jour chaque nuit sur GitHub)
Chaque ticker est ensuite valide contre l'API assets d'Alpaca (actif + tradable),
donc la liste est directement utilisable avec AlpacaProvider.

Filtres qualite pour la cointegration:
  - market cap >= 50 M$ (en dessous: illiquide, spreads intraitables)
  - volume quotidien >= 20 000 titres (hors membres S&P, liquides par construction)
  - exclusion des SPAC ("Blank Checks"): pseudo-cointegration a 10$ sans interet
  - exclusion warrants/units/preferred/rights

Usage: python3 build_universe.py
Cles Alpaca attendues dans APCA_API_KEY_ID / APCA_API_SECRET_KEY.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import date

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) data_manager/1.0"}

WIKI_PAGES = {
    "large": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "mid": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "small": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}

SCREENER_BASE = "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main"
SCREENER_EXCHANGES = ["nasdaq", "nyse", "amex"]

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
# .A/.B/.C/.K = classes d'actions (ok); .U/.W/.WS/... = units/warrants (exclus)
CLASS_SUFFIX_OK = re.compile(r"^[A-Z0-9]+([.\-][ABCK])?$")
BAD_NAME = re.compile(r"warrant|right|unit|preferred|depositary|acquisition corp", re.I)

MIN_MCAP = 50e6
MIN_VOLUME = 20_000
CAP_BUCKETS = [(10e9, "large"), (2e9, "mid"), (300e6, "small"), (MIN_MCAP, "micro")]

# Aligne la taxonomie du screener Nasdaq sur les secteurs GICS des listes S&P,
# pour que les groupes sectoriels (cointegration) ne soient pas coupes en deux.
SECTOR_MAP = {
    "Finance": "Financials",
    "Technology": "Information Technology",
    "Basic Materials": "Materials",
    "Telecommunications": "Communication Services",
    "Public Utilities": "Utilities",
    "Capital Goods": "Industrials",
    "Basic Industries": "Industrials",
    "Transportation": "Industrials",
    "Consumer Durables": "Consumer Discretionary",
    "Consumer Services": "Consumer Discretionary",
    "Consumer Non-Durables": "Consumer Staples",
}


def _pick_col(df: pd.DataFrame, *needles: str) -> str | None:
    for c in df.columns:
        name = str(c).lower()
        if any(n in name for n in needles):
            return c
    return None


def fetch_sp_lists() -> list[dict]:
    """S&P 500/400/600 depuis Wikipedia -> [{symbol, name, sector, industry, cap, source}]."""
    out = []
    for cap, url in WIKI_PAGES.items():
        html = requests.get(url, headers=UA, timeout=30).text
        tables = pd.read_html(io.StringIO(html))
        table = next(
            (
                t
                for t in tables
                if _pick_col(t, "symbol", "ticker") is not None
                and _pick_col(t, "gics sector") is not None
            ),
            None,
        )
        if table is None:
            raise RuntimeError(f"Table des constituants introuvable sur {url}")

        c_sym = _pick_col(table, "symbol", "ticker")
        c_name = _pick_col(table, "security", "company")
        c_sec = _pick_col(table, "gics sector")
        c_ind = _pick_col(table, "gics sub-industry")

        for _, row in table.iterrows():
            sym = str(row[c_sym]).strip().upper()
            if not TICKER_RE.match(sym):
                continue
            out.append(
                {
                    "symbol": sym,
                    "name": str(row[c_name]).strip() if c_name else sym,
                    "sector": str(row[c_sec]).strip(),
                    "industry": str(row[c_ind]).strip() if c_ind else None,
                    "cap": cap,
                    "source": f"sp-{cap}",
                }
            )
        print(f"  {cap:<6}: {sum(1 for x in out if x['cap'] == cap)} tickers (S&P)")
    return out


def fetch_screener() -> dict[str, dict]:
    """Screener NYSE/NASDAQ/AMEX -> {symbol: infos brutes}."""
    raw: dict[str, dict] = {}
    for ex in SCREENER_EXCHANGES:
        data = requests.get(f"{SCREENER_BASE}/{ex}/{ex}_full_tickers.json", timeout=30).json()
        for row in data:
            sym = str(row.get("symbol", "")).strip().upper().replace("/", ".")
            if sym and sym not in raw:
                row["exchange"] = ex
                raw[sym] = row
    print(f"  screener: {len(raw)} tickers bruts (NASDAQ/NYSE/AMEX)")
    return raw


def _to_float(v) -> float:
    try:
        return float(str(v).replace(",", "").replace("$", "") or 0)
    except ValueError:
        return 0.0


def screener_extras(raw: dict[str, dict], already: set[str]) -> list[dict]:
    """Filtre le screener et bucketise par market cap ce qui n'est pas deja dans les S&P."""
    out = []
    for sym, row in raw.items():
        if sym in already or not TICKER_RE.match(sym) or not CLASS_SUFFIX_OK.match(sym):
            continue
        name = str(row.get("name", "")).strip()
        sector = str(row.get("sector") or "").strip()
        sector = SECTOR_MAP.get(sector, sector)
        industry = str(row.get("industry") or "").strip()
        mcap = _to_float(row.get("marketCap"))
        volume = _to_float(row.get("volume"))

        if not sector or mcap < MIN_MCAP or volume < MIN_VOLUME:
            continue
        if industry == "Blank Checks" or BAD_NAME.search(name):
            continue

        cap = next(b for threshold, b in CAP_BUCKETS if mcap >= threshold)
        ipo = row.get("ipoyear")
        out.append(
            {
                "symbol": sym,
                "name": name,
                "sector": sector,
                "industry": industry or None,
                "cap": cap,
                "market_cap": round(mcap),
                "ipo_year": int(ipo) if str(ipo).strip().isdigit() else None,
                "source": f"screener-{row['exchange']}",
            }
        )
    print(f"  screener: {len(out)} tickers retenus apres filtres qualite")
    return out


def alpaca_valid_symbols() -> set[str]:
    """Symboles actifs et tradables chez Alpaca (US equities)."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest

    key = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
    secret = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        sys.exit("Cles Alpaca manquantes (APCA_API_KEY_ID / APCA_API_SECRET_KEY)")

    tc = TradingClient(key, secret, paper=True)
    assets = tc.get_all_assets(
        GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE)
    )
    return {a.symbol for a in assets if a.tradable}


def main() -> None:
    print("Recuperation des listes...")
    sp = fetch_sp_lists()
    raw = fetch_screener()

    # Enrichit les entrees S&P avec market cap / annee d'IPO du screener.
    for t in sp:
        row = raw.get(t["symbol"]) or raw.get(t["symbol"].replace(".", "-"))
        if row:
            mcap, ipo = _to_float(row.get("marketCap")), row.get("ipoyear")
            t["market_cap"] = round(mcap) if mcap else None
            t["ipo_year"] = int(ipo) if str(ipo).strip().isdigit() else None
        else:
            t["market_cap"] = t["ipo_year"] = None

    extras = screener_extras(raw, already={t["symbol"] for t in sp})
    candidates = {t["symbol"]: t for t in extras}
    candidates.update({t["symbol"]: t for t in sp})  # priorite aux S&P (secteurs GICS)

    print("Validation contre l'API assets Alpaca...")
    valid = alpaca_valid_symbols()
    print(f"  {len(valid)} actifs tradables chez Alpaca")

    kept, dropped = [], []
    for sym, t in candidates.items():
        for variant in (sym, sym.replace(".", "-"), sym.replace("-", ".")):
            if variant in valid:
                t["symbol"] = variant
                kept.append(t)
                break
        else:
            dropped.append(sym)

    prio = {"large": 0, "mid": 1, "small": 2, "micro": 3}
    kept.sort(key=lambda t: (prio[t["cap"]], t["sector"], t["symbol"]))
    counts = {c: sum(1 for t in kept if t["cap"] == c) for c in prio}

    universe = {
        "meta": {
            "description": (
                "Univers d'actions US pour etudes de cointegration. large/mid/small = "
                "S&P 500/400/600 (secteurs GICS) + complement screener bucketise par "
                "market cap (large >= 10Md$, mid 2-10Md$, small 0.3-2Md$, micro 50-300M$). "
                "Tous les symboles sont valides actifs+tradables chez Alpaca a la date de "
                "generation. Profondeur d'historique variable: donnees Alpaca depuis ~2016, "
                "voir ipo_year par ticker."
            ),
            "provider": "alpaca",
            "generated": date.today().isoformat(),
            "count": len(kept),
            "by_cap": counts,
            "filters": {
                "min_market_cap": MIN_MCAP,
                "min_daily_volume": MIN_VOLUME,
                "excluded": ["Blank Checks (SPAC)", "warrants/units/preferred/rights"],
            },
            "dropped_not_on_alpaca": len(dropped),
        },
        "tickers": kept,
    }

    with open("tickers_universe.json", "w") as f:
        json.dump(universe, f, indent=1)

    print(f"\ntickers_universe.json ecrit: {len(kept)} tickers {counts}")
    print(f"Ecartes (introuvables/non tradables chez Alpaca): {len(dropped)}")
    if dropped:
        print(f"  ex: {sorted(dropped)[:15]}")


if __name__ == "__main__":
    main()
