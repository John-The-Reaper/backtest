from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Union


def parse_duration(duration: str) -> timedelta:
    """
    Parse: 1mois, 3mois, 7j, 14d, 2w, 6h, 1an, 1y, 30min...
    """
    raw = duration.strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d+)([a-z]+)", raw)
    if not m:
        raise ValueError(f"Format de duree invalide: {duration}")

    n, unit = int(m.group(1)), m.group(2)

    if unit in {"min", "minute", "minutes"}:
        return timedelta(minutes=n)
    if unit in {"h", "hour", "hours"}:
        return timedelta(hours=n)
    if unit in {"j", "d", "day", "days"}:
        return timedelta(days=n)
    if unit in {"w", "week", "weeks"}:
        return timedelta(weeks=n)
    if unit in {"mois", "month", "months"}:
        return timedelta(days=30 * n)
    if unit in {"an", "ans", "y", "year", "years"}:
        return timedelta(days=365 * n)
    raise ValueError(f"Unite non supportee: {unit}")


def to_ms(value: Union[str, int, float, datetime]) -> int:
    """Convertit n'importe quelle representation de date en ms epoch UTC."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(value, (int, float)):
        # < 10^10 = secondes, sinon ms.
        return int(value * 1000) if value < 10_000_000_000 else int(value)
    if isinstance(value, str):
        import pandas as pd

        dt = pd.to_datetime(value, utc=True)
        return int(dt.timestamp() * 1000)
    raise TypeError(f"Type de date non supporte: {type(value)}")


_TIMEFRAME_UNITS_MS = {
    "s": 1_000,
    "sec": 1_000,
    "m": 60_000,
    "min": 60_000,
    "t": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 7 * 86_400_000,
    "wk": 7 * 86_400_000,
    # Un mois calendaire n'a pas de duree fixe: 31 jours est la borne haute, donc
    # une barre mensuelle n'est jamais jugee close trop tot ni un trou invente.
    "mo": 31 * 86_400_000,
}


def timeframe_ms(timeframe: str) -> int | None:
    """
    Duree d'une barre en millisecondes pour un timeframe `<N><unite>`
    (1m, 15min, 1h, 4h, 1d, 1w, 1wk, 1mo...), ou None si le format est inconnu.
    """
    m = re.fullmatch(r"(\d+)([a-z]+)", str(timeframe).strip().lower())
    if not m or int(m.group(1)) <= 0:
        return None
    unit_ms = _TIMEFRAME_UNITS_MS.get(m.group(2))
    return int(m.group(1)) * unit_ms if unit_ms else None
