"""IBKRProvider hors Gateway : durées, timeout explicite, découpage en tranches."""

from datetime import UTC, datetime

import pytest

pytest.importorskip("ib_async")

from data_manager.providers import ibkr_provider as mod
from data_manager.providers.ibkr_provider import IBKRDataError, IBKRProvider
from ib_async import BarData, Forex

H = 3_600_000
D = 24 * H


def _ms(*a):
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


class FakeIB:
    """Enregistre les requêtes ; `answer(call)` renvoie les barres (ou lève)."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def qualifyContracts(self, *contracts):
        return list(contracts)

    def reqHistoricalData(self, contract, **kw):
        self.calls.append(kw)
        return self.answer(kw)


def _bar(ts_ms):
    t = datetime.fromtimestamp(ts_ms / 1000, tz=UTC)
    return BarData(date=t, open=1.0, high=1.1, low=0.9, close=1.05, volume=1.0)


def _provider(ib):
    p = IBKRProvider(min_request_interval=0, request_timeout=60)
    p._ensure_connected = lambda: ib
    p._head_ms = lambda ib, c: None
    p._resolve_contract = lambda s: Forex("EURUSD")
    return p


# ---- _build_duration (KNOWN_ISSUES #1) ------------------------------------


@pytest.mark.parametrize(
    ("span_ms", "expected"),
    [
        (500, "1 S"),
        (3 * H, f"{3 * 3600} S"),
        (D, "86400 S"),  # 24 h pile : en secondes, jamais "1 D" (= 1 session)
        (D + 1000, "3 D"),  # 2 jours calendaires -> une session de plus
        (10 * D, "11 D"),
        (364 * D, "365 D"),
        (365 * D, "1 Y"),
        (800 * D, "3 Y"),
    ],
)
def test_build_duration(span_ms, expected):
    assert IBKRProvider._build_duration(0, span_ms) == expected


# ---- timeout explicite (KNOWN_ISSUES #2) ----------------------------------


def _clock(monkeypatch, step):
    t = {"now": 1000.0}

    def mono():
        t["now"] += step
        return t["now"]

    monkeypatch.setattr(mod.time, "monotonic", mono)


def test_tranche_vide_apres_timeout_leve(monkeypatch):
    _clock(monkeypatch, step=61)  # chaque lecture d'horloge avance de 61 s
    ib = FakeIB(lambda kw: [])
    with pytest.raises(IBKRDataError, match="Timeout IBKR"):
        _provider(ib).fetch("EURUSD", "1h", _ms(2026, 1, 1), _ms(2026, 1, 2))


def test_tranche_vide_rapide_reste_une_tranche_vide(monkeypatch):
    _clock(monkeypatch, step=0.01)
    ib = FakeIB(lambda kw: [])
    df = _provider(ib).fetch("EURUSD", "1h", _ms(2026, 1, 1), _ms(2026, 1, 2))
    assert df.empty
    assert ib.calls  # a bien interrogé IBKR


def test_request_timeout_est_transmis_et_copie():
    seen = []
    ib = FakeIB(lambda kw: seen.append(kw["timeout"]) or [_bar(_ms(2026, 1, 1, 12))])
    p = IBKRProvider(min_request_interval=0, request_timeout=180)
    p._ensure_connected = lambda: ib
    p._head_ms = lambda ib, c: None
    p._resolve_contract = lambda s: Forex("EURUSD")
    p.fetch("EURUSD", "1h", _ms(2026, 1, 1), _ms(2026, 1, 2))
    assert seen == [180]
    assert p.__deepcopy__({}).request_timeout == 180


# ---- fetch : découpage, bornes, doublons ----------------------------------


def test_fetch_decoupe_filtre_et_dedoublonne(monkeypatch):
    _clock(monkeypatch, step=0.01)

    def answer(kw):
        # chevauchement volontaire entre tranches + une barre hors plage
        return [_bar(_ms(2026, 1, 3, 12)), _bar(_ms(2026, 1, 3, 12)), _bar(_ms(2025, 12, 1))]

    ib = FakeIB(answer)
    df = _provider(ib).fetch("EURUSD", "5m", _ms(2026, 1, 1), _ms(2026, 1, 15))
    assert len(ib.calls) == 2  # tranches de 7 jours en 5m
    assert df["timestamp"].tolist() == [_ms(2026, 1, 3, 12)]
