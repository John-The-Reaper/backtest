"""DukascopyProvider hors réseau : décodage bi5, point, minutes vides, agrégation."""
import lzma
import struct
from datetime import UTC, datetime

import pytest
from data_manager.providers.dukascopy_provider import DukascopyError, DukascopyProvider


def _bi5(rows):
    return lzma.compress(b"".join(struct.pack(">5if", *r) for r in rows),
                         format=lzma.FORMAT_ALONE)


def _ms(*a):
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def test_minutes_point_et_minutes_vides():
    day = _bi5([
        (0, 108700, 108710, 108690, 108720, 5.0),      # 00:00
        (60, 108710, 108710, 108710, 108710, 0.0),     # 00:01 sans transaction : retirée
        (120, 108710, 108750, 108700, 108760, 2.5),    # 00:02
    ])
    calls = []

    def transport(url):
        calls.append(url)
        return day if "/2024/02/06/" in url else b""

    p = DukascopyProvider(transport=transport)
    df = p.fetch("eurusd", "1m", _ms(2024, 3, 6), _ms(2024, 3, 6, 23, 59))
    assert calls == ["https://datafeed.dukascopy.com/datafeed/EURUSD/2024/02/06/BID_candles_min_1.bi5"]
    assert df["timestamp"].tolist() == [_ms(2024, 3, 6, 0, 0), _ms(2024, 3, 6, 0, 2)]
    row = df.iloc[0]
    assert (row.open, row.high, row.low, row.close) == (1.087, 1.0872, 1.0869, 1.0871)


def test_agregation_5m():
    day = _bi5([(60 * i, 1000 + i, 1001 + i, 999 + i, 1002 + i, 1.0) for i in range(10)])
    p = DukascopyProvider(transport=lambda u: day)
    df = p.fetch("USDJPY", "5m", _ms(2024, 3, 6), _ms(2024, 3, 6, 0, 9))
    assert len(df) == 2
    first = df.iloc[0]
    assert first.open == 1.0 and first.close == 1.005 and first.high == 1.006
    assert first.low == 0.999 and first.volume == 5.0


def test_symbole_sans_point_refuse():
    with pytest.raises(DukascopyError):
        DukascopyProvider(transport=lambda u: b"").fetch("ABCXYZ", "1m", 0, 1)


def test_grille_agregee_independante_de_la_plage():
    """Une grille 5h / 3d ancrée sur le premier point chargé décalerait les barres du cache."""
    feb = _bi5([(3600 * i, 1000, 1001, 999, 1000, 1.0) for i in range(29 * 24)])
    mar = _bi5([(3600 * i, 1000, 1001, 999, 1000, 1.0) for i in range(31 * 24)])
    p = DukascopyProvider(
        transport=lambda u: feb if "/2024/01/" in u else mar if "/2024/02/" in u else b""
    )
    full = p.fetch("EURUSD", "5h", _ms(2024, 2, 1), _ms(2024, 3, 31))
    part = p.fetch("EURUSD", "5h", _ms(2024, 3, 10), _ms(2024, 3, 31))
    assert set(part["timestamp"]) <= set(full["timestamp"])
    assert all((t // 3_600_000) % 5 == 0 for t in full["timestamp"])
    d_full = p.fetch("EURUSD", "3d", _ms(2024, 2, 1), _ms(2024, 3, 31))
    d_part = p.fetch("EURUSD", "3d", _ms(2024, 3, 10), _ms(2024, 3, 31))
    assert set(d_part["timestamp"]) <= set(d_full["timestamp"])


class _Resp:
    def __init__(self, body):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _http_error(code):
    import urllib.error

    return urllib.error.HTTPError("u", code, "x", {}, None)


def test_http_404_est_un_jour_sans_fichier(monkeypatch):
    import urllib.request

    def fake(req, timeout):
        raise _http_error(404)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert DukascopyProvider._http("http://x") == b""


def test_http_erreur_non_reessayable_leve(monkeypatch):
    import urllib.request

    calls = []

    def fake(req, timeout):
        calls.append(1)
        raise _http_error(403)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(DukascopyError):
        DukascopyProvider._http("http://x")
    assert len(calls) == 1


def test_http_5xx_persistant_leve_apres_retries(monkeypatch):
    import urllib.request

    from data_manager.providers import dukascopy_provider as mod

    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    calls = []

    def fake(req, timeout):
        calls.append(1)
        raise _http_error(503)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(DukascopyError):
        DukascopyProvider._http("http://x")
    assert len(calls) == 6


def test_http_reussit_apres_un_5xx(monkeypatch):
    import urllib.request

    from data_manager.providers import dukascopy_provider as mod

    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    seq = [_http_error(500), _Resp(b"ok")]

    def fake(req, timeout):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert DukascopyProvider._http("http://x") == b"ok"
