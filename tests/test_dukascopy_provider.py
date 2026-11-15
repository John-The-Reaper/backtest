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
