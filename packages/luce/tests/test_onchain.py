"""On-chain client and publication delays, offline: every source is faked."""

import asyncio
from datetime import UTC, date, datetime, timedelta

import pytest
from data_manager.onchain import OnchainClient, OnchainPoint, dated_rows

NOW = datetime(2026, 11, 29, 20, tzinfo=UTC)
TODAY = NOW.date()


def epoch(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


class FakeSources:
    """Answers per URL fragment, records every call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, url: str):
        self.calls.append(url)
        t, y = TODAY, TODAY - timedelta(days=1)
        if "coinmetrics" in url:
            if "next=1" not in url:
                row = {"time": f"{y - timedelta(days=1)}T00:00:00.000000000Z", "CapMVRVCur": "1.1"}
                row |= {"SplyExNtv": "2709000", "SplyExNtv-status": "reviewed"}
                return {"data": [row], "next_page_url": url + "&next=1"}
            row = {"time": f"{y}T00:00:00.000000000Z", "CapMVRVCur": "1.12", "TxCnt": None}
            return {"data": [row | {"SplyExNtv": "2709426.3", "SplyExNtv-status": "flash"}]}
        if "stablecoincharts" in url:
            return [
                {"date": str(epoch(d)), "totalCirculatingUSD": {"peggedUSD": 280e9}} for d in (y, t)
            ]
        if "historicalChainTvl" in url:
            return [{"date": epoch(y), "tvl": 67e9}, {"date": epoch(t), "tvl": 68e9}]
        if "overview/dexs" in url:
            return {"totalDataChart": [[epoch(y), 5.2e9], [epoch(t), 1.1e9]]}
        if "alternative.me" in url:
            item = {"value": "11", "value_classification": "Extreme Fear"}
            return {"data": [item | {"timestamp": str(epoch(t))}], "metadata": {"error": None}}
        raise AssertionError(url)


def client(sources=None):
    return OnchainClient(transport=sources or FakeSources(), clock=lambda: NOW)


def test_coinmetrics_follows_pages():
    sources = FakeSources()
    points = asyncio.run(client(sources).coinmetrics("BTC"))
    assert len(sources.calls) == 2 and "start_time" not in sources.calls[0]
    reserves = sorted((p for p in points if p.series == "btc.SplyExNtv"), key=lambda p: p.ts)
    assert [p.status for p in reserves] == ["reviewed", "flash"]
    assert {p.series for p in points} == {"btc.CapMVRVCur", "btc.SplyExNtv"}  # null skipped


def test_defillama_marks_today_and_refuses_a_missing_chart():
    for p in asyncio.run(client().defillama()):
        assert (p.status == "partial") == (p.ts.date() == TODAY), p
    fake = FakeSources()

    def no_dex(url):
        return {"totalDataChart": []} if "overview/dexs" in url else fake(url)

    with pytest.raises(ValueError, match="dex.volume"):
        asyncio.run(client(no_dex).defillama())


def test_fear_greed_error_is_not_an_empty_series():
    points = asyncio.run(client().fear_greed(limit=0))
    assert points[0].value == 11 and points[0].label == "Extreme Fear"
    with pytest.raises(ValueError):
        asyncio.run(client(lambda url: {"metadata": {"error": "down"}}).fear_greed())


def test_dated_rows_carry_the_measured_delay_and_drop_provisional_values():
    rows = dated_rows(asyncio.run(client().coinmetrics("btc")))["btc.CapMVRVCur"]
    midnight = datetime(2026, 11, 27, tzinfo=UTC)
    # the 28th becomes usable on the 29th at 12:00, before NOW (20:00)
    assert list(rows["timestamp"]) == [midnight, midnight + timedelta(days=1)]
    assert (rows["available_at"] - rows["timestamp"] == timedelta(hours=36)).all()
    llama = dated_rows(asyncio.run(client().defillama()))
    assert list(llama["tvl.total"]["timestamp"]) == [midnight + timedelta(days=1)]  # not today
    assert llama["dex.volume"].empty  # 48 h: yesterday is still moving


def test_a_series_without_a_measured_delay_is_refused():
    point = OnchainPoint(source="s", series="hashrate.avg", ts=NOW, value=1.0, fetched_at=NOW)
    with pytest.raises(ValueError, match="hashrate.avg"):
        dated_rows([point])
