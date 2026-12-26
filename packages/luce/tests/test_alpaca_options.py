from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qs, urlparse

from data_manager.ibkr.models import (
    Instrument,
    MarketDataType,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    OptionSnapshot,
    UnderlyingQuote,
)
from data_manager.options import AlpacaOptionsProvider, fill_missing_from_alpaca


def _primary(observed_at: datetime, *, iv=None, oi=None, multiplier=100):
    contract = OptionContract(
        con_id=2, underlying_con_id=1, symbol="ASTS", expiry=date(2026, 10, 2),
        strike=61, right=OptionRight.CALL, exchange="SMART", currency="USD",
        trading_class="ASTS", multiplier=multiplier,
    )
    return OptionChainSnapshot(
        symbol="ASTS", started_at=observed_at, completed_at=observed_at,
        underlying=UnderlyingQuote(
            observed_at=observed_at,
            instrument=Instrument(con_id=1, symbol="ASTS", security_type="STK",
                                  exchange="SMART", currency="USD"),
            last=61, market_data_type=MarketDataType.DELAYED,
        ),
        options=(OptionSnapshot(
            observed_at=observed_at, contract=contract, implied_volatility=iv,
            open_interest=oi,
            field_sources={key: "ibkr" for key, value in (("implied_volatility", iv),
                                                            ("open_interest", oi)) if value is not None},
        ),),
    )


def _provider():
    calls = []

    def request_json(url):
        calls.append(url)
        query = parse_qs(urlparse(url).query)
        if "/options/snapshots/" in url:
            if query.get("page_token"):
                return {"snapshots": {}, "next_page_token": None}
            return {
                "snapshots": {
                    "ASTS261002C00061000": {
                        "latestQuote": {"bp": 1.1, "ap": 1.2,
                                        "t": "2026-09-25T19:59:59Z"},
                        "impliedVolatility": 0.72,
                        "greeks": {"gamma": 0.0686},
                    },
                    "ASTS1261002C00061000": {
                        "latestQuote": {"bp": 1, "ap": 2,
                                        "t": "2026-09-25T19:59:59Z"},
                        "impliedVolatility": 0.9,
                    },
                },
                "next_page_token": "page2",
            }
        return {
            "option_contracts": [{
                "symbol": "ASTS261002C00061000", "size": "100",
                "open_interest": "1200", "open_interest_date": "2026-09-24",
            }],
            "page_token": None,
        }

    return AlpacaOptionsProvider("key", "secret", request_json=request_json), calls


def test_alpaca_provider_parses_indicative_iv_and_dated_oi() -> None:
    provider, calls = _provider()
    result = provider.snapshot(
        "ASTS", expirations=[date(2026, 10, 2)], strike_min=60, strike_max=65,
    )

    assert len(result.observations) == 1  # Adjusted ASTS1 root is excluded.
    row = result.observations[0]
    assert row.implied_volatility == 0.72
    assert row.gamma == 0.0686
    assert row.open_interest == 1200
    assert row.open_interest_date == date(2026, 9, 24)
    assert len(calls) == 3
    assert "feed=indicative" in calls[0]


def test_alpaca_merge_preserves_ibkr_and_never_imports_modified_quotes() -> None:
    provider, _ = _provider()
    supplement = provider.snapshot(
        "ASTS", expirations=[date(2026, 10, 2)], strike_min=60, strike_max=65,
    )
    observed_at = datetime(2026, 9, 25, 20, tzinfo=UTC)
    merged = fill_missing_from_alpaca(_primary(observed_at), supplement).options[0]

    assert merged.implied_volatility == 0.72
    assert merged.open_interest == 1200
    assert merged.bid is None and merged.ask is None
    assert merged.gamma is None  # Recomputed locally using the IBKR spot.
    assert merged.field_sources["implied_volatility"] == "alpaca_indicative"
    assert merged.field_sources["open_interest"] == "alpaca_indicative"
    assert merged.field_as_of_dates["open_interest"] == date(2026, 9, 24)
    assert merged.field_observed_at["implied_volatility"] == datetime(
        2026, 9, 25, 19, 59, 59, tzinfo=UTC,
    )

    preserved = fill_missing_from_alpaca(
        _primary(observed_at, iv=0.5, oi=900), supplement,
    ).options[0]
    assert preserved.implied_volatility == 0.5
    assert preserved.open_interest == 900
    assert preserved.field_sources == {"implied_volatility": "ibkr", "open_interest": "ibkr"}


def test_alpaca_merge_rejects_stale_quote_and_wrong_multiplier() -> None:
    provider, _ = _provider()
    supplement = provider.snapshot(
        "ASTS", expirations=[date(2026, 10, 2)], strike_min=60, strike_max=65,
    )
    stale = fill_missing_from_alpaca(
        _primary(datetime(2026, 9, 25, 20, tzinfo=UTC) + timedelta(days=4)),
        supplement,
    ).options[0]
    assert stale.implied_volatility is None
    assert stale.open_interest == 1200

    adjusted = fill_missing_from_alpaca(
        _primary(datetime(2026, 9, 25, 20, tzinfo=UTC), multiplier=10),
        supplement,
    ).options[0]
    assert adjusted.implied_volatility is None
    assert adjusted.open_interest is None
