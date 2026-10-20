from datetime import date

import pytest
from data_manager.fred import FredClient


async def test_fred_client_normalizes_observations_and_skips_missing_values() -> None:
    payload = {
        "observations": [
            {"date": "2026-08-19", "value": "6745699"},
            {"date": "2026-08-26", "value": "."},
        ]
    }
    client = FredClient("test-key", transport=lambda _: payload)

    rows = await client.fetch_series("walcl", observation_start=date(2026, 1, 1))

    assert len(rows) == 1
    assert rows[0].series_id == "WALCL"
    assert rows[0].observation_date == date(2026, 8, 19)
    assert float(rows[0].value) == 6_745_699
    assert rows[0].units == "Millions of U.S. Dollars"


@pytest.mark.parametrize(
    "identifier,units,frequency",
    [
        ("DFF", "Percent", "Daily, 7-Day"),
        ("DGS2", "Percent", "Daily"),
        ("DGS10", "Percent", "Daily"),
        ("CPIAUCSL", "Index 1982-1984=100, Seasonally Adjusted", "Monthly"),
        ("PCEPI", "Index 2017=100, Seasonally Adjusted", "Monthly"),
        ("UNRATE", "Percent, Seasonally Adjusted", "Monthly"),
        ("GDPC1", "Billions of Chained 2017 Dollars (SAAR)", "Quarterly"),
    ],
)
async def test_macro_metadata_preserves_units_and_publication_frequency(
    identifier, units, frequency
):
    client = FredClient(
        "test",
        transport=lambda _: {
            "observations": [
                {"date": "2026-08-01", "value": "0"},
                {"date": "2026-08-02", "value": "NaN"},
                {"date": "2026-08-03", "value": "Infinity"},
            ]
        },
    )
    rows = await client.fetch_series(identifier)
    assert len(rows) == 1
    assert rows[0].value == 0
    assert rows[0].units == units
    assert rows[0].frequency == frequency
