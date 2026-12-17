# Data contract and quality gates

## Accepted shapes

**Wide close-price file**, CSV or Parquet:

```csv
date,AAA,BBB,CCC
2024-01-02,101.20,53.10,90.00
2024-01-03,102.40,53.32,90.20
```

**Long close-price file**, CSV or Parquet:

```csv
date,symbol,adj_close
2024-01-02,AAA,101.20
2024-01-02,BBB,53.10
2024-01-03,AAA,102.40
2024-01-03,BBB,53.32
```

- `date` or `timestamp`, convertible to timezone-aware UTC. Symbols must identify stable instruments, not ambiguous names.
- If long form, use `adj_close` if present, otherwise `close`; if wide form, all non-date columns are prices.
- Prices must be strictly positive and finite. Missing may be present in source, but the cointegration baseline **excludes** pairs with incomplete training samples and reports a failure (without changing pair selection) if the selected pair has incomplete OOS prices. Never silently fill weekends, exchange halts, suspensions, missing provider data or erroneous closes.
- Duplicate date+symbol rows or duplicate wide timestamps cause failure until corrected deliberately.
- Splits are global chronological in order to compare selected pairs on the same holdout date range.
- Default train fraction 70%, minimum 250 train and 60 test bars; use longer than 250 where possible. Default `bars_per_year=252` assumes trading-day daily bars, not crypto's continuous calendar.
- For Parquet support install `pyarrow` separately if absent.

## Point-in-time integrity

1. Name the provider and extraction timestamp; identify trading venue, currency, share class, adjusted close convention, dividend treatment, splits and corporate actions. Adjusted total-return price series may include synthetic reinvestment and **cannot be assumed tradable**.
2. Determine bar timestamp meaning (start vs end; exchange local vs UTC). A value known only after close[t] cannot fill at the same close[t]. Incorporate signal-to-fill lag and data publication lag.
3. Align across trading calendars and delistings. Do not allow future-listed securities into earlier pair universes. Survivorship bias exists when downloading only today-listed instruments.
4. Mark missing, stale, suspicious zero volume and repeated close prices. Conduct sensitivity to data vendors.
5. Never use later-revised fundamentals/earnings as if published on their fiscal date. For alternative signals preserve event_time, published_at, ingested_at, and effective_at.
6. Separate and inspect returns from prices. Nonstationary **price-level** correlation is not proof of a stable relationship.
7. Document any trimming, data repairs, interpolation or corporate action correction, save original and transformed versions.

## Narrow initial scope

This baseline is **pair discovery + static-parameter OOS research**, not a production market data service. The local adaptation acquires prices through `scripts/acquire_prices.py` and the shared `DataManager`, preserving OHLCV snapshots and a coverage/hash manifest. It does not account for all dividend/FX/carry effects, margin requirements, borrow recalls, exact bid/ask or exchange-native funding. State which economic assumptions remain unverified.
