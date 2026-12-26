"""Deterministic fusion of IBKR and delayed external option snapshots."""

from __future__ import annotations

from ..ibkr.models import OptionChainSnapshot, OptionSnapshot
from .alpaca import AlpacaOptionChain, AlpacaOptionObservation
from .models import DataSource, ExternalOptionChainSnapshot

FILLABLE_FIELDS = (
    "bid",
    "ask",
    "last",
    "volume",
    "open_interest",
    "implied_volatility",
    "delta",
    "gamma",
    "theta",
    "vega",
)


def fill_missing_from_external(
    primary: OptionChainSnapshot,
    fallback: ExternalOptionChainSnapshot,
) -> OptionChainSnapshot:
    """Fill only missing primary fields and record source provenance."""
    if primary.symbol.upper() != fallback.symbol.upper():
        raise ValueError(
            f"Cannot merge different symbols: {primary.symbol!r} and {fallback.symbol!r}"
        )

    by_key = {quote.key: quote for quote in fallback.quotes}
    merged = tuple(
        _merge_option(option, by_key.get(_key(option)))
        for option in primary.options
    )
    return primary.model_copy(update={"options": merged})


def _merge_option(
    option: OptionSnapshot,
    fallback_quote: object | None,
) -> OptionSnapshot:
    sources = dict(option.field_sources)
    observed = dict(option.field_observed_at)
    for field in FILLABLE_FIELDS:
        if getattr(option, field) is not None:
            sources.setdefault(field, DataSource.IBKR.value)

    if fallback_quote is None:
        return option.model_copy(update={"field_sources": sources, "field_observed_at": observed})

    fallback_source = getattr(fallback_quote, "source", DataSource.YFINANCE)
    source_val = fallback_source.value if hasattr(fallback_source, "value") else str(fallback_source)

    updates: dict[str, object] = {}
    for field in FILLABLE_FIELDS:
        fallback_value = getattr(fallback_quote, field, None)
        if getattr(option, field) is None and fallback_value is not None:
            updates[field] = fallback_value
            sources[field] = source_val
            # Fallback exposes the last trade's time, not quote/OI as-of times.
            # Fetch time is recorded on the chain, not presented as a source tick.
            if field == "last" and getattr(fallback_quote, "last_trade_at", None) is not None:
                observed[field] = fallback_quote.last_trade_at
    updates["field_sources"] = sources
    updates["field_observed_at"] = observed
    return option.model_copy(update=updates)


def _key(option: OptionSnapshot):
    contract = option.contract
    return contract.expiry, round(contract.strike, 8), contract.right


def fill_missing_from_alpaca(
    primary: OptionChainSnapshot,
    supplement: AlpacaOptionChain,
    *,
    max_quote_age_seconds: float = 1800,
    max_oi_age_days: int = 5,
) -> OptionChainSnapshot:
    """Use only fresh indicative IV and dated OI; never copy indicative quotes."""
    if primary.symbol.upper() != supplement.symbol.upper():
        raise ValueError("Cannot merge different symbols")
    by_key = {row.key: row for row in supplement.observations}
    return primary.model_copy(
        update={
            "options": tuple(
                _merge_alpaca_option(option, by_key.get(_key(option)), max_quote_age_seconds,
                                     max_oi_age_days)
                for option in primary.options
            )
        }
    )


def _merge_alpaca_option(
    option: OptionSnapshot,
    fallback: AlpacaOptionObservation | None,
    max_quote_age_seconds: float,
    max_oi_age_days: int,
) -> OptionSnapshot:
    if fallback is None or (fallback.multiplier is not None and
                            fallback.multiplier != option.contract.multiplier):
        return option
    updates: dict[str, object] = {}
    sources = dict(option.field_sources)
    observed = dict(option.field_observed_at)
    as_of_dates = dict(option.field_as_of_dates)
    if (
        option.implied_volatility is None
        and fallback.implied_volatility is not None
        and fallback.quote_at is not None
    ):
        age = abs((option.observed_at - fallback.quote_at).total_seconds())
        if age <= max_quote_age_seconds:
            updates["implied_volatility"] = fallback.implied_volatility
            sources["implied_volatility"] = DataSource.ALPACA_INDICATIVE.value
            observed["implied_volatility"] = fallback.quote_at
    if (
        option.open_interest is None
        and fallback.open_interest is not None
        and fallback.open_interest_date is not None
    ):
        age_days = (option.observed_at.date() - fallback.open_interest_date).days
        if 0 <= age_days <= max_oi_age_days:
            updates["open_interest"] = fallback.open_interest
            sources["open_interest"] = DataSource.ALPACA_INDICATIVE.value
            as_of_dates["open_interest"] = fallback.open_interest_date
    if not updates:
        return option
    return option.model_copy(
        update=updates | {
            "field_sources": sources,
            "field_observed_at": observed,
            "field_as_of_dates": as_of_dates,
        }
    )
