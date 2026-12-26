"""Local Black-Scholes-Merton estimation for missing option fields."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, time
from zoneinfo import ZoneInfo

from ..ibkr.models import OptionChainSnapshot, OptionRight, OptionSnapshot
from .models import DataSource


@dataclass(frozen=True, slots=True)
class GreekCalculationSettings:
    risk_free_rate: float = 0.04
    dividend_yield: float = 0.0
    expiration_timezone: str = "America/New_York"
    expiration_hour: int = 16
    days_per_year: float = 365.0
    min_volatility: float = 0.0001
    max_volatility: float = 5.0
    max_external_price_age_seconds: float = 1800.0


@dataclass(frozen=True, slots=True)
class BlackScholesResult:
    price: float
    delta: float
    gamma: float
    theta: float
    vega: float


def black_scholes(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    right: OptionRight,
) -> BlackScholesResult | None:
    """Return price and Greeks; theta is per day and vega per one IV point."""
    if min(spot, strike, time_to_expiry, volatility) <= 0:
        return None

    sqrt_t = math.sqrt(time_to_expiry)
    discount_r = math.exp(-risk_free_rate * time_to_expiry)
    discount_q = math.exp(-dividend_yield * time_to_expiry)
    d1 = (
        math.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility**2) * time_to_expiry
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    density = _normal_pdf(d1)

    gamma = discount_q * density / (spot * volatility * sqrt_t)
    vega = spot * discount_q * density * sqrt_t / 100
    common_theta = -(spot * discount_q * density * volatility) / (2 * sqrt_t)

    if right is OptionRight.CALL:
        price = spot * discount_q * _normal_cdf(d1) - strike * discount_r * _normal_cdf(d2)
        delta = discount_q * _normal_cdf(d1)
        theta_annual = (
            common_theta
            - risk_free_rate * strike * discount_r * _normal_cdf(d2)
            + dividend_yield * spot * discount_q * _normal_cdf(d1)
        )
    else:
        price = strike * discount_r * _normal_cdf(-d2) - spot * discount_q * _normal_cdf(-d1)
        delta = discount_q * (_normal_cdf(d1) - 1)
        theta_annual = (
            common_theta
            + risk_free_rate * strike * discount_r * _normal_cdf(-d2)
            - dividend_yield * spot * discount_q * _normal_cdf(-d1)
        )

    return BlackScholesResult(
        price=max(0.0, price),
        delta=delta,
        gamma=gamma,
        theta=theta_annual / 365,
        vega=vega,
    )


def implied_volatility(
    *,
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float,
    right: OptionRight,
    min_volatility: float = 0.0001,
    max_volatility: float = 5.0,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> float | None:
    """Infer IV by bounded bisection; return None for impossible prices."""
    if min(market_price, spot, strike, time_to_expiry) <= 0:
        return None

    low_result = black_scholes(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        volatility=min_volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        right=right,
    )
    high_result = black_scholes(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        volatility=max_volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        right=right,
    )
    if low_result is None or high_result is None:
        return None
    if market_price < low_result.price - tolerance or market_price > high_result.price + tolerance:
        return None

    low, high = min_volatility, max_volatility
    for _ in range(max_iterations):
        middle = (low + high) / 2
        result = black_scholes(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            volatility=middle,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            right=right,
        )
        if result is None:
            return None
        difference = result.price - market_price
        if abs(difference) <= tolerance:
            return middle
        if difference < 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def fill_missing_greeks(
    chain: OptionChainSnapshot,
    settings: GreekCalculationSettings | None = None,
    *,
    calculated_at: datetime | None = None,
) -> OptionChainSnapshot:
    """Fill missing IV/Greeks without overwriting provider values."""
    settings = settings or GreekCalculationSettings()
    calculated_at = (calculated_at or datetime.now(UTC)).astimezone(UTC)
    options = tuple(
        _fill_option(option, chain, settings, calculated_at) for option in chain.options
    )
    return chain.model_copy(update={"options": options})


def _fill_option(
    option: OptionSnapshot,
    chain: OptionChainSnapshot,
    settings: GreekCalculationSettings,
    calculated_at: datetime,
) -> OptionSnapshot:
    spot = option.underlying_price or chain.underlying.reference_price
    if spot is None or spot <= 0:
        return option
    years = _time_to_expiry(option, calculated_at, settings)
    if years <= 0:
        return option

    volatility = option.implied_volatility
    updates: dict[str, float | dict[str, str]] = {}
    sources = dict(option.field_sources)
    if volatility is None:
        price = _market_price(option, calculated_at, settings)
        if price is not None:
            volatility = implied_volatility(
                market_price=price,
                spot=spot,
                strike=option.contract.strike,
                time_to_expiry=years,
                risk_free_rate=settings.risk_free_rate,
                dividend_yield=settings.dividend_yield,
                right=option.contract.right,
                min_volatility=settings.min_volatility,
                max_volatility=settings.max_volatility,
            )
            if volatility is not None:
                updates["implied_volatility"] = volatility
                sources["implied_volatility"] = DataSource.CALCULATED.value
    if volatility is None or volatility <= 0:
        return option.model_copy(update=updates | {"field_sources": sources})

    result = black_scholes(
        spot=spot,
        strike=option.contract.strike,
        time_to_expiry=years,
        volatility=volatility,
        risk_free_rate=settings.risk_free_rate,
        dividend_yield=settings.dividend_yield,
        right=option.contract.right,
    )
    if result is None:
        return option.model_copy(update=updates | {"field_sources": sources})

    for field in ("delta", "gamma", "theta", "vega"):
        if getattr(option, field) is None:
            updates[field] = getattr(result, field)
            sources[field] = DataSource.CALCULATED.value
    if option.model_price is None:
        updates["model_price"] = result.price
        sources["model_price"] = DataSource.CALCULATED.value
    updates["field_sources"] = sources
    return option.model_copy(update=updates)


def _market_price(
    option: OptionSnapshot,
    calculated_at: datetime,
    settings: GreekCalculationSettings,
) -> float | None:
    if (
        option.bid is not None
        and option.ask is not None
        and option.bid > 0
        and option.ask >= option.bid
    ):
        return (option.bid + option.ask) / 2
    if option.last is not None and option.last > 0:
        if option.field_sources.get("last") == DataSource.YFINANCE.value:
            observed = option.field_observed_at.get("last")
            if observed is None:
                return None
            age = (calculated_at - observed.astimezone(UTC)).total_seconds()
            if age < 0 or age > settings.max_external_price_age_seconds:
                return None
        return option.last
    return None


def _time_to_expiry(
    option: OptionSnapshot,
    calculated_at: datetime,
    settings: GreekCalculationSettings,
) -> float:
    zone = ZoneInfo(settings.expiration_timezone)
    expiry_local = datetime.combine(
        option.contract.expiry,
        time(settings.expiration_hour),
        tzinfo=zone,
    )
    seconds = (expiry_local.astimezone(UTC) - calculated_at).total_seconds()
    return max(0.0, seconds / (settings.days_per_year * 86_400))


def _normal_cdf(value: float) -> float:
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def _normal_pdf(value: float) -> float:
    return math.exp(-0.5 * value**2) / math.sqrt(2 * math.pi)
