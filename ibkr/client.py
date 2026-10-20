"""Asynchronous Interactive Brokers acquisition client."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from itertools import islice
from typing import Any, ClassVar

from .chain import (
    OptionChainDefinition,
    select_chain_definition,
    select_contract_specs,
)
from .config import IBKRSettings, OptionChainSelection
from .models import (
    HistoricalBar,
    Instrument,
    MarketDataType,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    OptionSnapshot,
    UnderlyingQuote,
    bounded_float,
    finite_float,
    nonnegative_float,
)


class IBKRConnectionError(RuntimeError):
    """IB Gateway/TWS could not be reached or lost its connection."""


class IBKRDataError(RuntimeError):
    """IBKR returned no usable data for a requested operation."""


class IBKRDataClient:
    """High-level, normalized access to IBKR stocks and option chains.

    The optional ``ib`` argument is primarily intended for offline tests. Normal
    callers let the client lazily create an :class:`ib_async.IB` instance.
    """

    _MARKET_DATA_CODES: ClassVar[dict[MarketDataType, int]] = {
        MarketDataType.LIVE: 1,
        MarketDataType.FROZEN: 2,
        MarketDataType.DELAYED: 3,
        MarketDataType.DELAYED_FROZEN: 4,
    }

    def __init__(self, settings: IBKRSettings | None = None, *, ib: Any | None = None) -> None:
        self.settings = settings or IBKRSettings.from_env()
        self._ib = ib
        self._owns_ib = ib is None

    @property
    def is_connected(self) -> bool:
        return bool(self._ib is not None and self._ib.isConnected())

    async def __aenter__(self) -> IBKRDataClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.disconnect()

    async def connect(self) -> None:
        if self.is_connected:
            return
        if self._ib is None:
            try:
                from ib_async import IB
            except ImportError as exc:
                raise ImportError(
                    "IBKR support requires the optional dependency: "
                    "pip install 'market-data-manager[ibkr]'"
                ) from exc
            self._ib = IB()

        try:
            await self._ib.connectAsync(
                self.settings.host,
                self.settings.port,
                clientId=self.settings.client_id,
                timeout=self.settings.connect_timeout,
                readonly=self.settings.readonly,
                account=self.settings.account or "",
            )
        except Exception as exc:
            raise IBKRConnectionError(
                f"Unable to connect to IBKR at {self.settings.host}:{self.settings.port} "
                f"with clientId={self.settings.client_id}: {exc}"
            ) from exc

        if not self.is_connected:
            raise IBKRConnectionError("IBKR connectAsync returned without an active connection")

        code = self._MARKET_DATA_CODES.get(self.settings.market_data_type)
        if code is not None:
            self._ib.reqMarketDataType(code)

    def disconnect(self) -> None:
        if self._ib is not None and self._ib.isConnected():
            self._ib.disconnect()
        if self._owns_ib:
            self._ib = None

    async def resolve_stock(
        self,
        symbol: str,
        *,
        exchange: str = "SMART",
        currency: str = "USD",
    ) -> Instrument:
        await self._require_connection()
        from ib_async import Stock

        raw = Stock(symbol.strip().upper(), exchange, currency)
        qualified = await self._ib.qualifyContractsAsync(raw)
        if not qualified:
            raise IBKRDataError(f"IBKR could not qualify stock {symbol!r}")
        return _instrument_from_ib(qualified[0])

    async def resolve_isin(
        self, isin: str, *, preferred_symbol: str | None = None
    ) -> Instrument:
        """Resolve an exchange-traded security and choose a deterministic listing."""
        await self._require_connection()
        from ib_async import Contract

        raw = Contract(secType="STK", exchange="SMART", secIdType="ISIN", secId=isin.strip())
        details = await self._ib.reqContractDetailsAsync(raw)
        if not details:
            details = await self._ib.reqContractDetailsAsync(
                Contract(secIdType="ISIN", secId=isin.strip())
            )
        candidates = [detail.contract for detail in details if getattr(detail, "contract", None)]
        if not candidates:
            raise IBKRDataError(f"IBKR could not qualify ISIN {isin!r}")
        candidates.sort(
            key=lambda contract: (
                preferred_symbol is not None
                and preferred_symbol.upper()
                not in {str(contract.symbol).upper(), str(contract.localSymbol).upper()},
                contract.currency != "EUR",
                contract.primaryExchange not in {"IBIS", "IBIS2", "AEB", "BVME.ETF"},
                int(contract.conId),
            )
        )
        return _instrument_from_ib(candidates[0])

    async def get_historical_bars(
        self,
        instrument: Instrument,
        *,
        duration: str = "1 Y",
        bar_size: str = "1 day",
        use_rth: bool = True,
    ) -> tuple[HistoricalBar, ...]:
        await self._require_connection()
        raw = _stock_to_ib(instrument)
        if instrument.primary_exchange:
            raw.exchange = instrument.primary_exchange
            raw.primaryExchange = ""
        bars = await self._ib.reqHistoricalDataAsync(
            raw,
            endDateTime="",
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow="TRADES",
            useRTH=use_rth,
            formatDate=2,
            keepUpToDate=False,
        )
        return tuple(
            HistoricalBar(
                timestamp=bar.date,
                open=float(bar.open),
                high=float(bar.high),
                low=float(bar.low),
                close=float(bar.close),
                volume=max(0.0, float(bar.volume)),
            )
            for bar in bars
            if finite_float(getattr(bar, "close", None)) is not None
        )

    async def get_underlying_quote(self, instrument: Instrument) -> UnderlyingQuote:
        await self._require_connection()
        raw = _stock_to_ib(instrument)
        ticker = self._ib.reqMktData(raw, "", False, False)
        try:
            await asyncio.sleep(self.settings.snapshot_wait)
            return _underlying_quote_from_ticker(
                ticker,
                instrument,
                fallback_market_data_type=self.settings.market_data_type,
            )
        finally:
            self._ib.cancelMktData(raw)

    async def snapshot_underlyings(
        self,
        instruments: Sequence[Instrument],
    ) -> tuple[UnderlyingQuote, ...]:
        """Collect stock quotes in bounded batches instead of waiting per symbol."""

        await self._require_connection()
        snapshots: list[UnderlyingQuote] = []
        for batch in _batched(instruments, self.settings.batch_size):
            subscriptions: list[tuple[Any, Any, Instrument]] = []
            try:
                for instrument in batch:
                    raw = _stock_to_ib(instrument)
                    ticker = self._ib.reqMktData(raw, "", False, False)
                    subscriptions.append((raw, ticker, instrument))
                await asyncio.sleep(self.settings.snapshot_wait)
                snapshots.extend(
                    _underlying_quote_from_ticker(
                        ticker,
                        instrument,
                        fallback_market_data_type=self.settings.market_data_type,
                    )
                    for _, ticker, instrument in subscriptions
                )
            finally:
                for raw, _, _ in subscriptions:
                    self._ib.cancelMktData(raw)
        return tuple(snapshots)

    async def discover_option_chain(
        self,
        instrument: Instrument,
        *,
        preferred_exchange: str = "SMART",
    ) -> OptionChainDefinition:
        await self._require_connection()
        chains = await self._ib.reqSecDefOptParamsAsync(
            instrument.symbol,
            "",
            instrument.security_type,
            instrument.con_id,
        )
        return select_chain_definition(chains, preferred_exchange=preferred_exchange)

    async def get_option_chain(
        self,
        instrument: Instrument,
        *,
        spot: float,
        selection: OptionChainSelection | None = None,
    ) -> tuple[OptionContract, ...]:
        """Discover, filter and qualify the useful option contracts."""
        await self._require_connection()
        selection = selection or OptionChainSelection()
        definition = await self.discover_option_chain(
            instrument, preferred_exchange=selection.exchange
        )
        specs = select_contract_specs(definition, spot, selection)
        if not specs:
            raise IBKRDataError(
                f"No {instrument.symbol} contracts match the requested expiry/strike filters"
            )

        from ib_async import Option

        raw_contracts = [
            Option(
                instrument.symbol,
                spec.expiry.strftime("%Y%m%d"),
                spec.strike,
                spec.right.ib_code,
                definition.exchange,
                multiplier=str(definition.multiplier),
                currency=instrument.currency,
                tradingClass=definition.trading_class,
            )
            for spec in specs
        ]

        qualified: list[Any] = []
        for batch in _batched(raw_contracts, self.settings.qualification_batch_size):
            results = await self._ib.qualifyContractsAsync(*batch)
            qualified.extend(raw for raw in results if raw is not None)

        if not qualified:
            raise IBKRDataError(
                f"IBKR could not qualify any {instrument.symbol} option contract "
                "from the selected expiration/strike combinations"
            )

        return tuple(
            sorted(
                (_option_contract_from_ib(raw, instrument.con_id) for raw in qualified),
                key=lambda item: (item.expiry, item.strike, item.right.value),
            )
        )

    async def snapshot_options(
        self,
        contracts: Sequence[OptionContract],
        *,
        underlying_price: float | None,
    ) -> tuple[OptionSnapshot, ...]:
        """Collect one bounded market-data window for already qualified contracts."""
        await self._require_connection()
        snapshots: list[OptionSnapshot] = []

        for batch in _batched(contracts, self.settings.batch_size):
            pairs = [(_option_to_ib(contract), contract) for contract in batch]
            subscriptions: list[tuple[Any, Any, OptionContract]] = []
            try:
                for raw, contract in pairs:
                    ticker = self._ib.reqMktData(raw, "100,101", False, False)
                    subscriptions.append((raw, ticker, contract))
                await asyncio.sleep(self.settings.snapshot_wait)
                observed_at = datetime.now(UTC)
                snapshots.extend(
                    _option_snapshot_from_ticker(
                        ticker,
                        contract,
                        observed_at=observed_at,
                        underlying_price=underlying_price,
                        fallback_market_data_type=self.settings.market_data_type,
                    )
                    for _, ticker, contract in subscriptions
                )
            finally:
                for raw, _, _ in subscriptions:
                    self._ib.cancelMktData(raw)

        return tuple(snapshots)

    async def collect_option_chain(
        self,
        symbol: str,
        *,
        selection: OptionChainSelection | None = None,
    ) -> OptionChainSnapshot:
        """Run the complete underlying -> chain -> market-data pipeline."""
        started_at = datetime.now(UTC)
        instrument = await self.resolve_stock(symbol)
        underlying = await self.get_underlying_quote(instrument)
        spot = underlying.reference_price
        if spot is None or spot <= 0:
            raise IBKRDataError(f"No usable underlying price received for {instrument.symbol}")
        contracts = await self.get_option_chain(
            instrument,
            spot=spot,
            selection=selection,
        )
        options = await self.snapshot_options(contracts, underlying_price=spot)
        return OptionChainSnapshot(
            symbol=instrument.symbol,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            underlying=underlying,
            options=options,
        )

    async def _require_connection(self) -> None:
        if not self.is_connected:
            await self.connect()


def _instrument_from_ib(contract: Any) -> Instrument:
    return Instrument(
        con_id=int(contract.conId),
        symbol=contract.symbol,
        local_symbol=contract.localSymbol or None,
        security_type=contract.secType,
        exchange=contract.exchange,
        primary_exchange=contract.primaryExchange or None,
        currency=contract.currency,
        trading_class=contract.tradingClass or None,
    )


def _option_contract_from_ib(contract: Any, underlying_con_id: int) -> OptionContract:
    multiplier = int(float(contract.multiplier or 100))
    return OptionContract(
        con_id=int(contract.conId),
        underlying_con_id=underlying_con_id,
        symbol=contract.symbol,
        local_symbol=contract.localSymbol or None,
        expiry=contract.lastTradeDateOrContractMonth,
        strike=float(contract.strike),
        right=OptionRight.from_ib(contract.right),
        exchange=contract.exchange,
        currency=contract.currency,
        trading_class=contract.tradingClass,
        multiplier=multiplier,
    )


def _stock_to_ib(instrument: Instrument) -> Any:
    from ib_async import Stock

    return Stock(
        symbol=instrument.symbol,
        exchange=instrument.exchange,
        currency=instrument.currency,
        conId=instrument.con_id,
        primaryExchange=instrument.primary_exchange or "",
        tradingClass=instrument.trading_class or "",
    )


def _option_to_ib(contract: OptionContract) -> Any:
    from ib_async import Option

    return Option(
        symbol=contract.symbol,
        lastTradeDateOrContractMonth=contract.expiry.strftime("%Y%m%d"),
        strike=contract.strike,
        right=contract.right.ib_code,
        exchange=contract.exchange,
        multiplier=str(contract.multiplier),
        currency=contract.currency,
        tradingClass=contract.trading_class,
        conId=contract.con_id,
        localSymbol=contract.local_symbol or "",
    )


def _underlying_quote_from_ticker(
    ticker: Any,
    instrument: Instrument,
    *,
    fallback_market_data_type: MarketDataType,
) -> UnderlyingQuote:
    observed_at = getattr(ticker, "time", None) or datetime.now(UTC)
    return UnderlyingQuote(
        observed_at=observed_at,
        instrument=instrument,
        bid=nonnegative_float(getattr(ticker, "bid", None)),
        ask=nonnegative_float(getattr(ticker, "ask", None)),
        last=nonnegative_float(getattr(ticker, "last", None)),
        bid_size=nonnegative_float(getattr(ticker, "bidSize", None)),
        ask_size=nonnegative_float(getattr(ticker, "askSize", None)),
        volume=nonnegative_float(getattr(ticker, "volume", None)),
        market_data_type=_ticker_market_data_type(ticker, fallback_market_data_type),
    )


def _option_snapshot_from_ticker(
    ticker: Any,
    contract: OptionContract,
    *,
    observed_at: datetime,
    underlying_price: float | None,
    fallback_market_data_type: MarketDataType,
) -> OptionSnapshot:
    greeks = getattr(ticker, "modelGreeks", None)
    if contract.right is OptionRight.CALL:
        volume = getattr(ticker, "callVolume", None)
        open_interest = getattr(ticker, "callOpenInterest", None)
    else:
        volume = getattr(ticker, "putVolume", None)
        open_interest = getattr(ticker, "putOpenInterest", None)

    # The regular volume tick belongs to this exact option contract. Generic
    # call/put volume is retained only as a fallback because its availability
    # varies with TWS version and market-data permissions.
    contract_volume = nonnegative_float(getattr(ticker, "volume", None))
    volume = contract_volume if contract_volume is not None else nonnegative_float(volume)
    open_interest = nonnegative_float(open_interest)
    if open_interest is None:
        open_interest = nonnegative_float(getattr(ticker, "openInterest", None))

    greek_underlying = nonnegative_float(getattr(greeks, "undPrice", None)) if greeks else None
    snapshot = OptionSnapshot(
        observed_at=observed_at,
        contract=contract,
        underlying_price=greek_underlying or underlying_price,
        bid=nonnegative_float(getattr(ticker, "bid", None)),
        ask=nonnegative_float(getattr(ticker, "ask", None)),
        last=nonnegative_float(getattr(ticker, "last", None)),
        bid_size=nonnegative_float(getattr(ticker, "bidSize", None)),
        ask_size=nonnegative_float(getattr(ticker, "askSize", None)),
        last_size=nonnegative_float(getattr(ticker, "lastSize", None)),
        volume=volume,
        open_interest=open_interest,
        implied_volatility=(
            nonnegative_float(getattr(greeks, "impliedVol", None)) if greeks else None
        ),
        delta=(bounded_float(getattr(greeks, "delta", None), -1, 1) if greeks else None),
        gamma=nonnegative_float(getattr(greeks, "gamma", None)) if greeks else None,
        theta=finite_float(getattr(greeks, "theta", None)) if greeks else None,
        vega=nonnegative_float(getattr(greeks, "vega", None)) if greeks else None,
        model_price=nonnegative_float(getattr(greeks, "optPrice", None)) if greeks else None,
        market_data_type=_ticker_market_data_type(ticker, fallback_market_data_type),
    )
    sourced_fields = (
        "bid",
        "ask",
        "last",
        "bid_size",
        "ask_size",
        "last_size",
        "volume",
        "open_interest",
        "implied_volatility",
        "delta",
        "gamma",
        "theta",
        "vega",
        "model_price",
    )
    return snapshot.model_copy(
        update={
            "field_sources": {
                field: "ibkr" for field in sourced_fields if getattr(snapshot, field) is not None
            },
            # Ticker.time is not a field-specific timestamp. In particular it
            # cannot date the displayed bid/ask or the OI reference session.
            "field_observed_at": {},
        }
    )


def _ticker_market_data_type(ticker: Any, fallback: MarketDataType) -> MarketDataType:
    value = getattr(ticker, "marketDataType", None)
    actual = MarketDataType.from_ib(value)
    return fallback if actual is MarketDataType.UNKNOWN else actual


def _batched(values: Iterable[Any], size: int) -> Iterator[tuple[Any, ...]]:
    iterator = iter(values)
    while batch := tuple(islice(iterator, size)):
        yield batch
