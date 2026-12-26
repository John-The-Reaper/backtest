# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["nautilus_trader==1.231.0", "numpy", "pandas"]
# ///
"""nautilus_trader : `BacktestEngine`, une venue, ordres au marché servis à la clôture.

Le moteur n'a pas de glissement proportionnel : il est ajouté aux frais.
"""

from decimal import Decimal

import numpy as np
import pandas as pd
from common import FEE, SLIP, main
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig, StrategyConfig
from nautilus_trader.model.currencies import BTC, USDT
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler
from nautilus_trader.trading.strategy import Strategy

VENUE, CASH = Venue("SIM"), 1_000_000


def instrument(name, rate):
    return CurrencyPair(
        instrument_id=InstrumentId(Symbol(name), VENUE),
        raw_symbol=Symbol(name),
        base_currency=BTC,
        quote_currency=USDT,
        price_precision=8,
        size_precision=6,
        price_increment=Price(1e-8, 8),
        size_increment=Quantity(1e-6, 6),
        lot_size=None,
        max_quantity=None,
        min_quantity=None,
        max_notional=None,
        min_notional=None,
        max_price=None,
        min_price=None,
        margin_init=Decimal(0),
        margin_maint=Decimal(0),
        maker_fee=Decimal(str(rate)),
        taker_fee=Decimal(str(rate)),
        ts_event=0,
        ts_init=0,
    )


class LongOnly(Strategy):
    def __init__(self, pair, bar_type, entries, exits):
        super().__init__(StrategyConfig())
        self.pair, self.bar_type = pair, bar_type
        self.entries, self.exits, self.bar = entries, exits, -1
        self.held = None

    def on_start(self):
        self.subscribe_bars(self.bar_type)

    def on_bar(self, bar):
        self.bar += 1
        if self.held is not None:
            if self.exits[self.bar]:
                self.send(OrderSide.SELL, self.held)
                self.held = None
        elif self.entries[self.bar] and not self.exits[self.bar]:
            cash = self.portfolio.account(VENUE).balance_free(USDT).as_double()
            units = cash / (float(bar.close) * (1 + FEE + SLIP)) * (1 - 1e-9)
            self.held = self.pair.make_qty(units, round_down=True)
            self.send(OrderSide.BUY, self.held)

    def send(self, side, quantity):
        self.submit_order(
            self.order_factory.market(self.pair.id, side, quantity, time_in_force=TimeInForce.IOC)
        )


def bars_of(d, i, pair, step):
    bar_type = BarType.from_str(f"{pair.id}-1-{step}-LAST-EXTERNAL")
    frame = pd.DataFrame(
        {f: getattr(d, f)[:, i] for f in ("open", "high", "low", "close")},
        index=pd.DatetimeIndex(d.ts, tz="UTC", name="timestamp"),
    ).round(8)
    frame["volume"] = 1e9  # liquidité sans limite, comme pour les autres moteurs
    return bar_type, BarDataWrangler(bar_type, pair).process(frame)


def signals(d):
    out = []
    for i in range(d.close.shape[1]):
        pair = instrument(f"S{i:03d}", FEE + SLIP)
        out.append((pair, *bars_of(d, i, pair, "HOUR"), d.entries[:, i], d.exits[:, i]))
    return out


def engine_for(pairs):
    engine = BacktestEngine(
        BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True), run_analysis=False)
    )
    engine.add_venue(
        venue=VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[Money(CASH, USDT)],
    )
    for pair in pairs:
        engine.add_instrument(pair)
    return engine


def long_only(state):
    final, orders = [], 0
    for pair, bar_type, bars, entries, exits in state:
        engine = engine_for([pair])
        engine.add_data(bars)
        engine.add_strategy(LongOnly(pair, bar_type, entries, exits))
        engine.run()
        account = engine.portfolio.account(VENUE)
        final.append(account.balance_total(USDT).as_double() / CASH)
        orders += len(engine.cache.orders_closed())
        engine.dispose()
    return np.array(final), orders


if __name__ == "__main__":
    main("nautilus_trader", {"un_actif": (signals, long_only), "panel": (signals, long_only)})
