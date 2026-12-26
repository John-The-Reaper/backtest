# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["hftbacktest==2.4.4", "numpy"]
# ///
"""hftbacktest : même carnet, même teneur de marché que l'épreuve `carnet` de Noxa.

Les instantanés deviennent des événements de profondeur (seuls les niveaux modifiés). Les deux
moteurs n'estiment pas la file d'attente de la même façon : les exécutions diffèrent.
"""

import numpy as np
from common import main
from hftbacktest import (
    BUY_EVENT,
    DEPTH_EVENT,
    EXCH_EVENT,
    GTX,
    LIMIT,
    LOCAL_EVENT,
    SELL_EVENT,
    TRADE_EVENT,
    BacktestAsset,
    ROIVectorMarketDepthBacktest,
    event_dtype,
)  # fmt: skip
from numba import njit


@njit
def put(out, k, flag, ts, price, quantity):
    event = out[k]
    event.ev, event.exch_ts, event.local_ts, event.px, event.qty = flag, ts, ts, price, quantity


@njit
def to_events(ts, px, sz, side_flag, out, k):
    """Un événement par niveau ajouté, modifié ou disparu entre deux instantanés."""
    for t in range(len(ts)):
        for old in range(px.shape[1]):
            if t and not (px[t] == px[t - 1, old]).any():
                put(out, k, side_flag, ts[t], px[t - 1, old], 0.0)
                k += 1
        for new in range(px.shape[1]):
            same = t and ((px[t - 1] == px[t, new]) & (sz[t - 1] == sz[t, new])).any()
            if not same:
                put(out, k, side_flag, ts[t], px[t, new], sz[t, new])
                k += 1
    return k


def prepare(d):
    n, depth = d.bid_px.shape
    out = np.zeros(4 * n * depth + len(d.trade_ts), dtype=event_dtype)
    both = EXCH_EVENT | LOCAL_EVENT
    side = np.where(d.trade_side > 0, BUY_EVENT, SELL_EVENT)
    k = len(d.trade_ts)  # à horodatage égal : transactions, puis carnet
    out["ev"][:k] = TRADE_EVENT | side | both
    out["exch_ts"][:k] = out["local_ts"][:k] = d.trade_ts
    out["px"][:k], out["qty"][:k] = d.trade_px, d.trade_sz
    k = to_events(d.ts, d.bid_px, d.bid_sz, DEPTH_EVENT | BUY_EVENT | both, out, k)
    k = to_events(d.ts, d.ask_px, d.ask_sz, DEPTH_EVENT | SELL_EVENT | both, out, k)
    out = out[:k]
    return out[np.argsort(out["exch_ts"], kind="stable")], float(d.tick), d.bid_px, d.ask_px


@njit
def quote(hbt, tick):
    while hbt.elapse(100_000_000) == 0:
        hbt.clear_inactive_orders(0)
        depth, position = hbt.depth(0), hbt.position(0)
        bid, ask = depth.best_bid_tick, depth.best_ask_tick
        want_bid, want_ask = position < 10, position > -10
        orders = hbt.orders(0)
        values = orders.values()
        while values.has_next():
            order = values.get()
            if order.cancellable:
                keep = (order.side == 1 and want_bid and order.price_tick == bid) or (
                    order.side == -1 and want_ask and order.price_tick == ask
                )
                if not keep:
                    hbt.cancel(0, order.order_id, False)
        if want_bid and bid not in orders:
            hbt.submit_buy_order(0, bid, bid * tick, 1.0, GTX, LIMIT, False)
        if want_ask and ask not in orders:
            hbt.submit_sell_order(0, ask, ask * tick, 1.0, GTX, LIMIT, False)
    return hbt.state_values(0).num_trades


def market_making(state):
    events, tick, bid, ask = state
    asset = (
        BacktestAsset()
        .data(events)
        .linear_asset(1.0)
        .constant_order_latency(5_000_000, 0)
        .risk_adverse_queue_model()
        .no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0004)
        .tick_size(tick)
        .lot_size(0.001)
        .roi_lb(float(bid.min()) - 10 * tick)
        .roi_ub(float(ask.max()) + 10 * tick)
    )
    hbt = ROIVectorMarketDepthBacktest([asset])
    trades = quote(hbt, tick)
    values = hbt.state_values(0)
    mid = (bid[-1, 0] + ask[-1, 0]) / 2
    capital = values.balance + values.position * mid - values.fee
    hbt.close()
    return capital, trades


if __name__ == "__main__":
    main("hftbacktest", {"carnet": (prepare, market_making)})
