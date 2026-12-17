"""Simulateur sur carnet d'ordres : un scénario construit à la main par règle du marché.

Horodatages en ns entiers petits (0, 5, 10...) ; réveils tous les 10 ns à partir du
premier instantané ; tick de 1. Les résultats attendus se calculent de tête.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numba import njit

from backtest_lib.simulation.lob import (
    BookConfig,
    BookData,
    BookStrategy,
    market_maker,
    run_book,
    run_book_sweep,
    scheduled_orders,
    synthetic_book,
    twap,
)

NAN = np.nan
INIT = 1000.0


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #


def make_book(rows, trades=(), depth=None) -> BookData:
    """rows : [(ts, [(px, sz), ...] bids, [(px, sz), ...] asks)] ; trades : (ts, px, sz, side)."""
    depth = depth or max(max(len(b), len(a)) for _, b, a in rows)
    n = len(rows)
    arrays = {k: np.full((n, depth), NAN) for k in ("bid_px", "ask_px")}
    arrays.update({k: np.zeros((n, depth)) for k in ("bid_sz", "ask_sz")})
    for i, (_, bids, asks) in enumerate(rows):
        for d, (px, sz) in enumerate(bids):
            arrays["bid_px"][i, d], arrays["bid_sz"][i, d] = px, sz
        for d, (px, sz) in enumerate(asks):
            arrays["ask_px"][i, d], arrays["ask_sz"][i, d] = px, sz
    trades = list(trades)
    return BookData(
        book_ts=np.array([r[0] for r in rows], dtype=np.int64),
        trade_ts=np.array([t[0] for t in trades], dtype=np.int64),
        trade_px=np.array([t[1] for t in trades], dtype=float),
        trade_sz=np.array([t[2] for t in trades], dtype=float),
        trade_side=np.array([t[3] for t in trades], dtype=np.int8),
        symbol="TEST",
        tick_size=1.0,
        source="test",
        **arrays,
    )


BIDS = [(99.0, 5.0), (98.0, 5.0)]
ASKS = [(101.0, 2.0), (102.0, 3.0)]


def flat_book(times, trades=(), bids=BIDS, asks=ASKS) -> BookData:
    return make_book([(t, bids, asks) for t in times], trades)


@njit
def _scripted(
    now, position, cash, bid_px, bid_sz, ask_px, ask_sz, last_px, live_bid, live_ask,
    want_bid_px, want_bid_sz, want_ask_px, want_ask_sz,
    s_ts, s_bp, s_bs, s_ap, s_as, s_mkt, cursor, placed, rec,
):  # fmt: skip
    """Script de test : la ligne i vaut de s_ts[i] à s_ts[i+1].

    Au premier réveil d'une ligne, ses cotations sont exprimées telles quelles (et son
    ordre au marché envoyé) ; aux réveils suivants, chaque ordre vivant est gardé
    (taille min(ligne, reste)) et un ordre terminé n'est pas renvoyé.
    """
    log = rec[0]
    n = int(log[0, 0])
    if n + 1 < log.shape[0]:
        log[n + 1, 0] = now
        log[n + 1, 1] = bid_px[0]
        log[n + 1, 2] = bid_sz[0]
        log[n + 1, 3] = last_px
        log[n + 1, 4] = live_bid[0]
        log[n + 1, 5] = position
        log[0, 0] = n + 1
    i = -1
    for j in range(s_ts.shape[0]):
        if s_ts[j] <= now:
            i = j
    market = 0.0
    while cursor[0] <= i:
        market += s_mkt[cursor[0]]
        cursor[0] += 1
    if i < 0:
        return market
    for k in range(want_bid_px.shape[0]):
        if placed[0, k] != i:
            placed[0, k] = i
            want_bid_px[k] = s_bp[i, k]
            want_bid_sz[k] = s_bs[i, k]
        elif live_bid[k] > 0:
            want_bid_px[k] = s_bp[i, k]
            want_bid_sz[k] = min(s_bs[i, k], live_bid[k])
        if placed[1, k] != i:
            placed[1, k] = i
            want_ask_px[k] = s_ap[i, k]
            want_ask_sz[k] = s_as[i, k]
        elif live_ask[k] > 0:
            want_ask_px[k] = s_ap[i, k]
            want_ask_sz[k] = min(s_as[i, k], live_ask[k])
    return market


def script(rows, levels=1):
    """rows : [(ts, {"bid": [(px, sz)], "ask": [(px, sz)], "mkt": x})] -> (stratégie, journal)."""
    n = len(rows)
    bp = np.full((n, levels), NAN)
    bs = np.zeros((n, levels))
    ap = np.full((n, levels), NAN)
    as_ = np.zeros((n, levels))
    mkt = np.zeros(n)
    for i, (_, row) in enumerate(rows):
        for k, (px, sz) in enumerate(row.get("bid", [])):
            bp[i, k], bs[i, k] = px, sz
        for k, (px, sz) in enumerate(row.get("ask", [])):
            ap[i, k], as_[i, k] = px, sz
        mkt[i] = row.get("mkt", 0.0)
    log = np.zeros((200, 6))
    args = (
        np.array([r[0] for r in rows], dtype=np.int64),
        bp,
        bs,
        ap,
        as_,
        mkt,
        np.zeros(1, dtype=np.int64),
        np.full((2, levels), -1, dtype=np.int64),
        (log,),  # tuple : non copié, sert à observer ce que voit la stratégie
    )
    return BookStrategy(_scripted, args, "script"), log


def cfg(**kw) -> BookConfig:
    base = {"init_cash": INIT, "wake_interval": 10}
    base.update(kw)
    return BookConfig(**base)


def fills_of(result):
    f = result.fills
    return list(zip(f["timestamp"].astype("int64"), f["price"], f["size"], f["liquidity"]))


# --------------------------------------------------------------------------- #
# Règle 3 : ordres exécutables à l'arrivée
# --------------------------------------------------------------------------- #


def test_market_order_walks_two_levels_with_taker_fee():
    strat, _ = script([(0, {"mkt": 4.0})])
    res = run_book(flat_book([0]), strat, cfg(taker_fee=0.001))
    assert fills_of(res) == [(0, 101.0, 2.0, "taker"), (0, 102.0, 2.0, "taker")]
    order = res.orders.iloc[0]
    assert order["status"] == "filled"
    assert order["avg_price"] == pytest.approx(101.5)
    assert res.fills["fee"].sum() == pytest.approx(0.001 * (202.0 + 204.0))
    assert res.final_cash == pytest.approx(INIT - 406.0 - 0.406)
    assert res.final_position == 4.0


def test_market_remainder_is_dropped():
    strat, _ = script([(0, {"mkt": -12.0})])
    res = run_book(flat_book([0]), strat, cfg())
    assert res.fills["size"].sum() == 10.0  # 5 @ 99 + 5 @ 98
    order = res.orders.iloc[0]
    assert order["status"] == "expired" and order["filled"] == 10.0
    assert res.summary()["market_unfilled"] == 2.0


def test_taken_liquidity_not_reused_until_next_snapshot():
    strat, _ = script([(0, {"mkt": 2.0}), (10, {"mkt": 2.0}), (20, {"mkt": 2.0})])
    res = run_book(flat_book([0, 20]), strat, cfg())
    # au réveil 10, le niveau 101 déjà pris sur l'instantané 0 n'est plus disponible
    assert fills_of(res) == [
        (0, 101.0, 2.0, "taker"),
        (10, 102.0, 2.0, "taker"),
        (20, 101.0, 2.0, "taker"),
    ]


def test_post_only_crossing_quote_is_rejected():
    strat, _ = script([(0, {"bid": [(101.0, 1.0)]}), (1, {})])
    res = run_book(flat_book([0]), strat, cfg(quote_tif="POST_ONLY"))
    assert res.fills.empty
    order = res.orders.iloc[0]
    assert order["status"] == "rejected" and order["reason"] == "post_only_cross"


def test_ioc_limit_takes_up_to_its_price_then_expires():
    strat, _ = script([(0, {"bid": [(102.0, 7.0)]}), (1, {})])
    res = run_book(flat_book([0]), strat, cfg(quote_tif="IOC"))
    assert fills_of(res) == [(0, 101.0, 2.0, "taker"), (0, 102.0, 3.0, "taker")]
    order = res.orders.iloc[0]
    assert order["status"] == "expired" and order["filled"] == 5.0


def test_gtc_remainder_rests_and_is_served_later():
    trades = [(5, 102.0, 1.0, -1)]
    strat, _ = script([(0, {"bid": [(102.0, 7.0)]})])
    res = run_book(flat_book([0], trades), strat, cfg(quote_tif="GTC"))
    assert fills_of(res) == [
        (0, 101.0, 2.0, "taker"),
        (0, 102.0, 3.0, "taker"),
        (5, 102.0, 1.0, "maker"),
    ]
    order = res.orders.iloc[0]
    assert order["status"] == "resting" and order["remaining"] == 1.0
    assert order["queue_ahead"] == 0.0  # 102 n'est pas affiché côté bid


# --------------------------------------------------------------------------- #
# Règles 4 et 5 : file d'attente et transactions
# --------------------------------------------------------------------------- #


def test_queue_must_burn_before_fill_then_exact_partial():
    trades = [(5, 99.0, 3.0, -1), (6, 99.0, 3.0, -1), (7, 99.0, 4.0, -1)]
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    res = run_book(flat_book([0], trades), strat, cfg())
    assert res.orders.iloc[0]["queue_ahead"] == 5.0
    # 5 devant : 3 brûlés à t=5, puis 2 + 1 servi à t=6, le reste à t=7
    assert fills_of(res) == [(6, 99.0, 1.0, "maker"), (7, 99.0, 1.0, "maker")]


def test_trade_through_fills_at_our_price_despite_queue():
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    res = run_book(flat_book([0], [(5, 98.0, 1.0, -1)]), strat, cfg(maker_fee=0.001))
    assert fills_of(res) == [(5, 99.0, 1.0, "maker")]
    assert res.fills["fee"].iloc[0] == pytest.approx(0.099)


def test_wrong_side_aggressor_has_no_effect():
    trades = [(4, 99.0, 100.0, 1), (5, 99.0, 5.0, -1), (6, 99.0, 1.0, -1)]
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    res = run_book(flat_book([0], trades), strat, cfg())
    # l'achat agresseur ne sert pas notre bid et ne brûle pas la file
    assert fills_of(res) == [(6, 99.0, 1.0, "maker")]


def test_priority_between_our_orders_same_price():
    rows = [
        (0, {"bid": [(99.0, 2.0)]}),
        (10, {"bid": [(99.0, 2.0), (99.0, 2.0)]}),
    ]
    strat, _ = script(rows, levels=2)
    bids = [(99.0, 1.0)]
    res = run_book(flat_book([0], [(15, 99.0, 4.0, -1)], bids=bids), strat, cfg(levels=2))
    orders = res.orders.set_index("order_id")
    assert list(orders["queue_ahead"]) == [1.0, 3.0]  # 1 affiché, puis 1 + nos 2 plus anciens
    f = res.fills
    assert list(zip(f["order_id"], f["size"])) == [(0, 2.0), (1, 1.0)]
    assert f["size"].sum() <= 4.0


def test_price_priority_and_single_trade_never_overdistributes():
    rows = [(0, {"bid": [(99.0, 2.0), (100.0, 2.0)]})]
    strat, _ = script(rows, levels=2)
    res = run_book(flat_book([0], [(5, 98.0, 3.0, -1)]), strat, cfg(levels=2))
    f = res.fills
    # 100 (meilleur prix) servi d'abord, puis 99, total limité à 3
    assert list(zip(f["price"], f["size"])) == [(100.0, 2.0), (99.0, 1.0)]


# --------------------------------------------------------------------------- #
# Règle 6 : instantanés
# --------------------------------------------------------------------------- #


def test_queue_advances_on_snapshot_but_never_recedes():
    shrink = make_book([(0, BIDS, ASKS), (5, [(99.0, 1.0)], ASKS)], [(6, 99.0, 2.0, -1)])
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    assert fills_of(run_book(shrink, strat, cfg())) == [(6, 99.0, 1.0, "maker")]

    grow = make_book(
        [(0, BIDS, ASKS), (5, [(99.0, 20.0)], ASKS)], [(6, 99.0, 5.0, -1), (7, 99.0, 1.0, -1)]
    )
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    assert fills_of(run_book(grow, strat, cfg())) == [(7, 99.0, 1.0, "maker")]


@pytest.mark.parametrize("cross_fills", [True, False])
def test_cross_fills_on_strict_traversal(cross_fills):
    rows = [(0, BIDS, ASKS), (5, [(97.0, 5.0)], [(98.0, 5.0)])]
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    res = run_book(make_book(rows), strat, cfg(cross_fills=cross_fills))
    expected = [(5, 99.0, 2.0, "maker")] if cross_fills else []
    assert fills_of(res) == expected


def test_no_cross_fill_when_opposite_touches_our_price():
    rows = [(0, BIDS, ASKS), (5, [(98.0, 5.0)], [(99.0, 5.0)])]
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    assert run_book(make_book(rows), strat, cfg()).fills.empty


# --------------------------------------------------------------------------- #
# Règle 2 : latences, réductions, remplacements
# --------------------------------------------------------------------------- #


def test_entry_latency_order_not_served_before_arrival():
    trades = [(3, 98.0, 1.0, -1), (5, 98.0, 1.0, -1), (6, 98.0, 1.0, -1)]
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]})])
    res = run_book(flat_book([0], trades), strat, cfg(entry_latency=5))
    assert res.orders.iloc[0]["arrived"].value == 5
    # à t=5 la transaction passe avant l'arrivée (règle 1)
    assert fills_of(res) == [(6, 99.0, 1.0, "maker")]


def test_cancel_latency_order_served_while_cancel_travels():
    trades = [(12, 98.0, 1.0, -1), (15, 98.0, 1.0, -1), (16, 98.0, 1.0, -1)]
    strat, _ = script([(0, {"bid": [(99.0, 5.0)]}), (10, {})])
    res = run_book(flat_book([0, 20], trades), strat, cfg(cancel_latency=5))
    assert fills_of(res) == [(12, 99.0, 1.0, "maker"), (15, 99.0, 1.0, "maker")]
    order = res.orders.iloc[0]
    assert order["status"] == "cancelled"
    assert order["cancel_emitted"].value == 10 and order["ended"].value == 15


def test_cancel_arriving_before_its_order_prevents_resting():
    strat, _ = script([(0, {"bid": [(99.0, 2.0)]}), (5, {})])
    data = flat_book([0, 20], [(12, 98.0, 1.0, -1)])
    res = run_book(data, strat, cfg(wake_interval=5, entry_latency=10, cancel_latency=2))
    order = res.orders.iloc[0]
    assert order["status"] == "cancelled" and order["ended"].value == 7
    assert order["arrived"].value == 10
    assert res.fills.empty


def test_size_reduction_keeps_queue_place():
    trades = [(5, 99.0, 3.0, -1), (12, 99.0, 3.0, -1)]
    strat, _ = script([(0, {"bid": [(99.0, 4.0)]}), (10, {"bid": [(99.0, 2.0)]})])
    res = run_book(flat_book([0], trades), strat, cfg())
    assert len(res.orders) == 1  # même ordre, réduit sur place
    # file 5 -> 2 à t=5 ; à t=12 : 2 brûlés, 1 servi
    assert fills_of(res) == [(12, 99.0, 1.0, "maker")]
    assert res.orders.iloc[0]["remaining"] == 1.0


def test_reduction_counts_fills_in_flight():
    trades = [(12, 98.0, 1.0, -1)]
    strat, _ = script([(0, {"bid": [(99.0, 4.0)]}), (10, {"bid": [(99.0, 2.0)]})])
    res = run_book(flat_book([0, 20], trades), strat, cfg(cancel_latency=5))
    # réduction de 2 émise à 10, 1 exécuté en vol à 12 : reste 4 - 1 - 2 = 1
    assert fills_of(res) == [(12, 99.0, 1.0, "maker")]
    assert res.orders.iloc[0]["remaining"] == 1.0


def test_larger_size_or_new_price_loses_queue_place():
    trades = [(5, 99.0, 3.0, -1), (12, 99.0, 3.0, -1)]
    bigger, _ = script([(0, {"bid": [(99.0, 2.0)]}), (10, {"bid": [(99.0, 6.0)]})])
    res = run_book(flat_book([0], trades), bigger, cfg())
    assert list(res.orders["status"]) == ["cancelled", "resting"]
    assert res.orders.iloc[1]["queue_ahead"] == 5.0  # en queue de file
    assert res.fills.empty

    moved, _ = script([(0, {"bid": [(99.0, 2.0)]}), (10, {"bid": [(98.0, 2.0)]})])
    res = run_book(flat_book([0], [(5, 99.0, 3.0, -1), (12, 98.0, 3.0, -1)]), moved, cfg())
    assert list(res.orders["price"]) == [99.0, 98.0]
    assert res.orders.iloc[1]["queue_ahead"] == 5.0
    assert res.fills.empty


# --------------------------------------------------------------------------- #
# Règle 1 : ordre des événements à horodatage égal
# --------------------------------------------------------------------------- #


def test_same_timestamp_order_trades_snapshot_arrivals_wake():
    rows = [(0, BIDS, ASKS), (10, [(99.0, 7.0)], ASKS)]
    data = make_book(rows, [(10, 98.0, 1.0, -1)])
    strat, log = script([(0, {"bid": [(99.0, 2.0)]})])
    res = run_book(data, strat, cfg(entry_latency=10))
    # la transaction de t=10 passe avant l'arrivée de l'ordre : pas d'exécution
    assert res.fills.empty
    # l'instantané de t=10 passe avant l'arrivée : file = 7
    assert res.orders.iloc[0]["queue_ahead"] == 7.0
    # le réveil de t=10 voit l'instantané et la transaction de t=10
    n = int(log[0, 0])
    wake10 = log[1 : n + 1][log[1 : n + 1, 0] == 10][0]
    assert wake10[2] == 7.0 and wake10[3] == 98.0
    wake0 = log[1]
    assert wake0[0] == 0 and np.isnan(wake0[3])


def test_zero_latency_order_arrives_after_its_wake():
    strat, log = script([(0, {"mkt": 1.0})])
    res = run_book(flat_book([0, 10]), strat, cfg())
    assert res.fills["timestamp"].astype("int64").tolist() == [0]
    assert log[1, 5] == 0.0  # au réveil 0, l'ordre n'est pas encore exécuté
    assert res.position.iloc[1] == 1.0


# --------------------------------------------------------------------------- #
# Règle 7 : comptabilité
# --------------------------------------------------------------------------- #


def test_accounting_cash_position_equity_and_maker_rebate():
    rows = [(0, {"mkt": 2.0}), (10, {"ask": [(102.0, 2.0)]})]
    strat, _ = script(rows)
    data = flat_book([0, 10, 20], [(15, 102.0, 5.0, 1)])
    res = run_book(data, strat, cfg(taker_fee=0.001, maker_fee=-0.0002))
    assert fills_of(res) == [(0, 101.0, 2.0, "taker"), (15, 102.0, 2.0, "maker")]
    cash = INIT - 202.0 - 0.202 + 204.0 + 0.0408
    assert res.final_cash == pytest.approx(cash)
    assert res.final_position == 0.0
    assert res.fills["fee"].sum() == pytest.approx(0.202 - 0.0408)
    # capital au réveil 10 : cash + 2 x mid (100)
    assert res.equity.iloc[1] == pytest.approx(INIT - 202.202 + 200.0)
    assert res.equity.iloc[2] == pytest.approx(cash)
    assert res.summary()["pnl"] == pytest.approx(cash - INIT)


def test_max_position_clips_orders():
    strat, _ = script([(0, {"mkt": 10.0})])
    res = run_book(make_book([(0, BIDS, [(101.0, 20.0)])]), strat, cfg(max_position=3.0))
    assert res.final_position == 3.0
    strat, _ = script([(0, {"mkt": 10.0}), (10, {"mkt": 1.0})])
    deep = flat_book([0, 10], asks=[(101.0, 20.0)])
    res = run_book(deep, strat, cfg(max_position=3.0))
    assert res.final_position == 3.0
    assert list(res.orders["status"]) == ["filled", "rejected"]
    assert res.orders.iloc[1]["reason"] == "max_position"


def test_orders_below_min_size_are_ignored():
    strat, _ = script([(0, {"mkt": 1e-10, "bid": [(99.0, 1e-10)]})])
    res = run_book(flat_book([0]), strat, cfg())
    assert res.orders.empty and res.fills.empty


# --------------------------------------------------------------------------- #
# Propriétés globales
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def synth():
    return synthetic_book(3000, depth=5, trades_per_snapshot=2.0, seed=3)


MM_CFG = BookConfig(
    init_cash=100_000.0,
    maker_fee=-0.0001,
    taker_fee=0.0005,
    entry_latency="20ms",
    cancel_latency="10ms",
    wake_interval="250ms",
    max_position=10.0,
)


def test_no_lookahead_truncation_leaves_past_unchanged(synth):
    strat = market_maker(size=1.0, offset_ticks=0, skew_ticks_per_unit=0.5, max_position=5)
    full = run_book(synth, strat, MM_CFG)
    cut = int(synth.book_ts[1500]) + 7
    part = run_book(synth.truncate(cut), strat, MM_CFG)
    assert len(full.fills) > 20

    def before(frame, col):
        return frame[frame[col].astype("int64") < cut].reset_index(drop=True)

    pd.testing.assert_frame_equal(before(full.fills, "timestamp"), before(part.fills, "timestamp"))
    cols = ["order_id", "side", "kind", "price", "size", "emitted", "mid_at_emit"]
    pd.testing.assert_frame_equal(
        before(full.orders, "emitted")[cols], before(part.orders, "emitted")[cols]
    )
    eq_full = full.equity[full.equity.index.asi8 < cut]
    pd.testing.assert_series_equal(eq_full, part.equity[part.equity.index.asi8 < cut])


def test_no_lookahead_future_perturbation(synth):
    """Modifier le carnet et les transactions après T ne change rien avant T."""
    strat = market_maker(size=1.0, skew_ticks_per_unit=0.2)
    cut = int(synth.book_ts[1000])
    nb = int(np.searchsorted(synth.book_ts, cut))
    nt = int(np.searchsorted(synth.trade_ts, cut))
    bid_px, ask_px = synth.bid_px.copy(), synth.ask_px.copy()
    bid_px[nb:] -= 5.0
    ask_px[nb:] -= 5.0
    trade_px = synth.trade_px.copy()
    trade_px[nt:] -= 5.0
    other = BookData(
        synth.book_ts, bid_px, synth.bid_sz, ask_px, synth.ask_sz,
        synth.trade_ts, trade_px, synth.trade_sz, synth.trade_side,
        tick_size=synth.tick_size,
    )  # fmt: skip
    a = run_book(synth, strat, MM_CFG)
    b = run_book(other, strat, MM_CFG)
    fa = a.fills[a.fills["timestamp"].astype("int64") < cut].reset_index(drop=True)
    fb = b.fills[b.fills["timestamp"].astype("int64") < cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(fa, fb)
    assert not a.fills.equals(b.fills)


def test_determinism(synth):
    for strat in (market_maker(size=2.0, offset_ticks=1), twap(5.0, 10)):
        a = run_book(synth, strat, MM_CFG)
        b = run_book(synth, strat, MM_CFG)
        pd.testing.assert_frame_equal(a.fills, b.fills)
        pd.testing.assert_frame_equal(a.orders, b.orders)
        pd.testing.assert_series_equal(a.equity, b.equity)


def test_conservation(synth):
    strat = market_maker(size=1.5, skew_ticks_per_unit=0.3, max_position=6)
    res = run_book(synth, strat, MM_CFG)
    f = res.fills
    sign = np.where(f["side"] == "buy", 1.0, -1.0)
    assert (sign * f["size"]).sum() == pytest.approx(res.final_position, abs=1e-9)
    buys = (f["price"] * f["size"])[sign > 0].sum()
    sells = (f["price"] * f["size"])[sign < 0].sum()
    cash = MM_CFG.init_cash - buys + sells - f["fee"].sum()
    assert res.final_cash == pytest.approx(cash, rel=1e-12)
    filled = res.orders.set_index("order_id")["filled"]
    by_order = f.groupby("order_id")["size"].sum()
    np.testing.assert_allclose(filled.loc[by_order.index], by_order)
    assert res.position.abs().max() <= 10.0 + 1e-9


# --------------------------------------------------------------------------- #
# Stratégies fournies, de bout en bout
# --------------------------------------------------------------------------- #


def test_market_maker_end_to_end(synth):
    res = run_book(synth, market_maker(size=1.0, skew_ticks_per_unit=0.5, max_position=5), MM_CFG)
    s = res.summary()
    assert s["n_fills"] > 20 and s["maker_share"] == 1.0
    assert s["fees"] < 0  # rabais maker
    assert res.position.abs().max() <= 5.0 + 1e-9
    assert set(res.orders["status"]) <= {"filled", "cancelled", "rejected", "resting", "pending"}
    for key in ("pnl", "volume", "fill_rate", "sharpe", "max_drawdown", "max_abs_position"):
        assert key in s.index


def test_twap_market_end_to_end(synth):
    res = run_book(synth, twap(8.0, 16), MM_CFG)
    s = res.summary()
    assert res.final_position == pytest.approx(8.0)
    assert s["maker_share"] == 0.0 and len(res.orders) == 16
    assert s["market_slippage_bps"] > 0  # achat à l'ask, au-dessus du mid


def test_twap_passive_end_to_end(synth):
    res = run_book(synth, twap(-6.0, 6, passive=True), MM_CFG)
    s = res.summary()
    assert -6.0 - 1e-9 <= res.final_position < 0.0
    assert s["maker_share"] == 1.0
    assert (res.fills["side"] == "sell").all()


def test_scheduled_orders_end_to_end(synth):
    times = synth.book_ts[[200, 1200, 2500]]
    res = run_book(synth, scheduled_orders(times, [2.0, -1.0, 3.0]), MM_CFG)
    orders = res.orders
    assert len(orders) == 3 and (orders["kind"] == "market").all()
    assert (orders["emitted"].astype("int64").to_numpy() >= times).all()
    assert res.final_position == pytest.approx(4.0)
    assert res.summary()["market_slippage_bps"] > 0


def test_sweep_matches_single_runs(synth):
    grid = {"size": [1.0, 2.0], "offset_ticks": [0.0, 1.0]}
    table = run_book_sweep(synth, market_maker, grid, MM_CFG, n_jobs=2)
    assert len(table) == 4 and {"size", "offset_ticks", "pnl"} <= set(table.columns)
    single = run_book(synth, market_maker(size=2.0, offset_ticks=1.0), MM_CFG).summary()
    row = table[(table["size"] == 2.0) & (table["offset_ticks"] == 1.0)].iloc[0]
    assert row["pnl"] == pytest.approx(single["pnl"])
    assert row["n_fills"] == single["n_fills"]


def test_assumptions_are_explicit(synth):
    res = run_book(synth, twap(1.0, 2), MM_CFG)
    a = res.assumptions()
    assert a["entry_latency_ns"] == 20_000_000 and a["cancel_latency_ns"] == 10_000_000
    assert a["cross_fills"] is True and a["data"]["source"] == "synthetic(seed=3)"
    assert "queue_model" in a and a["taker_fee"] == 0.0005


# --------------------------------------------------------------------------- #
# Données et validation
# --------------------------------------------------------------------------- #


def test_synthetic_book_is_plausible(synth):
    assert synth.n_trades > 1000 and synth.depth == 5
    assert np.all(np.diff(synth.book_ts) > 0)
    assert np.all(synth.ask_px[:, 0] - synth.bid_px[:, 0] >= synth.tick_size - 1e-9)
    assert np.all(synth.bid_sz > 0) and np.all(synth.ask_sz > 0)
    ticks = synth.bid_px / synth.tick_size
    np.testing.assert_allclose(ticks, np.round(ticks), atol=1e-6)
    prev = np.searchsorted(synth.book_ts, synth.trade_ts, side="right") - 1
    assert np.all(prev >= 0)
    buy = synth.trade_side > 0
    assert np.all(synth.trade_px[buy] >= synth.ask_px[prev[buy], 0] - 1e-9)
    assert np.all(synth.trade_px[~buy] <= synth.bid_px[prev[~buy], 0] + 1e-9)
    again = synthetic_book(3000, depth=5, trades_per_snapshot=2.0, seed=3)
    np.testing.assert_array_equal(again.trade_px, synth.trade_px)


def test_frames_and_parquet_roundtrip(tmp_path):
    data = synthetic_book(50, depth=3, seed=1)
    book, trades = data.to_frames()
    back = BookData.from_frames(book, trades, tick_size=data.tick_size)
    np.testing.assert_array_equal(back.book_ts, data.book_ts)
    np.testing.assert_array_equal(back.ask_sz, data.ask_sz)
    np.testing.assert_array_equal(back.trade_side, data.trade_side)
    data.to_parquet(tmp_path / "snap")
    loaded = BookData.from_parquet(tmp_path / "snap")
    np.testing.assert_array_equal(loaded.bid_px, data.bid_px)
    np.testing.assert_array_equal(loaded.trade_ts, data.trade_ts)
    assert loaded.symbol == data.symbol and loaded.tick_size == data.tick_size
    trades["side"] = np.where(trades["side"] > 0, "buy", "sell")
    assert np.array_equal(BookData.from_frames(book, trades).trade_side, data.trade_side)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(book_ts=np.array([0, 0])), "strictement croissant"),
        (lambda d: d["bid_px"].__setitem__((1, 0), 101.5), "croisé"),
        (lambda d: d["bid_sz"].__setitem__((0, 0), -1.0), ">= 0"),
        (lambda d: d["ask_sz"].__setitem__((0, 1), 0.0) or d["ask_px"].__setitem__((0, 0), NAN), "absent"),
        (lambda d: d.update(trade_side=np.array([2], dtype=np.int8)), "trade_side"),
        (lambda d: d.update(trade_ts=np.array([5, 1]), trade_px=np.ones(2), trade_sz=np.ones(2), trade_side=np.ones(2, np.int8)), "croissant"),
        (lambda d: d.update(trade_sz=np.array([0.0])), "trade_sz"),
        (lambda d: d["ask_px"].__setitem__((0, 1), 100.0), "ordonnés"),
    ],
)  # fmt: skip
def test_book_data_validation(change, message):
    base = {
        "book_ts": np.array([0, 10]),
        "bid_px": np.array([[99.0, 98.0], [99.0, 98.0]]),
        "bid_sz": np.ones((2, 2)),
        "ask_px": np.array([[101.0, 102.0], [101.0, 102.0]]),
        "ask_sz": np.ones((2, 2)),
        "trade_ts": np.array([5]),
        "trade_px": np.array([99.0]),
        "trade_sz": np.array([1.0]),
        "trade_side": np.array([-1], dtype=np.int8),
    }
    BookData(**{k: v.copy() for k, v in base.items()})
    change(base)
    with pytest.raises(ValueError, match=message):
        BookData(**base)


def test_config_and_strategy_validation():
    for kw in (
        {"entry_latency": -1},
        {"wake_interval": 0},
        {"quote_tif": "FOK"},
        {"levels": 0},
        {"init_cash": 0.0},
        {"taker_fee": 1.5},
        {"max_position": -1.0},
    ):
        with pytest.raises(ValueError):
            BookConfig(**kw)
    assert BookConfig(entry_latency=pd.Timedelta("3ms")).entry_latency == 3_000_000
    assert BookConfig(maker_fee=-0.0002).maker_fee == -0.0002
    with pytest.raises(TypeError):
        BookStrategy(lambda *a: 0.0)
    with pytest.raises(ValueError):
        scheduled_orders([3, 1], [1.0, 1.0])
