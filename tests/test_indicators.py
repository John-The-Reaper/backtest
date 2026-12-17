"""Indicateurs compilés : références pandas/numpy indépendantes, causalité, API.

Panel de test : trois marches aléatoires, une colonne cotée tardivement (NaN au
début), une colonne constante par morceaux (plages plates de 40 barres) et une
colonne avec un trou de trois barres en milieu de série.

Tolérances : rtol 1e-9 (atol 1e-10) partout où le calcul est exact au sens
mathématique ; elles ne sont relâchées que là où un commentaire l'indique.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from backtest_lib import indicators as ind

N_BARS = 500
LATE = 60
GAP = slice(200, 203)
BLOCK = 40


def _panel(n_bars: int = N_BARS, seed: int = 3) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cols = ["A", "B", "C", "late", "flat", "gap"]
    index = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_bars, len(cols))), axis=0))
    close *= np.arange(1, len(cols) + 1)
    open_ = np.vstack([close[:1], close[:-1]]) * (1 + rng.normal(0, 0.002, close.shape))
    spread = np.abs(rng.normal(0, 0.004, close.shape))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.uniform(10, 100, close.shape)
    flat = np.repeat(100 + rng.normal(0, 2, n_bars // BLOCK + 1), BLOCK)[:n_bars]
    for arr in (open_, high, low, close):
        arr[:, 4] = flat
        arr[:LATE, 3] = np.nan
        arr[GAP, 5] = np.nan
    volume[:LATE, 3] = np.nan
    volume[GAP, 5] = np.nan
    fields = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    return {k: pd.DataFrame(v, index=index, columns=cols) for k, v in fields.items()}


P = _panel()
O, H, L, C, V = (P[k] for k in ("open", "high", "low", "close", "volume"))


def check(actual, expected, rtol=1e-9, atol=1e-10):
    """Mêmes index/colonnes, même masque de NaN, valeurs proches."""
    assert type(actual) is type(expected)
    pd.testing.assert_index_equal(actual.index, expected.index)
    if isinstance(actual, pd.DataFrame):
        pd.testing.assert_index_equal(actual.columns, expected.columns)
    a = actual.to_numpy(dtype=float)
    e = expected.to_numpy(dtype=float)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(e), err_msg="masques de NaN différents")
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)


def ewm_ref(s, alpha, minp):
    """Règle documentée : ewm adjust=False, NaN ignorés et masqués aux barres absentes."""
    out = s.ewm(alpha=alpha, adjust=False, ignore_na=True, min_periods=minp).mean()
    return out.where(s.notna())


def ema_ref(s, w):
    return ewm_ref(s, 2.0 / (w + 1), w)


def rma_ref(s, w):
    return ewm_ref(s, 1.0 / w, w)


def rsum(s, w):
    """Somme exacte fenêtre par fenêtre (0 exact sur une fenêtre de zéros)."""
    return s.rolling(w).apply(np.sum, raw=True)


def flat(s, w):
    """Fenêtres constantes (max == min)."""
    return s.rolling(w).max() == s.rolling(w).min()


def div(a, b):
    out = a / b.where(b != 0)
    return out.where(np.isfinite(out))


def var_ref(s, w, ddof=1):
    """Variance pandas, 0 exact sur fenêtre constante (pandas y laisse ~1e-15)."""
    v = s.rolling(w).var(ddof=ddof)
    return v.where(~flat(s, w) | v.isna(), 0.0)


def std_ref(s, w, ddof=1):
    return np.sqrt(var_ref(s, w, ddof))


def wma_ref(s, w):
    weights = np.arange(1, w + 1, dtype=float)
    return s.rolling(w).apply(lambda a: a @ weights / weights.sum(), raw=True)


def tr_frame(h, lo, c):
    pc = c.shift(1)
    out = np.maximum(h - lo, np.maximum((h - pc).abs(), (lo - pc).abs()))
    return out.where(pc.notna())


# --------------------------------------------------------------------------- #
# Panel lui-même
# --------------------------------------------------------------------------- #


def test_panel_has_the_awkward_columns():
    assert C["late"].iloc[:LATE].isna().all() and C["late"].iloc[LATE:].notna().all()
    assert C["gap"].iloc[GAP].isna().all()
    assert flat(C["flat"], 10).sum() > 200


# --------------------------------------------------------------------------- #
# Statistiques glissantes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("w", [1, 3, 20])
def test_rolling_sum_mean(w):
    check(ind.rolling_sum(C, w), C.rolling(w).sum())
    check(ind.rolling_mean(C, w), C.rolling(w).mean())
    check(ind.sma(C, w), C.rolling(w).mean())


@pytest.mark.parametrize("w", [1, 2, 20])
@pytest.mark.parametrize("ddof", [0, 1])
def test_rolling_var_std(w, ddof):
    check(ind.rolling_var(C, w, ddof), var_ref(C, w, ddof), atol=1e-9)
    check(ind.rolling_std(C, w, ddof), std_ref(C, w, ddof), atol=1e-9)


def test_rolling_std_is_exactly_zero_on_flat_windows():
    out = ind.rolling_std(C, 10)
    assert (out["flat"][flat(C["flat"], 10)] == 0.0).all()


def test_zscore():
    w = 20
    ref = ((C - C.rolling(w).mean()) / C.rolling(w).std(ddof=0)).where(~flat(C, w))
    check(ind.zscore(C, w), ref, rtol=1e-8)


@pytest.mark.parametrize("w", [1, 5, 30])
def test_rolling_min_max_arg(w):
    check(ind.rolling_min(C, w), C.rolling(w).min())
    check(ind.rolling_max(C, w), C.rolling(w).max())
    # le plus récent des extrêmes ex aequo
    since_max = C.rolling(w).apply(lambda a: np.argmax(a[::-1]), raw=True)
    since_min = C.rolling(w).apply(lambda a: np.argmin(a[::-1]), raw=True)
    check(ind.rolling_argmax(C, w), since_max)
    check(ind.rolling_argmin(C, w), since_min)


def _other():
    return pd.DataFrame(C.to_numpy()[:, ::-1], index=C.index, columns=C.columns)


@pytest.mark.parametrize("w", [3, 20])
def test_rolling_cov_corr_beta(w):
    x, y = C, _other()
    const = flat(x, w) | flat(y, w)
    # covariance exactement nulle quand l'une des séries est plate (pandas : ~1e-9)
    cov1, cov0 = x.rolling(w).cov(y), x.rolling(w).cov(y, ddof=0)
    check(ind.rolling_cov(x, y, w), cov1.where(~const | cov1.isna(), 0.0), atol=1e-8)
    check(ind.rolling_cov(x, y, w, ddof=0), cov0.where(~const | cov0.isna(), 0.0), atol=1e-8)
    # corrélation : pandas relâché à 1e-7 (sa propre somme glissante dérive davantage)
    check(ind.rolling_corr(x, y, w), x.rolling(w).corr(y).where(~const), rtol=1e-7, atol=1e-9)
    beta = (x.rolling(w).cov(y) / y.rolling(w).var()).where(~flat(y, w))
    beta = beta.where(~flat(x, w) | beta.isna(), 0.0)
    check(ind.rolling_beta(x, y, w), beta, rtol=1e-8, atol=1e-10)


def test_rolling_corr_with_series_benchmark():
    market = C["A"]
    ref = C.rolling(20).corr(market).where(~flat(C, 20))
    ref["A"] = ref["A"].clip(-1, 1)
    check(ind.rolling_corr(C, market, 20), ref, rtol=1e-7, atol=1e-9)
    beta = ind.rolling_beta(C, market, 20)
    check(beta, (C.rolling(20).cov(market).div(market.rolling(20).var(), axis=0)), rtol=1e-8)


def _moment_ref(s, w, kurt):
    def one(a):
        if a.max() == a.min():
            return np.nan
        d = a - a.mean()
        m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
        if kurt:
            return ((w * w - 1) * m4 / m2**2 - 3 * (w - 1) ** 2) / ((w - 2) * (w - 3))
        return np.sqrt(w * (w - 1)) / (w - 2) * m3 / m2**1.5

    return s.rolling(w).apply(one, raw=True)


@pytest.mark.parametrize("w", [4, 25])
def test_rolling_skew_kurt(w):
    # référence : moments centrés recalculés fenêtre par fenêtre ; tolérance 1e-7
    # (sommes de puissances mises à jour d'une barre à l'autre)
    check(ind.rolling_skew(C, w), _moment_ref(C, w, False), rtol=1e-7, atol=1e-8)
    check(ind.rolling_kurt(C, w), _moment_ref(C, w, True), rtol=1e-7, atol=1e-8)
    if w < 10:
        return  # pandas (sommes de puissances brutes) s'écarte de ~1e-5 sur 4 barres
    # pandas 3.0 renvoie NaN pour toute la suite d'une colonne après un NaN en milieu
    # de série (colonne "gap") : comparaison directe limitée aux autres colonnes
    cols = ["A", "B", "C", "late"]
    check(ind.rolling_skew(C[cols], w), C[cols].rolling(w).skew(), rtol=1e-6, atol=1e-7)
    check(ind.rolling_kurt(C[cols], w), C[cols].rolling(w).kurt(), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("w", [1, 4, 15])
def test_rolling_order_statistics(w):
    check(ind.rolling_median(C, w), C.rolling(w).median())
    for q in (0.0, 0.1, 0.5, 0.75, 1.0):
        check(ind.rolling_quantile(C, w, q), C.rolling(w).quantile(q))
    check(ind.rolling_rank(C, w), C.rolling(w).rank(pct=True))
    mad = C.rolling(w).apply(lambda a: np.abs(a - a.mean()).mean(), raw=True)
    check(ind.rolling_mad(C, w), mad.where(~flat(C, w), 0.0), atol=1e-9)


def test_rolling_rank_with_ties():
    s = pd.Series([1.0, 2.0, 2.0, 1.0, 2.0, 3.0, 3.0, 3.0, np.nan, 1.0, 1.0, 1.0])
    check(ind.rolling_rank(s, 3), s.rolling(3).rank(pct=True))


@pytest.mark.parametrize("w", [3, 12])
def test_rolling_slope_r2(w):
    t = np.arange(w, dtype=float)

    def slope(a):
        return np.polyfit(t, a, 1)[0]

    def r2(a):
        if a.max() == a.min():
            return np.nan
        return np.corrcoef(t, a)[0, 1] ** 2

    ref_slope = C.rolling(w).apply(slope, raw=True).where(~flat(C, w), 0.0)
    # polyfit (moindres carrés par SVD) : comparaison à 1e-7
    check(ind.rolling_slope(C, w), ref_slope, rtol=1e-7, atol=1e-8)
    check(ind.rolling_r2(C, w), C.rolling(w).apply(r2, raw=True), rtol=1e-7, atol=1e-8)


def test_ewm_std():
    w = 10
    ref = C.ewm(span=w, adjust=False, ignore_na=True, min_periods=w).std().where(C.notna())
    check(ind.ewm_std(C, w), ref, rtol=1e-8, atol=1e-10)
    # colonne cotée tard : identique à pandas par défaut (ignore_na=False)
    late = C["late"].ewm(span=w, adjust=False, min_periods=w).std()
    check(ind.ewm_std(C["late"], w), late, rtol=1e-8)


def test_returns_log_returns_drawdown():
    for p in (1, 5):
        check(ind.returns(C, p), C / C.shift(p) - 1)
        check(ind.log_returns(C, p), np.log(C / C.shift(p)))
    check(ind.drawdown(C), (C / C.cummax() - 1).where(C.notna()))
    dd = ind.drawdown(C)
    assert ((dd <= 0) | dd.isna()).all().all()


# --------------------------------------------------------------------------- #
# Moyennes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("w", [1, 3, 14])
def test_ema_rma(w):
    check(ind.ema(C, w), ema_ref(C, w))
    check(ind.rma(C, w), rma_ref(C, w))


def test_ema_matches_pandas_default_on_late_listed_column():
    w = 14
    for name in ("A", "late", "flat"):
        s = C[name]
        check(ind.ema(s, w), s.ewm(span=w, adjust=False, min_periods=w).mean())
        check(ind.rma(s, w), s.ewm(alpha=1 / w, adjust=False, min_periods=w).mean())


def test_ema_mid_series_nan_rule():
    s = pd.Series([1.0, 2.0, 3.0, np.nan, np.nan, 4.0, 5.0])
    out = ind.ema(s, 2)
    a = 2.0 / 3.0
    e1 = 1.0
    e2 = (1 - a) * e1 + a * 2
    e3 = (1 - a) * e2 + a * 3
    e4 = (1 - a) * e3 + a * 4  # la barre absente est sautée, l'état conservé
    e5 = (1 - a) * e4 + a * 5
    expected = pd.Series([np.nan, e2, e3, np.nan, np.nan, e4, e5])
    check(out, expected)


@pytest.mark.parametrize("w", [1, 4, 10])
def test_wma_dema_tema_hma(w):
    check(ind.wma(C, w), wma_ref(C, w), atol=1e-9)
    e1 = ema_ref(C, w)
    e2 = ema_ref(e1, w)
    check(ind.dema(C, w), 2 * e1 - e2, atol=1e-9)
    check(ind.tema(C, w), 3 * e1 - 3 * e2 + ema_ref(e2, w), atol=1e-9)
    half, root = max(w // 2, 1), max(int(np.sqrt(w)), 1)
    raw = 2 * wma_ref(C, half) - wma_ref(C, w)
    check(ind.hma(C, w), wma_ref(raw, root), atol=1e-8)


def _kama_ref(s, w, fast, slow):
    x = s.to_numpy()
    out = np.full(len(x), np.nan)
    fs, ss = 2 / (fast + 1), 2 / (slow + 1)
    state = np.nan
    for t in range(len(x)):
        if t < w:
            continue
        win = x[t - w : t + 1]
        if np.isnan(win).any():
            continue
        change = abs(x[t] - x[t - w])
        noise = np.abs(np.diff(win)).sum()
        er = 0.0 if change == 0 else min(change / noise, 1.0)
        sc = (er * (fs - ss) + ss) ** 2
        state = x[t] if np.isnan(state) else state + sc * (x[t] - state)
        out[t] = state
    return pd.Series(out, index=s.index, name=s.name)


def test_kama_and_efficiency_ratio():
    w = 10
    ref = pd.concat({c: _kama_ref(C[c], w, 2, 30) for c in C}, axis=1)
    check(ind.kama(C, w), ref, rtol=1e-9, atol=1e-9)
    change = (C - C.shift(w)).abs()
    noise = rsum(C.diff().abs(), w)
    er = div(change, noise).clip(0, 1).where(change != 0, 0.0).where(change.notna() & noise.notna())
    check(ind.efficiency_ratio(C, w), er, atol=1e-9)


def test_vwma():
    w = 12
    ref = div((C * V).rolling(w).sum(), V.rolling(w).sum())
    check(ind.vwma(C, V, w), ref)


# --------------------------------------------------------------------------- #
# Dispersion et canaux
# --------------------------------------------------------------------------- #


def test_bollinger():
    w, k = 20, 2.0
    mid = C.rolling(w).mean()
    std = std_ref(C, w, ddof=0)
    upper, lower = mid + k * std, mid - k * std
    out = ind.bollinger(C, w, k)
    check(out.mid, mid)
    check(out.upper, upper, atol=1e-8)
    check(out.lower, lower, atol=1e-8)
    check(out.percent_b, ((C - lower) / (upper - lower)).where(~flat(C, w)), rtol=1e-7)
    check(out.bandwidth, (upper - lower) / mid, rtol=1e-7, atol=1e-9)
    assert out.percent_b["flat"][flat(C["flat"], w)].isna().all()


def test_true_range_atr_natr():
    tr = tr_frame(H, L, C)
    check(ind.true_range(H, L, C), tr)
    check(ind.atr(H, L, C, 14), rma_ref(tr, 14))
    check(ind.natr(H, L, C, 14), 100 * rma_ref(tr, 14) / C)


def test_keltner_donchian_ulcer():
    out = ind.keltner(H, L, C, 20, 1.5, 10)
    band = 1.5 * rma_ref(tr_frame(H, L, C), 10)
    check(out.mid, ema_ref(C, 20))
    check(out.upper, ema_ref(C, 20) + band)
    check(out.lower, ema_ref(C, 20) - band)
    don = ind.donchian(H, L, 15)
    check(don.upper, H.rolling(15).max())
    check(don.lower, L.rolling(15).min())
    check(don.mid, (H.rolling(15).max() + L.rolling(15).min()) / 2)
    dd = 100 * (C / C.rolling(14).max() - 1)
    check(ind.ulcer_index(C, 14), np.sqrt((dd**2).rolling(14).mean()), atol=1e-9)


# --------------------------------------------------------------------------- #
# Momentum et oscillateurs
# --------------------------------------------------------------------------- #


def test_roc_momentum():
    check(ind.roc(C, 10), 100 * (C / C.shift(10) - 1))
    check(ind.momentum(C, 10), C - C.shift(10))


def rsi_ref(s, w):
    d = s.diff()
    up = rma_ref(d.clip(lower=0), w)
    down = rma_ref((-d).clip(lower=0), w)
    return 100 * div(up, up + down)


@pytest.mark.parametrize("w", [2, 14])
def test_rsi(w):
    check(ind.rsi(C, w), rsi_ref(C, w))


def stoch_ref(x, lo, hi, w):
    hh, ll = hi.rolling(w).max(), lo.rolling(w).min()
    wide = (hh - ll) > 1e-10 * np.maximum(hh.abs(), ll.abs())
    return (100 * (x - ll) / (hh - ll)).where(wide)


def test_stochastic_williams():
    out = ind.stochastic(H, L, C, 14, 3, 1)
    k = stoch_ref(C, L, H, 14)
    check(out.k, k)
    check(out.d, k.rolling(3).mean())
    slow = ind.stochastic(H, L, C, 14, 3, 3)
    check(slow.k, k.rolling(3).mean())
    check(slow.d, k.rolling(3).mean().rolling(3).mean())
    check(ind.williams_r(H, L, C, 14), k - 100)


def test_stoch_rsi():
    r = rsi_ref(C, 14)
    k = stoch_ref(r, r, r, 14).rolling(3).mean()
    out = ind.stoch_rsi(C, 14, 14, 3, 3)
    check(out.k, k, atol=1e-8)
    check(out.d, k.rolling(3).mean(), atol=1e-8)


def test_macd_ppo():
    line = ema_ref(C, 12) - ema_ref(C, 26)
    sig = ema_ref(line, 9)
    out = ind.macd(C)
    check(out.line, line)
    check(out.signal, sig)
    check(out.hist, line - sig)
    pline = 100 * (ema_ref(C, 12) - ema_ref(C, 26)) / ema_ref(C, 26)
    p = ind.ppo(C)
    check(p.line, pline, atol=1e-9)
    check(p.signal, ema_ref(pline, 9), atol=1e-9)


def test_cci():
    tp = (H + L + C) / 3
    mad = tp.rolling(20).apply(lambda a: np.abs(a - a.mean()).mean(), raw=True)
    ref = ((tp - tp.rolling(20).mean()) / (0.015 * mad)).where(~flat(tp, 20))
    check(ind.cci(H, L, C, 20), ref, rtol=1e-8, atol=1e-8)


def test_adx():
    w = 14
    up, down = H.diff(), -L.diff()
    plus = up.where((up > down) & (up > 0), 0.0).where(up.notna() & down.notna())
    minus = down.where((down > up) & (down > 0), 0.0).where(up.notna() & down.notna())
    atr_ = rma_ref(tr_frame(H, L, C), w)
    pdi = 100 * div(rma_ref(plus, w), atr_)
    mdi = 100 * div(rma_ref(minus, w), atr_)
    dx = 100 * div((pdi - mdi).abs(), pdi + mdi)
    out = ind.adx(H, L, C, w)
    check(out.plus_di, pdi)
    check(out.minus_di, mdi)
    check(out.adx, rma_ref(dx, w), atol=1e-9)
    assert out.adx["A"].first_valid_index() == C.index[2 * w - 1]


def test_aroon():
    w = 25
    since_hi = H.rolling(w + 1).apply(lambda a: np.argmax(a[::-1]), raw=True)
    since_lo = L.rolling(w + 1).apply(lambda a: np.argmin(a[::-1]), raw=True)
    out = ind.aroon(H, L, w)
    check(out.up, 100 * (w - since_hi) / w)
    check(out.down, 100 * (w - since_lo) / w)
    check(out.oscillator, 100 * (since_lo - since_hi) / w)


def test_trix_tsi_cmo():
    e3 = ema_ref(ema_ref(ema_ref(C, 15), 15), 15)
    check(ind.trix(C, 15), 100 * (e3 / e3.shift(1) - 1), atol=1e-9)
    d = C.diff()
    num = ema_ref(ema_ref(d, 25), 13)
    den = ema_ref(ema_ref(d.abs(), 25), 13)
    check(ind.tsi(C, 25, 13), 100 * div(num, den), rtol=1e-8, atol=1e-9)
    up = rsum(d.clip(lower=0), 14)
    down = rsum((-d).clip(lower=0), 14)
    check(ind.cmo(C, 14), 100 * div(up - down, up + down), atol=1e-9)
    assert ind.cmo(C, 14)["flat"][flat(C["flat"], 15)].isna().all()


def test_ultimate_oscillator():
    pc = C.shift(1)
    bp = C - np.minimum(L, pc)
    tr = np.maximum(H, pc) - np.minimum(L, pc)
    avg = [div(rsum(bp, w), rsum(tr, w)) for w in (7, 14, 28)]
    ref = 100 * (4 * avg[0] + 2 * avg[1] + avg[2]) / 7
    check(ind.ultimate_oscillator(H, L, C), ref, atol=1e-9)


# --------------------------------------------------------------------------- #
# Volume
# --------------------------------------------------------------------------- #


def test_obv():
    contrib = np.sign(C.diff()) * V
    ref = contrib.fillna(0).cumsum().where(C.notna() & V.notna())
    check(ind.obv(C, V), ref)
    assert ind.obv(C, V)["late"].iloc[LATE] == 0.0


def test_rolling_vwap_mfi():
    tp = (H + L + C) / 3
    check(ind.rolling_vwap(H, L, C, V, 20), (tp * V).rolling(20).sum() / V.rolling(20).sum())
    d = tp.diff()
    flow = (tp * V).where(d.notna())
    pos = rsum(flow.where(d > 0, 0.0).where(d.notna()), 14)
    neg = rsum(flow.where(d < 0, 0.0).where(d.notna()), 14)
    check(ind.mfi(H, L, C, V, 14), 100 * div(pos, pos + neg), atol=1e-9)


def _mfv(h, lo, c, v):
    mfm = (((c - lo) - (h - c)) / (h - lo)).where(h > lo, 0.0).where(c.notna())
    return mfm * v


def test_cmf_ad_chaikin_force():
    mfv = _mfv(H, L, C, V)
    check(ind.cmf(H, L, C, V, 20), mfv.rolling(20).sum() / V.rolling(20).sum(), atol=1e-9)
    ad = mfv.fillna(0).cumsum().where(mfv.notna())
    check(ind.ad_line(H, L, C, V), ad, atol=1e-9)
    check(ind.chaikin_oscillator(H, L, C, V), ema_ref(ad, 3) - ema_ref(ad, 10), atol=1e-8)
    check(ind.force_index(C, V, 13), ema_ref(C.diff() * V, 13), atol=1e-9)


# --------------------------------------------------------------------------- #
# Volatilité
# --------------------------------------------------------------------------- #


def test_volatility_estimators():
    w = 20
    lr = np.log(C / C.shift(1))
    check(ind.realized_vol(C, w), std_ref(lr, w), atol=1e-12)
    check(ind.realized_vol(C, w, periods_per_year=8760), std_ref(lr, w) * np.sqrt(8760))
    hl = np.log(H / L)
    check(ind.parkinson(H, L, w), np.sqrt((hl**2).rolling(w).mean() / (4 * np.log(2))))
    co = np.log(C / O)
    gk = (0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).rolling(w).mean()
    check(ind.garman_klass(O, H, L, C, w), np.sqrt(gk.where(gk >= 0)), atol=1e-12)
    rs = np.log(H / C) * np.log(H / O) + np.log(L / C) * np.log(L / O)
    check(ind.rogers_satchell(O, H, L, C, w), np.sqrt(rs.rolling(w).mean()), atol=1e-12)
    k = 0.34 / (1.34 + (w + 1) / (w - 1))
    on = var_ref(np.log(O / C.shift(1)), w)
    oc = var_ref(co, w)
    yz = np.sqrt(on + k * oc + (1 - k) * rs.rolling(w).mean())
    check(ind.yang_zhang(O, H, L, C, w), yz, rtol=1e-8, atol=1e-12)


# --------------------------------------------------------------------------- #
# En coupe et signaux
# --------------------------------------------------------------------------- #


def test_cross_sectional():
    x = ind.returns(C)
    rank = x.rank(axis=1)
    count = x.notna().sum(axis=1)
    check(ind.cs_rank(x), rank.sub(1).div(count - 1, axis=0))
    check(ind.cs_demean(x), x.sub(x.mean(axis=1), axis=0))
    z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1, ddof=0), axis=0)
    check(ind.cs_zscore(x), z)
    check(ind.cs_scale(x, 2.0), x.mul(2.0).div(x.abs().sum(axis=1), axis=0))
    assert np.allclose(ind.cs_scale(x).abs().sum(axis=1).iloc[1:], 1.0)
    lo, hi = x.quantile(0.1, axis=1), x.quantile(0.9, axis=1)
    check(ind.cs_winsorize(x, 0.1, 0.9), x.clip(lower=lo, upper=hi, axis=0))


def test_cross_sectional_edge_cases():
    x = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [1.0, np.nan, np.nan], "c": [1.0, 5.0, 3.0]})
    z = ind.cs_zscore(x)
    assert z.iloc[0].isna().all()  # ligne constante
    rank = ind.cs_rank(x)
    assert rank.iloc[0].tolist() == [0.5, 0.5, 0.5]
    assert rank.iloc[2].tolist()[2] == 0.5 and rank.iloc[2].isna().sum() == 2
    assert ind.cs_scale(pd.DataFrame({"a": [0.0], "b": [0.0]})).isna().all().all()


def test_crossover_crossunder_bars_since():
    a = pd.Series([1.0, 2.0, 3.0, 2.0, np.nan, 3.0, 1.0, 3.0])
    b = pd.Series(2.0, index=a.index)
    assert ind.crossover(a, b).tolist() == [False, False, True, False, False, False, False, True]
    assert ind.crossunder(a, b).tolist() == [False, False, False, False, False, False, True, False]
    assert ind.crossover(a, 2.0).equals(ind.crossover(a, b))
    fast, slow = C.rolling(5).mean(), C.rolling(20).mean()
    ref = (fast > slow) & (fast.shift(1) <= slow.shift(1))
    pd.testing.assert_frame_equal(ind.crossover(fast, slow), ref)
    ref_under = (fast < slow) & (fast.shift(1) >= slow.shift(1))
    pd.testing.assert_frame_equal(ind.crossunder(fast, slow), ref_under)
    cond = pd.Series([False, True, False, False, True, True, False])
    expected = pd.Series([np.nan, 0, 1, 2, 0, 0, 1], dtype=float)
    check(ind.bars_since(cond), expected)


# --------------------------------------------------------------------------- #
# Causalité, API et validation, sur tout le registre
# --------------------------------------------------------------------------- #


def _sources(panel):
    c = panel["close"]
    return {
        "x": c,
        "price": c,
        "open_": panel["open"],
        "high": panel["high"],
        "low": panel["low"],
        "close": c,
        "volume": panel["volume"],
        "y": np.log(c).diff().rolling(3).sum(),
        "a": c,
        "b": c.rolling(10).mean(),
        "condition": c > c.rolling(10).mean(),
    }


REQUIRED = {"window": 10, "q": 0.3}


def _call(func, panel, **overrides):
    sources = _sources(panel)
    kwargs = {}
    for name, param in inspect.signature(func).parameters.items():
        if name in overrides:
            kwargs[name] = overrides[name]
        elif param.default is inspect.Parameter.empty:
            kwargs[name] = sources[name] if name in sources else REQUIRED[name]
    return func(**kwargs)


def _outputs(result):
    return list(result) if isinstance(result, tuple) else [result]


def _sliced(panel, start, stop):
    return {k: v.iloc[start:stop] for k, v in panel.items()}


def _series_panel(panel, column):
    return {k: v[column] for k, v in panel.items()}


NAMES = sorted(ind.INDICATORS)


def test_registry_and_all():
    assert len(NAMES) >= 70
    assert set(NAMES) <= set(ind.__all__)
    for name in ind.__all__:
        assert hasattr(ind, name)


@pytest.mark.parametrize("name", NAMES)
def test_causality(name):
    func = ind.INDICATORS[name]
    full = _outputs(_call(func, P))
    for k in (1, 25, LATE + 7, 201, 333, N_BARS - 1):
        part = _outputs(_call(func, _sliced(P, 0, k)))
        for f, p in zip(full, part, strict=True):
            np.testing.assert_array_equal(
                f.iloc[:k].to_numpy(), p.to_numpy(), err_msg=f"{name} : k={k}"
            )


@pytest.mark.parametrize("name", NAMES)
def test_shapes_and_series(name):
    func = ind.INDICATORS[name]
    for out in _outputs(_call(func, P)):
        assert isinstance(out, pd.DataFrame)
        pd.testing.assert_index_equal(out.index, C.index)
        pd.testing.assert_index_equal(out.columns, C.columns)
    frame_out = _outputs(_call(func, P))
    for col in ("A", "late"):
        series_out = _outputs(_call(func, _series_panel(P, col)))
        for s, f in zip(series_out, frame_out, strict=True):
            assert isinstance(s, pd.Series)
            pd.testing.assert_index_equal(s.index, C.index)
            if name not in {"cs_rank", "cs_zscore", "cs_demean", "cs_scale", "cs_winsorize"}:
                np.testing.assert_array_equal(s.to_numpy(), f[col].to_numpy())


@pytest.mark.parametrize(
    "name", [n for n in NAMES if "window" in inspect.signature(ind.INDICATORS[n]).parameters]
)
def test_window_longer_than_series_is_all_nan(name):
    func = ind.INDICATORS[name]
    short = _sliced(P, 100, 130)
    for out in _outputs(_call(func, short, window=31)):
        assert out.isna().all().all(), name


@pytest.mark.parametrize(
    "name", [n for n in NAMES if "window" in inspect.signature(ind.INDICATORS[n]).parameters]
)
@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "10"])
def test_invalid_window_raises(name, bad):
    with pytest.raises(ValueError):
        _call(ind.INDICATORS[name], P, window=bad)


def test_other_invalid_arguments():
    with pytest.raises(ValueError):
        ind.rolling_quantile(C, 10, 1.5)
    with pytest.raises(ValueError):
        ind.macd(C, fast=26, slow=12)
    with pytest.raises(ValueError):
        ind.rolling_skew(C, 2)
    with pytest.raises(ValueError):
        ind.rolling_kurt(C, 3)
    with pytest.raises(ValueError):
        ind.rolling_std(C, 10, ddof=-1)
    with pytest.raises(ValueError):
        ind.cs_winsorize(C, 0.9, 0.1)
    with pytest.raises(ValueError):
        ind.realized_vol(C, 10, periods_per_year=0)
    with pytest.raises(ValueError):
        ind.atr(H.iloc[:-1], L, C)  # entrées non alignées
    with pytest.raises(ValueError):
        ind.atr(H["A"], L, C)  # Series et DataFrame mélangées
    with pytest.raises(TypeError):
        ind.sma(C.to_numpy(), 10)


def test_does_not_modify_inputs():
    before = {k: v.copy() for k, v in P.items()}
    for name in NAMES:
        _call(ind.INDICATORS[name], P)
    for k, v in P.items():
        pd.testing.assert_frame_equal(v, before[k])
