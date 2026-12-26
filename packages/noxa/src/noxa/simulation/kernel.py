"""Noyau de simulation compilé (numba), sans dépendance à vectorbt.

Deux simulateurs, qui suivent les mêmes règles comptables que vectorbt (remplissage
partiel faute de cash, frais proportionnels et fixes, glissement défavorable,
tolérances d'arrondi, rejet des ordres de moins de 1e-8 unité) afin que les deux moteurs soient interchangeables et que
`tests/simulation/test_kernel.py` puisse les comparer ordre par ordre :

- `simulate_signals` : un compte par actif, signaux d'entrée et de sortie, toute la
  trésorerie engagée à chaque entrée (équivalent de `Portfolio.from_signals`).
- `simulate_targets` : un seul compte partagé, poids cibles en fraction du capital,
  ventes exécutées avant les achats (équivalent de `Portfolio.from_orders` en
  `targetpercent`, `cash_sharing=True`, `call_seq="auto"`).

Les sorties sont des tableaux bruts : position et flux de trésorerie cumulés par
barre et par actif, plus la liste des ordres exécutés. `exit_trades` en déduit les
trades. Aucune de ces fonctions ne décale un signal : le délai d'exécution est
appliqué par `engine.simulate` avant l'appel.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..threads import column_kernel

_REL_TOL = 1e-9
_ABS_TOL = 1e-12
# quantité minimale d'un ordre : en dessous, il est rejeté (défaut de vectorbt)
MIN_SIZE = 1e-8

BUY = 0
SELL = 1
LONG = 0
SHORT = 1
CLOSED = 1
OPEN = 0


@njit(cache=True, inline="always")
def _is_close(a, b):  # pragma: no cover - numba
    if np.isnan(a) or np.isnan(b) or np.isinf(a) or np.isinf(b):
        return False
    if a == b:
        return True
    return abs(a - b) <= max(_REL_TOL * max(abs(a), abs(b)), _ABS_TOL)


@njit(cache=True, inline="always")
def _add(a, b):  # pragma: no cover - numba
    """Addition qui renvoie exactement 0 quand les deux termes s'annulent à l'arrondi près."""
    if np.sign(a) != np.sign(b):
        if _is_close(abs(a), abs(b)):
            return 0.0
    elif _is_close(a + b, 0.0):
        return 0.0
    return a + b


@njit(cache=True, inline="always")
def _snap(x):  # pragma: no cover - numba
    return 0.0 if _is_close(x, 0.0) else x


@njit(cache=True, inline="always")
def _too_small(size):  # pragma: no cover - numba
    """Vrai pour une quantité nettement sous `MIN_SIZE` : l'ordre est rejeté."""
    return size < MIN_SIZE and not _is_close(size, MIN_SIZE)


@njit(cache=True, nogil=True)
def _buy(
    cash, position, debt, free_cash, size, price, fees, fixed_fees, slippage, short_only
):  # pragma: no cover - numba
    """Achat (ouverture longue ou rachat d'un short), limité par la trésorerie.

    Renvoie `(exécuté, cash, position, dette, cash_libre, quantité, prix, frais)`.
    `size` peut être infini : toute la trésorerie est alors engagée.
    """
    adj_price = price * (1.0 + slippage)
    cash_limit = cash
    if short_only:
        if position == 0.0:
            return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0
        adj_size = min(-position, size)
    else:
        if cash_limit == 0.0:
            return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0
        adj_size = size
    if adj_size == 0.0:
        return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0

    req_cash = adj_size * adj_price
    req_fees = req_cash * fees + fixed_fees
    total_req_cash = req_cash + req_fees
    if _is_close(total_req_cash, cash_limit) or total_req_cash < cash_limit:
        final_size = adj_size
        fees_paid = req_fees
        final_req_cash = total_req_cash
    else:
        max_req_cash = _add(cash_limit, -fixed_fees) / (1.0 + fees)
        if max_req_cash <= 0.0:
            return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0
        final_size = max_req_cash / adj_price
        fees_paid = cash_limit - max_req_cash
        final_req_cash = cash_limit
    if _is_close(adj_size, 0.0) or _too_small(final_size):
        return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0

    new_cash = _add(cash, -final_req_cash)
    new_position = _add(position, final_size)
    if position < 0.0:
        short_size = final_size if new_position < 0.0 else abs(position)
        debt_diff = short_size * (debt / abs(position))
        new_debt = _add(debt, -debt_diff)
        new_free_cash = _add(free_cash + 2.0 * debt_diff, -final_req_cash)
    else:
        new_debt = debt
        new_free_cash = _add(free_cash, -final_req_cash)
    return True, new_cash, new_position, new_debt, new_free_cash, final_size, adj_price, fees_paid


@njit(cache=True, nogil=True)
def _sell(
    cash, position, debt, free_cash, size, price, fees, fixed_fees, slippage, long_only, all_in
):  # pragma: no cover - numba
    """Vente (clôture longue ou ouverture short).

    `all_in` : vend la position longue et ouvre un short avec tout le cash libre.
    """
    adj_price = price * (1.0 - slippage)
    if long_only:
        if position == 0.0:
            return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0
        size_limit = min(position, size)
    elif all_in:
        long_size = max(position, 0.0)
        total_free_cash = _add(free_cash, long_size * adj_price * (1.0 - fees))
        if total_free_cash <= 0.0:
            if position <= 0.0:
                return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0
            size_limit = long_size
        else:
            max_short = _add(total_free_cash, -fixed_fees) / (adj_price * (1.0 + fees))
            size_limit = _add(long_size, max_short)
            if size_limit <= 0.0:
                return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0
    else:
        size_limit = size
    if _is_close(size_limit, 0.0) or _too_small(size_limit):
        return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0

    acq_cash = size_limit * adj_price
    fees_paid = acq_cash * fees + fixed_fees
    final_acq_cash = _add(acq_cash, -fees_paid)
    if final_acq_cash < 0.0:
        return False, cash, position, debt, free_cash, 0.0, 0.0, 0.0

    new_cash = cash + final_acq_cash
    new_position = _add(position, -size_limit)
    if new_position < 0.0:
        short_size = size_limit if position < 0.0 else abs(new_position)
        short_value = short_size * adj_price
        new_debt = debt + short_value
        new_free_cash = _add(free_cash, _add(final_acq_cash, -2.0 * short_value))
    else:
        new_debt = debt
        new_free_cash = free_cash + final_acq_cash
    return True, new_cash, new_position, new_debt, new_free_cash, size_limit, adj_price, fees_paid


@njit(cache=True, inline="always")
def _valid_price(p):  # pragma: no cover - numba
    return np.isfinite(p) and p > 0.0


@njit(cache=True, nogil=True)
def fill_prices(prices):  # pragma: no cover - numba
    """Comble les trous par colonne : dernière valeur connue, sinon première à venir."""
    n_bars, n_cols = prices.shape
    out = np.empty((n_cols, n_bars)).T
    for col in range(n_cols):
        last = np.nan
        first = -1
        for i in range(n_bars):
            v = prices[i, col]
            if not np.isnan(v):
                last = v
                if first < 0:
                    first = i
            out[i, col] = last
        if first > 0:
            for i in range(first):
                out[i, col] = prices[first, col]
    return out


@column_kernel
def rolling_zscore(values, window):  # pragma: no cover - numba
    """Z-score glissant par colonne : (x - moyenne) / écart-type de population.

    NaN tant que la fenêtre n'est pas pleine, si elle contient une valeur absente ou
    infinie, ou si elle est constante. La moyenne et la somme des carrés des écarts
    sont mises à jour d'une barre à l'autre, puis recalculées exactement à intervalles
    réguliers et dès que la dispersion s'effondre : l'erreur d'arrondi accumulée reste
    ainsi négligeable devant l'écart-type courant.
    """
    n_bars, n_cols = values.shape
    out = np.full((n_cols, n_bars), np.nan).T
    if window < 1 or n_bars < window:
        return out
    refresh = max(512, 4 * window)
    for col in prange(n_cols):
        last_gap = -1
        same = 0
        valid = False
        mean = 0.0
        ssd = 0.0
        peak = 0.0
        since = 0
        for i in range(n_bars):
            x = values[i, col]
            if not np.isfinite(x):
                last_gap = i
                same = 0
                valid = False
                continue
            same = same + 1 if i > 0 and x == values[i - 1, col] else 1
            if i - last_gap < window:
                valid = False
                continue
            if since >= refresh:
                valid = False
            if valid:
                old = values[i - window, col]
                delta = x - old
                new_mean = mean + delta / window
                ssd += delta * (x - new_mean + old - mean)
                mean = new_mean
                since += 1
                peak = max(peak, ssd)
                if ssd < 1e-3 * peak:
                    valid = False
            if not valid:
                mean = 0.0
                for k in range(i - window + 1, i + 1):
                    mean += values[k, col]
                mean /= window
                ssd = 0.0
                for k in range(i - window + 1, i + 1):
                    d = values[k, col] - mean
                    ssd += d * d
                valid = True
                since = 0
                peak = ssd
            if same < window and ssd > 0.0:
                out[i, col] = (x - mean) / np.sqrt(ssd / window)
    return out


@column_kernel
def mean_returns(close, filled):  # pragma: no cover - numba
    """Moyenne par barre des rendements close à close des actifs cotés (0 s'il n'y en a aucun).

    `filled` est `fill_prices(close)`. Un actif compte de sa première à sa dernière
    clôture connue. Sur une barre sans cotation entre les deux, il est tenu à son dernier
    prix (rendement nul) et tout le mouvement du trou est compté à la barre de reprise :
    c'est la valorisation que le moteur applique aux positions.
    """
    n_bars, n_cols = close.shape
    first = np.empty(n_cols, dtype=np.int64)
    last = np.empty(n_cols, dtype=np.int64)
    for col in range(n_cols):
        start = 0
        while start < n_bars and np.isnan(close[start, col]):
            start += 1
        stop = n_bars - 1
        while stop >= 0 and np.isnan(close[stop, col]):
            stop -= 1
        first[col] = start
        last[col] = stop
    out = np.zeros(n_bars)
    for i in prange(1, n_bars):
        total = 0.0
        count = 0
        for col in range(n_cols):
            if first[col] < i <= last[col]:
                total += filled[i, col] / filled[i - 1, col] - 1.0
                count += 1
        if count:
            out[i] = total / count
    return out


# --------------------------------------------------------------------------- #
# Comptes indépendants pilotés par des signaux
# --------------------------------------------------------------------------- #


@njit(cache=True, inline="always")
def _signal_step(
    le, lx, se, sx, p, cash, pos, debt, free_cash, fees, fixed_fees, slippage
):  # pragma: no cover - numba
    """Applique les signaux d'une barre à un compte ; renvoie l'état et l'ordre exécuté.

    Une entrée et une sortie du même côté s'annulent, comme deux entrées de sens
    opposé ; une entrée opposée à la position la retourne.
    """
    done = False
    side = BUY
    size = 0.0
    fill = 0.0
    paid = 0.0
    if le or se:
        if le and lx:
            le = False
            lx = False
        if se and sx:
            se = False
            sx = False
        if le and se:
            le = False
            se = False
    if not _valid_price(p):
        return done, cash, pos, debt, free_cash, size, fill, paid, side
    cash = _snap(cash)
    pos = _snap(pos)
    debt = _snap(debt)
    free_cash = _snap(free_cash)
    if pos > 0.0:
        if se:
            done, cash, pos, debt, free_cash, size, fill, paid = _sell(
                cash, pos, debt, free_cash, np.inf, p, fees, fixed_fees, slippage, False, True
            )
            side = SELL
        elif lx:
            done, cash, pos, debt, free_cash, size, fill, paid = _sell(
                cash, pos, debt, free_cash, pos, p, fees, fixed_fees, slippage, True, False
            )
            side = SELL
    elif pos < 0.0:
        if le:
            done, cash, pos, debt, free_cash, size, fill, paid = _buy(
                cash, pos, debt, free_cash, np.inf, p, fees, fixed_fees, slippage, False
            )
        elif sx:
            done, cash, pos, debt, free_cash, size, fill, paid = _buy(
                cash, pos, debt, free_cash, -pos, p, fees, fixed_fees, slippage, True
            )
    elif le:
        done, cash, pos, debt, free_cash, size, fill, paid = _buy(
            cash, pos, debt, free_cash, np.inf, p, fees, fixed_fees, slippage, False
        )
    elif se:
        done, cash, pos, debt, free_cash, size, fill, paid = _sell(
            cash, pos, debt, free_cash, np.inf, p, fees, fixed_fees, slippage, False, True
        )
        side = SELL
    return done, cash, pos, debt, free_cash, size, fill, paid, side


@njit(cache=True, inline="always")
def _stop_price(pos, entry, sl_stop, tp_stop, open_, high, low, close):  # pragma: no cover - numba
    """Prix auquel un stop est touché sur la barre, NaN s'il ne l'est pas.

    `entry` est la clôture de la barre d'entrée. Le stop-loss est testé avant le
    take-profit ; un niveau déjà franchi à l'ouverture est exécuté à l'ouverture,
    sinon au niveau lui-même s'il est dans [bas, haut]. Une ouverture absente vaut la
    clôture, un extrême absent le plus proche de l'ouverture et de la clôture.
    """
    if np.isnan(open_):
        open_ = close
    if np.isnan(low):
        low = min(open_, close)
    if np.isnan(high):
        high = max(open_, close)
    hit = np.nan
    if not np.isnan(sl_stop):
        if pos > 0.0:
            level = entry * (1.0 - sl_stop)
            if open_ <= level:
                hit = open_
            elif low <= level <= high:
                hit = level
        else:
            level = entry * (1.0 + sl_stop)
            if level <= open_:
                hit = open_
            elif low <= level <= high:
                hit = level
    if np.isnan(hit) and not np.isnan(tp_stop):
        if pos > 0.0:
            level = entry * (1.0 + tp_stop)
            if level <= open_:
                hit = open_
            elif low <= level <= high:
                hit = level
        else:
            level = entry * (1.0 - tp_stop)
            if open_ <= level:
                hit = open_
            elif low <= level <= high:
                hit = level
    return hit


@njit(cache=True, inline="always")
def _stop_entry(before, pos, entry, close):  # pragma: no cover - numba
    """Prix de référence des stops après un ordre exécuté : la clôture de la barre d'entrée."""
    if pos == 0.0:
        return np.nan
    if before == 0.0 or (pos > 0.0) != (before > 0.0):
        return close
    return entry


@column_kernel
def simulate_signals(  # pragma: no cover - numba
    price,
    long_entries,
    long_exits,
    short_entries,
    short_exits,
    has_shorts,
    delay,
    start,
    init_cash,
    fees,
    fixed_fees,
    slippage,
    open_,
    high,
    low,
    close,
    sl_stop,
    tp_stop,
):
    """Un compte de `init_cash` par colonne ; entrée = tout le cash, sortie = toute la position.

    Le signal de la barre `t` est exécuté à la barre `t + delay`, au prix `price` ; les
    signaux antérieurs à la barre `start` sont ignorés (warm-up d'un walk-forward).
    `short_entries` et `short_exits` ne sont lus que si `has_shorts`.

    `sl_stop` et `tp_stop` sont des fractions de la clôture de la barre d'entrée, NaN
    pour aucun stop ; `open_`, `high`, `low` et `close` (bruts, avec leurs trous) ne
    sont lus que si l'un des deux est défini. Un stop est testé à chaque barre qui suit
    l'entrée, sans délai ; il ferme la position à son niveau, sans glissement, et les
    signaux de cette barre sont ignorés.

    Renvoie `(position, cash_cumulé, nombre d'ordres par colonne, idx, quantité, prix,
    frais, sens)` ; les cinq derniers tableaux ont la forme (barres, colonnes) tronquée
    au plus grand nombre d'ordres, lus colonne par colonne.
    """
    n_bars, n_cols = price.shape
    use_stops = not (np.isnan(sl_stop) and np.isnan(tp_stop))
    position = np.empty((n_cols, n_bars)).T
    cash_cum = np.empty((n_cols, n_bars)).T
    capacity = np.zeros(n_cols, dtype=np.int64)
    for col in prange(n_cols):
        count = 0
        for i in range(start, n_bars):
            signal = long_entries[i, col] or long_exits[i, col]
            if has_shorts and not signal:
                signal = short_entries[i, col] or short_exits[i, col]
            if signal:
                count += 1
        capacity[col] = count
    width = max(1, capacity.max()) if n_cols else 1
    if use_stops:
        # chaque ordre de stop ferme une position ouverte par un signal
        width = min(2 * width, max(1, n_bars))
    o_idx = np.empty((n_cols, width), dtype=np.int64).T
    o_size = np.empty((n_cols, width)).T
    o_price = np.empty((n_cols, width)).T
    o_fees = np.empty((n_cols, width)).T
    o_side = np.empty((n_cols, width), dtype=np.int8).T
    n_orders = np.zeros(n_cols, dtype=np.int64)

    for col in prange(n_cols):
        cash = init_cash
        free_cash = init_cash
        pos = 0.0
        debt = 0.0
        entry = np.nan
        k = 0
        for i in range(n_bars):
            done = False
            stopped = False
            before = pos
            size = 0.0
            fill = 0.0
            paid = 0.0
            side = BUY
            if use_stops and pos != 0.0:
                hit = _stop_price(
                    pos,
                    entry,
                    sl_stop,
                    tp_stop,
                    open_[i, col],
                    high[i, col],
                    low[i, col],
                    close[i, col],
                )
                if not np.isnan(hit):
                    stopped = True
                    done, cash, pos, debt, free_cash, size, fill, paid, side = _signal_step(
                        False,
                        before > 0.0,
                        False,
                        before < 0.0,
                        hit,
                        cash,
                        pos,
                        debt,
                        free_cash,
                        fees,
                        fixed_fees,
                        0.0,
                    )
            j = i - delay
            if not stopped and j >= start:
                le = long_entries[j, col]
                lx = long_exits[j, col]
                se = has_shorts and short_entries[j, col]
                sx = has_shorts and short_exits[j, col]
                if le or lx or se or sx:
                    done, cash, pos, debt, free_cash, size, fill, paid, side = _signal_step(
                        le,
                        lx,
                        se,
                        sx,
                        price[i, col],
                        cash,
                        pos,
                        debt,
                        free_cash,
                        fees,
                        fixed_fees,
                        slippage,
                    )
            if done:
                o_idx[k, col] = i
                o_size[k, col] = size
                o_price[k, col] = fill
                o_fees[k, col] = paid
                o_side[k, col] = side
                k += 1
                if use_stops:
                    entry = _stop_entry(before, pos, entry, close[i, col])
            position[i, col] = pos
            cash_cum[i, col] = cash - init_cash
        n_orders[col] = k
    return position, cash_cum, n_orders, o_idx, o_size, o_price, o_fees, o_side


@column_kernel
def simulate_signals_equity(  # pragma: no cover - numba
    price,
    valuation,
    long_entries,
    long_exits,
    short_entries,
    short_exits,
    has_shorts,
    delay,
    start,
    init_cash,
    fees,
    fixed_fees,
    slippage,
    open_,
    high,
    low,
    close,
    sl_stop,
    tp_stop,
):
    """Capital total par barre de `simulate_signals`, sans conserver positions ni ordres.

    Voie légère des balayages : mêmes ordres, mais seule la somme des comptes sort.
    `valuation` est la matrice des clôtures sans trou qui valorise les positions.
    """
    n_bars, n_cols = price.shape
    use_stops = not (np.isnan(sl_stop) and np.isnan(tp_stop))
    value = np.empty((n_cols, n_bars)).T
    for col in prange(n_cols):
        cash = init_cash
        free_cash = init_cash
        pos = 0.0
        debt = 0.0
        entry = np.nan
        for i in range(n_bars):
            done = False
            stopped = False
            before = pos
            if use_stops and pos != 0.0:
                hit = _stop_price(
                    pos,
                    entry,
                    sl_stop,
                    tp_stop,
                    open_[i, col],
                    high[i, col],
                    low[i, col],
                    close[i, col],
                )
                if not np.isnan(hit):
                    stopped = True
                    done, cash, pos, debt, free_cash, _, _, _, _ = _signal_step(
                        False,
                        before > 0.0,
                        False,
                        before < 0.0,
                        hit,
                        cash,
                        pos,
                        debt,
                        free_cash,
                        fees,
                        fixed_fees,
                        0.0,
                    )
            j = i - delay
            if not stopped and j >= start:
                le = long_entries[j, col]
                lx = long_exits[j, col]
                se = has_shorts and short_entries[j, col]
                sx = has_shorts and short_exits[j, col]
                if le or lx or se or sx:
                    done, cash, pos, debt, free_cash, _, _, _, _ = _signal_step(
                        le,
                        lx,
                        se,
                        sx,
                        price[i, col],
                        cash,
                        pos,
                        debt,
                        free_cash,
                        fees,
                        fixed_fees,
                        slippage,
                    )
            if done and use_stops:
                entry = _stop_entry(before, pos, entry, close[i, col])
            value[i, col] = cash + pos * valuation[i, col] if pos != 0.0 else cash
    equity = np.empty(n_bars)
    for i in prange(n_bars):
        total = 0.0
        for col in range(n_cols):
            total += value[i, col]
        equity[i] = total
    return equity


@column_kernel
def curves(position, cash_cum, close, init_cash, shared):  # pragma: no cover - numba
    """Capital total et valeur absolue des positions, par barre."""
    n_bars, n_cols = position.shape
    equity = np.empty(n_bars)
    gross = np.empty(n_bars)
    base = init_cash if shared else init_cash * n_cols
    for i in prange(n_bars):
        total = 0.0
        exposure = 0.0
        for col in range(n_cols):
            pos = position[i, col]
            total += cash_cum[i, col]
            if pos != 0.0:
                held = pos * close[i, col]
                total += held
                exposure += abs(held)
        equity[i] = base + total
        gross[i] = exposure
    return equity, gross


@column_kernel
def account_returns(position, cash_cum, close, init_cash):  # pragma: no cover - numba
    """Rendement par barre de chaque compte indépendant, le capital initial servant de base."""
    n_bars, n_cols = position.shape
    out = np.empty((n_cols, n_bars)).T
    for col in prange(n_cols):
        previous = init_cash
        for i in range(n_bars):
            pos = position[i, col]
            value = init_cash + cash_cum[i, col]
            if pos != 0.0:
                value += pos * close[i, col]
            if previous == 0.0:
                # compte à zéro : rendement nul s'il y reste, infini sinon
                out[i, col] = 0.0 if value == 0.0 else np.sign(value) * np.inf
            else:
                r = (value - previous) / previous
                out[i, col] = -r if previous < 0.0 else r
            previous = value
    return out


@column_kernel
def contribution_returns(position, cash_cum, close, equity, init_cash):  # pragma: no cover - numba
    """Contribution de chaque actif au rendement du compte partagé."""
    n_bars, n_cols = position.shape
    out = np.empty((n_cols, n_bars)).T
    for col in prange(n_cols):
        previous = 0.0
        for i in range(n_bars):
            pos = position[i, col]
            pnl = cash_cum[i, col]
            if pos != 0.0:
                pnl += pos * close[i, col]
            base = init_cash if i == 0 else equity[i - 1]
            out[i, col] = (pnl - previous) / base
            previous = pnl
    return out


@njit(cache=True, nogil=True)
def flatten_orders(n_orders, o_idx, o_size, o_price, o_fees, o_side):  # pragma: no cover - numba
    """Met à plat les ordres par colonne en listes (colonne, barre, quantité, prix, frais, sens)."""
    total = n_orders.sum()
    col = np.empty(total, dtype=np.int64)
    idx = np.empty(total, dtype=np.int64)
    size = np.empty(total)
    price = np.empty(total)
    fees = np.empty(total)
    side = np.empty(total, dtype=np.int8)
    j = 0
    for c in range(n_orders.shape[0]):
        for k in range(n_orders[c]):
            col[j] = c
            idx[j] = o_idx[k, c]
            size[j] = o_size[k, c]
            price[j] = o_price[k, c]
            fees[j] = o_fees[k, c]
            side[j] = o_side[k, c]
            j += 1
    return col, idx, size, price, fees, side


# --------------------------------------------------------------------------- #
# Compte partagé piloté par des poids cibles
# --------------------------------------------------------------------------- #


@njit(cache=True, nogil=True)
def _stable_sort(keys, items, n, key_buffer, item_buffer):  # pragma: no cover - numba
    """Trie `items[:n]` par `keys[:n]` croissant, en gardant l'ordre initial des égalités.

    Insertion par blocs de 16, puis fusions successives dans les tampons fournis :
    aucun coût quadratique sur un univers large, aucune allocation par barre.
    """
    run = 32
    for start in range(0, n, run):
        stop = min(start + run, n)
        for j in range(start + 1, stop):
            key = keys[j]
            item = items[j]
            m = j - 1
            while m >= start and keys[m] > key:
                keys[m + 1] = keys[m]
                items[m + 1] = items[m]
                m -= 1
            keys[m + 1] = key
            items[m + 1] = item
    while run < n:
        for start in range(0, n, 2 * run):
            middle = min(start + run, n)
            stop = min(start + 2 * run, n)
            if middle >= stop or keys[middle - 1] <= keys[middle]:
                continue  # déjà dans l'ordre
            left = start
            right = middle
            for dest in range(start, stop):
                # à égalité, l'élément de gauche passe d'abord : le tri reste stable
                if left < middle and (right >= stop or keys[left] <= keys[right]):
                    key_buffer[dest] = keys[left]
                    item_buffer[dest] = items[left]
                    left += 1
                else:
                    key_buffer[dest] = keys[right]
                    item_buffer[dest] = items[right]
                    right += 1
            for dest in range(start, stop):
                keys[dest] = key_buffer[dest]
                items[dest] = item_buffer[dest]
        run *= 2


@column_kernel
def target_orders(target, scale, price, close, delay, start, tolerance):  # pragma: no cover - numba
    """Consignes à exécuter barre par barre (NaN = aucun ordre) à partir des poids visés.

    Le poids `target[t] * scale` est exécutable à la barre `t + delay` ; avant la barre
    `start` la consigne est d'être à plat. Une consigne n'est émise que si elle diffère
    de la précédente, ou, avec `tolerance`, si elle s'écarte de plus de `tolerance` de la
    dernière consigne émise (un retour à zéro est toujours émis). Aucun ordre n'est
    possible sur une barre sans prix d'exécution ou sans clôture.
    """
    n_bars, n_cols = target.shape
    out = np.full((n_cols, n_bars), np.nan).T
    for col in prange(n_cols):
        last = 0.0
        for i in range(delay, n_bars):
            j = i - delay
            wanted = target[j, col] * scale if j >= start else 0.0
            if np.isnan(wanted):
                continue
            if tolerance <= 0.0:
                emit = wanted != last
                last = wanted
            else:
                emit = abs(wanted - last) > tolerance or (wanted == 0.0 and last != 0.0)
                if emit:
                    last = wanted
            if emit and not np.isnan(price[i, col]) and not np.isnan(close[i, col]):
                out[i, col] = wanted
    return out


@njit(cache=True, nogil=True)
def simulate_targets(
    price, target, init_cash, fees, fixed_fees, slippage
):  # pragma: no cover - numba
    """Un seul compte ; `target[t, a]` est le poids visé (NaN = aucun ordre).

    À chaque barre, le capital est évalué au prix d'exécution (dernier prix connu
    pour un actif sans cotation), puis les ventes sont passées avant les achats pour
    les financer. Si le cash ne suffit pas à tous les achats, ils sont servis du plus
    petit au plus gros et le dernier est exécuté partiellement.

    Renvoie `(position, cash_cumulé par actif, colonne, barre, quantité, prix, frais, sens)`,
    ordres triés par colonne puis par barre.
    """
    n_bars, n_cols = price.shape
    position = np.zeros((n_cols, n_bars)).T
    cash_cum = np.zeros((n_cols, n_bars)).T
    capacity = 0
    for i in range(n_bars):
        for col in range(n_cols):
            if not np.isnan(target[i, col]):
                capacity += 1
    r_col = np.empty(capacity, dtype=np.int64)
    r_idx = np.empty(capacity, dtype=np.int64)
    r_size = np.empty(capacity)
    r_price = np.empty(capacity)
    r_fees = np.empty(capacity)
    r_side = np.empty(capacity, dtype=np.int8)
    n = 0

    pos = np.zeros(n_cols)
    debt = np.zeros(n_cols)
    flow = np.zeros(n_cols)
    last_val = np.full(n_cols, np.nan)
    order_value = np.empty(n_cols)
    sequence = np.empty(n_cols, dtype=np.int64)
    key_buffer = np.empty(n_cols)
    item_buffer = np.empty(n_cols, dtype=np.int64)
    cash = init_cash
    free_cash = init_cash

    for i in range(n_bars):
        n_active = 0
        for col in range(n_cols):
            p = price[i, col]
            if not np.isnan(p):
                last_val[col] = p
            if not np.isnan(target[i, col]):
                sequence[n_active] = col
                n_active += 1
        if n_active:
            value = cash
            for col in range(n_cols):
                if pos[col] != 0.0:
                    value += pos[col] * last_val[col]
            # Les ventes passent d'abord, dans l'ordre des colonnes : aucune ne dépend du
            # cash disponible, leur ordre ne change donc pas ce qui est exécuté. Les achats
            # suivent ; ils ne sont triés, du plus petit au plus gros comme le fait
            # vectorbt, que si le cash peut manquer : c'est le seul cas où l'ordre décide
            # de qui est servi.
            n_sell = 0
            n_buy = 0
            for k in range(n_active):
                col = sequence[k]
                wanted = target[i, col] * value - pos[col] * last_val[col]
                if np.isnan(wanted):
                    continue
                if wanted > 0.0:
                    order_value[n_buy] = wanted
                    item_buffer[n_buy] = col
                    n_buy += 1
                else:
                    sequence[n_sell] = col
                    n_sell += 1
            for k in range(n_buy):
                sequence[n_sell + k] = item_buffer[k]
            if np.isnan(value) or value <= 0.0:
                n_sell = 0
                n_buy = 0

            for k in range(n_sell + n_buy):
                if k == n_sell and n_buy > 1:
                    required = 0.0
                    for b in range(n_sell, n_sell + n_buy):
                        col = sequence[b]
                        p = price[i, col]
                        if _valid_price(p) and last_val[col] > 0.0:
                            size = target[i, col] * value / last_val[col] - _snap(pos[col])
                            if size > 0.0:
                                required += size * p * (1.0 + slippage) * (1.0 + fees) + fixed_fees
                    if not required <= cash * (1.0 - _REL_TOL):
                        _stable_sort(
                            order_value,
                            sequence[n_sell : n_sell + n_buy],
                            n_buy,
                            key_buffer,
                            item_buffer,
                        )
                col = sequence[k]
                weight = target[i, col]
                p = price[i, col]
                if not _valid_price(p):
                    continue
                val_price = last_val[col]
                if val_price <= 0.0:
                    continue
                cash = _snap(cash)
                free_cash = _snap(free_cash)
                position_now = _snap(pos[col])
                debt_now = _snap(debt[col])
                size = weight * value / val_price - position_now
                cash_before = cash
                if size > 0.0:
                    done, cash, position_now, debt_now, free_cash, filled, fill, paid = _buy(
                        cash,
                        position_now,
                        debt_now,
                        free_cash,
                        size,
                        p,
                        fees,
                        fixed_fees,
                        slippage,
                        False,
                    )
                    side = BUY
                else:
                    done, cash, position_now, debt_now, free_cash, filled, fill, paid = _sell(
                        cash,
                        position_now,
                        debt_now,
                        free_cash,
                        -size,
                        p,
                        fees,
                        fixed_fees,
                        slippage,
                        False,
                        False,
                    )
                    side = SELL
                if done:
                    pos[col] = position_now
                    debt[col] = debt_now
                    flow[col] += cash - cash_before
                    r_col[n] = col
                    r_idx[n] = i
                    r_size[n] = filled
                    r_price[n] = fill
                    r_fees[n] = paid
                    r_side[n] = side
                    n += 1
        for col in range(n_cols):
            position[i, col] = pos[col]
            cash_cum[i, col] = flow[col]

    # tri stable par colonne (les ordres sont déjà chronologiques)
    counts = np.zeros(n_cols + 1, dtype=np.int64)
    for j in range(n):
        counts[r_col[j] + 1] += 1
    for col in range(n_cols):
        counts[col + 1] += counts[col]
    o_col = np.empty(n, dtype=np.int64)
    o_idx = np.empty(n, dtype=np.int64)
    o_size = np.empty(n)
    o_price = np.empty(n)
    o_fees = np.empty(n)
    o_side = np.empty(n, dtype=np.int8)
    for j in range(n):
        dest = counts[r_col[j]]
        counts[r_col[j]] += 1
        o_col[dest] = r_col[j]
        o_idx[dest] = r_idx[j]
        o_size[dest] = r_size[j]
        o_price[dest] = r_price[j]
        o_fees[dest] = r_fees[j]
        o_side[dest] = r_side[j]
    return position, cash_cum, o_col, o_idx, o_size, o_price, o_fees, o_side


@njit(cache=True, nogil=True)
def replay_orders(
    n_bars, n_cols, o_col, o_idx, o_size, o_price, o_fees, o_side
):  # pragma: no cover - numba
    """Position et flux de trésorerie cumulés reconstruits depuis une liste d'ordres."""
    position = np.zeros((n_cols, n_bars)).T
    cash_cum = np.zeros((n_cols, n_bars)).T
    for j in range(o_col.shape[0]):
        signed = o_size[j] if o_side[j] == BUY else -o_size[j]
        position[o_idx[j], o_col[j]] += signed
        cash_cum[o_idx[j], o_col[j]] += -signed * o_price[j] - o_fees[j]
    for col in range(n_cols):
        for i in range(1, n_bars):
            position[i, col] = _add(position[i - 1, col], position[i, col])
            cash_cum[i, col] += cash_cum[i - 1, col]
    return position, cash_cum


# --------------------------------------------------------------------------- #
# Trades
# --------------------------------------------------------------------------- #


@njit(cache=True, inline="always")
def _trade(
    out,
    t,
    col,
    size,
    entry_idx,
    entry_price,
    entry_fees,
    exit_idx,
    exit_price,
    exit_fees,
    direction,
    status,
):  # pragma: no cover - numba
    entry_val = size * entry_price
    diff = _add(size * exit_price, -entry_val)
    if diff != 0.0 and direction == SHORT:
        diff = -diff
    pnl = diff - entry_fees - exit_fees
    out[t, 0] = col
    out[t, 1] = size
    out[t, 2] = entry_idx
    out[t, 3] = entry_price
    out[t, 4] = entry_fees
    out[t, 5] = exit_idx
    out[t, 6] = exit_price
    out[t, 7] = exit_fees
    out[t, 8] = pnl
    out[t, 9] = pnl / entry_val
    out[t, 10] = direction
    out[t, 11] = status


@njit(cache=True, nogil=True)
def exit_trades(
    o_col, o_idx, o_size, o_price, o_fees, o_side, last_close, n_bars
):  # pragma: no cover - numba
    """Un trade par réduction de position (ordres triés par colonne puis par barre).

    Colonnes du résultat : colonne, quantité, barre d'entrée, prix d'entrée moyen,
    frais d'entrée, barre de sortie, prix de sortie, frais de sortie, pnl, rendement,
    direction (0 long, 1 short), statut (1 clos, 0 ouvert). Une position encore
    ouverte est valorisée à la dernière clôture.
    """
    n = o_col.shape[0]
    n_cols = last_close.shape[0]
    out = np.empty((n + n_cols, 12))
    t = 0
    j = 0
    last_bar = n_bars - 1
    for col in range(n_cols):
        in_position = False
        direction = LONG
        entry_idx = -1
        size_sum = 0.0
        gross_sum = 0.0
        fees_sum = 0.0
        while j < n and o_col[j] == col:
            i = o_idx[j]
            size = o_size[j]
            price = o_price[j]
            paid = o_fees[j]
            side = o_side[j]
            j += 1
            if not in_position:
                in_position = True
                entry_idx = i
                direction = LONG if side == BUY else SHORT
                size_sum = 0.0
                gross_sum = 0.0
                fees_sum = 0.0
            if (direction == LONG) == (side == BUY):
                size_sum += size
                gross_sum += size * price
                fees_sum += paid
            elif _is_close(size, size_sum) or size < size_sum:
                closes = _is_close(size, size_sum)
                exit_size = size_sum if closes else size
                _trade(
                    out,
                    t,
                    col,
                    exit_size,
                    entry_idx,
                    gross_sum / size_sum,
                    exit_size / size_sum * fees_sum,
                    i,
                    price,
                    paid,
                    direction,
                    CLOSED,
                )
                t += 1
                if closes:
                    in_position = False
                else:
                    keep = (size_sum - size) / size_sum
                    size_sum *= keep
                    gross_sum *= keep
                    fees_sum *= keep
            else:
                close_fees = size_sum / size * paid
                _trade(
                    out,
                    t,
                    col,
                    size_sum,
                    entry_idx,
                    gross_sum / size_sum,
                    fees_sum,
                    i,
                    price,
                    close_fees,
                    direction,
                    CLOSED,
                )
                t += 1
                size_sum = size - size_sum
                gross_sum = size_sum * price
                fees_sum = paid - close_fees
                entry_idx = i
                direction = SHORT if direction == LONG else LONG
        if in_position and size_sum > 0.0 and not _is_close(size_sum, 0.0):
            _trade(
                out,
                t,
                col,
                size_sum,
                entry_idx,
                gross_sum / size_sum,
                fees_sum,
                last_bar,
                last_close[col],
                0.0,
                direction,
                OPEN,
            )
            t += 1
    return out[:t]
