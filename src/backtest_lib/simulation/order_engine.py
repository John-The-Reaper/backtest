"""Moteur d'ordres général sur barres : ce que le noyau rapide ne sait pas faire.

`kernel.py` ne connaît que deux gestes, tout le cash sur un signal ou un poids cible,
et c'est ce qui le rend comparable à vectorbt ordre pour ordre. Ce module simule des
ORDRES : au marché, limite, stop, stop-limite, dimensionnés en unités, en valeur, en
fraction du capital ou vers une cible, avec durée de validité, stop-loss, take-profit
et stop suiveur attachés, frais maker et taker par actif, levier, coût d'emprunt des
ventes à découvert et funding. La stratégie les donne soit en tableaux (`Orders`), soit
par une règle compilée appelée à chaque barre avec l'état du compte (`OrderRule`).

Déroulé d'une barre `i`, pour chaque actif :

1. financement de la position tenue depuis la barre précédente (funding, emprunt) ;
2. sorties attachées : stop-loss et stop suiveur d'abord, puis take-profit, testés sur
   l'ouverture, le haut et le bas ; un niveau déjà franchi à l'ouverture est exécuté à
   l'ouverture. Le stop paie le glissement et les frais taker, le take-profit les
   frais maker. Si une sortie est exécutée, rien d'autre ne l'est sur cet actif ;
3. ordres en attente, jusqu'à `MAX_SLOTS` par actif, un par emplacement (un nouvel ordre
   remplace celui de son emplacement), traités dans l'ordre où la barre les atteint :
   au marché et à l'ouverture d'abord, puis par distance de leur prix à l'ouverture.
   Marché au prix d'exécution du moteur, limite si la barre l'atteint (à l'ouverture si
   elle ouvre au-delà), stop si la barre le franchit. Un ordre exécuté annule les autres
   ordres de son groupe OCO ;
4. en compte partagé, les ordres qui réduisent une position passent avant ceux qui
   en ouvrent, pour que le cash libéré serve ;
5. la stratégie voit l'état à la clôture de `i` et émet l'ordre suivant, qui ne peut
   pas être exécuté avant la barre `i + délai` (sauf `same_close` pour un ordre au
   marché).

Un ordre qui augmente l'exposition est rogné pour que l'exposition brute reste sous
`levier x capital` ; un ordre qui la réduit passe toujours. Un compte dont le capital
tombe à zéro est liquidé à la clôture et ne négocie plus.

Capacité, si elle est demandée : les exécutions d'un actif sur une barre ne dépassent
pas `participation x volume de la barre`. Ce qui n'a pas pu être servi reste en attente
(`carry`) ou est abandonné ; un stop déclenché mais servi en partie laisse un ordre au
marché pour le reste. Les exécutions agressives (marché, stop, stop-loss) paient en plus
un impact `m = impact x sqrt(quantité / volume)`, loi en racine carrée : un achat paie
`prix x (1 + m)`, une vente reçoit `prix / (1 + m)` ; les exécutions passives (limite, take-profit) n'en paient pas mais comptent dans le
plafond. Une barre sans volume ne sert alors aucun ordre. La liquidation d'un compte
épuisé échappe au plafond et à l'impact.

Une taille en fraction du capital se lit, en compte séparé, sur le capital au prix
d'exécution ; en compte partagé, sur le capital du compte en début de barre, tous les
actifs valorisés à leur prix d'exécution : toutes les cibles d'une même barre partagent
la même base, quel que soit l'ordre dans lequel elles passent.

Les tests comparent ce moteur au noyau rapide (lui-même égal à vectorbt) sur les
stratégies à signaux : mêmes ordres, à l'arrondi près.
"""

from __future__ import annotations

import functools
import inspect
import textwrap

import numpy as np
from numba import njit, prange

from ..threads import column_kernel, default_workers, in_worker, map_tasks
from .kernel import BUY, MIN_SIZE, SELL

# nature d'un ordre
NONE, MARKET, LIMIT, STOP, STOP_LIMIT, CANCEL, EXITS = 0, 1, 2, 3, 4, 5, 6
# unité de sa taille
UNITS, VALUE, PERCENT, TARGET_UNITS, TARGET_VALUE, TARGET_PERCENT = 0, 1, 2, 3, 4, 5

SIZE_TYPES = {
    "units": UNITS,
    "value": VALUE,
    "percent": PERCENT,
    "target_units": TARGET_UNITS,
    "target_value": TARGET_VALUE,
    "target_percent": TARGET_PERCENT,
}

# état d'un actif (une ligne de `st`) : position et sorties attachées, puis `MAX_SLOTS`
# emplacements d'ordres en attente de `_NP` champs chacun, à partir de la colonne `_PEND`
(
    S_POS,
    S_FLOW,
    S_ENTRY,
    S_HELD,
    S_SL,
    S_TP,
    S_TRAIL,
    S_PEAK,
    S_FILLED,
    S_VAL,
    S_USED,
    S_USED_BAR,
) = range(12)
# champs d'un emplacement, relatifs à son début ; R_* : exécution préparée (compte partagé)
(
    P_KIND,
    P_SIZE,
    P_TYPE,
    P_LIMIT,
    P_STOP,
    P_FROM,
    P_EXPIRE,
    P_SL,
    P_TP,
    P_TRAIL,
    P_OCO,
    R_PRICE,
    R_QUOTE,
    R_FEE,
) = range(14)
MAX_SLOTS = 4  # ordres en attente par actif
_NP = 14
_PEND = 16
_N_STATE = _PEND + MAX_SLOTS * _NP  # 72 : neuf lignes de cache, pas de faux partage
# état d'un compte
A_CASH, A_DEAD, A_NET, A_GROSS, A_VALUE = 0, 1, 2, 3, 4
# constantes de capacité, rangées dans le compte : numba ne sait pas inscrire en ligne
# une fonction de plus de trente arguments
A_PART, A_CARRY = 5, 6
# A_AT_CLOSE : un ordre au marché est exécuté à la clôture (rien ne reste de la barre) ;
# A_MAINT : marge de maintenance, en fraction de l'exposition brute ; A_LIQ_FEE : frais de
# liquidation, en fraction du notionnel liquidé
A_AT_CLOSE, A_MAINT, A_LIQ_FEE = 7, 8, 9
_N_ACCOUNT = 10


# --------------------------------------------------------------------------- #
# Ordres, côté stratégie (à appeler depuis une règle `@njit`)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def no_order():  # pragma: no cover - numba
    """Aucun ordre : les ordres en attente restent en place."""
    return (NONE, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, 0, 0)


@njit(cache=True)
def cancel(slot=-1):  # pragma: no cover - numba
    """Annule l'ordre en attente de l'emplacement `slot`, ou tous (-1, défaut)."""
    return (CANCEL, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, slot, 0)


@njit(cache=True)
def market(
    size, size_type=UNITS, sl=np.nan, tp=np.nan, trail=np.nan, slot=0, oco=0
):  # pragma: no cover - numba
    """Ordre au marché, exécuté à la prochaine barre au prix d'exécution du moteur.

    Pour toutes les fonctions d'ordre : `slot` (0 à `MAX_SLOTS - 1`) est l'emplacement
    de l'ordre, qui remplace celui qui l'occupait ; `oco` > 0 nomme un groupe : quand un
    ordre du groupe est exécuté, les autres ordres en attente du même groupe sont annulés.
    """
    return (
        MARKET,
        float(size),
        size_type,
        np.nan,
        np.nan,
        1,
        float(sl),
        float(tp),
        float(trail),
        slot,
        oco,
    )


@njit(cache=True)
def limit(
    size, price, size_type=UNITS, valid_for=0, sl=np.nan, tp=np.nan, trail=np.nan, slot=0, oco=0
):  # pragma: no cover - numba
    """Ordre limite ; `valid_for` barres de validité, 0 = jusqu'à remplacement."""
    return (
        LIMIT,
        float(size),
        size_type,
        float(price),
        np.nan,
        valid_for,
        float(sl),
        float(tp),
        float(trail),
        slot,
        oco,
    )


@njit(cache=True)
def stop(
    size, trigger, size_type=UNITS, valid_for=0, sl=np.nan, tp=np.nan, trail=np.nan, slot=0, oco=0
):  # pragma: no cover - numba
    """Ordre stop : au marché dès que la barre franchit `trigger`."""
    return (
        STOP,
        float(size),
        size_type,
        np.nan,
        float(trigger),
        valid_for,
        float(sl),
        float(tp),
        float(trail),
        slot,
        oco,
    )


@njit(cache=True)
def stop_limit(
    size,
    trigger,
    price,
    size_type=UNITS,
    valid_for=0,
    sl=np.nan,
    tp=np.nan,
    trail=np.nan,
    slot=0,
    oco=0,
):  # pragma: no cover - numba
    """Ordre stop-limite : devient un ordre limite à `price` la barre qui suit le déclenchement."""
    return (
        STOP_LIMIT,
        float(size),
        size_type,
        float(price),
        float(trigger),
        valid_for,
        float(sl),
        float(tp),
        float(trail),
        slot,
        oco,
    )


@njit(cache=True)
def close_position():  # pragma: no cover - numba
    """Ferme la position au marché (emplacement 0)."""
    return (MARKET, 0.0, TARGET_UNITS, np.nan, np.nan, 1, np.nan, np.nan, np.nan, 0, 0)


@njit(cache=True)
def set_exits(sl=np.nan, tp=np.nan, trail=np.nan):  # pragma: no cover - numba
    """Change les sorties attachées à la position ouverte, à partir de la barre suivante.

    `sl` et `tp` sont des PRIX (et non des fractions comme dans les ordres), `trail` une
    fraction du meilleur prix atteint : depuis l'entrée si un stop suiveur était déjà posé,
    sinon depuis cette clôture. NaN (défaut) laisse la sortie en place, `np.inf` la retire.
    Un prix déjà franchi sort à l'ouverture suivante. Sans position, l'ordre est ignoré.
    """
    return (EXITS, np.nan, UNITS, float(tp), float(sl), 0, np.nan, np.nan, float(trail), 0, 0)


# --------------------------------------------------------------------------- #
# Règles fournies : tableaux d'ordres, signaux
# --------------------------------------------------------------------------- #
@njit(cache=True, inline="always")
def _flex(values, i, col):  # pragma: no cover - numba
    """Lecture d'un tableau (barres, actifs) dont une dimension peut valoir 1."""
    return values[i if values.shape[0] > 1 else 0, col if values.shape[1] > 1 else 0]


@njit(cache=True)
def frame_rule(
    i,
    col,
    position,
    cash,
    equity,
    entry,
    held,
    open_,
    high,
    low,
    close,
    size,
    size_type,
    limit_price,
    stop_price,
    cancel_flag,
    valid_for,
    sl,
    tp,
    trail,
):  # pragma: no cover - numba
    """Règle des stratégies `Orders` : lit l'ordre de la barre dans des tableaux."""
    if _flex(cancel_flag, i, col):
        return (CANCEL, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, -1, 0)
    amount = _flex(size, i, col)
    if np.isnan(amount):
        return (NONE, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, 0, 0)
    at_limit = _flex(limit_price, i, col)
    at_stop = _flex(stop_price, i, col)
    kind = MARKET
    life = 1
    if not np.isnan(at_limit) and not np.isnan(at_stop):
        kind = STOP_LIMIT
        life = valid_for
    elif not np.isnan(at_limit):
        kind = LIMIT
        life = valid_for
    elif not np.isnan(at_stop):
        kind = STOP
        life = valid_for
    return (
        kind,
        amount,
        np.int64(_flex(size_type, i, col)),
        at_limit,
        at_stop,
        life,
        _flex(sl, i, col),
        _flex(tp, i, col),
        _flex(trail, i, col),
        0,
        0,
    )


@njit(cache=True, inline="always")
def _flex3(values, k, i, col):  # pragma: no cover - numba
    """Lecture d'un tableau (emplacements, barres, actifs) dont une dimension peut valoir 1."""
    return values[k, i if values.shape[1] > 1 else 0, col if values.shape[2] > 1 else 0]


@njit(cache=True, inline="always")
def _slot_order(
    k, i, col, size, size_type, limit_price, stop_price, cancel_flag, valid_for, sl, tp, trail, oco
):  # pragma: no cover - numba
    """Ordre de l'emplacement `k` à la barre `i`, lu dans les tableaux de `slots_rule`."""
    if k >= size.shape[0]:
        return (NONE, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, 0, 0)
    if _flex3(cancel_flag, k, i, col):
        return (CANCEL, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, k, 0)
    amount = _flex3(size, k, i, col)
    if np.isnan(amount):
        return (NONE, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, 0, 0)
    at_limit = _flex3(limit_price, k, i, col)
    at_stop = _flex3(stop_price, k, i, col)
    kind = MARKET
    life = 1
    if not np.isnan(at_limit) and not np.isnan(at_stop):
        kind = STOP_LIMIT
        life = valid_for[k]
    elif not np.isnan(at_limit):
        kind = LIMIT
        life = valid_for[k]
    elif not np.isnan(at_stop):
        kind = STOP
        life = valid_for[k]
    return (
        kind,
        amount,
        np.int64(size_type[k]),
        at_limit,
        at_stop,
        np.int64(life),
        _flex3(sl, k, i, col),
        _flex3(tp, k, i, col),
        _flex3(trail, k, i, col),
        k,
        np.int64(oco[k]),
    )


@njit(cache=True)
def slots_rule(
    i,
    col,
    position,
    cash,
    equity,
    entry,
    held,
    open_,
    high,
    low,
    close,
    size,
    size_type,
    limit_price,
    stop_price,
    cancel_flag,
    valid_for,
    sl,
    tp,
    trail,
    oco,
):  # pragma: no cover - numba
    """Règle des stratégies `OrderSlots` : un ordre par emplacement et par barre.

    Les tableaux sont rangés (emplacements, barres, actifs) ; `size_type`, `valid_for`
    et `oco` ont un élément par emplacement.
    """
    return (
        _slot_order(
            0,
            i,
            col,
            size,
            size_type,
            limit_price,
            stop_price,
            cancel_flag,
            valid_for,
            sl,
            tp,
            trail,
            oco,
        ),
        _slot_order(
            1,
            i,
            col,
            size,
            size_type,
            limit_price,
            stop_price,
            cancel_flag,
            valid_for,
            sl,
            tp,
            trail,
            oco,
        ),
        _slot_order(
            2,
            i,
            col,
            size,
            size_type,
            limit_price,
            stop_price,
            cancel_flag,
            valid_for,
            sl,
            tp,
            trail,
            oco,
        ),
        _slot_order(
            3,
            i,
            col,
            size,
            size_type,
            limit_price,
            stop_price,
            cancel_flag,
            valid_for,
            sl,
            tp,
            trail,
            oco,
        ),
    )


@njit(cache=True)
def signal_rule(
    i,
    col,
    position,
    cash,
    equity,
    entry,
    held,
    open_,
    high,
    low,
    close,
    long_entries,
    long_exits,
    short_entries,
    short_exits,
    has_shorts,
    fraction,
    sl,
    tp,
    trail,
):  # pragma: no cover - numba
    """Règle des stratégies `Signals` : entrée à `fraction` du capital, sortie totale.

    Mêmes conflits que le noyau rapide : une entrée et une sortie du même côté
    s'annulent, deux entrées opposées aussi, une entrée opposée retourne la position.
    """
    le = long_entries[i, col]
    lx = long_exits[i, col]
    se = has_shorts and short_entries[i, col]
    sx = has_shorts and short_exits[i, col]
    if le and lx:
        le = False
        lx = False
    if se and sx:
        se = False
        sx = False
    if le and se:
        le = False
        se = False
    target = np.nan
    if position > 0.0:
        if se:
            target = -fraction
        elif lx:
            target = 0.0
    elif position < 0.0:
        if le:
            target = fraction
        elif sx:
            target = 0.0
    elif le:
        target = fraction
    elif se:
        target = -fraction
    if np.isnan(target):
        return (NONE, np.nan, UNITS, np.nan, np.nan, 0, np.nan, np.nan, np.nan, 0, 0)
    if target == 0.0:
        return (MARKET, 0.0, TARGET_UNITS, np.nan, np.nan, 1, np.nan, np.nan, np.nan, 0, 0)
    return (MARKET, target, TARGET_PERCENT, np.nan, np.nan, 1, sl, tp, trail, 0, 0)


# --------------------------------------------------------------------------- #
# Comptabilité
# --------------------------------------------------------------------------- #
@njit(cache=True, inline="always")
def _delta(size, size_type, position, equity, price):  # pragma: no cover - numba
    """Quantité signée à négocier pour un ordre de taille `size` exprimée en `size_type`."""
    if size_type == UNITS:
        return size
    if size_type == VALUE:
        return size / price
    if size_type == PERCENT:
        return size * equity / price
    if size_type == TARGET_UNITS:
        return size - position
    if size_type == TARGET_VALUE:
        return size / price - position
    return size * equity / price - position


@njit(cache=True)
def _apply(
    st, sc, acct, shared, delta, price, fee_rate, fixed_fees, leverage, allow_short, ref_close
):  # pragma: no cover - numba
    """Exécute `delta` unités au prix `price` ; renvoie `(exécuté, quantité, frais, sens)`.

    La partie qui réduit la position passe toujours. Celle qui augmente l'exposition est
    rognée pour que l'exposition brute du compte reste sous `leverage` fois son capital,
    frais compris : à levier 1 et compte à plat, c'est « tout le cash, frais déduits ».
    """
    cash = acct[A_CASH]
    pos = st[sc, S_POS]
    if not allow_short and delta < 0.0:
        delta = -min(-delta, max(pos, 0.0))
    if np.isnan(delta) or delta == 0.0:
        return False, 0.0, 0.0, BUY
    net_other = 0.0
    gross_other = 0.0
    if shared:
        net_other = acct[A_NET] - pos * ref_close
        gross_other = acct[A_GROSS] - abs(pos) * ref_close
    sign = 1.0 if delta > 0.0 else -1.0
    want = abs(delta)
    reduce = 0.0
    if pos != 0.0 and (pos > 0.0) != (delta > 0.0):
        reduce = min(want, abs(pos))
    increase = want - reduce
    if increase > 0.0:
        kept = abs(pos) - reduce
        equity = cash + net_other + pos * price
        room = (
            leverage * (equity - fee_rate * price * reduce - fixed_fees)
            - gross_other
            - kept * price
        )
        most = room / (price * (1.0 + leverage * fee_rate))
        if most < increase:
            increase = max(most, 0.0)
    total = reduce + increase
    if total < MIN_SIZE:
        return False, 0.0, 0.0, BUY
    fees = total * price * fee_rate + fixed_fees
    flow = -sign * total * price - fees
    new_pos = pos + sign * total
    if increase == 0.0 and reduce >= abs(pos):
        new_pos = 0.0
    acct[A_CASH] = cash + flow
    st[sc, S_FLOW] += flow
    st[sc, S_POS] = new_pos
    if shared:
        acct[A_NET] += (new_pos - pos) * ref_close
        acct[A_GROSS] += (abs(new_pos) - abs(pos)) * ref_close
    if new_pos == 0.0:
        st[sc, S_ENTRY] = np.nan
        st[sc, S_HELD] = 0.0
        st[sc, S_SL] = np.nan
        st[sc, S_TP] = np.nan
        st[sc, S_TRAIL] = np.nan
        st[sc, S_PEAK] = np.nan
    elif pos == 0.0 or (pos > 0.0) != (new_pos > 0.0):
        st[sc, S_ENTRY] = price
        st[sc, S_HELD] = 0.0
        st[sc, S_SL] = np.nan
        st[sc, S_TP] = np.nan
        st[sc, S_TRAIL] = np.nan
        st[sc, S_PEAK] = np.nan
    elif increase > 0.0:
        st[sc, S_ENTRY] = (abs(pos) * st[sc, S_ENTRY] + increase * price) / abs(new_pos)
    return True, total, fees, (BUY if sign > 0.0 else SELL)


@njit(cache=True, inline="always")
def _capped(st, sc, acct, i, delta, volume, impact):  # pragma: no cover - numba
    """Rogne `delta` à ce que le volume de la barre `i` laisse encore négocier.

    Sans plafond ni impact, `delta` revient tel quel et le volume n'est pas lu.
    """
    participation = acct[A_PART]
    if np.isinf(participation) and impact == 0.0:
        return delta
    if not volume > 0.0:
        return 0.0  # aucun échange sur la barre : rien n'est servi
    if np.isinf(participation):
        return delta
    used = st[sc, S_USED] if st[sc, S_USED_BAR] == i else 0.0
    room = max(participation * volume - used, 0.0)
    if abs(delta) > room:
        return room if delta > 0.0 else -room
    return delta


@njit(cache=True, inline="always")
def _impacted(price, delta, volume, impact):  # pragma: no cover - numba
    """Prix d'une exécution agressive de `delta` unités : loi d'impact en racine carrée.

    Un achat paie `prix x (1 + m)`, une vente reçoit `prix / (1 + m)` : au premier ordre
    c'est `1 - m`, et le prix reste positif quand `m` est grand (ordre très supérieur au
    volume, hors du domaine où la loi est mesurée).
    """
    if impact == 0.0 or delta == 0.0:
        return price
    moved = impact * np.sqrt(abs(delta) / volume)
    return price * (1.0 + moved) if delta > 0.0 else price / (1.0 + moved)


@njit(cache=True, inline="always")
def _consume(st, sc, acct, i, size):  # pragma: no cover - numba
    """Compte `size` unités dans le volume pris sur la barre `i`."""
    if np.isinf(acct[A_PART]):
        return
    if st[sc, S_USED_BAR] != i:
        st[sc, S_USED_BAR] = i
        st[sc, S_USED] = 0.0
    st[sc, S_USED] += size


@njit(cache=True, inline="always")
def _attach(st, sc, price, sl, tp, trail):  # pragma: no cover - numba
    """Pose les sorties d'un ordre exécuté, en fraction de son prix d'exécution."""
    pos = st[sc, S_POS]
    if pos == 0.0:
        return
    if not np.isnan(sl):
        st[sc, S_SL] = price * (1.0 - sl) if pos > 0.0 else price * (1.0 + sl)
    if not np.isnan(tp):
        st[sc, S_TP] = price * (1.0 + tp) if pos > 0.0 else price * (1.0 - tp)
    if not np.isnan(trail):
        st[sc, S_TRAIL] = trail
        st[sc, S_PEAK] = price


@njit(cache=True)
def _entry_bar_stop(
    i,
    col,
    st,
    sc,
    acct,
    shared,
    low,
    high,
    taker,
    slippage,
    fixed_fees,
    leverage,
    ref_close,
    volume,
    impact,
    n_orders,
    o_idx,
    o_size,
    o_price,
    o_fees,
    o_side,
):  # pragma: no cover - numba
    """Stop-loss (ou stop suiveur) touché sur le reste de la barre d'entrée.

    Ce qui suit l'exécution dans la barre est inconnu : on suppose, par prudence, que le
    bas (le haut pour un short) vient après. Le take-profit n'est pas testé sur cette
    barre, pour la même raison. `low` NaN signifie qu'il ne reste rien de la barre
    (exécution à la clôture).
    """
    pos = st[sc, S_POS]
    if pos == 0.0 or np.isnan(low) or np.isnan(high):
        return
    level = st[sc, S_SL]
    trail = st[sc, S_TRAIL]
    if not np.isnan(trail):
        if pos > 0.0:
            trailing = st[sc, S_PEAK] * (1.0 - trail)
            if np.isnan(level) or trailing > level:
                level = trailing
        else:
            trailing = st[sc, S_PEAK] * (1.0 + trail)
            if np.isnan(level) or trailing < level:
                level = trailing
    if np.isnan(level):
        return
    if (pos > 0.0 and low > level) or (pos < 0.0 and high < level):
        return
    out = _capped(st, sc, acct, i, -pos, volume, impact)
    hit = level * (1.0 - slippage) if pos > 0.0 else level * (1.0 + slippage)
    hit = _impacted(hit, out, volume, impact)
    if not hit > 0.0:
        return
    if acct[A_CARRY] != 0.0 and out != -pos:
        _pending_close(st, sc, i)
    done, size, fees, side = _apply(
        st, sc, acct, shared, out, hit, taker, fixed_fees, leverage, True, ref_close
    )
    if done:
        _consume(st, sc, acct, i, size)
        _record(col, i, size, hit, fees, side, n_orders, o_idx, o_size, o_price, o_fees, o_side)


@njit(cache=True, inline="always")
def _liquidation_price(cash, pos, maintenance):  # pragma: no cover - numba
    """Prix auquel le capital d'un compte à une position tombe à la marge de maintenance.

    Long : `cash + pos x P = m x pos x P` ; short : `cash + pos x P = m x |pos| x P`.
    NaN si ce prix n'existe pas (long sans emprunt de cash).
    """
    if pos > 0.0:
        price = -cash / (pos * (1.0 - maintenance))
    else:
        price = cash / (-pos * (1.0 + maintenance))
    return price if price > 0.0 else np.nan


@njit(cache=True, inline="always")
def _stop_level(st, sc, pos):  # pragma: no cover - numba
    """Niveau du stop-loss attaché, stop suiveur compris (NaN sans stop)."""
    level = st[sc, S_SL]
    trail = st[sc, S_TRAIL]
    if not np.isnan(trail):
        if pos > 0.0:
            trailing = st[sc, S_PEAK] * (1.0 - trail)
            if np.isnan(level) or trailing > level:
                level = trailing
        else:
            trailing = st[sc, S_PEAK] * (1.0 + trail)
            if np.isnan(level) or trailing < level:
                level = trailing
    return level


@njit(cache=True)
def _liquidate(
    col,
    i,
    st,
    sc,
    acct,
    shared,
    price,
    taker,
    slippage,
    fixed_fees,
    leverage,
    ref_close,
    n_orders,
    o_idx,
    o_size,
    o_price,
    o_fees,
    o_side,
):  # pragma: no cover - numba
    """Ferme toute la position au prix `price`, glissement, frais taker et de liquidation.

    Hors plafond de volume et sans impact ; l'ordre en attente est annulé.
    """
    pos = st[sc, S_POS]
    _cancel_all(st, sc)
    if pos == 0.0:
        return
    fill = price * (1.0 - slippage) if pos > 0.0 else price * (1.0 + slippage)
    done, size, fees, side = _apply(
        st,
        sc,
        acct,
        shared,
        -pos,
        fill,
        taker + acct[A_LIQ_FEE],
        fixed_fees,
        leverage,
        True,
        ref_close,
    )
    if done:
        _record(col, i, size, fill, fees, side, n_orders, o_idx, o_size, o_price, o_fees, o_side)


@njit(cache=True, inline="always")
def _grew(before, after):  # pragma: no cover - numba
    """Vrai si une exécution a ouvert, retourné ou agrandi la position."""
    return abs(after) > abs(before) or before * after < 0.0


@njit(cache=True, inline="always")
def _pending_close(st, sc, i):  # pragma: no cover - numba
    """Ordre au marché qui ferme le reste de la position (stop servi en partie).

    Il prend l'emplacement 0 et annule les autres : la position sort entièrement.
    """
    _cancel_all(st, sc)
    b = _PEND
    st[sc, b + P_KIND] = MARKET
    st[sc, b + P_SIZE] = 0.0
    st[sc, b + P_TYPE] = TARGET_UNITS
    st[sc, b + P_LIMIT] = np.nan
    st[sc, b + P_STOP] = np.nan
    st[sc, b + P_FROM] = i + 1
    st[sc, b + P_EXPIRE] = -1.0
    st[sc, b + P_SL] = np.nan
    st[sc, b + P_TP] = np.nan
    st[sc, b + P_TRAIL] = np.nan
    st[sc, b + P_OCO] = 0.0


@njit(cache=True, inline="always")
def _cancel_all(st, sc):  # pragma: no cover - numba
    for slot in range(MAX_SLOTS):
        st[sc, _PEND + slot * _NP + P_KIND] = NONE


@njit(cache=True, inline="always")
def _has_pending(st, sc):  # pragma: no cover - numba
    for slot in range(MAX_SLOTS):
        if st[sc, _PEND + slot * _NP + P_KIND] != NONE:
            return True
    return False


@njit(cache=True, inline="always")
def _cancel_group(st, sc, b):  # pragma: no cover - numba
    """Annule les autres ordres en attente du groupe OCO de l'emplacement `b`."""
    group = st[sc, b + P_OCO]
    if group == 0.0:
        return
    for slot in range(MAX_SLOTS):
        other = _PEND + slot * _NP
        if other != b and st[sc, other + P_OCO] == group:
            st[sc, other + P_KIND] = NONE


@njit(cache=True, inline="always")
def _record(
    col, i, size, price, fees, side, n_orders, o_idx, o_size, o_price, o_fees, o_side
):  # pragma: no cover - numba
    k = n_orders[col]
    if k < o_idx.shape[0]:
        o_idx[k, col] = i
        o_size[k, col] = size
        o_price[k, col] = price
        o_fees[k, col] = fees
        o_side[k, col] = side
    n_orders[col] = k + 1  # au-delà de la capacité on compte : l'appelant relance plus grand


@njit(cache=True)
def _execute_pending(
    i,
    col,
    st,
    sc,
    b,
    acct,
    shared,
    quote,
    price,
    fee_rate,
    fixed_fees,
    leverage,
    allow_short,
    ref_close,
    volume,
    impact,
    n_orders,
    o_idx,
    o_size,
    o_price,
    o_fees,
    o_side,
):  # pragma: no cover - numba
    """Exécute l'ordre de l'emplacement `b` au prix `price`, puis le retire, exécuté ou non.

    Une exécution annule les autres ordres de son groupe OCO.

    `quote` est le prix avant glissement : c'est lui qui convertit une taille en valeur
    ou en fraction du capital en quantité. Si le volume de la barre ne suffit pas et que
    `carry` est vrai, l'ordre reste en attente pour ce qui manque : une cible garde sa
    cible, une quantité devient le reste à négocier, un ordre au marché ou stop déjà
    déclenché reste au marché jusqu'à être servi, remplacé ou annulé.
    """
    pos = st[sc, S_POS]
    kind = np.int64(st[sc, b + P_KIND])
    equity = acct[A_VALUE] if shared else acct[A_CASH] + pos * price
    wanted = _delta(st[sc, b + P_SIZE], np.int64(st[sc, b + P_TYPE]), pos, equity, quote)
    delta = _capped(st, sc, acct, i, wanted, volume, impact)
    if kind != LIMIT:
        price = _impacted(price, delta, volume, impact)
    done = False
    if price > 0.0:
        done, size, fees, side = _apply(
            st,
            sc,
            acct,
            shared,
            delta,
            price,
            fee_rate,
            fixed_fees,
            leverage,
            allow_short,
            ref_close,
        )
        if done:
            _consume(st, sc, acct, i, size)
            _record(
                col, i, size, price, fees, side, n_orders, o_idx, o_size, o_price, o_fees, o_side
            )
            opened = pos == 0.0 or (pos > 0.0) != (st[sc, S_POS] > 0.0)
            adds = abs(st[sc, S_POS]) > abs(pos)
            if opened or adds:
                _attach(st, sc, price, st[sc, b + P_SL], st[sc, b + P_TP], st[sc, b + P_TRAIL])
            st[sc, S_FILLED] = 1.0
            _cancel_group(st, sc, b)
    if acct[A_CARRY] != 0.0 and delta != wanted and not np.isnan(wanted):
        if np.int64(st[sc, b + P_TYPE]) < TARGET_UNITS:
            st[sc, b + P_SIZE] = wanted - delta
            st[sc, b + P_TYPE] = UNITS
        if kind != LIMIT:
            st[sc, b + P_KIND] = MARKET
            st[sc, b + P_EXPIRE] = -1.0
        st[sc, b + P_FROM] = i + 1
    else:
        st[sc, b + P_KIND] = NONE
    return done


@njit(cache=True, inline="always")
def _open_bar(
    i,
    col,
    st,
    sc,
    acct,
    shared,
    open_,
    high,
    low,
    close,
    exec_price,
    ref_close,
    funding,
    borrow_bar,
    taker,
    maker,
    slippage,
    fixed_fees,
    leverage,
    allow_short,
    through,
    volume,
    impact,
    n_orders,
    o_idx,
    o_size,
    o_price,
    o_fees,
    o_side,
):  # pragma: no cover - numba
    """Financement, sorties attachées, puis ordre en attente d'un actif sur la barre `i`.

    En compte partagé, un ordre qui ouvre ou agrandit une position est seulement
    préparé (`R_PRICE`) : `_second_pass` l'exécute après les ordres qui libèrent du cash.
    """
    for slot in range(MAX_SLOTS):
        st[sc, _PEND + slot * _NP + R_PRICE] = np.nan
    st[sc, S_FILLED] = 0.0
    pos = st[sc, S_POS]
    if pos != 0.0 and i > 0:
        cost = pos * ref_close * funding
        if pos < 0.0:
            cost += -pos * ref_close * borrow_bar
        if cost != 0.0:
            acct[A_CASH] -= cost
            st[sc, S_FLOW] -= cost
        st[sc, S_HELD] += 1.0
    if acct[A_DEAD] != 0.0:
        return
    if np.isnan(open_) and np.isnan(close):
        return  # pas de cotation sur cette barre
    if np.isnan(open_):
        open_ = close
    if np.isnan(close):
        close = open_
    if np.isnan(low):
        low = min(open_, close)
    if np.isnan(high):
        high = max(open_, close)

    if pos != 0.0 and not shared:
        liq = _liquidation_price(acct[A_CASH], pos, acct[A_MAINT])
        if not np.isnan(liq):
            guard = _stop_level(st, sc, pos)
            if pos > 0.0:
                first = open_ <= liq or (low <= liq and (np.isnan(guard) or liq >= guard))
                at = min(open_, liq)
            else:
                first = open_ >= liq or (high >= liq and (np.isnan(guard) or liq <= guard))
                at = max(open_, liq)
            if first:
                _liquidate(
                    col,
                    i,
                    st,
                    sc,
                    acct,
                    False,
                    at,
                    taker,
                    slippage,
                    fixed_fees,
                    leverage,
                    at,
                    n_orders,
                    o_idx,
                    o_size,
                    o_price,
                    o_fees,
                    o_side,
                )
                if acct[A_CASH] <= 0.0:
                    acct[A_DEAD] = 1.0
                st[sc, S_FILLED] = 1.0
                return

    if pos != 0.0:
        level = st[sc, S_SL]
        trail = st[sc, S_TRAIL]
        target = st[sc, S_TP]
        hit = np.nan
        stopped = False
        if pos > 0.0:
            if not np.isnan(trail):
                trailing = st[sc, S_PEAK] * (1.0 - trail)
                if np.isnan(level) or trailing > level:
                    level = trailing
            if not np.isnan(level) and (open_ <= level or low <= level):
                hit = min(open_, level)
                stopped = True
            elif not np.isnan(target) and (open_ >= target or high >= target):
                hit = max(open_, target)
        else:
            if not np.isnan(trail):
                trailing = st[sc, S_PEAK] * (1.0 + trail)
                if np.isnan(level) or trailing < level:
                    level = trailing
            if not np.isnan(level) and (open_ >= level or high >= level):
                hit = max(open_, level)
                stopped = True
            elif not np.isnan(target) and (open_ <= target or low <= target):
                hit = min(open_, target)
        if not np.isnan(hit):
            fee_rate = maker
            out = _capped(st, sc, acct, i, -pos, volume, impact)
            if stopped:
                fee_rate = taker
                hit = hit * (1.0 - slippage) if pos > 0.0 else hit * (1.0 + slippage)
                hit = _impacted(hit, out, volume, impact)
                if acct[A_CARRY] != 0.0 and out != -pos:
                    # stop déclenché, volume insuffisant : le reste part au marché
                    _pending_close(st, sc, i)
            done = False
            if hit > 0.0:
                done, size, fees, side = _apply(
                    st, sc, acct, shared, out, hit, fee_rate, fixed_fees, leverage, True, ref_close
                )
            if done:
                _consume(st, sc, acct, i, size)
                _record(
                    col, i, size, hit, fees, side, n_orders, o_idx, o_size, o_price, o_fees, o_side
                )
                st[sc, S_FILLED] = 1.0
                return
        if not np.isnan(trail):
            if pos > 0.0:
                st[sc, S_PEAK] = max(st[sc, S_PEAK], high)
            else:
                st[sc, S_PEAK] = min(st[sc, S_PEAK], low)

    # ordres en attente, dans l'ordre où la barre les atteint : au marché et à l'ouverture
    # d'abord, puis par distance de leur prix à l'ouverture
    for _ in range(MAX_SLOTS):
        best = -1
        best_dist = np.inf
        best_fill = np.nan
        best_quote = np.nan
        best_fee = 0.0
        for slot in range(MAX_SLOTS):
            b = _PEND + slot * _NP
            if st[sc, b + P_KIND] == NONE or not np.isnan(st[sc, b + R_PRICE]):
                continue
            fill, quote, fee_rate, dist = _quote_slot(
                i,
                st,
                sc,
                b,
                acct,
                shared,
                open_,
                high,
                low,
                exec_price,
                taker,
                maker,
                slippage,
                through,
            )
            if not np.isnan(fill) and dist < best_dist:
                best, best_dist = b, dist
                best_fill, best_quote, best_fee = fill, quote, fee_rate
        if best < 0:
            return
        b = best
        pos = st[sc, S_POS]
        wanted_buy = (
            _delta(
                st[sc, b + P_SIZE],
                np.int64(st[sc, b + P_TYPE]),
                pos,
                acct[A_VALUE] if shared else acct[A_CASH] + pos * best_quote,
                best_quote,
            )
            > 0.0
        )
        if shared and not (pos != 0.0 and (pos > 0.0) != wanted_buy):
            # ouvre ou agrandit : exécuté après les ordres qui libèrent du cash
            st[sc, b + R_PRICE] = best_fill
            st[sc, b + R_QUOTE] = best_quote
            st[sc, b + R_FEE] = best_fee
            continue
        kind = np.int64(st[sc, b + P_KIND])
        done = _execute_pending(
            i,
            col,
            st,
            sc,
            b,
            acct,
            shared,
            best_quote,
            best_fill,
            best_fee,
            fixed_fees,
            leverage,
            allow_short,
            ref_close,
            volume,
            impact,
            n_orders,
            o_idx,
            o_size,
            o_price,
            o_fees,
            o_side,
        )
        if done and _grew(pos, st[sc, S_POS]) and not (kind == MARKET and acct[A_AT_CLOSE] != 0.0):
            _entry_bar_stop(
                i,
                col,
                st,
                sc,
                acct,
                shared,
                low,
                high,
                taker,
                slippage,
                fixed_fees,
                leverage,
                ref_close,
                volume,
                impact,
                n_orders,
                o_idx,
                o_size,
                o_price,
                o_fees,
                o_side,
            )


@njit(cache=True)
def _quote_slot(
    i, st, sc, b, acct, shared, open_, high, low, exec_price, taker, maker, slippage, through
):  # pragma: no cover - numba
    """Prix d'exécution de l'ordre de l'emplacement `b` sur la barre `i`, NaN s'il ne l'est pas.

    Renvoie `(prix, prix avant glissement, taux de frais, distance à l'ouverture)`. Retire
    un ordre expiré ou invalide ; un stop-limite déclenché devient un ordre limite actif
    à la barre suivante.
    """
    nan = np.nan
    kind = np.int64(st[sc, b + P_KIND])
    if i < st[sc, b + P_FROM]:
        return nan, nan, 0.0, nan
    if st[sc, b + P_EXPIRE] >= 0.0 and i > st[sc, b + P_EXPIRE]:
        st[sc, b + P_KIND] = NONE
        return nan, nan, 0.0, nan
    reference = exec_price
    if kind == LIMIT:
        reference = st[sc, b + P_LIMIT]
    elif kind != MARKET:
        reference = st[sc, b + P_STOP]
    if np.isnan(reference) or reference <= 0.0:
        if kind != MARKET:
            st[sc, b + P_KIND] = NONE  # prix d'ordre invalide
        return nan, nan, 0.0, nan
    pos = st[sc, S_POS]
    wanted = _delta(
        st[sc, b + P_SIZE],
        np.int64(st[sc, b + P_TYPE]),
        pos,
        acct[A_VALUE] if shared else acct[A_CASH] + pos * reference,
        reference,
    )
    if np.isnan(wanted) or wanted == 0.0:
        st[sc, b + P_KIND] = NONE
        return nan, nan, 0.0, nan
    buy = wanted > 0.0
    if kind == MARKET:
        fill = exec_price * (1.0 + slippage) if buy else exec_price * (1.0 - slippage)
        return fill, exec_price, taker, 0.0
    if kind == LIMIT:
        wanted_price = st[sc, b + P_LIMIT]
        fill = nan
        if buy:
            if open_ <= wanted_price:
                fill = open_
            elif low < wanted_price or (low == wanted_price and not through):
                fill = wanted_price
        elif open_ >= wanted_price:
            fill = open_
        elif high > wanted_price or (high == wanted_price and not through):
            fill = wanted_price
        return fill, fill, maker, abs(fill - open_)
    trigger = st[sc, b + P_STOP]
    touched = nan
    if buy:
        if open_ >= trigger:
            touched = open_
        elif high >= trigger:
            touched = trigger
    elif open_ <= trigger:
        touched = open_
    elif low <= trigger:
        touched = trigger
    if np.isnan(touched):
        return nan, nan, 0.0, nan
    if kind == STOP_LIMIT:
        st[sc, b + P_KIND] = LIMIT
        st[sc, b + P_FROM] = i + 1
        return nan, nan, 0.0, nan
    fill = touched * (1.0 + slippage) if buy else touched * (1.0 - slippage)
    return fill, touched, taker, abs(touched - open_)


@njit(cache=True, inline="always")
def _realized(st, sc):  # pragma: no cover - numba
    """Gain réalisé cumulé de l'actif, net des frais payés et du financement."""
    pos = st[sc, S_POS]
    return st[sc, S_FLOW] if pos == 0.0 else st[sc, S_FLOW] + pos * st[sc, S_ENTRY]


@njit(cache=True)
def _set_exits(st, sc, last, sl, tp, trail):  # pragma: no cover - numba
    """Applique un ordre `set_exits` à la position tenue à la clôture `last`."""
    if st[sc, S_POS] == 0.0:
        return
    if not np.isnan(sl):
        st[sc, S_SL] = np.nan if np.isinf(sl) else sl
    if not np.isnan(tp):
        st[sc, S_TP] = np.nan if np.isinf(tp) else tp
    if np.isinf(trail):
        st[sc, S_TRAIL] = np.nan
        st[sc, S_PEAK] = np.nan
    elif not np.isnan(trail):
        st[sc, S_TRAIL] = trail
        if np.isnan(st[sc, S_PEAK]):
            st[sc, S_PEAK] = last


@njit(cache=True, inline="always")
def _store_order(st, sc, i, delay, last, order):  # pragma: no cover - numba
    """Range l'ordre émis à la clôture `last` de la barre `i` dans son emplacement.

    Renvoie l'emplacement (son début dans `st`) s'il s'exécute tout de suite, -1 sinon.
    """
    kind = order[0]
    if kind == NONE:
        return -1
    if kind == EXITS:
        _set_exits(st, sc, last, order[4], order[3], order[8])
        return -1
    slot = np.int64(order[9])
    if kind == CANCEL:
        if slot < 0:
            _cancel_all(st, sc)
        elif slot < MAX_SLOTS:
            st[sc, _PEND + slot * _NP + P_KIND] = NONE
        return -1
    if slot < 0 or slot >= MAX_SLOTS:
        return -1  # emplacement inexistant : ordre ignoré (lever ici couperait le parallélisme)
    b = _PEND + slot * _NP
    first = i + delay if kind == MARKET else i + 1
    st[sc, b + P_KIND] = kind
    st[sc, b + P_SIZE] = order[1]
    st[sc, b + P_TYPE] = order[2]
    st[sc, b + P_LIMIT] = order[3]
    st[sc, b + P_STOP] = order[4]
    st[sc, b + P_FROM] = first
    st[sc, b + P_EXPIRE] = first + order[5] - 1 if order[5] > 0 else -1.0
    st[sc, b + P_SL] = order[6]
    st[sc, b + P_TP] = order[7]
    st[sc, b + P_TRAIL] = order[8]
    st[sc, b + P_OCO] = order[10]
    st[sc, b + R_PRICE] = np.nan
    return b if kind == MARKET and delay == 0 else -1


# --------------------------------------------------------------------------- #
# Boucles
# --------------------------------------------------------------------------- #
def _run_independent(
    rule,
    args,
    open_,
    high,
    low,
    close,
    exec_price,
    close_filled,
    funding,
    start,
    delay,
    init_cash,
    taker,
    maker,
    slippage,
    fixed_fees,
    leverage,
    allow_short,
    through,
    borrow_bar,
    volume,
    participation,
    impact,
    carry,
    at_close,
    maintenance,
    liq_fee,
    last_bar,
    delisting_loss,
    first_col,
    last_col,
    position,
    cash_cum,
    n_orders,
    o_idx,
    o_size,
    o_price,
    o_fees,
    o_side,
):  # pragma: no cover - numba
    """Un compte de `init_cash` par actif, pour les colonnes `first_col` à `last_col` exclue.

    Écrit dans les tableaux donnés par `_outputs`, colonne par colonne : des appels sur
    des colonnes différentes peuvent tourner en même temps (gabarit : voir `driver`).
    """
    # UNPACK
    n_bars = close.shape[0]
    for col in prange(first_col, last_col):
        # MEMORY
        st = np.zeros((1, _N_STATE))
        st[0, S_ENTRY] = np.nan
        st[0, S_SL] = np.nan
        st[0, S_TP] = np.nan
        st[0, S_TRAIL] = np.nan
        st[0, S_PEAK] = np.nan
        st[0, S_USED_BAR] = -1.0
        acct = np.zeros(_N_ACCOUNT)
        acct[A_CASH] = init_cash
        acct[A_PART] = participation
        acct[A_CARRY] = 1.0 if carry else 0.0
        acct[A_AT_CLOSE] = 1.0 if at_close else 0.0
        acct[A_MAINT] = maintenance
        acct[A_LIQ_FEE] = liq_fee
        for i in range(n_bars):
            ref_close = close_filled[i - 1, col] if i > 0 else close_filled[0, col]
            # à plat et sans ordre en attente : la barre n'a rien à traiter
            if st[0, S_POS] != 0.0 or _has_pending(st, 0):
                _open_bar(
                    i,
                    col,
                    st,
                    0,
                    acct,
                    False,
                    open_[i, col],
                    high[i, col],
                    low[i, col],
                    close[i, col],
                    exec_price[i, col],
                    ref_close,
                    _flex(funding, i, col),
                    borrow_bar,
                    taker[col],
                    maker[col],
                    slippage[col],
                    fixed_fees,
                    leverage,
                    allow_short,
                    through,
                    _flex(volume, i, col),
                    _flex(impact, i, col),
                    n_orders,
                    o_idx,
                    o_size,
                    o_price,
                    o_fees,
                    o_side,
                )
            last = close_filled[i, col]
            if i >= start and acct[A_DEAD] == 0.0:
                out = rule(
                    i,
                    col,
                    st[0, S_POS],
                    acct[A_CASH],
                    acct[A_CASH] + st[0, S_POS] * last,
                    st[0, S_ENTRY],
                    np.int64(st[0, S_HELD]),
                    open_,
                    high,
                    low,
                    close,
                    *args,  # ARGS
                )
                for q in range(1):  # N_OUT
                    order = out  # PICK
                    b = _store_order(st, 0, i, delay, last, order)
                    if b < 0 or np.isnan(close[i, col]):
                        continue
                    wanted = _delta(
                        order[1],
                        order[2],
                        st[0, S_POS],
                        acct[A_CASH] + st[0, S_POS] * last,
                        last,
                    )
                    if np.isnan(wanted) or wanted == 0.0:
                        st[0, b + P_KIND] = NONE
                    else:
                        fill = (
                            last * (1.0 + slippage[col])
                            if wanted > 0.0
                            else last * (1.0 - slippage[col])
                        )
                        _execute_pending(
                            i,
                            col,
                            st,
                            0,
                            b,
                            acct,
                            False,
                            last,
                            fill,
                            taker[col],
                            fixed_fees,
                            leverage,
                            allow_short,
                            last,
                            _flex(volume, i, col),
                            _flex(impact, i, col),
                            n_orders,
                            o_idx,
                            o_size,
                            o_price,
                            o_fees,
                            o_side,
                        )
            pos = st[0, S_POS]
            if i >= last_bar[col]:
                # plus de cotation (délistage) : fermeture au dernier prix connu, plus d'ordre
                if acct[A_DEAD] == 0.0 and pos != 0.0:
                    gone = last * (1.0 - delisting_loss if pos > 0.0 else 1.0 + delisting_loss)
                    _liquidate(
                        col,
                        i,
                        st,
                        0,
                        acct,
                        False,
                        gone,
                        taker[col],
                        slippage[col],
                        fixed_fees,
                        leverage,
                        last,
                        n_orders,
                        o_idx,
                        o_size,
                        o_price,
                        o_fees,
                        o_side,
                    )
                    pos = 0.0
                _cancel_all(st, 0)
            if (
                acct[A_DEAD] == 0.0
                and pos != 0.0
                and acct[A_CASH] + pos * last <= maintenance * abs(pos) * last
            ):
                # capital sous la marge de maintenance à la clôture : liquidation
                _liquidate(
                    col,
                    i,
                    st,
                    0,
                    acct,
                    False,
                    last,
                    taker[col],
                    slippage[col],
                    fixed_fees,
                    leverage,
                    last,
                    n_orders,
                    o_idx,
                    o_size,
                    o_price,
                    o_fees,
                    o_side,
                )
                if acct[A_CASH] <= 0.0:
                    acct[A_DEAD] = 1.0
            position[i, col] = st[0, S_POS]
            cash_cum[i, col] = st[0, S_FLOW]


def _run_shared(
    rule,
    args,
    open_,
    high,
    low,
    close,
    exec_price,
    close_filled,
    funding,
    start,
    delay,
    init_cash,
    taker,
    maker,
    slippage,
    fixed_fees,
    leverage,
    allow_short,
    through,
    borrow_bar,
    volume,
    participation,
    impact,
    carry,
    at_close,
    maintenance,
    liq_fee,
    last_bar,
    delisting_loss,
    capacity,
):  # pragma: no cover - numba
    """Un seul compte pour tous les actifs ; mêmes sorties que `run_independent`."""
    # UNPACK
    n_bars, n_cols = close.shape
    # un seul compte : la boucle va barre par barre, les matrices sont rangées par ligne
    position = np.empty((n_bars, n_cols))
    cash_cum = np.empty((n_bars, n_cols))
    o_idx = np.empty((n_cols, capacity), dtype=np.int64).T
    o_size = np.empty((n_cols, capacity)).T
    o_price = np.empty((n_cols, capacity)).T
    o_fees = np.empty((n_cols, capacity)).T
    o_side = np.empty((n_cols, capacity), dtype=np.int8).T
    n_orders = np.zeros(n_cols, dtype=np.int64)
    # MEMORY
    st = np.zeros((n_cols, _N_STATE))
    for col in range(n_cols):
        st[col, S_ENTRY] = np.nan
        st[col, S_SL] = np.nan
        st[col, S_TP] = np.nan
        st[col, S_TRAIL] = np.nan
        st[col, S_PEAK] = np.nan
        st[col, S_VAL] = np.nan
        st[col, S_USED_BAR] = -1.0
    acct = np.zeros(_N_ACCOUNT)
    acct[A_CASH] = init_cash
    acct[A_PART] = participation
    acct[A_CARRY] = 1.0 if carry else 0.0
    acct[A_AT_CLOSE] = 1.0 if at_close else 0.0
    acct[A_MAINT] = maintenance
    acct[A_LIQ_FEE] = liq_fee
    immediate = np.full((n_cols, MAX_SLOTS), -1, dtype=np.int64)
    for i in range(n_bars):
        before = i - 1 if i > 0 else 0
        net = 0.0
        gross = 0.0
        valued = acct[A_CASH]
        for col in range(n_cols):
            value = st[col, S_POS] * close_filled[before, col]
            net += value
            gross += abs(value)
            quote = exec_price[i, col]
            if not np.isnan(quote) and quote > 0.0:
                st[col, S_VAL] = quote
            elif np.isnan(st[col, S_VAL]):
                st[col, S_VAL] = close_filled[before, col]
            valued += st[col, S_POS] * st[col, S_VAL]
        acct[A_NET] = net
        acct[A_GROSS] = gross
        acct[A_VALUE] = valued
        for col in range(n_cols):
            if st[col, S_POS] != 0.0 or _has_pending(st, col):
                _open_bar(
                    i,
                    col,
                    st,
                    col,
                    acct,
                    True,
                    open_[i, col],
                    high[i, col],
                    low[i, col],
                    close[i, col],
                    exec_price[i, col],
                    close_filled[before, col],
                    _flex(funding, i, col),
                    borrow_bar,
                    taker[col],
                    maker[col],
                    slippage[col],
                    fixed_fees,
                    leverage,
                    allow_short,
                    through,
                    _flex(volume, i, col),
                    _flex(impact, i, col),
                    n_orders,
                    o_idx,
                    o_size,
                    o_price,
                    o_fees,
                    o_side,
                )
            else:
                for slot in range(MAX_SLOTS):
                    st[col, _PEND + slot * _NP + R_PRICE] = np.nan
        for col in range(n_cols):
            for slot in range(MAX_SLOTS):
                b = _PEND + slot * _NP
                if np.isnan(st[col, b + R_PRICE]) or st[col, b + P_KIND] == NONE:
                    continue
                kind = np.int64(st[col, b + P_KIND])
                before_pos = st[col, S_POS]
                done = _execute_pending(
                    i,
                    col,
                    st,
                    col,
                    b,
                    acct,
                    True,
                    st[col, b + R_QUOTE],
                    st[col, b + R_PRICE],
                    st[col, b + R_FEE],
                    fixed_fees,
                    leverage,
                    allow_short,
                    close_filled[before, col],
                    _flex(volume, i, col),
                    _flex(impact, i, col),
                    n_orders,
                    o_idx,
                    o_size,
                    o_price,
                    o_fees,
                    o_side,
                )
                if done and _grew(before_pos, st[col, S_POS]) and not (kind == MARKET and at_close):
                    _entry_bar_stop(
                        i,
                        col,
                        st,
                        col,
                        acct,
                        True,
                        low[i, col],
                        high[i, col],
                        taker[col],
                        slippage[col],
                        fixed_fees,
                        leverage,
                        close_filled[before, col],
                        _flex(volume, i, col),
                        _flex(impact, i, col),
                        n_orders,
                        o_idx,
                        o_size,
                        o_price,
                        o_fees,
                        o_side,
                    )
        # état à la clôture : capital du compte, puis la stratégie
        net = 0.0
        gross = 0.0
        for col in range(n_cols):
            value = st[col, S_POS] * close_filled[i, col]
            net += value
            gross += abs(value)
        acct[A_NET] = net
        acct[A_GROSS] = gross
        equity = acct[A_CASH] + net
        if i >= start and acct[A_DEAD] == 0.0:
            any_immediate = False
            for col in range(n_cols):
                out = rule(
                    i,
                    col,
                    st[col, S_POS],
                    acct[A_CASH],
                    equity,
                    st[col, S_ENTRY],
                    np.int64(st[col, S_HELD]),
                    open_,
                    high,
                    low,
                    close,
                    *args,  # ARGS
                )
                immediate[col, :] = -1
                for q in range(1):  # N_OUT
                    order = out  # PICK
                    b = _store_order(st, col, i, delay, close_filled[i, col], order)
                    if b >= 0 and np.isnan(close[i, col]):
                        b = -1
                    immediate[col, q] = b
                    any_immediate = any_immediate or b >= 0
            if any_immediate:
                # `same_close` : les ordres qui réduisent d'abord, comme en cours de barre
                acct[A_VALUE] = equity
                for reducing in (True, False):
                    for col in range(n_cols):
                        for q in range(MAX_SLOTS):
                            b = immediate[col, q]
                            if b < 0 or st[col, b + P_KIND] == NONE:
                                continue
                            last = close_filled[i, col]
                            pos = st[col, S_POS]
                            wanted = _delta(
                                st[col, b + P_SIZE],
                                np.int64(st[col, b + P_TYPE]),
                                pos,
                                acct[A_VALUE],
                                last,
                            )
                            if np.isnan(wanted) or wanted == 0.0:
                                st[col, b + P_KIND] = NONE
                                continue
                            if (pos != 0.0 and (pos > 0.0) != (wanted > 0.0)) != reducing:
                                continue
                            fill = (
                                last * (1.0 + slippage[col])
                                if wanted > 0.0
                                else last * (1.0 - slippage[col])
                            )
                            _execute_pending(
                                i,
                                col,
                                st,
                                col,
                                b,
                                acct,
                                True,
                                last,
                                fill,
                                taker[col],
                                fixed_fees,
                                leverage,
                                allow_short,
                                last,
                                _flex(volume, i, col),
                                _flex(impact, i, col),
                                n_orders,
                                o_idx,
                                o_size,
                                o_price,
                                o_fees,
                                o_side,
                            )
                equity = acct[A_CASH] + acct[A_NET]
        if acct[A_DEAD] == 0.0:
            for col in range(n_cols):
                if i >= last_bar[col]:
                    # plus de cotation (délistage) : fermeture au dernier prix connu
                    pos = st[col, S_POS]
                    if pos != 0.0:
                        last = close_filled[i, col]
                        gone = last * (1.0 - delisting_loss if pos > 0.0 else 1.0 + delisting_loss)
                        _liquidate(
                            col,
                            i,
                            st,
                            col,
                            acct,
                            True,
                            gone,
                            taker[col],
                            slippage[col],
                            fixed_fees,
                            leverage,
                            last,
                            n_orders,
                            o_idx,
                            o_size,
                            o_price,
                            o_fees,
                            o_side,
                        )
                    _cancel_all(st, col)
            equity = acct[A_CASH] + acct[A_NET]
        if acct[A_DEAD] == 0.0 and acct[A_GROSS] > 0.0 and equity <= maintenance * acct[A_GROSS]:
            # capital sous la marge de maintenance à la clôture : tout est liquidé
            for col in range(n_cols):
                last = close_filled[i, col]
                _liquidate(
                    col,
                    i,
                    st,
                    col,
                    acct,
                    True,
                    last,
                    taker[col],
                    slippage[col],
                    fixed_fees,
                    leverage,
                    last,
                    n_orders,
                    o_idx,
                    o_size,
                    o_price,
                    o_fees,
                    o_side,
                )
            if acct[A_CASH] <= 0.0:
                acct[A_DEAD] = 1.0
        for col in range(n_cols):
            position[i, col] = st[col, S_POS]
            cash_cum[i, col] = st[col, S_FLOW]
    return position, cash_cum, n_orders, o_idx, o_size, o_price, o_fees, o_side


@functools.cache
def driver(
    shared: bool, n_args: int, builtin: str | None = None, n_out: int = 1, memory: bool = False
):
    """Boucle de simulation compilée pour une règle à `n_args` arguments supplémentaires.

    Le gabarit appelle `rule(..., *args)` à chaque barre de chaque actif. Compilé tel quel,
    numba déballerait le tuple à chaque appel, avec un comptage de références atomique par
    tableau : une vingtaine de nanosecondes par cellule, et des threads qui se gênent. La
    boucle est donc réécrite pour déballer `args` une seule fois, avant de commencer.

    `builtin` nomme une règle de ce module (`signal_rule`, `frame_rule`) : elle est alors
    inscrite dans la boucle au lieu d'être passée en argument, ce qui permet à numba de
    garder la compilation en cache sur disque. Une règle utilisateur est compilée une
    fois par processus, sans `parallel=True` : cette option quadruple le temps de compilation
    (8 s contre 2), et `run_independent` répartit lui-même les actifs sur des threads. `n_out` > 1 : la règle renvoie un tuple de
    `n_out` ordres par appel, rangés chacun dans son emplacement. `memory` : le premier
    élément d'`args` est le nombre de cases de mémoire par actif, et la règle reçoit en plus
    son gain réalisé et cette mémoire ; sans elle, la boucle n'en porte aucune trace.
    """
    template = _run_shared if shared else _run_independent
    names = "".join(f"arg{k}, " for k in range(n_args))
    source = textwrap.dedent(inspect.getsource(template))
    unpacked = f"n_memory, {names}" if memory else names
    source = source.replace("# UNPACK", f"({unpacked}) = args" if unpacked else "pass", 1)
    if source.count("*args,  # ARGS") != 1 or source.count("    rule,\n") != 1:
        raise RuntimeError("gabarit du moteur d'ordres : appel de la règle introuvable")
    if memory:
        # en comptes séparés, chaque compte a sa propre matrice : même indice `memory[col]`
        # qu'en compte partagé, sans qu'un actif puisse lire ou écrire celle d'un autre
        if source.count("# MEMORY") != 1:
            raise RuntimeError("gabarit du moteur d'ordres : place de la mémoire introuvable")
        source = source.replace("# MEMORY", "memory = np.zeros((close.shape[1], n_memory))")
        names = f"_realized(st, {'col' if shared else 0}), memory, {names}"
    source = source.replace("*args,  # ARGS", names)
    if n_out > 1:
        markers = ("for q in range(1):  # N_OUT", "order = out  # PICK")
        if any(source.count(marker) != 1 for marker in markers):
            raise RuntimeError("gabarit du moteur d'ordres : boucle des ordres introuvable")
        source = source.replace(markers[0], f"for q in range({n_out}):")
        source = source.replace(markers[1], "order = out[q]")
    name = f"{template.__name__}_{n_args}_{n_out}{'_memory' if memory else ''}"
    if builtin is not None:
        if source.count("rule(\n") != 1:
            raise RuntimeError("gabarit du moteur d'ordres : appel de la règle introuvable")
        source = source.replace("    rule,\n", "", 1).replace("rule(\n", f"{builtin}(\n", 1)
        name = f"{name}_{builtin}"
    source = source.replace(f"def {template.__name__}(", f"def {name}(", 1)
    scope: dict = {}
    # compilé au nom de ce fichier : numba y range son cache et l'invalide s'il change
    exec(compile(source, __file__, "exec"), globals(), scope)  # noqa: S102
    function = scope[name]
    function.__module__ = __name__
    if shared or builtin is None:
        return njit(cache=builtin is not None, nogil=True)(function)
    return column_kernel(function)


_COMPILED = type(no_order)  # une boucle sans variante parallèle
_BUILTIN_RULES = {"signal_rule": signal_rule, "frame_rule": frame_rule, "slots_rule": slots_rule}
_BUILTIN_OUTPUTS = {"slots_rule": MAX_SLOTS}


def _compiled(shared, rule, args, n_out, memory):
    """Boucle compilée pour `rule`, et les premiers arguments à lui donner."""
    if not 1 <= n_out <= MAX_SLOTS:
        raise ValueError(f"une règle émet de 1 à {MAX_SLOTS} ordres par barre")
    for name, builtin in _BUILTIN_RULES.items():
        if rule is builtin:
            return driver(shared, len(args), name, _BUILTIN_OUTPUTS.get(name, 1)), (args,)
    if memory:
        return driver(shared, len(args), None, n_out, True), (rule, (int(memory), *args))
    return driver(shared, len(args), None, n_out), (rule, args)


def _outputs(n_bars, n_cols, capacity):
    """Tableaux remplis par `_run_independent`, contigus par actif."""
    return (
        np.empty((n_bars, n_cols), order="F"),
        np.empty((n_bars, n_cols), order="F"),
        np.zeros(n_cols, dtype=np.int64),
        np.empty((capacity, n_cols), dtype=np.int64, order="F"),
        np.empty((capacity, n_cols), order="F"),
        np.empty((capacity, n_cols), order="F"),
        np.empty((capacity, n_cols), order="F"),
        np.empty((capacity, n_cols), dtype=np.int8, order="F"),
    )


def run_independent(rule, args, *inputs, n_out=1, memory=0):
    """Un compte de `init_cash` par actif, simulés en parallèle.

    `inputs` : les paramètres de `_run_independent`, de `open_` à `delisting_loss`, puis la
    capacité des tampons d'ordres. Renvoie `(position, flux de trésorerie cumulé, nombre
    d'ordres par actif, idx, quantité, prix, frais, sens)`. Si un actif passe plus d'ordres
    que cette capacité, son compteur le dit et l'appelant relance avec la bonne.
    """
    *inputs, capacity = inputs
    n_bars, n_cols = inputs[0].shape
    out = _outputs(n_bars, n_cols, capacity)
    kernel, leading = _compiled(False, rule, args, n_out, memory)

    def simulate(columns):
        kernel(*leading, *inputs, *columns, *out)

    if isinstance(kernel, _COMPILED) and not in_worker():
        # règle utilisateur : la boucle n'est pas parallèle, les actifs vont sur des threads.
        # Des lots plus petits que la part d'un cœur équilibrent des actifs inégaux
        workers = default_workers()
        step = max(1, n_cols // (2 * workers))
        map_tasks(simulate, [(a, min(a + step, n_cols)) for a in range(0, n_cols, step)], workers)
    else:
        simulate((0, n_cols))
    return out


def run_shared(rule, args, *inputs, n_out=1, memory=0):
    """Un seul compte pour tous les actifs : voir `_run_shared`."""
    kernel, leading = _compiled(True, rule, args, n_out, memory)
    return kernel(*leading, *inputs)
