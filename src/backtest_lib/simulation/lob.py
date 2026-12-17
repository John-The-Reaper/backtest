"""Simulation au niveau des ordres contre un carnet d'ordres (L2 + flux de transactions).

Le moteur sur barres (`kernel`, `engine`) suppose qu'un ordre s'exécute au prix d'une
barre. Ce module rejoue au contraire un carnet à profondeur fixe (instantanés L2) et
le flux des transactions d'UN symbole, et simule des ordres limites avec file
d'attente, des ordres au marché qui consomment la profondeur affichée, la latence
d'entrée et d'annulation, et des frais maker/taker distincts.

Stratégie
---------
La stratégie est une fonction compilée (`@njit`) appelée à chaque réveil (tous les
`wake_interval` ns, à partir du premier instantané) :

    market_size = quote_fn(now, position, cash, bid_px, bid_sz, ask_px, ask_sz,
                           last_trade_px, live_bid_sz, live_ask_sz,
                           want_bid_px, want_bid_sz, want_ask_px, want_ask_sz, *args)

Elle voit le dernier instantané d'horodatage <= `now` (copies : l'écrire ne modifie
pas les données), le prix de la dernière transaction d'horodatage <= `now` (NaN s'il
n'y en a pas) et, par emplacement (K = `levels` par côté), le reste de ses propres
ordres encore vivants (taille d'un ordre en route comprise, réductions en vol
déduites). Elle remplit ses cotations CIBLES dans `want_*` (remis à NaN / 0 avant
chaque appel : une cotation non ré-exprimée est annulée) et renvoie une taille
signée d'ordre au marché (0 = aucun ; > 0 achat). Les tableaux de `args` sont copiés
avant chaque simulation : un tableau d'état modifié par la fonction repart de sa
valeur initiale à chaque passage.

Réconciliation, emplacement par emplacement : même prix et taille voulue <= reste
=> l'ordre garde sa place (réduction sur place si la taille diminue) ; sinon
annulation de l'ancien et nouvel ordre, en queue de file. À un réveil, les ordres
sont émis dans cet ordre : ordre au marché, puis cotations acheteuses (emplacements
0..K-1), puis vendeuses ; pour un emplacement, l'annulation précède le nouvel ordre.

Règles du marché simulé
-----------------------
1. Ordre des événements à horodatage égal : transactions, puis instantané de carnet,
   puis arrivées (ordres, annulations, réductions, dans l'ordre d'émission), puis
   réveil de la stratégie. Un ordre émis à un réveil avec une latence nulle arrive
   au même horodatage, juste après ce réveil.
2. Latence : un ordre émis à `t` arrive à `t + entry_latency` ; une annulation ou
   une réduction de taille émise à `t` arrive à `t + cancel_latency`. Tant que
   l'annulation n'est pas arrivée, l'ordre peut être servi. Une annulation arrivée
   avant l'ordre qu'elle vise l'annule d'avance : il ne repose jamais. Une
   réduction de `d` unités retire `d` au reste à son arrivée (sémantique d'une
   modification de quantité totale : ce qui a été exécuté en vol compte).
3. Ordre exécutable à l'arrivée (marché, ou limite qui croise le meilleur prix
   opposé affiché) : il consomme l'échelle opposée AFFICHÉE dans l'instantané
   courant, niveau par niveau, dans la limite de son prix ; une exécution par
   niveau, au prix du niveau, frais taker. La liquidité déjà prise par nos ordres
   sur un instantané n'est plus disponible jusqu'au prochain instantané (compteur
   par niveau remis à zéro à chaque instantané). Reste d'un ordre au marché :
   abandonné (statut `expired`, compté dans `market_unfilled`). Reste d'une limite
   selon `tif` : `GTC` repose à son prix, `IOC` expire, `POST_ONLY` : l'ordre
   entier est rejeté s'il croise à l'arrivée. Une limite `IOC` qui ne croise pas
   expire sans exécution. Les cotations de la stratégie ont le `tif` de
   `BookConfig.quote_tif` (`POST_ONLY` par défaut).
4. Ordre qui repose : file devant lui = taille affichée à ce prix de son côté dans
   l'instantané courant (0 si le prix n'est pas affiché, y compris au-delà de la
   profondeur visible : hypothèse optimiste), plus le reste de nos propres ordres
   plus anciens au même prix. Cette seconde part est recalculée à chaque
   transaction : si l'un de nos ordres plus anciens est servi ou annulé, ceux qui le
   suivent avancent d'autant.
5. Transaction au prix `q`, taille `s`, agresseur `a`, contre notre achat au prix
   `p` (symétrique pour une vente) : seulement si l'agresseur est vendeur. Si
   `q < p` (strictement au travers) : exécution de `min(reste, s)`. Si `q == p` :
   la file brûle d'abord (file -= `s`) et l'excédent nous sert, `min(reste,
   excédent)`. Prix d'exécution = notre prix `p`, frais maker. Une même transaction
   sert nos ordres par priorité prix puis ancienneté (ordre d'arrivée), sans
   distribuer plus que `s` au total ; au prix `q`, la file brûle de ce qui reste de
   `s` après nos ordres mieux placés.
6. Nouvel instantané : file = min(file, taille affichée à notre prix) (les
   annulations devant nous font avancer la file, jamais reculer). Si `cross_fills`
   (défaut) et que le meilleur prix opposé a traversé STRICTEMENT notre prix, l'ordre
   est exécuté en entier à son prix, frais maker, même sans transaction. SANS FLUX
   DE TRANSACTIONS, C'EST LE SEUL MÉCANISME D'EXÉCUTION PASSIVE : un ordre au
   meilleur prix n'est jamais servi tant que le prix ne le traverse pas.
7. Comptabilité : `cash` et `position` (vente à découvert permise, aucune limite de
   trésorerie ni marge), frais `maker_fee` / `taker_fee` en fraction du notionnel
   (un rabais maker négatif est permis), capital = cash + position x mid courant
   (dernier mid valide). Les ordres et exécutions de moins de `MIN_SIZE` sont
   ignorés. `max_position` (optionnel, côté venue) : un ordre est rogné à son
   arrivée à la marge restante, et chaque exécution l'est aussi (un ordre qui
   n'aurait plus de marge reste en carnet sans être servi).

Ce que le modèle ne simule pas : l'impact de nos ordres sur le carnet et sur les
transactions des autres (le carnet rejoué est exogène : notre liquidité prise
réapparaît au prochain instantané, nos ordres au repos n'y figurent pas), les ordres
cachés ou icebergs, les ordres stop et les brackets, plusieurs symboles à la fois,
les enchères d'ouverture/clôture, les rejets de la venue autres que `POST_ONLY` et
`max_position`, les limites de trésorerie, la marge et le financement, une latence
aléatoire, et la position exacte dans la file au-delà de la profondeur affichée.

Le noyau prend la fonction de la stratégie en argument : numba le spécialise pour
chaque fonction. Il n'est pas mis en cache disque (`cache=True` est impossible :
numba identifie une fonction passée en argument par l'objet lui-même, chaque
processus recompilerait et ajouterait une entrée au cache) ; ses fonctions
auxiliaires le sont.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from ..evaluation import metrics
from .kernel import MIN_SIZE, _is_close, _too_small

__all__ = [
    "MIN_SIZE",
    "BookConfig",
    "BookData",
    "BookResult",
    "BookStrategy",
    "market_maker",
    "run_book",
    "run_book_sweep",
    "scheduled_orders",
    "synthetic_book",
    "twap",
]

# --------------------------------------------------------------------------- #
# Constantes du noyau
# --------------------------------------------------------------------------- #

GTC = 0
IOC = 1
POST_ONLY = 2
_TIF_CODES = {"GTC": GTC, "IOC": IOC, "POST_ONLY": POST_ONLY}
_TIF_NAMES = {v: k for k, v in _TIF_CODES.items()}

LIMIT = 0
MARKET = 1

PENDING = 0
RESTING = 1
FILLED = 2
CANCELLED = 3
REJECTED = 4
EXPIRED = 5
_STATUS_NAMES = ("pending", "resting", "filled", "cancelled", "rejected", "expired")

MAKER = 0
TAKER = 1

REASON_NONE = 0
REASON_POST_ONLY = 1
REASON_MAX_POSITION = 2
_REASON_NAMES = ("", "post_only_cross", "max_position")

CANCEL = 0
REDUCE = 1

_NAT = np.iinfo(np.int64).min
_NEVER = np.iinfo(np.int64).max

# colonnes réelles du journal des ordres
OF_PRICE = 0
OF_SIZE = 1
OF_REM = 2
OF_FILLED = 3
OF_MQ = 4  # file du marché devant l'ordre (hors nos propres ordres)
OF_QUEUE0 = 5  # file totale à l'arrivée (marché + nos ordres plus anciens)
OF_MID = 6  # mid à l'émission
OF_PEND = 7  # réductions en vol
OF_NOTIONAL = 8
OF_FEES = 9
_NOF = 10

# colonnes entières du journal des ordres
OI_SIDE = 0
OI_KIND = 1
OI_TIF = 2
OI_SLOT = 3
OI_STATUS = 4
OI_EMIT = 5
OI_ARRIVE = 6
OI_CANCEL_EMIT = 7
OI_END = 8
OI_SEQ = 9  # rang d'émission (ordres et annulations confondus)
OI_PRIO = 10  # rang d'arrivée à la venue (priorité temporelle)
OI_REASON = 11
_NOI = 12

# compteurs
C_ORDERS = 0
C_FILLS = 1
C_CANCELS = 2
C_SEQ = 3
C_PRIO = 4
C_LIVE = 5
_NC = 6


# --------------------------------------------------------------------------- #
# Fonctions auxiliaires compilées
# --------------------------------------------------------------------------- #


@njit(cache=True, inline="always")
def _ge(a, b):  # pragma: no cover - numba
    return a > b or _is_close(a, b)


@njit(cache=True, inline="always")
def _gt(a, b):  # pragma: no cover - numba
    return a > b and not _is_close(a, b)


@njit(cache=True, inline="always")
def _negligible(x):  # pragma: no cover - numba
    return x <= 0.0 or _is_close(x, 0.0) or _too_small(x)


@njit(cache=True)
def _grow_rows(a, need):  # pragma: no cover - numba
    """Agrandit (au moins x2) un tableau 2D pour contenir `need` lignes."""
    cap = a.shape[0]
    if need <= cap:
        return a
    new_cap = max(2 * cap, need)
    out = np.empty((new_cap, a.shape[1]), dtype=a.dtype)
    out[:cap] = a
    return out


@njit(cache=True)
def _grow_vec(a, need):  # pragma: no cover - numba
    cap = a.shape[0]
    if need <= cap:
        return a
    new_cap = max(2 * cap, need)
    out = np.empty(new_cap, dtype=a.dtype)
    out[:cap] = a
    return out


@njit(cache=True)
def _displayed(px_row, sz_row, price):  # pragma: no cover - numba
    """Taille affichée au prix `price` sur une échelle (0 si le prix n'y figure pas)."""
    for d in range(px_row.shape[0]):
        if _is_close(px_row[d], price):
            return sz_row[d]
    return 0.0


@njit(cache=True)
def _new_order(of, oi, cnt, side, kind, tif, slot, price, size, ts, mid):  # pragma: no cover
    o = cnt[C_ORDERS]
    of[o, OF_PRICE] = price
    of[o, OF_SIZE] = size
    of[o, OF_REM] = size
    of[o, OF_FILLED] = 0.0
    of[o, OF_MQ] = 0.0
    of[o, OF_QUEUE0] = np.nan
    of[o, OF_MID] = mid
    of[o, OF_PEND] = 0.0
    of[o, OF_NOTIONAL] = 0.0
    of[o, OF_FEES] = 0.0
    oi[o, OI_SIDE] = side
    oi[o, OI_KIND] = kind
    oi[o, OI_TIF] = tif
    oi[o, OI_SLOT] = slot
    oi[o, OI_STATUS] = PENDING
    oi[o, OI_EMIT] = ts
    oi[o, OI_ARRIVE] = _NAT
    oi[o, OI_CANCEL_EMIT] = _NAT
    oi[o, OI_END] = _NAT
    oi[o, OI_SEQ] = cnt[C_SEQ]
    oi[o, OI_PRIO] = -1
    oi[o, OI_REASON] = REASON_NONE
    cnt[C_SEQ] += 1
    cnt[C_ORDERS] += 1
    return o


@njit(cache=True)
def _push_cancel(ci, cf, cnt, o, kind, delta, arrive_ts):  # pragma: no cover - numba
    c = cnt[C_CANCELS]
    ci[c, 0] = o
    ci[c, 1] = kind
    ci[c, 2] = cnt[C_SEQ]
    ci[c, 3] = arrive_ts
    cf[c] = delta
    cnt[C_SEQ] += 1
    cnt[C_CANCELS] += 1


@njit(cache=True)
def _apply_fill(
    o, qty, px, liq, ts, of, oi, ff, fi, cnt, acct, fee_rate, max_pos
):  # pragma: no cover
    """Exécute `qty` de l'ordre `o` au prix `px` ; renvoie la quantité réellement exécutée.

    La quantité est rognée à la marge de `max_pos`. La capacité de `ff`/`fi` est
    garantie par l'appelant.
    """
    side = oi[o, OI_SIDE]
    position = acct[1]
    headroom = max_pos - side * position
    qty = min(qty, headroom)
    rem = of[o, OF_REM]
    qty = min(qty, rem)
    if _negligible(qty):
        return 0.0
    notional = qty * px
    fee = notional * fee_rate
    acct[0] = acct[0] - side * notional - fee
    new_pos = position + side * qty
    acct[1] = 0.0 if _is_close(new_pos, 0.0) else new_pos
    acct[2] += fee
    rem = rem - qty
    if _negligible(rem):
        rem = 0.0
        oi[o, OI_STATUS] = FILLED
        oi[o, OI_END] = ts
    of[o, OF_REM] = rem
    of[o, OF_FILLED] += qty
    of[o, OF_NOTIONAL] += notional
    of[o, OF_FEES] += fee
    f = cnt[C_FILLS]
    ff[f, 0] = px
    ff[f, 1] = qty
    ff[f, 2] = fee
    fi[f, 0] = ts
    fi[f, 1] = o
    fi[f, 2] = side
    fi[f, 3] = liq
    cnt[C_FILLS] += 1
    return qty


@njit(cache=True)
def _compact_live(live, cnt, oi):  # pragma: no cover - numba
    """Retire de la liste des ordres au repos ceux qui ne reposent plus."""
    k = 0
    for j in range(cnt[C_LIVE]):
        o = live[j]
        if oi[o, OI_STATUS] == RESTING:
            live[k] = o
            k += 1
    cnt[C_LIVE] = k


@njit(cache=True)
def _own_ahead(o, live, cnt, of, oi):  # pragma: no cover - numba
    """Reste de nos ordres au repos plus anciens, même côté, même prix que `o`."""
    total = 0.0
    side = oi[o, OI_SIDE]
    price = of[o, OF_PRICE]
    prio = oi[o, OI_PRIO]
    for j in range(cnt[C_LIVE]):
        x = live[j]
        if x == o or oi[x, OI_STATUS] != RESTING or oi[x, OI_SIDE] != side:
            continue
        if oi[x, OI_PRIO] < prio and _is_close(of[x, OF_PRICE], price):
            total += of[x, OF_REM]
    return total


@njit(cache=True)
def _on_trade(
    q, s, aggressor, ts, live, cand, cnt, of, oi, ff, fi, acct, maker_fee, max_pos
):  # pragma: no cover - numba
    """Règle 5 : une transaction sert nos ordres au repos du côté opposé à l'agresseur."""
    want_side = -aggressor
    nc = 0
    for j in range(cnt[C_LIVE]):
        o = live[j]
        if oi[o, OI_STATUS] != RESTING or oi[o, OI_SIDE] != want_side:
            continue
        p = of[o, OF_PRICE]
        if (want_side > 0 and _ge(p, q)) or (want_side < 0 and _ge(q, p)):
            cand[nc] = o
            nc += 1
    if nc == 0:
        return
    # tri par insertion : meilleur prix d'abord, puis ancienneté
    for i in range(1, nc):
        x = cand[i]
        px = of[x, OF_PRICE]
        j = i - 1
        while j >= 0:
            y = cand[j]
            py = of[y, OF_PRICE]
            if _is_close(px, py):
                before = oi[x, OI_PRIO] < oi[y, OI_PRIO]
            elif want_side > 0:
                before = px > py
            else:
                before = px < py
            if not before:
                break
            cand[j + 1] = y
            j -= 1
        cand[j + 1] = x
    avail = s
    level = -1.0
    own_pre = 0.0
    for i in range(nc):
        o = cand[i]
        p = of[o, OF_PRICE]
        rem = of[o, OF_REM]
        if _is_close(p, q):
            if level < 0.0:
                level = avail
            mq = of[o, OF_MQ]
            excess = level - mq - own_pre
            own_pre += rem
            of[o, OF_MQ] = max(mq - level, 0.0)
            if excess <= 0.0:
                continue
            qty = min(rem, excess, avail)
        else:
            qty = min(rem, avail)
        if _negligible(qty):
            continue
        got = _apply_fill(o, qty, p, MAKER, ts, of, oi, ff, fi, cnt, acct, maker_fee, max_pos)
        avail -= got
    _compact_live(live, cnt, oi)


@njit(cache=True)
def _on_snapshot(
    cur,
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    ts,
    live,
    cnt,
    of,
    oi,
    ff,
    fi,
    acct,
    maker_fee,
    max_pos,
    cross_fills,
    taken_bid,
    taken_ask,
):  # pragma: no cover - numba
    """Règle 6 : avancée de la file et exécutions par traversée du prix."""
    taken_bid[:] = 0.0
    taken_ask[:] = 0.0
    b0 = bid_px[cur, 0]
    a0 = ask_px[cur, 0]
    for j in range(cnt[C_LIVE]):
        o = live[j]
        if oi[o, OI_STATUS] != RESTING:
            continue
        p = of[o, OF_PRICE]
        if oi[o, OI_SIDE] > 0:
            if cross_fills and np.isfinite(a0) and _gt(p, a0):
                _apply_fill(
                    o, of[o, OF_REM], p, MAKER, ts, of, oi, ff, fi, cnt, acct, maker_fee, max_pos
                )
            disp = _displayed(bid_px[cur], bid_sz[cur], p)
        else:
            if cross_fills and np.isfinite(b0) and _gt(b0, p):
                _apply_fill(
                    o, of[o, OF_REM], p, MAKER, ts, of, oi, ff, fi, cnt, acct, maker_fee, max_pos
                )
            disp = _displayed(ask_px[cur], ask_sz[cur], p)
        of[o, OF_MQ] = min(of[o, OF_MQ], disp)
    _compact_live(live, cnt, oi)


@njit(cache=True)
def _on_arrival(
    o,
    ts,
    cur,
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    taken_bid,
    taken_ask,
    live,
    cnt,
    of,
    oi,
    ff,
    fi,
    acct,
    maker_fee,
    taker_fee,
    max_pos,
):  # pragma: no cover - numba
    """Règles 3 et 4 : arrivée d'un ordre à la venue."""
    oi[o, OI_ARRIVE] = ts
    if oi[o, OI_STATUS] != PENDING:
        return  # annulé avant son arrivée
    side = oi[o, OI_SIDE]
    headroom = max_pos - side * acct[1]
    if of[o, OF_REM] > headroom:
        of[o, OF_REM] = max(headroom, 0.0)
    if _negligible(of[o, OF_REM]):
        oi[o, OI_STATUS] = REJECTED
        oi[o, OI_REASON] = REASON_MAX_POSITION
        oi[o, OI_END] = ts
        return
    if side > 0:
        opp_px = ask_px[cur]
        opp_sz = ask_sz[cur]
        taken = taken_ask
        own_px = bid_px[cur]
        own_sz = bid_sz[cur]
    else:
        opp_px = bid_px[cur]
        opp_sz = bid_sz[cur]
        taken = taken_bid
        own_px = ask_px[cur]
        own_sz = ask_sz[cur]
    kind = oi[o, OI_KIND]
    tif = oi[o, OI_TIF]
    p = of[o, OF_PRICE]
    best = opp_px[0]
    if kind == MARKET:
        crosses = True
    elif not np.isfinite(best):
        crosses = False
    elif side > 0:
        crosses = _ge(p, best)
    else:
        crosses = _ge(best, p)
    if crosses and kind == LIMIT and tif == POST_ONLY:
        oi[o, OI_STATUS] = REJECTED
        oi[o, OI_REASON] = REASON_POST_ONLY
        oi[o, OI_END] = ts
        return
    if crosses:
        for d in range(opp_px.shape[0]):
            lp = opp_px[d]
            if not np.isfinite(lp):
                break
            if kind == LIMIT and ((side > 0 and _gt(lp, p)) or (side < 0 and _gt(p, lp))):
                break
            avail = opp_sz[d] - taken[d]
            if _negligible(avail):
                continue
            want = min(of[o, OF_REM], avail)
            got = _apply_fill(o, want, lp, TAKER, ts, of, oi, ff, fi, cnt, acct, taker_fee, max_pos)
            taken[d] += got
            if oi[o, OI_STATUS] == FILLED or got < want:
                break
    if oi[o, OI_STATUS] == FILLED:
        return
    if kind == MARKET or tif == IOC:
        oi[o, OI_STATUS] = EXPIRED
        oi[o, OI_END] = ts
        return
    mq = _displayed(own_px, own_sz, p)
    oi[o, OI_STATUS] = RESTING
    oi[o, OI_PRIO] = cnt[C_PRIO]
    cnt[C_PRIO] += 1
    of[o, OF_MQ] = mq
    of[o, OF_QUEUE0] = mq + _own_ahead(o, live, cnt, of, oi)
    live[cnt[C_LIVE]] = o
    cnt[C_LIVE] += 1


@njit(cache=True)
def _on_cancel(c, ts, ci, cf, of, oi):  # pragma: no cover - numba
    """Règle 2 : arrivée d'une annulation ou d'une réduction de taille."""
    o = ci[c, 0]
    status = oi[o, OI_STATUS]
    active = status == PENDING or status == RESTING
    if ci[c, 1] == CANCEL:
        if active:
            oi[o, OI_STATUS] = CANCELLED
            oi[o, OI_END] = ts
        return
    delta = cf[c]
    of[o, OF_PEND] -= delta
    if not active:
        return
    rem = of[o, OF_REM] - delta
    if _negligible(rem):
        of[o, OF_REM] = max(rem, 0.0)
        oi[o, OI_STATUS] = CANCELLED
        oi[o, OI_END] = ts
    else:
        of[o, OF_REM] = rem


@njit(cache=True)
def _live_sizes(slots, s, out, of, oi):  # pragma: no cover - numba
    for k in range(out.shape[0]):
        o = slots[s, k]
        out[k] = 0.0
        if o >= 0:
            status = oi[o, OI_STATUS]
            if status == PENDING or status == RESTING:
                out[k] = max(of[o, OF_REM] - of[o, OF_PEND], 0.0)


@njit(cache=True)
def _reconcile(
    s, want_px, want_sz, slots, of, oi, ci, cf, cnt, now, entry_lat, cancel_lat, tif, mid
):  # pragma: no cover - numba
    """Compare les cotations voulues aux ordres vivants et émet ordres et annulations."""
    side = 1 if s == 0 else -1
    for k in range(want_px.shape[0]):
        px = want_px[k]
        sz = want_sz[k]
        valid = np.isfinite(px) and px > 0.0 and np.isfinite(sz) and not _negligible(sz)
        o = slots[s, k]
        if o >= 0:
            status = oi[o, OI_STATUS]
            if status == PENDING or status == RESTING:
                eff = of[o, OF_REM] - of[o, OF_PEND]
                if valid and _is_close(of[o, OF_PRICE], px) and (sz <= eff or _is_close(sz, eff)):
                    if not _is_close(sz, eff):
                        delta = eff - sz
                        of[o, OF_PEND] += delta
                        _push_cancel(ci, cf, cnt, o, REDUCE, delta, now + cancel_lat)
                    continue
                oi[o, OI_CANCEL_EMIT] = now
                _push_cancel(ci, cf, cnt, o, CANCEL, 0.0, now + cancel_lat)
            slots[s, k] = -1
        if valid:
            slots[s, k] = _new_order(of, oi, cnt, side, LIMIT, tif, k, px, sz, now, mid)


# --------------------------------------------------------------------------- #
# Noyau
# --------------------------------------------------------------------------- #


@njit(nogil=True)
def _simulate(
    book_ts,
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    trade_ts,
    trade_px,
    trade_sz,
    trade_side,
    init_cash,
    maker_fee,
    taker_fee,
    entry_lat,
    cancel_lat,
    wake_int,
    quote_tif,
    cross_fills,
    max_pos,
    levels,
    quote_fn,
    args,
):  # pragma: no cover - numba
    """Boucle d'événements : fusionne transactions, instantanés, arrivées et réveils."""
    nb, depth = bid_px.shape
    nt = trade_ts.shape[0]
    start = book_ts[0]
    end_ts = book_ts[nb - 1]
    if nt > 0 and trade_ts[nt - 1] > end_ts:
        end_ts = trade_ts[nt - 1]
    n_wakes = (end_ts - start) // wake_int + 1
    w_eq = np.empty(n_wakes)
    w_pos = np.empty(n_wakes)
    w_cash = np.empty(n_wakes)

    of = np.empty((256, _NOF))
    oi = np.empty((256, _NOI), dtype=np.int64)
    ff = np.empty((256, 3))
    fi = np.empty((256, 4), dtype=np.int64)
    ci = np.empty((256, 4), dtype=np.int64)
    cf = np.empty(256)
    live = np.empty(16, dtype=np.int64)
    cand = np.empty(16, dtype=np.int64)
    cnt = np.zeros(_NC, dtype=np.int64)
    acct = np.zeros(3)  # cash, position, frais cumulés
    acct[0] = init_cash
    taken_bid = np.zeros(depth)
    taken_ask = np.zeros(depth)
    slots = np.full((2, levels), -1, dtype=np.int64)
    want_bid_px = np.empty(levels)
    want_bid_sz = np.empty(levels)
    want_ask_px = np.empty(levels)
    want_ask_sz = np.empty(levels)
    live_bid = np.empty(levels)
    live_ask = np.empty(levels)
    view_bid_px = np.empty(depth)
    view_bid_sz = np.empty(depth)
    view_ask_px = np.empty(depth)
    view_ask_sz = np.empty(depth)

    cur = -1
    mid = np.nan
    last_px = np.nan
    ti = 0
    bi = 0
    ne = 0  # prochain ordre à arriver (les arrivées suivent l'ordre d'émission)
    ch = 0  # prochaine annulation à arriver
    k = 0
    n_arrivals = 0
    while True:
        t_trade = trade_ts[ti] if ti < nt else _NEVER
        t_book = book_ts[bi] if bi < nb else _NEVER
        t_entry = oi[ne, OI_EMIT] + entry_lat if ne < cnt[C_ORDERS] else _NEVER
        t_cancel = ci[ch, 3] if ch < cnt[C_CANCELS] else _NEVER
        t_wake = start + k * wake_int if k < n_wakes else _NEVER
        t = min(t_trade, t_book, t_entry, t_cancel, t_wake)
        if t > end_ts:
            break
        need = cnt[C_FILLS] + cnt[C_LIVE] + depth + 1
        if need > ff.shape[0]:
            ff = _grow_rows(ff, need)
            fi = _grow_rows(fi, need)
        if t_trade == t:
            last_px = trade_px[ti]
            if cnt[C_LIVE] > 0:
                _on_trade(
                    trade_px[ti],
                    trade_sz[ti],
                    trade_side[ti],
                    t,
                    live,
                    cand,
                    cnt,
                    of,
                    oi,
                    ff,
                    fi,
                    acct,
                    maker_fee,
                    max_pos,
                )
            ti += 1
        elif t_book == t:
            cur = bi
            b0 = bid_px[cur, 0]
            a0 = ask_px[cur, 0]
            if np.isfinite(b0) and np.isfinite(a0):
                mid = 0.5 * (b0 + a0)
            _on_snapshot(
                cur,
                bid_px,
                bid_sz,
                ask_px,
                ask_sz,
                t,
                live,
                cnt,
                of,
                oi,
                ff,
                fi,
                acct,
                maker_fee,
                max_pos,
                cross_fills,
                taken_bid,
                taken_ask,
            )
            bi += 1
        elif t_entry == t or t_cancel == t:
            n_arrivals += 1
            if t_entry == t and (t_cancel != t or oi[ne, OI_SEQ] < ci[ch, 2]):
                if cnt[C_LIVE] + 1 > live.shape[0]:
                    live = _grow_vec(live, cnt[C_LIVE] + 1)
                    cand = np.empty(live.shape[0], dtype=np.int64)
                _on_arrival(
                    ne,
                    t,
                    cur,
                    bid_px,
                    bid_sz,
                    ask_px,
                    ask_sz,
                    taken_bid,
                    taken_ask,
                    live,
                    cnt,
                    of,
                    oi,
                    ff,
                    fi,
                    acct,
                    maker_fee,
                    taker_fee,
                    max_pos,
                )
                ne += 1
            else:
                _on_cancel(ch, t, ci, cf, of, oi)
                _compact_live(live, cnt, oi)
                ch += 1
        else:
            # réveil : capital avant décision, puis appel de la stratégie
            position = acct[1]
            w_pos[k] = position
            w_cash[k] = acct[0]
            w_eq[k] = acct[0] if position == 0.0 else acct[0] + position * mid
            for d in range(depth):
                view_bid_px[d] = bid_px[cur, d]
                view_bid_sz[d] = bid_sz[cur, d]
                view_ask_px[d] = ask_px[cur, d]
                view_ask_sz[d] = ask_sz[cur, d]
            _live_sizes(slots, 0, live_bid, of, oi)
            _live_sizes(slots, 1, live_ask, of, oi)
            want_bid_px[:] = np.nan
            want_bid_sz[:] = 0.0
            want_ask_px[:] = np.nan
            want_ask_sz[:] = 0.0
            market = quote_fn(
                t,
                position,
                acct[0],
                view_bid_px,
                view_bid_sz,
                view_ask_px,
                view_ask_sz,
                last_px,
                live_bid,
                live_ask,
                want_bid_px,
                want_bid_sz,
                want_ask_px,
                want_ask_sz,
                *args,
            )
            need_o = cnt[C_ORDERS] + 2 * levels + 1
            if need_o > of.shape[0]:
                of = _grow_rows(of, need_o)
                oi = _grow_rows(oi, need_o)
            need_c = cnt[C_CANCELS] + 2 * levels
            if need_c > ci.shape[0]:
                ci = _grow_rows(ci, need_c)
                cf = _grow_vec(cf, need_c)
            m = float(market)
            if np.isfinite(m) and not _negligible(abs(m)):
                _new_order(of, oi, cnt, 1 if m > 0 else -1, MARKET, IOC, -1, np.nan, abs(m), t, mid)
            _reconcile(
                0,
                want_bid_px,
                want_bid_sz,
                slots,
                of,
                oi,
                ci,
                cf,
                cnt,
                t,
                entry_lat,
                cancel_lat,
                quote_tif,
                mid,
            )
            _reconcile(
                1,
                want_ask_px,
                want_ask_sz,
                slots,
                of,
                oi,
                ci,
                cf,
                cnt,
                t,
                entry_lat,
                cancel_lat,
                quote_tif,
                mid,
            )
            k += 1
    stats = np.zeros(6, dtype=np.int64)
    stats[0] = ti
    stats[1] = bi
    stats[2] = n_arrivals
    stats[3] = k
    stats[4] = end_ts
    stats[5] = ti + bi + n_arrivals + k
    n_o = cnt[C_ORDERS]
    n_f = cnt[C_FILLS]
    return (
        of[:n_o].copy(),
        oi[:n_o].copy(),
        ff[:n_f].copy(),
        fi[:n_f].copy(),
        w_eq[:k].copy(),
        w_pos[:k].copy(),
        w_cash[:k].copy(),
        acct.copy(),
        mid,
        stats,
    )


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #


def _to_ns_array(values: Any) -> np.ndarray:
    """Horodatages (datetime, chaînes ou entiers ns) -> int64 ns UTC."""
    arr = np.asarray(values)
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    index = pd.DatetimeIndex(pd.to_datetime(arr, utc=True))
    return index.as_unit("ns").asi8.astype(np.int64)


def _to_ns(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} : durée attendue (ns ou pd.Timedelta), reçu {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        return int(pd.Timedelta(value).value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} : durée illisible {value!r}") from exc


def _to_ts_ns(value: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.as_unit("ns").value)


@dataclass(frozen=True, eq=False)
class BookData:
    """Carnet L2 à profondeur fixe et flux de transactions d'un symbole.

    Carnet : `book_ts` (int64 ns UTC, strictement croissant) et `bid_px`, `bid_sz`,
    `ask_px`, `ask_sz` de forme (instantanés, profondeur), meilleur niveau en colonne
    0, niveaux absents en fin d'échelle (prix NaN, taille 0). Transactions :
    `trade_ts` (croissant), `trade_px`, `trade_sz` (> 0), `trade_side` (+1 acheteur
    agresseur, -1 vendeur agresseur) ; le flux peut être vide.
    """

    book_ts: np.ndarray
    bid_px: np.ndarray
    bid_sz: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    trade_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    trade_px: np.ndarray = field(default_factory=lambda: np.empty(0))
    trade_sz: np.ndarray = field(default_factory=lambda: np.empty(0))
    trade_side: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))
    symbol: str = "UNKNOWN"
    tick_size: float = 0.01
    source: str = "unknown"

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        ts = np.ascontiguousarray(self.book_ts)
        if ts.dtype.kind not in "iu":
            raise ValueError("book_ts : entiers ns attendus (int64)")
        put("book_ts", ts.astype(np.int64))
        for name in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
            arr = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"{name} : tableau 2D (instantanés, profondeur) attendu")
            put(name, arr)
        n = self.book_ts.shape[0]
        if self.book_ts.ndim != 1 or n == 0:
            raise ValueError("book_ts : au moins un instantané requis (tableau 1D)")
        shape = self.bid_px.shape
        if shape[1] == 0:
            raise ValueError("profondeur nulle : au moins un niveau requis")
        for name in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
            if getattr(self, name).shape != (n, shape[1]):
                raise ValueError(
                    f"{name} : forme {getattr(self, name).shape} au lieu de {(n, shape[1])}"
                )
        if n > 1 and not np.all(np.diff(self.book_ts) > 0):
            raise ValueError("book_ts doit être strictement croissant")
        for side, px, sz in (("bid", self.bid_px, self.bid_sz), ("ask", self.ask_px, self.ask_sz)):
            missing = np.isnan(px)
            if not np.all(np.isfinite(sz)) or np.any(sz < 0):
                raise ValueError(f"{side}_sz : tailles finies et >= 0 attendues")
            if np.any(missing & (sz != 0)):
                raise ValueError(f"{side} : un niveau absent (prix NaN) doit avoir une taille 0")
            if np.any(~missing & ~(np.isfinite(px) & (px > 0))):
                raise ValueError(f"{side}_px : prix finis et > 0 attendus")
            if shape[1] > 1:
                if np.any(missing[:, :-1] & ~missing[:, 1:]):
                    raise ValueError(f"{side} : les niveaux absents doivent être en fin d'échelle")
                both = ~missing[:, :-1] & ~missing[:, 1:]
                step = np.diff(px, axis=1)
                bad = step >= 0 if side == "bid" else step <= 0
                if np.any(both & bad):
                    raise ValueError(f"{side}_px : niveaux non strictement ordonnés")
        b0, a0 = self.bid_px[:, 0], self.ask_px[:, 0]
        both = ~np.isnan(b0) & ~np.isnan(a0)
        if np.any(both & (b0 >= a0)):
            first = int(np.flatnonzero(both & (b0 >= a0))[0])
            raise ValueError(f"carnet croisé (bid >= ask) à l'instantané {first}")

        tts = np.ascontiguousarray(self.trade_ts)
        if tts.size and tts.dtype.kind not in "iu":
            raise ValueError("trade_ts : entiers ns attendus (int64)")
        put("trade_ts", tts.astype(np.int64).reshape(-1))
        put("trade_px", np.ascontiguousarray(self.trade_px, dtype=np.float64).reshape(-1))
        put("trade_sz", np.ascontiguousarray(self.trade_sz, dtype=np.float64).reshape(-1))
        side = np.asarray(self.trade_side).reshape(-1)
        m = self.trade_ts.shape[0]
        if not (self.trade_px.shape[0] == self.trade_sz.shape[0] == side.shape[0] == m):
            raise ValueError(
                "transactions : trade_ts, trade_px, trade_sz, trade_side de même taille"
            )
        if m:
            if np.any(np.diff(self.trade_ts) < 0):
                raise ValueError("trade_ts doit être croissant")
            if not np.all(np.isfinite(self.trade_px) & (self.trade_px > 0)):
                raise ValueError("trade_px : prix finis et > 0 attendus")
            if not np.all(np.isfinite(self.trade_sz) & (self.trade_sz > 0)):
                raise ValueError("trade_sz : tailles finies et > 0 attendues")
            if not np.all((side == 1) | (side == -1)):
                raise ValueError("trade_side : +1 (acheteur agresseur) ou -1 (vendeur) attendu")
        put("trade_side", np.ascontiguousarray(side, dtype=np.int8))
        if not (np.isfinite(self.tick_size) and self.tick_size > 0):
            raise ValueError("tick_size doit être > 0")
        put("tick_size", float(self.tick_size))
        put("symbol", str(self.symbol))
        put("source", str(self.source))

    @property
    def depth(self) -> int:
        return int(self.bid_px.shape[1])

    @property
    def n_snapshots(self) -> int:
        return int(self.book_ts.shape[0])

    @property
    def n_trades(self) -> int:
        return int(self.trade_ts.shape[0])

    @classmethod
    def from_frames(
        cls,
        book: pd.DataFrame,
        trades: pd.DataFrame | None = None,
        *,
        symbol: str = "UNKNOWN",
        tick_size: float = 0.01,
        source: str = "unknown",
    ) -> BookData:
        """Construit depuis des DataFrames.

        `book` : colonnes `timestamp, bid_px_0..bid_px_{d-1}, bid_sz_0.., ask_px_0..,
        ask_sz_0..`. `trades` : colonnes `timestamp, price, size, side` (`side` en
        +1/-1 ou `buy`/`sell`, côté de l'agresseur).
        """
        if "timestamp" not in book.columns:
            raise ValueError("book : colonne 'timestamp' manquante")
        depth = 0
        while f"bid_px_{depth}" in book.columns:
            depth += 1
        if depth == 0:
            raise ValueError("book : aucune colonne bid_px_0")
        cols = {}
        for prefix in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
            names = [f"{prefix}_{d}" for d in range(depth)]
            missing = [c for c in names if c not in book.columns]
            if missing:
                raise ValueError(f"book : colonnes manquantes {missing}")
            cols[prefix] = book[names].to_numpy(dtype=np.float64)
        kwargs: dict[str, Any] = {}
        if trades is not None and len(trades):
            missing = [c for c in ("timestamp", "price", "size", "side") if c not in trades.columns]
            if missing:
                raise ValueError(f"trades : colonnes manquantes {missing}")
            side = trades["side"]
            if side.dtype == object or pd.api.types.is_string_dtype(side):
                mapped = side.astype(str).str.lower().map({"buy": 1, "sell": -1, "1": 1, "-1": -1})
                if mapped.isna().any():
                    raise ValueError("trades.side : valeurs attendues buy/sell ou +1/-1")
                side = mapped
            kwargs = {
                "trade_ts": _to_ns_array(trades["timestamp"].to_numpy()),
                "trade_px": trades["price"].to_numpy(dtype=np.float64),
                "trade_sz": trades["size"].to_numpy(dtype=np.float64),
                "trade_side": side.to_numpy(dtype=np.int64),
            }
        return cls(
            book_ts=_to_ns_array(book["timestamp"].to_numpy()),
            symbol=symbol,
            tick_size=tick_size,
            source=source,
            **cols,
            **kwargs,
        )

    def to_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(carnet, transactions) au format de `from_frames`, horodatages en UTC."""
        data: dict[str, Any] = {"timestamp": pd.to_datetime(self.book_ts, unit="ns", utc=True)}
        for prefix in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
            arr = getattr(self, prefix)
            for d in range(self.depth):
                data[f"{prefix}_{d}"] = arr[:, d]
        book = pd.DataFrame(data)
        trades = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(self.trade_ts, unit="ns", utc=True),
                "price": self.trade_px,
                "size": self.trade_sz,
                "side": self.trade_side.astype(np.int8),
            }
        )
        return book, trades

    def to_parquet(self, directory: str | Path) -> tuple[Path, Path]:
        """Écrit `book.parquet` et `trades.parquet` dans `directory` (créé au besoin)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        book, trades = self.to_frames()
        meta = {"symbol": self.symbol, "tick_size": self.tick_size, "source": self.source}
        book.attrs = dict(meta)
        trades.attrs = dict(meta)
        paths = (directory / "book.parquet", directory / "trades.parquet")
        book.to_parquet(paths[0], index=False)
        trades.to_parquet(paths[1], index=False)
        return paths

    @classmethod
    def from_parquet(cls, directory: str | Path) -> BookData:
        """Relit un dossier écrit par `to_parquet`."""
        directory = Path(directory)
        book = pd.read_parquet(directory / "book.parquet")
        trades_path = directory / "trades.parquet"
        trades = pd.read_parquet(trades_path) if trades_path.exists() else None
        meta = book.attrs
        return cls.from_frames(
            book,
            trades,
            symbol=meta.get("symbol", "UNKNOWN"),
            tick_size=float(meta.get("tick_size", 0.01)),
            source=meta.get("source", f"parquet:{directory}"),
        )

    def truncate(self, end: Any) -> BookData:
        """Copie limitée aux événements d'horodatage < `end` (ns ou horodatage)."""
        end_ns = _to_ts_ns(end)
        nb = int(np.searchsorted(self.book_ts, end_ns, side="left"))
        nt = int(np.searchsorted(self.trade_ts, end_ns, side="left"))
        if nb == 0:
            raise ValueError("truncate : aucun instantané avant la date de coupure")
        return BookData(
            book_ts=self.book_ts[:nb],
            bid_px=self.bid_px[:nb],
            bid_sz=self.bid_sz[:nb],
            ask_px=self.ask_px[:nb],
            ask_sz=self.ask_sz[:nb],
            trade_ts=self.trade_ts[:nt],
            trade_px=self.trade_px[:nt],
            trade_sz=self.trade_sz[:nt],
            trade_side=self.trade_side[:nt],
            symbol=self.symbol,
            tick_size=self.tick_size,
            source=self.source,
        )


def synthetic_book(
    n_snapshots: int,
    depth: int = 5,
    trades_per_snapshot: float = 2.0,
    seed: int = 0,
    *,
    tick_size: float = 0.01,
    start_price: float = 100.0,
    interval: Any = "100ms",
    start: Any = "2024-01-01",
    symbol: str = "SYN/USD",
) -> BookData:
    """Carnet et transactions synthétiques, déterministes pour une graine donnée.

    Meilleur bid en marche aléatoire sur la grille des ticks, spread de 1 à 3 ticks,
    niveaux contigus, tailles positives ; intervalle entre instantanés tiré autour de
    `interval`. Les transactions (Poisson de moyenne `trades_per_snapshot` par
    intervalle) tombent strictement entre deux instantanés et s'impriment contre le
    carnet en vigueur : un achat agresseur au meilleur ask (5 % des fois un tick
    au-delà), une vente au meilleur bid (ou un tick en dessous).
    """
    if n_snapshots < 1 or depth < 1:
        raise ValueError("synthetic_book : n_snapshots et depth doivent être >= 1")
    if trades_per_snapshot < 0:
        raise ValueError("synthetic_book : trades_per_snapshot doit être >= 0")
    rng = np.random.default_rng(seed)
    n = int(n_snapshots)
    step_ns = max(_to_ns(interval, "interval"), 4)
    gaps = rng.integers(step_ns // 2, 3 * step_ns // 2, size=n, dtype=np.int64)
    gaps[0] = 0
    ts = _to_ts_ns(start) + np.cumsum(gaps)
    moves = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n, p=[0.2, 0.6, 0.2])
    moves[0] = 0
    base = round(start_price / tick_size)
    bid_t = np.maximum(base + np.cumsum(moves), depth + 1)
    spread = 1 + rng.binomial(2, 0.15, size=n)
    ask_t = bid_t + spread
    offs = np.arange(depth, dtype=np.int64)
    bid_px = np.round((bid_t[:, None] - offs) * tick_size, 10)
    ask_px = np.round((ask_t[:, None] + offs) * tick_size, 10)
    scale = 1.0 + 0.5 * offs
    bid_sz = np.round(rng.gamma(2.0, 5.0, size=(n, depth)) * scale, 3) + 0.001
    ask_sz = np.round(rng.gamma(2.0, 5.0, size=(n, depth)) * scale, 3) + 0.001

    counts = rng.poisson(trades_per_snapshot, size=n)
    counts[-1] = 0
    idx = np.repeat(np.arange(n), counts)
    m = idx.shape[0]
    if m:
        gap_next = ts[idx + 1] - ts[idx]
        offset = 1 + (rng.random(m) * (gap_next - 1)).astype(np.int64)
        offset = np.minimum(offset, gap_next - 1)
        t_ts = ts[idx] + offset
        side = rng.choice(np.array([-1, 1], dtype=np.int8), size=m)
        through = (rng.random(m) < 0.05).astype(np.int64)
        tick_px = np.where(side > 0, ask_t[idx] + through, bid_t[idx] - through)
        t_px = np.round(tick_px * tick_size, 10)
        t_sz = np.round(rng.exponential(3.0, size=m), 3) + 0.001
        order = np.argsort(t_ts, kind="stable")
        t_ts, t_px, t_sz, side = t_ts[order], t_px[order], t_sz[order], side[order]
    else:
        t_ts = np.empty(0, dtype=np.int64)
        t_px = np.empty(0)
        t_sz = np.empty(0)
        side = np.empty(0, dtype=np.int8)
    return BookData(
        book_ts=ts,
        bid_px=bid_px,
        bid_sz=bid_sz,
        ask_px=ask_px,
        ask_sz=ask_sz,
        trade_ts=t_ts,
        trade_px=t_px,
        trade_sz=t_sz,
        trade_side=side,
        symbol=symbol,
        tick_size=tick_size,
        source=f"synthetic(seed={seed})",
    )


# --------------------------------------------------------------------------- #
# Configuration, stratégie, résultat
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BookConfig:
    """Hypothèses de la venue simulée. Durées en ns (entier) ou `pd.Timedelta`/chaîne."""

    init_cash: float = 100_000.0
    maker_fee: float = 0.0
    taker_fee: float = 0.0
    entry_latency: Any = 0
    cancel_latency: Any = 0
    wake_interval: Any = 1_000_000_000
    quote_tif: str = "POST_ONLY"
    cross_fills: bool = True
    max_position: float | None = None
    levels: int = 1

    def __post_init__(self) -> None:
        for name in ("entry_latency", "cancel_latency", "wake_interval"):
            object.__setattr__(self, name, _to_ns(getattr(self, name), name))
        if self.entry_latency < 0 or self.cancel_latency < 0:
            raise ValueError("les latences doivent être >= 0")
        if self.wake_interval <= 0:
            raise ValueError("wake_interval doit être > 0")
        if not (np.isfinite(self.init_cash) and self.init_cash > 0):
            raise ValueError("init_cash doit être > 0")
        for name in ("maker_fee", "taker_fee"):
            value = getattr(self, name)
            if not (np.isfinite(value) and -1.0 < value < 1.0):
                raise ValueError(f"{name} : fraction du notionnel dans ]-1, 1[ attendue")
        tif = str(self.quote_tif).upper()
        if tif not in _TIF_CODES:
            raise ValueError(f"quote_tif inconnu : {self.quote_tif!r} (GTC, IOC, POST_ONLY)")
        object.__setattr__(self, "quote_tif", tif)
        if self.max_position is not None and not (self.max_position > 0):
            raise ValueError("max_position doit être > 0 (ou None)")
        if isinstance(self.levels, bool) or int(self.levels) != self.levels or self.levels < 1:
            raise ValueError("levels doit être un entier >= 1")
        object.__setattr__(self, "levels", int(self.levels))
        object.__setattr__(self, "cross_fills", bool(self.cross_fills))


@dataclass(frozen=True)
class BookStrategy:
    """Fonction `@njit` de cotation et ses arguments.

    `args` est un tuple, ou une fonction `BookData -> tuple` résolue au lancement
    (pour dépendre du tick ou des dates des données). Les tableaux sont copiés avant
    chaque simulation.
    """

    fn: Any
    args: tuple | Callable[[BookData], tuple] = ()
    name: str = "custom"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not hasattr(self.fn, "py_func"):
            raise TypeError("BookStrategy.fn doit être une fonction compilée par numba (@njit)")

    def resolve_args(self, data: BookData) -> tuple:
        args = self.args(data) if callable(self.args) else self.args
        if not isinstance(args, tuple):
            raise TypeError("BookStrategy.args doit être (ou produire) un tuple")
        return tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)


def _timeframe_to_freq(timeframe: str) -> str:
    unit = timeframe[-1]
    return timeframe[:-1] + {"m": "min", "h": "h", "d": "D", "w": "W"}[unit]


@dataclass
class BookResult:
    """Résultat d'une simulation sur carnet."""

    fills: pd.DataFrame
    orders: pd.DataFrame
    equity: pd.Series
    position: pd.Series
    cash: pd.Series
    config: BookConfig
    strategy_name: str
    strategy_params: dict[str, Any]
    data_info: dict[str, Any]
    final_cash: float
    final_position: float
    final_mid: float
    stats: dict[str, int]

    @property
    def final_equity(self) -> float:
        if self.final_position == 0.0:
            return self.final_cash
        return self.final_cash + self.final_position * self.final_mid

    def summary(self, timeframe: str = "1m", calendar: str = "crypto") -> pd.Series:
        """Bilan : PnL, frais, volume, exécutions, glissement et métriques de risque.

        Sharpe, Sortino, volatilité et drawdown viennent de `metrics.summary` sur le
        capital rééchantillonné à `timeframe` (dernière valeur, rendements simples).
        `market_slippage_bps` : coût moyen (pondéré par la quantité) des ordres au
        marché, prix moyen d'exécution contre le mid à l'émission, positif = coût.
        """
        cfg = self.config
        fills, orders = self.fills, self.orders
        qty = fills["size"].to_numpy() if len(fills) else np.empty(0)
        maker = (fills["liquidity"] == "maker").to_numpy() if len(fills) else np.empty(0, bool)
        notional = float((fills["price"] * fills["size"]).sum()) if len(fills) else 0.0
        arrived = orders[orders["arrived"].notna()] if len(orders) else orders
        submitted = float(arrived["size"].sum()) if len(arrived) else 0.0
        filled = float(arrived["filled"].sum()) if len(arrived) else 0.0
        mkt = (
            orders[(orders["kind"] == "market") & orders["arrived"].notna()]
            if len(orders)
            else orders
        )
        slip = np.nan
        if len(mkt):
            done = mkt[mkt["filled"] > 0]
            if len(done):
                sign = np.where(done["side"] == "buy", 1.0, -1.0)
                bps = sign * (done["avg_price"] - done["mid_at_emit"]) / done["mid_at_emit"] * 1e4
                slip = float(np.average(bps, weights=done["filled"]))
        out: dict[str, float] = {
            "pnl": self.final_equity - cfg.init_cash,
            "return": self.final_equity / cfg.init_cash - 1.0,
            "final_equity": self.final_equity,
            "final_position": self.final_position,
            "fees": float(fills["fee"].sum()) if len(fills) else 0.0,
            "volume": float(qty.sum()),
            "notional": notional,
            "n_fills": float(len(fills)),
            "n_orders": float(len(orders)),
            "maker_share": float(qty[maker].sum() / qty.sum()) if qty.sum() > 0 else np.nan,
            "max_abs_position": float(self.position.abs().max()) if len(self.position) else 0.0,
            "fill_rate": filled / submitted if submitted > 0 else np.nan,
            "market_slippage_bps": slip,
            "market_unfilled": float((mkt["size"] - mkt["filled"]).sum()) if len(mkt) else 0.0,
        }
        eq = self.equity.dropna()
        risk = {"total_return": np.nan, "sharpe": np.nan, "sortino": np.nan}
        risk.update({"volatility": np.nan, "max_drawdown": np.nan})
        if len(eq) > 2:
            sampled = eq.resample(_timeframe_to_freq(timeframe)).last().ffill()
            returns = sampled.pct_change().dropna()
            if len(returns) > 1:
                table = metrics.summary(returns, metrics.periods_per_year(timeframe, calendar))
                for key in risk:
                    risk[key] = float(table[key])
        out.update({k: v for k, v in risk.items() if k != "total_return"})
        return pd.Series(out, dtype=float, name=self.strategy_name)

    def assumptions(self) -> dict[str, Any]:
        """Hypothèses de la simulation, lisibles et sérialisables."""
        cfg = self.config
        return {
            "simulation": "carnet L2 + transactions (ordres simulés, pas d'exécution réelle)",
            "data": dict(self.data_info),
            "strategy": {"name": self.strategy_name, "params": dict(self.strategy_params)},
            "init_cash": cfg.init_cash,
            "maker_fee": cfg.maker_fee,
            "taker_fee": cfg.taker_fee,
            "entry_latency_ns": cfg.entry_latency,
            "cancel_latency_ns": cfg.cancel_latency,
            "wake_interval_ns": cfg.wake_interval,
            "quote_tif": cfg.quote_tif,
            "levels": cfg.levels,
            "max_position": cfg.max_position,
            "cross_fills": cfg.cross_fills,
            "queue_model": (
                "file FIFO : taille affichée au prix à l'arrivée + nos ordres plus anciens ; "
                "brûlée par les transactions au prix, ne recule jamais aux instantanés"
            ),
            "taker_model": (
                "consomme la profondeur affichée de l'instantané courant, liquidité prise "
                "indisponible jusqu'au prochain instantané ; reste au marché abandonné"
            ),
            "market_impact": "aucun : le carnet rejoué est exogène",
            "cash_constraint": "aucune (vente à découvert et trésorerie négative permises)",
            "equity": "cash + position x dernier mid valide, aux réveils",
        }


# --------------------------------------------------------------------------- #
# Lancement
# --------------------------------------------------------------------------- #


def _orders_frame(of: np.ndarray, oi: np.ndarray) -> pd.DataFrame:
    def ts(col: int) -> pd.Series:
        return pd.Series(pd.to_datetime(oi[:, col].view("datetime64[ns]"), utc=True))

    filled = of[:, OF_FILLED]
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(filled > 0, of[:, OF_NOTIONAL] / np.where(filled > 0, filled, 1.0), np.nan)
    status = oi[:, OI_STATUS]
    return pd.DataFrame(
        {
            "order_id": np.arange(of.shape[0], dtype=np.int64),
            "side": np.where(oi[:, OI_SIDE] > 0, "buy", "sell"),
            "kind": np.where(oi[:, OI_KIND] == MARKET, "market", "limit"),
            "tif": [_TIF_NAMES[int(c)] for c in oi[:, OI_TIF]],
            "slot": oi[:, OI_SLOT],
            "price": of[:, OF_PRICE],
            "size": of[:, OF_SIZE],
            "filled": filled,
            "remaining": np.where(status == RESTING, of[:, OF_REM], 0.0),
            "avg_price": avg,
            "fees": of[:, OF_FEES],
            "status": [_STATUS_NAMES[int(c)] for c in status],
            "reason": [_REASON_NAMES[int(c)] for c in oi[:, OI_REASON]],
            "emitted": ts(OI_EMIT),
            "arrived": ts(OI_ARRIVE),
            "cancel_emitted": ts(OI_CANCEL_EMIT),
            "ended": ts(OI_END),
            "queue_ahead": of[:, OF_QUEUE0],
            "mid_at_emit": of[:, OF_MID],
        }
    )


def run_book(
    data: BookData, strategy: BookStrategy, config: BookConfig | None = None
) -> BookResult:
    """Simule `strategy` contre le carnet et les transactions de `data`."""
    if not isinstance(data, BookData):
        raise TypeError("run_book : data doit être un BookData")
    if not isinstance(strategy, BookStrategy):
        raise TypeError("run_book : strategy doit être un BookStrategy")
    cfg = config or BookConfig()
    args = strategy.resolve_args(data)
    max_pos = np.inf if cfg.max_position is None else float(cfg.max_position)
    of, oi, ff, fi, w_eq, w_pos, w_cash, acct, mid, stats = _simulate(
        data.book_ts,
        data.bid_px,
        data.bid_sz,
        data.ask_px,
        data.ask_sz,
        data.trade_ts,
        data.trade_px,
        data.trade_sz,
        data.trade_side,
        float(cfg.init_cash),
        float(cfg.maker_fee),
        float(cfg.taker_fee),
        np.int64(cfg.entry_latency),
        np.int64(cfg.cancel_latency),
        np.int64(cfg.wake_interval),
        np.int64(_TIF_CODES[cfg.quote_tif]),
        bool(cfg.cross_fills),
        max_pos,
        np.int64(cfg.levels),
        strategy.fn,
        args,
    )
    wake_ts = data.book_ts[0] + np.arange(w_eq.shape[0], dtype=np.int64) * cfg.wake_interval
    index = pd.DatetimeIndex(pd.to_datetime(wake_ts, unit="ns", utc=True), name="timestamp")
    fills = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(fi[:, 0], unit="ns", utc=True),
            "order_id": fi[:, 1],
            "side": np.where(fi[:, 2] > 0, "buy", "sell"),
            "price": ff[:, 0],
            "size": ff[:, 1],
            "fee": ff[:, 2],
            "liquidity": np.where(fi[:, 3] == MAKER, "maker", "taker"),
        }
    )
    stat_names = ("trades", "snapshots", "arrivals", "wakes", "end_ts", "events")
    return BookResult(
        fills=fills,
        orders=_orders_frame(of, oi),
        equity=pd.Series(w_eq, index=index, name="equity"),
        position=pd.Series(w_pos, index=index, name="position"),
        cash=pd.Series(w_cash, index=index, name="cash"),
        config=cfg,
        strategy_name=strategy.name,
        strategy_params=dict(strategy.params),
        data_info={
            "symbol": data.symbol,
            "source": data.source,
            "tick_size": data.tick_size,
            "depth": data.depth,
            "n_snapshots": data.n_snapshots,
            "n_trades": data.n_trades,
            "start": str(pd.Timestamp(int(data.book_ts[0]), unit="ns", tz="UTC")),
            "end": str(pd.Timestamp(int(stats[4]), unit="ns", tz="UTC")),
        },
        final_cash=float(acct[0]),
        final_position=float(acct[1]),
        final_mid=float(mid),
        stats={k: int(v) for k, v in zip(stat_names, stats, strict=True)},
    )


def run_book_sweep(
    data: BookData,
    strategy_factory: Callable[..., BookStrategy],
    grid: Mapping[str, Sequence[Any]],
    config: BookConfig | None = None,
    *,
    n_jobs: int | None = None,
    timeframe: str = "1m",
) -> pd.DataFrame:
    """Un passage par combinaison de `grid`, en parallèle (threads, noyau sans GIL).

    Renvoie une ligne par combinaison : paramètres puis `BookResult.summary`. Le
    meilleur résultat d'un balayage est un résultat dans l'échantillon.
    """
    if not grid:
        raise ValueError("run_book_sweep : grille vide")
    names = list(grid)
    combos = [dict(zip(names, values, strict=True)) for values in itertools.product(*grid.values())]
    if not combos:
        raise ValueError("run_book_sweep : grille sans combinaison")
    strategies = [strategy_factory(**combo) for combo in combos]

    def one(strategy: BookStrategy) -> pd.Series:
        return run_book(data, strategy, config).summary(timeframe)

    # premier passage seul : la compilation numba a lieu une fois, hors des threads
    rows = [one(strategies[0])]
    workers = n_jobs or min(len(strategies) - 1, os.cpu_count() or 1)
    if len(strategies) > 1:
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            rows.extend(pool.map(one, strategies[1:]))
    table = pd.DataFrame([r.to_numpy() for r in rows], columns=rows[0].index)
    params = pd.DataFrame(combos)
    return pd.concat([params, table], axis=1)


# --------------------------------------------------------------------------- #
# Stratégies fournies
# --------------------------------------------------------------------------- #


@njit(cache=True)
def _market_maker_quote(
    now,
    position,
    cash,
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    last_trade_px,
    live_bid_sz,
    live_ask_sz,
    want_bid_px,
    want_bid_sz,
    want_ask_px,
    want_ask_sz,
    tick,
    offset_ticks,
    size,
    skew_ticks_per_unit,
    max_position,
):  # pragma: no cover - numba
    b0 = bid_px[0]
    a0 = ask_px[0]
    if not (np.isfinite(b0) and np.isfinite(a0)):
        return 0.0
    base_b = np.round(b0 / tick)
    base_a = np.round(a0 / tick)
    # long : les deux cotations baissent (on vend plus volontiers), short : l'inverse
    off_b = offset_ticks + skew_ticks_per_unit * position
    off_a = offset_ticks - skew_ticks_per_unit * position
    bid_t = base_b - np.ceil(off_b - 1e-9)
    ask_t = base_a + np.ceil(off_a - 1e-9)
    if bid_t >= base_a:
        bid_t = base_a - 1.0
    if ask_t <= base_b:
        ask_t = base_b + 1.0
    buy = min(size, max_position - position)
    sell = min(size, max_position + position)
    if buy > 0.0 and bid_t > 0.0:
        want_bid_px[0] = bid_t * tick
        want_bid_sz[0] = buy
    if sell > 0.0:
        want_ask_px[0] = ask_t * tick
        want_ask_sz[0] = sell
    return 0.0


def market_maker(
    size: float = 1.0,
    offset_ticks: float = 0.0,
    skew_ticks_per_unit: float = 0.0,
    max_position: float = np.inf,
) -> BookStrategy:
    """Teneur de marché : cote au meilleur bid/ask écarté de `offset_ticks`.

    Les deux cotations glissent de `skew_ticks_per_unit` ticks par unité de position
    (long : plus bas, short : plus haut), arrondies vers l'extérieur sur la grille et
    jamais croisées avec le carnet visible. Le côté qui augmenterait |position|
    au-delà de `max_position` est réduit, puis retiré.
    """
    if not size > 0 or not max_position > 0:
        raise ValueError("market_maker : size et max_position doivent être > 0")
    params = {
        "size": float(size),
        "offset_ticks": float(offset_ticks),
        "skew_ticks_per_unit": float(skew_ticks_per_unit),
        "max_position": float(max_position),
    }

    def args(data: BookData) -> tuple:
        return (
            data.tick_size,
            params["offset_ticks"],
            params["size"],
            params["skew_ticks_per_unit"],
            params["max_position"],
        )

    return BookStrategy(_market_maker_quote, args, "market_maker", params)


@njit(cache=True)
def _twap_quote(
    now,
    position,
    cash,
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    last_trade_px,
    live_bid_sz,
    live_ask_sz,
    want_bid_px,
    want_bid_sz,
    want_ask_px,
    want_ask_sz,
    quantity,
    start,
    slice_ns,
    n_slices,
    passive,
    sent,
):  # pragma: no cover - numba
    if now < start:
        return 0.0
    k = (now - start) // slice_ns + 1
    if k > n_slices:
        if passive:
            return 0.0  # fenêtre terminée : plus de cotation
        k = n_slices
    target = quantity * k / n_slices
    if not passive:
        delta = target - sent[0]
        if abs(delta) < 1e-12:
            return 0.0
        sent[0] = target
        return delta
    rest = target - position
    if quantity > 0 and rest > 0 and np.isfinite(bid_px[0]):
        want_bid_px[0] = bid_px[0]
        want_bid_sz[0] = rest
    elif quantity < 0 and rest < 0 and np.isfinite(ask_px[0]):
        want_ask_px[0] = ask_px[0]
        want_ask_sz[0] = -rest
    return 0.0


def twap(
    quantity: float,
    n_slices: int,
    start: Any = None,
    end: Any = None,
    passive: bool = False,
) -> BookStrategy:
    """Exécute `quantity` (signée) en `n_slices` tranches égales entre `start` et `end`.

    Par défaut (`start`/`end` à None) : du premier au dernier instantané. Tranche `i`
    due à `start + i * (end - start) / n_slices`. Mode marché : un ordre au marché par
    tranche au premier réveil qui suit ; le reste non servi d'un ordre au marché est
    perdu (`market_unfilled`). Mode `passive=True` : cote au meilleur prix de son côté
    la quantité due non encore exécutée (cible cumulée - position, position initiale
    supposée nulle), jusqu'à `end` ; ce qui n'est pas servi à `end` reste non exécuté.
    """
    if not np.isfinite(quantity) or quantity == 0:
        raise ValueError("twap : quantity non nulle requise")
    if int(n_slices) != n_slices or n_slices < 1:
        raise ValueError("twap : n_slices entier >= 1 requis")
    params = {"quantity": float(quantity), "n_slices": int(n_slices), "passive": bool(passive)}
    params.update({"start": None if start is None else str(start)})
    params.update({"end": None if end is None else str(end)})

    def args(data: BookData) -> tuple:
        t0 = int(data.book_ts[0]) if start is None else _to_ts_ns(start)
        t1 = int(max(data.book_ts[-1], data.trade_ts[-1] if data.n_trades else 0))
        t1 = t1 if end is None else _to_ts_ns(end)
        if t1 <= t0:
            raise ValueError("twap : end doit suivre start")
        slice_ns = max((t1 - t0) // int(n_slices), 1)
        return (
            float(quantity),
            np.int64(t0),
            np.int64(slice_ns),
            np.int64(n_slices),
            bool(passive),
            np.zeros(1),
        )

    return BookStrategy(_twap_quote, args, "twap", params)


@njit(cache=True)
def _scheduled_quote(
    now,
    position,
    cash,
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    last_trade_px,
    live_bid_sz,
    live_ask_sz,
    want_bid_px,
    want_bid_sz,
    want_ask_px,
    want_ask_sz,
    times,
    sizes,
    cursor,
):  # pragma: no cover - numba
    total = 0.0
    i = cursor[0]
    while i < times.shape[0] and times[i] <= now:
        total += sizes[i]
        i += 1
    cursor[0] = i
    return total


def scheduled_orders(times: Any, sizes: Any) -> BookStrategy:
    """Ordres au marché de tailles signées `sizes` émis aux instants `times`.

    Chaque ordre part au premier réveil d'horodatage >= son instant (les ordres dus
    au même réveil sont regroupés) : choisir `wake_interval` en conséquence. Sert à
    rejouer contre le carnet les ordres d'une stratégie sur barres (par exemple les
    ordres de `kernel`, datés à l'instant où leur signal est connu) pour mesurer le
    glissement réel (`summary()['market_slippage_bps']`).
    """
    t = _to_ns_array(times).reshape(-1)
    s = np.asarray(sizes, dtype=np.float64).reshape(-1)
    if t.shape != s.shape:
        raise ValueError("scheduled_orders : times et sizes de même taille")
    if t.size and np.any(np.diff(t) < 0):
        raise ValueError("scheduled_orders : times doit être croissant")
    if not np.all(np.isfinite(s)):
        raise ValueError("scheduled_orders : tailles finies attendues")
    params = {"n_orders": int(t.size), "total_buy": float(s[s > 0].sum())}
    params["total_sell"] = float(-s[s < 0].sum())
    return BookStrategy(
        _scheduled_quote, (t, s, np.zeros(1, dtype=np.int64)), "scheduled_orders", params
    )
