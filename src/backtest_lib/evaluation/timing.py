"""Le signal vaut-il quelque chose ? Deux tests du moment choisi par une stratégie.

- `forward_returns` : que fait le prix après chaque signal d'entrée, sans simulation ;
- `random_timing` : le backtest fait-il mieux que les mêmes signaux placés au hasard ?

Les deux se comparent au hasard de la même façon : la suite des signaux est décalée
circulairement dans le temps. Leur nombre, leur durée, leur regroupement et leur
simultanéité entre actifs restent les mêmes ; seul leur lien avec les prix est rompu.

Ces mesures regardent le futur : elles jugent un signal, elles ne doivent jamais en nourrir un.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import MarketData
from ..simulation.engine import EXECUTIONS, BacktestResult, simulate_returns
from ..strategy import Signals, Weights
from ..threads import map_tasks
from . import metrics
from .sweep import sweep_workers

_METRICS = ("total_return", "sharpe", "max_drawdown")


def forward_returns(
    data: MarketData,
    signals: Signals,
    horizons: Sequence[int] = (1, 4, 24),
    *,
    execution: str = "next_open",
) -> pd.DataFrame:
    """Rendement brut (sans frais) dans les `h` barres qui suivent chaque signal d'entrée.

    Un signal resté vrai plusieurs barres de suite compte une fois, à sa première barre.
    L'entrée se fait comme dans le moteur (`execution`), la sortie à la clôture `h` barres
    plus tard. Le rendement d'un short est compté dans son sens : positif si le prix baisse.

    Une ligne par sens et par horizon :

    - `signals` : signaux mesurés (ceux dont l'horizon dépasse les données sont écartés) ;
    - `mean`, `median`, `hit_rate` : rendement moyen, médian, part de rendements positifs ;
    - `baseline` : rendement moyen des mêmes actifs sur toutes les barres, signal ou pas ;
    - `excess` : `mean - baseline`, ce que le signal ajoute à la dérive du marché ;
    - `p_value` : part des décalages circulaires dont l'écart atteint `excess` (tous les
      décalages sont comptés, y compris le nul). Petite : le hasard explique mal l'écart.

    Chaque ligne est un test : en regarder vingt et garder la meilleure donne un « bon »
    résultat par hasard. `mean` doit aussi dépasser le coût d'un aller-retour.
    """
    if not isinstance(signals, Signals):
        raise TypeError("forward_returns attend des Signals (sortie de strategy.generate)")
    if execution not in EXECUTIONS:
        raise ValueError(f"execution doit être dans {EXECUTIONS}")
    horizons = [int(h) for h in horizons]
    if not horizons or min(horizons) < 1:
        raise ValueError("les horizons doivent être >= 1 barre")

    sides = [("long", 1.0, signals.entries)]
    if signals.has_shorts:
        sides.append(("short", -1.0, signals.short_entries))
    rows = []
    for side, sign, entries in sides:
        starts = _first_bars(_aligned(entries, data))
        for h in horizons:
            forward = sign * _forward(data, h, execution)
            rows.append({"side": side, "horizon": h, **_study(forward, starts)})
    return pd.DataFrame(rows).set_index(["side", "horizon"])


def _aligned(frame: pd.DataFrame, data: MarketData) -> np.ndarray:
    if not frame.index.equals(data.index) or list(frame.columns) != data.symbols:
        raise ValueError("les signaux n'ont pas les barres et les symboles du panel")
    return frame.fillna(False).to_numpy(dtype=bool)


def _first_bars(active: np.ndarray) -> np.ndarray:
    """Vrai à la première barre de chaque suite de signaux vrais."""
    starts = active.copy()
    starts[1:] &= ~active[:-1]
    return starts


def _forward(data: MarketData, horizon: int, execution: str) -> np.ndarray:
    """Rendement d'une position ouverte sur le signal de `t` et tenue `horizon` barres."""
    close = data.close_values
    delay = 0 if execution == "same_close" else 1
    entry = data.open_values if execution == "next_open" else close
    # entrée à l'ouverture : la barre d'entrée est la première des `horizon` barres tenues
    last = delay + horizon - (execution == "next_open")
    out = np.full(close.shape, np.nan)
    n = len(close) - last
    if n > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:n] = close[last:] / entry[delay : delay + n] - 1.0
    out[~np.isfinite(out)] = np.nan
    return out


def _study(forward: np.ndarray, starts: np.ndarray) -> dict[str, float]:
    known = np.isfinite(forward)
    hits = starts & known
    count = int(hits.sum())
    if count == 0:
        return {"signals": 0} | dict.fromkeys(
            ("mean", "median", "hit_rate", "baseline", "excess", "p_value"), np.nan
        )
    # écart à la moyenne de l'actif : un décalage qui change la part de chaque actif ne
    # confond pas la dérive d'un actif avec l'effet du signal
    drift = np.where(known, forward, 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    gap = np.where(known, forward - drift, 0.0)
    values = forward[hits]
    excess = float(gap[hits].mean())

    # pour chaque décalage k : somme de gap[t + k] sur les signaux t, et leur nombre
    n = len(forward)
    events = np.conj(np.fft.rfft(starts.astype(float), axis=0))
    total = np.fft.irfft((np.fft.rfft(gap, axis=0) * events).sum(axis=1), n)
    usable = np.rint(np.fft.irfft((np.fft.rfft(known.astype(float), axis=0) * events).sum(1), n))
    shifted = total[usable > 0] / usable[usable > 0]
    # marge d'arrondi de la FFT : le décalage nul doit toujours atteindre l'observé
    margin = 1e-9 * (abs(excess) + float(gap.std()))
    return {
        "signals": count,
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "hit_rate": float((values > 0).mean()),
        "baseline": float(values.mean()) - excess,
        "excess": excess,
        "p_value": float((shifted >= excess - margin).mean()),
    }


@dataclass
class RandomTimingResult:
    """Le run face aux mêmes signaux placés au hasard.

    `table` : une ligne par métrique, avec la valeur du run (`observed`), la médiane et
    les quantiles à 5 et 95 % des tirages, et `p_value`, la part des tirages au moins
    aussi bons (le run compris). `samples` : les métriques de chaque tirage.
    """

    table: pd.DataFrame
    samples: pd.DataFrame
    n_random: int


def random_timing(
    result: BacktestResult,
    *,
    n_random: int = 500,
    seed: int = 0,
    workers: int | None = None,
) -> RandomTimingResult:
    """Rejoue un run avec ses signaux décalés au hasard dans le temps.

    Chaque tirage garde les hypothèses du run (frais, glissement, stops, portefeuille) et
    la suite de ses signaux ou de ses poids, décalée circulairement d'un nombre de barres
    au hasard. Une stratégie acheteuse dans un marché haussier gagne aussi au hasard :
    c'est l'écart avec les tirages qui mesure le signal, pas son rendement.

    Des signaux sont décalés dans la période cotée de chaque actif ; des poids le sont tous
    ensemble, pour garder leur équilibre. Avec `trade_from`, seules les barres à partir de
    cette date sont décalées et mesurées.

    Limites : peu de trades, ou des positions très longues, donnent des tirages proches les
    uns des autres et un test peu sensible. Une p-valeur ne corrige pas le choix de
    paramètres : pour le meilleur d'un balayage, utiliser `validation.reality_check`. Les
    ordres explicites sont refusés : leurs prix n'ont pas de sens à une autre date.
    """
    output, data, config = result.output, result.data, result.config
    if not isinstance(output, Signals | Weights):
        raise TypeError("random_timing ne traite que les stratégies à Signals ou à Weights")
    if n_random < 1:
        raise ValueError("n_random doit être >= 1")
    if len(result.sim.order_idx) == 0:
        raise ValueError("Le run n'a passé aucun ordre : rien à comparer")
    n = len(data)
    start = 0 if result.trade_from is None else int(data.index.searchsorted(result.trade_from))
    if n - start < 3:
        raise ValueError("Il faut au moins 3 barres")
    spans = _quoted_spans(data, start) if isinstance(output, Signals) else None

    def simulate_shift(shift: int) -> np.ndarray:
        moved = _shift_output(output, shift, start, spans)
        return simulate_returns(
            data, moved, config, trade_from=result.trade_from, untraded=result.untraded
        )[start:]

    rng = np.random.default_rng(seed)
    shifts = rng.choice(np.arange(1, n - start), n_random, replace=n_random > n - start - 1)
    tasks = [int(k) for k in shifts]
    returns = map_tasks(
        simulate_shift, tasks, sweep_workers(result.strategy, config, workers, data)
    )

    def measure(columns: list[np.ndarray]) -> pd.DataFrame:
        frame = pd.DataFrame(np.column_stack(columns), index=data.index[start:])
        return metrics.summary(frame, result.ppy, risk_free=config.risk_free)[list(_METRICS)]

    observed = measure([result.sim.returns[start:]]).iloc[0]
    samples = measure(returns)
    samples.index = pd.Index(tasks, name="shift")
    # un tirage sans aucun trade n'a pas de Sharpe : il compte comme un Sharpe nul
    filled = samples.fillna(0.0)
    table = pd.DataFrame(
        {
            "observed": observed,
            "random_median": filled.median(),
            "random_q05": filled.quantile(0.05),
            "random_q95": filled.quantile(0.95),
            # toutes les métriques retenues sont meilleures quand elles sont plus grandes
            "p_value": ((filled >= observed).sum() + 1) / (n_random + 1),
        }
    )
    table.index.name = "metric"
    return RandomTimingResult(table=table, samples=samples, n_random=int(n_random))


def _quoted_spans(data: MarketData, start: int) -> list[tuple[int, int]]:
    """Barres [début, fin[ entre la première et la dernière clôture cotées de chaque actif."""
    quoted = np.isfinite(data.close_values)
    first = np.maximum(np.argmax(quoted, axis=0), start)
    return [(int(a), int(b) + 1) for a, b in zip(first, data.last_quotes, strict=True)]


def _shift_output(
    output: Signals | Weights, shift: int, start: int, spans: list[tuple[int, int]] | None
) -> Signals | Weights:
    def moved(frame: pd.DataFrame) -> pd.DataFrame:
        values = frame.to_numpy(copy=True)
        if spans is None:
            values[start:] = np.roll(values[start:], shift, axis=0)
        else:
            for col, (a, b) in enumerate(spans):
                if b > a:
                    values[a:b, col] = np.roll(values[a:b, col], shift)
        return pd.DataFrame(values, index=frame.index, columns=frame.columns, copy=False)

    names = [f.name for f in dataclasses.fields(output) if f.name != "indicators"]
    frames = {name: getattr(output, name) for name in names}
    return type(output)(**{k: None if f is None else moved(f) for k, f in frames.items()})
