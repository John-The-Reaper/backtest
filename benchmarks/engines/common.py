"""Socle commun des adaptateurs : données, épreuves, chronomètre. Ne dépend que de numpy.

Chaque adaptateur déclare ses épreuves sous la forme `(préparer, lancer)` :

- `préparer(d)` convertit les données au format du moteur. Hors chronomètre, durée notée à part.
- `lancer(état)` simule et renvoie `(capital final / capital initial, nombre d'ordres)`, le
  premier étant un tableau par actif, ou un seul nombre pour un compte partagé.

Les signaux sont calculés une fois, à l'avance, et donnés tels quels à tous les moteurs. Les
positions sont soldées avant la dernière barre : le capital final est donc de l'argent
disponible, qui ne dépend pas de la façon dont chaque moteur valorise une position ouverte.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from importlib import metadata
from statistics import median
from types import SimpleNamespace

import numpy as np

FEE, SLIP = 0.001, 0.0005
STOP, TARGET = 0.02, 0.03
BUDGET_S = 20.0  # temps maximal passé à répéter une mesure à chaud
GRIDS = {
    12: ([12, 24, 48, 96], [1.5, 2.0, 2.5]),
    48: (list(range(12, 108, 12)), [1.0, 1.4, 1.8, 2.2, 2.6, 3.0]),
    192: (list(range(12, 108, 6)), [1 + 0.2 * k for k in range(12)]),
}


def load(path: str) -> SimpleNamespace:
    with np.load(path) as stored:
        return SimpleNamespace(**{name: stored[name] for name in stored.files})


def combos(n: int) -> list[tuple[int, float]]:
    windows, entries = GRIDS[n]
    return [(w, e) for w in windows for e in entries]


def zscore(close: np.ndarray, window: int) -> np.ndarray:
    """Z-score glissant par sommes cumulées, pour les moteurs sans indicateur équivalent."""
    x = close - close.mean(axis=0)
    total = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    square = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x * x]), axis=0)
    mean = (total[window:] - total[:-window]) / window
    var = (square[window:] - square[:-window]) / window - mean * mean
    out = np.full_like(x, np.nan)
    out[window - 1 :] = (x[window - 1 :] - mean) / np.sqrt(np.maximum(var, 1e-300))
    return out


def main(package: str, tasks: dict, wait=lambda: 0.0) -> None:
    """`python <adaptateur>.py <épreuve> <données.npz>` : une épreuve, un processus, un JSON.

    `wait` renvoie les secondes d'attente que le moteur s'impose depuis son démarrage.
    """
    if len(sys.argv) < 3:
        print(json.dumps(sorted(tasks)))
        return
    name, data = sys.argv[1], load(sys.argv[2])
    prepare, run = tasks[name]
    start = time.perf_counter()
    state = prepare(data)
    prepared = time.perf_counter() - start
    start = time.perf_counter()
    final, orders = run(state)
    cold = time.perf_counter() - start
    times, waits, begun = [], [], time.perf_counter()
    while len(times) < 3 or (len(times) < 30 and time.perf_counter() - begun < BUDGET_S):
        waited, start = wait(), time.perf_counter()
        run(state)
        times.append(time.perf_counter() - start)
        waits.append(wait() - waited)
        if time.perf_counter() - begun > 3 * BUDGET_S:
            break
    print(
        "@@"
        + json.dumps(
            {
                "version": metadata.version(package),
                "préparation_ms": prepared * 1e3,
                "froid_ms": cold * 1e3,
                "chaud_ms": median(times) * 1e3,
                "mesures": len(times),
                "attente_ms": median(waits) * 1e3,
                "mémoire_mo": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                "final": np.atleast_1d(np.asarray(final, dtype=float)).tolist(),
                "ordres": None if orders is None else int(orders),
            }
        )
    )
