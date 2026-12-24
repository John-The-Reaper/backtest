"""backtest_lib : recherche et simulation quantitatives multi-actifs.

Le paquet est rangé par rôle : `data`, `strategy`, `indicators` et `portfolio` à la
racine, les moteurs dans `simulation/`, la mesure et la validation dans `evaluation/`,
les expériences enregistrées dans `runs/`, la recherche de paires dans `research/`,
l'exécution barre par barre contre un broker dans `live/`.
Tout se charge à la demande depuis la racine (`from backtest_lib import run_backtest,
metrics, lob`), pour que `import backtest_lib` reste léger : vectorbt et matplotlib ne
sont importés que si l'on s'en sert.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.2.0"

# nom public -> sous-module qui le définit
_EXPORTS = {
    "MarketData": "data",
    "OrderRule": "strategy",
    "Orders": "strategy",
    "OrderSlots": "strategy",
    "Signals": "strategy",
    "Strategy": "strategy",
    "Weights": "strategy",
    "BookConfig": "simulation.lob",
    "BookData": "simulation.lob",
    "BookResult": "simulation.lob",
    "BookStrategy": "simulation.lob",
    "run_book": "simulation.lob",
    "run_book_sweep": "simulation.lob",
    "BacktestConfig": "simulation.engine",
    "BacktestResult": "simulation.engine",
    "run_backtest": "simulation.engine",
    "SweepResult": "evaluation.sweep",
    "run_sweep": "evaluation.sweep",
    "WalkForwardResult": "evaluation.walkforward",
    "walk_forward": "evaluation.walkforward",
    "save_run": "runs.store",
}
# sous-module public -> son emplacement dans le paquet
_SUBMODULES = {
    "capacity": "evaluation.capacity",
    "data": "data",
    "engine": "simulation.engine",
    "experiment": "runs.experiment",
    "indicators": "indicators",
    "kernel": "simulation.kernel",
    "live": "live",
    "lob": "simulation.lob",
    "metrics": "evaluation.metrics",
    "order_engine": "simulation.order_engine",
    "portfolio": "portfolio",
    "report": "evaluation.report",
    "research": "research",
    "store": "runs.store",
    "strategies": "strategies",
    "strategy": "strategy",
    "sweep": "evaluation.sweep",
    "threads": "threads",
    "timing": "evaluation.timing",
    "validation": "evaluation.validation",
    "walkforward": "evaluation.walkforward",
}

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "BookConfig",
    "BookData",
    "BookResult",
    "BookStrategy",
    "MarketData",
    "OrderRule",
    "OrderSlots",
    "Orders",
    "Signals",
    "Strategy",
    "SweepResult",
    "WalkForwardResult",
    "Weights",
    "__version__",
    "capacity",
    "data",
    "engine",
    "experiment",
    "indicators",
    "kernel",
    "live",
    "lob",
    "metrics",
    "order_engine",
    "portfolio",
    "report",
    "research",
    "run_backtest",
    "run_sweep",
    "save_run",
    "store",
    "strategies",
    "strategy",
    "sweep",
    "threads",
    "timing",
    "validation",
    "walk_forward",
    "walkforward",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(f"{__name__}.{_EXPORTS[name]}")
        return getattr(module, name)
    if name in _SUBMODULES:
        return import_module(f"{__name__}.{_SUBMODULES[name]}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return __all__
