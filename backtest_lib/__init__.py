"""backtest_lib : recherche et simulation quantitatives multi-actifs.

Les sous-modules sont chargés à la demande pour que `import backtest_lib` reste
léger (vectorbt et matplotlib ne sont importés que si l'on s'en sert).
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
    "Signals": "strategy",
    "Strategy": "strategy",
    "Weights": "strategy",
    "BookConfig": "lob",
    "BookData": "lob",
    "BookResult": "lob",
    "BookStrategy": "lob",
    "run_book": "lob",
    "run_book_sweep": "lob",
    "BacktestConfig": "engine",
    "BacktestResult": "engine",
    "run_backtest": "engine",
    "SweepResult": "sweep",
    "run_sweep": "sweep",
    "WalkForwardResult": "walkforward",
    "walk_forward": "walkforward",
    "save_run": "store",
}
_SUBMODULES = {
    "capacity",
    "data",
    "engine",
    "experiment",
    "indicators",
    "kernel",
    "lob",
    "metrics",
    "order_engine",
    "portfolio",
    "report",
    "research",
    "store",
    "strategies",
    "strategy",
    "sweep",
    "threads",
    "validation",
    "walkforward",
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
    "validation",
    "walk_forward",
    "walkforward",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(f"{__name__}.{_EXPORTS[name]}")
        return getattr(module, name)
    if name in _SUBMODULES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return __all__
