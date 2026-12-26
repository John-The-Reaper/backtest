"""OHLCV provider implementations, loaded lazily by SDK."""

from typing import Any

from .base import Provider

__all__ = [
    "AlpacaProvider",
    "CCXTProvider",
    "EToroProvider",
    "IBKRProvider",
    "MassiveProvider",
    "Provider",
    "YFinanceProvider",
]


def __getattr__(name: str) -> Any:
    modules = {
        "AlpacaProvider": (".alpaca_provider", "AlpacaProvider"),
        "CCXTProvider": (".ccxt_provider", "CCXTProvider"),
        "EToroProvider": (".etoro_provider", "EToroProvider"),
        "IBKRProvider": (".ibkr_provider", "IBKRProvider"),
        "MassiveProvider": (".massive_provider", "MassiveProvider"),
        "YFinanceProvider": (".Yfinance_provider", "YFinanceProvider"),
    }
    if name not in modules:
        raise AttributeError(name)
    module_name, attribute = modules[name]
    from importlib import import_module

    return getattr(import_module(module_name, __name__), attribute)
