"""Common market-data acquisition package.

Provider classes are imported lazily so installing one optional integration
does not require installing every provider SDK.
"""

from typing import Any

from .manager import DataManager
from .providers.base import Provider

__all__ = [
    "AlpacaProvider",
    "CCXTProvider",
    "DukascopyProvider",
    "DataManager",
    "EToroProvider",
    "IBKRProvider",
    "MassiveProvider",
    "Provider",
    "YFinanceProvider",
]


def __getattr__(name: str) -> Any:
    modules = {
        "AlpacaProvider": (".providers.alpaca_provider", "AlpacaProvider"),
        "CCXTProvider": (".providers.ccxt_provider", "CCXTProvider"),
        "DukascopyProvider": (".providers.dukascopy_provider", "DukascopyProvider"),
        "EToroProvider": (".providers.etoro_provider", "EToroProvider"),
        "IBKRProvider": (".providers.ibkr_provider", "IBKRProvider"),
        "MassiveProvider": (".providers.massive_provider", "MassiveProvider"),
        "YFinanceProvider": (".providers.Yfinance_provider", "YFinanceProvider"),
    }
    if name not in modules:
        raise AttributeError(name)
    module_name, attribute = modules[name]
    from importlib import import_module

    return getattr(import_module(module_name, __name__), attribute)
