"""
Récupération du top 100 de stocks

"""

import json
from pathlib import Path

from luce import AlpacaProvider, DataManager

symbols = [t["symbol"] for t in json.load(open(Path(__file__).with_name("tickers_100.json")))["tickers"]]

dm = DataManager(AlpacaProvider())
dfs = dm.get_many(symbols, "1h", "10ans", max_workers=4)
