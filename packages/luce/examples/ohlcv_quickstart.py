from data_manager import CCXTProvider, DataManager, YFinanceProvider

#
#  Crypto explicite
dm = DataManager(CCXTProvider("binance"))
df = dm.get("BTC/USDT", "1h", "3mois")
df = dm.get("BTC/USDT", "1h", "2024-01-01", "2024-06-01")

# Crypto auto-fallback
dm = DataManager(CCXTProvider())  # essaie binance, bybit, kraken...
df = dm.get("SOL/USDT", "4h", "1an")

# Actions
dm = DataManager(YFinanceProvider())
df = dm.get("AAPL", "1d", "2y")
dfs = dm.get_many(["AAPL", "GOOGL"], "1d", "1y", max_workers=3)
