from data_manager import DataManager, YFinanceProvider

dm = DataManager(YFinanceProvider())
df = dm.get("MSTR", "1d", "1y")

print(df.head())
print(df.tail())
print(f"\n{len(df)} bougies | {df.index.min()} -> {df.index.max()}")
