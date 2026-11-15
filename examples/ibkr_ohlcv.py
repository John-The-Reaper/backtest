from data_manager import DataManager, IBKRProvider

provider = IBKRProvider(port=4002)
dm = DataManager(provider)

df = dm.get("MSTR", "1h", "10d")
print(df.head())
print(df.tail())
print(f"\n{len(df)} bougies | {df.index.min()} -> {df.index.max()}")

provider.disconnect()
