from data_manager import AlpacaProvider, DataManager

# Cles via env (APCA_API_KEY_ID / APCA_API_SECRET_KEY) ou en dur:
# provider = AlpacaProvider(api_key="...", secret_key="...")
provider = AlpacaProvider()
dm = DataManager(provider)

df = dm.get("AAPL", "1h", "30j")
print(df.head())
print(df.tail())
print(f"\n{len(df)} bougies | {df.index.min()} -> {df.index.max()}")
