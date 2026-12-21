# Exécution live (paper / réel)

Ce paquet envoie de vrais ordres. Il n'est relié à aucune stratégie : rien dans
`backtest_lib` ne l'appelle.

[Retour au README](../README.md)

Le package [`broker`](../src/broker/) ajoute une couche d'execution d'ordres reels, totalement decouplee du backtest. Une interface unique (`Broker`) pour les 3 brokers supportes :

- **`BinanceBroker`** (spot) via `ccxt` — testnet `binance.vision` quand `paper=True`
- **`IBKRBroker`** via `ib_insync` — TWS / IB Gateway paper (port 7497 / 4002) quand `paper=True`
- **`SaxoBroker`** via REST OpenAPI — endpoint `gateway.saxobank.com/sim/openapi` quand `paper=True`

Les ordres, positions et balances sont normalises dans des dataclasses (`Order`, `Position`, `Balance`, `Fill`) et toutes les exceptions natives sont wrappees dans `BrokerError` et ses sous-classes (`AuthError`, `InsufficientFunds`, `InvalidOrder`, `OrderNotFound`, `SymbolNotFound`, `RateLimited`, `BrokerConnectionError`).

Credentials via `.env` (voir `.env.example`) :

```text
BINANCE_API_KEY=...
BINANCE_API_SECRET=...
IBKR_HOST=127.0.0.1
IBKR_PORT=7497
IBKR_CLIENT_ID=
SAXO_ACCESS_TOKEN=...
SAXO_ACCOUNT_KEY=
```

Exemple minimal (testnet Binance) :

```python
from broker import BinanceBroker, OrderSide, OrderType

bro = BinanceBroker(paper=True)              # lit .env
bro.validate("BTC/USDT")

mkt = bro.place_order("BTC/USDT", OrderSide.BUY, 0.001, OrderType.MARKET)
print(bro.get_position("BTC/USDT"))

lmt = bro.place_order("BTC/USDT", OrderSide.SELL, 0.001, OrderType.LIMIT, price=200_000)
bro.cancel_order(lmt.id, symbol="BTC/USDT")

print(bro.get_balance())
```

Voir [`examples/live_broker_demo.py`](../examples/live_broker_demo.py).

## Smart entry (marchés illiquides)

Pour entrer en position au meilleur prix possible sans rester pendu indefiniment, chaque broker expose `smart_buy` / `smart_sell` :

```python
bro.smart_buy("AAPL", 10, max_wait_s=10, steps=3, allow_market_fallback=True)
```

- **IBKR** : utilise le type d'ordre natif `MIDPRICE` (execution au mid NBBO ou mieux), puis fallback `MARKET` au bout de `max_wait_s` si pas rempli.
- **Binance / Saxo** : *climbing limit* — lit le quote, poste un LIMIT au mid, grimpe en `steps` paliers vers l'ask (BUY) ou le bid (SELL), avec fallback `MARKET` final.

Si `allow_market_fallback=False`, leve `InvalidOrder` si la quantite restante n'est pas remplie dans le temps imparti (utile pour ne jamais payer le spread complet).

**Pre-market / after-hours IBKR** : passer `outside_rth=True` au `smart_buy`/`smart_sell`. Sur IBKR, ca bypass le MIDPRICE natif (qu'IBKR refuse hors RTH) et utilise le climb LIMIT generique avec le flag `outsideRth=True` propage a chaque ordre. Le fallback final devient LIMIT cross-spread au lieu de MARKET (que IBKR refuse aussi en extended hours). Sur Binance/Saxo, le flag est ignore (crypto 24/7 / pas d'equivalent direct OpenAPI Saxo V1).

## Faire tourner une stratégie contre un broker (`LiveRunner`)

`backtest_lib.live.LiveRunner` relie une stratégie du backtest à n'importe quel `Broker`.
À la clôture de chaque barre, `runner.step(data)` reçoit l'historique jusqu'à cette
barre, appelle `strategy.generate` comme `run_backtest`, lit la dernière ligne et en
déduit les ordres au marché qui amènent les positions du broker vers la cible. Ils sont
servis à la barre suivante : c'est l'hypothèse `execution="next_open"`, la seule acceptée.

```python
from backtest_lib import BacktestConfig
from backtest_lib.live import LiveRunner, PaperBroker
from backtest_lib.strategies import ZScoreReversion

config = BacktestConfig(init_cash=1000.0, fees=0.001, slippage=0.0005)
broker = PaperBroker(cash=3000.0, fees=config.fees, slippage=config.slippage)
runner = LiveRunner(ZScoreReversion(window=12, entry=1.5), broker, config, send=True)

# à chaque nouvelle barre : le broker papier sert les ordres en attente, puis le runner décide
broker.on_bar(time_ms, {"BTC/USDT": (open_, high, low, close), ...})
runner.step(historique_jusqu_a_cette_barre)
```

- `send=False` (défaut) : les ordres sont calculés et notés dans `runner.journal`, rien
  n'est placé. Avec un broker réel, `send=True` envoie de vrais ordres.
- Dimensionnement identique au moteur : sous-compte virtuel de `init_cash` par actif en
  `portfolio="independent"`, poids du capital du compte en compte partagé.
- `PaperBroker` exécute en mémoire : marché à l'ouverture suivante avec glissement et frais,
  limite si la barre touche son prix, ventes avant achats.
- Seulement `Signals` et `Weights` : `Orders`, `OrderSlots` et `OrderRule` ne sont pas
  reliés.

`tests/live/test_runner.py` vérifie la parité : la même stratégie, rejouée barre par
barre sur le broker papier, passe les mêmes ordres aux mêmes barres que `run_backtest`,
avec un capital final égal à quelques millièmes près. L'écart vient des quantités : le
runner les calcule sur la clôture, le moteur sur l'ouverture suivante.

