# Exécution live (paper / réel)

Ce paquet envoie de vrais ordres. Seul `noxa.live.LiveRunner` l'appelle depuis
`noxa`, et il n'envoie rien sans `send=True`.

[Retour au README](../README.md)

Le package [`noxa.broker`](../packages/noxa/src/noxa/broker/) ajoute une couche d'execution d'ordres reels, totalement decouplee du backtest. Une interface unique (`Broker`) pour les 3 brokers supportes :

- **`BinanceBroker`** (spot) via `ccxt` — testnet `binance.vision` quand `paper=True`
- **`IBKRBroker`** via `ib_insync` — TWS / IB Gateway paper (port 7497 / 4002) quand `paper=True`
- **`SaxoBroker`** via REST OpenAPI — endpoint `gateway.saxobank.com/sim/openapi` quand `paper=True`

Les ordres, positions et balances sont normalises dans des dataclasses (`Order`, `Position`, `Balance`) et toutes les exceptions natives sont wrappees dans `BrokerError` et ses sous-classes (`AuthError`, `InsufficientFunds`, `InvalidOrder`, `OrderNotFound`, `SymbolNotFound`, `RateLimited`, `BrokerConnectionError`).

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

`IBKRBroker` refuse un port qui contredit `paper` : 7497 et 4002 sont ceux d'un compte paper,
7496 et 4001 ceux d'un compte réel. Avec `IBKR_PORT=7497` dans `.env`, `paper=False` lève donc
une erreur. Un port personnalisé n'est pas vérifié.

L'identifiant d'un ordre IBKR est `<clientId>-<numéro>`, car chaque client a sa propre
numérotation. Seul le client qui a placé un ordre peut l'annuler : fixer `IBKR_CLIENT_ID` pour
qu'un `LiveRunner` relancé puisse encore annuler ses ordres (il est aléatoire par défaut).

Une machine qui ne fait que trader peut s'installer sans les outils de développement
(ni pytest, ni ruff, ni vectorbt) :

```bash
uv sync --locked --no-dev
```

`SaxoBroker` n'accepte qu'un symbole identique à celui de Saxo : `T`, ou `T:xnys` quand
plusieurs places le cotent (l'erreur les liste).

Exemple minimal (testnet Binance) :

```python
from noxa.broker import BinanceBroker, OrderSide, OrderType

bro = BinanceBroker(paper=True)              # lit .env
bro.validate("BTC/USDT")

mkt = bro.place_order("BTC/USDT", OrderSide.BUY, 0.001, OrderType.MARKET)
print(bro.get_position("BTC/USDT"))

lmt = bro.place_order("BTC/USDT", OrderSide.SELL, 0.001, OrderType.LIMIT, price=200_000)
bro.cancel_order(lmt.id, symbol="BTC/USDT")

print(bro.get_balance())
```

Voir [`examples/live_broker_demo.py`](../packages/noxa/examples/live_broker_demo.py).

## Smart entry (marchés illiquides)

Pour entrer en position au meilleur prix possible sans rester pendu indefiniment, chaque broker expose `smart_buy` / `smart_sell` :

```python
bro.smart_buy("AAPL", 10, max_wait_s=10, steps=3, allow_market_fallback=True)
```

- **IBKR** : utilise le type d'ordre natif `MIDPRICE` (execution au mid NBBO ou mieux), puis fallback `MARKET` au bout de `max_wait_s` si pas rempli.
- **Binance / Saxo** : *climbing limit* — lit le quote, poste un LIMIT au mid, grimpe en `steps` paliers vers l'ask (BUY) ou le bid (SELL), avec fallback `MARKET` final.

Avant de renvoyer un ordre, l'annulation du precedent est confirmee par une relecture. Sans etat final au bout de 5 s, `BrokerError` est levee et rien d'autre n'est envoye : verifier l'ordre chez le broker.

Si `allow_market_fallback=False`, leve `InvalidOrder` si la quantite restante n'est pas remplie dans le temps imparti (utile pour ne jamais payer le spread complet).

**Pre-market / after-hours IBKR** : passer `outside_rth=True` au `smart_buy`/`smart_sell`. Sur IBKR, ca bypass le MIDPRICE natif (qu'IBKR refuse hors RTH) et utilise le climb LIMIT generique avec le flag `outsideRth=True` propage a chaque ordre. Le fallback final devient LIMIT cross-spread au lieu de MARKET (que IBKR refuse aussi en extended hours). Sur Binance/Saxo, le flag est ignore (crypto 24/7 / pas d'equivalent direct OpenAPI Saxo V1).

## Faire tourner une stratégie contre un broker (`LiveRunner`)

`noxa.live.LiveRunner` relie une stratégie du backtest à n'importe quel `Broker`.
À la clôture de chaque barre, `runner.step(data)` reçoit l'historique jusqu'à cette
barre, appelle `strategy.generate` comme `run_backtest`, lit la dernière ligne et en
déduit les ordres au marché qui amènent les positions du broker vers la cible. Ils sont
servis à la barre suivante : c'est l'hypothèse `execution="next_open"`, la seule acceptée.

```python
from noxa import BacktestConfig
from noxa.live import LiveRunner, PaperBroker
from noxa.strategies import ZScoreReversion

config = BacktestConfig(init_cash=1000.0, fees=0.001, slippage=0.0005)
broker = PaperBroker(cash=3000.0, fees=config.fees, slippage=config.slippage)
runner = LiveRunner(ZScoreReversion(window=12, entry=1.5), broker, config, send=True)

# à chaque nouvelle barre : le broker papier sert les ordres en attente, puis le runner décide
broker.on_bar(time_ms, {"BTC/USDT": (open_, high, low, close), ...})
runner.step(historique_jusqu_a_cette_barre)
```

- `send=False` (défaut) : les ordres sont calculés et notés dans `runner.journal`, rien
  n'est placé. Avec un broker réel, `send=True` envoie de vrais ordres.
- L'historique donné à `step` commence toujours à la même barre et s'allonge : une fenêtre
  glissante (« les 500 dernières barres ») oublierait les entrées anciennes et créerait de faux
  ordres. Elle est refusée, y compris après un redémarrage avec `state_path`.
- Les réglages que le runner n'applique pas sont refusés : `sl_stop`, `tp_stop`, `trail_stop`,
  `leverage`, `allow_short`, `rebalance_tolerance`, `max_participation`, `asset_fees`,
  `asset_slippage`. Les hypothèses sur le marché (impact, emprunt, liquidation...) sont acceptées
  et sans effet.
- En compte partagé, le capital est compté dans `quote_currency`. Sans elle, la devise est
  déduite des symboles (`BTC/USDT` : USDT) ou du solde unique ; en cas de doute, erreur.
- En comptes séparés, une position déjà dans le bon sens n'est jamais ajustée. Quand le broker
  prend ses frais dans l'actif acheté (Binance spot), le sous-compte retient la quantité
  réellement reçue.
- Dimensionnement identique au moteur : sous-compte virtuel de `init_cash` par actif en
  `portfolio="independent"`, poids du capital du compte en compte partagé.
- Un seul ordre à la fois par actif : tant qu'un ordre reste ouvert chez le broker, rien
  d'autre ne part sur cet actif (un avertissement est journalisé) et la décision est
  reprise une fois l'ordre soldé. Un ordre posé à la main sur le même actif bloque donc
  aussi la stratégie. Le runner n'annule un ordre que lors d'un arrêt
  (voir les garde-fous).
- `PaperBroker` exécute en mémoire : marché à l'ouverture suivante avec glissement et frais,
  limite si la barre touche son prix, ventes avant achats.
- Seulement `Signals` et `Weights` : `Orders`, `OrderSlots` et `OrderRule` ne sont pas
  reliés.

### Reprise après arrêt et envois en erreur

```python
runner = LiveRunner(strategy, broker, config, send=True, state_path="etat/zscore_btc.json")
```

Avec `state_path`, les sous-comptes, les derniers poids émis, les consignes reportées et les
ordres en attente sont écrits sur disque avant et après chaque envoi, puis relus au
démarrage. Sans lui, tout est perdu à l'arrêt, sauf les ordres ouverts, relus chez le broker.

- Un fichier par runner. Il est refusé si la stratégie, ses paramètres, la configuration ou
  le broker ont changé : prendre un autre fichier pour repartir de zéro.
- `send=False` lit l'état mais ne l'écrit jamais.
- Un poids cible donné pendant l'arrêt est appliqué au redémarrage, au prix du moment.
- Le `PaperBroker` vit en mémoire : ses positions ne survivent pas à l'arrêt du processus.

| Erreur à l'envoi | Traitement |
|---|---|
| Refus : solde, ordre invalide, symbole, quota, authentification | Rien n'est parti ; la décision est reprise à la barre suivante. |
| Autre `BrokerError` (réseau...) ou arrêt pendant l'envoi | Envoi incertain : à la barre suivante, l'ordre est cherché par son identifiant client parmi les ordres ouverts, sinon son exécution est déduite du mouvement de la position. Il n'est renvoyé que si rien n'a bougé. |

Une erreur sur un actif n'arrête pas les autres ; elle est notée dans `PlannedOrder.error` et
journalisée. Une exécution déduite de la position est comptée au prix de décision, faute du
vrai prix. Un achat ou une vente à la main sur le même actif fausse cette déduction, et deux
runners ne doivent pas partager un actif.

### Garde-fous de risque

```python
from noxa.live import RiskLimits

limits = RiskLimits(max_loss=0.10, max_order_value=500.0, kill_file="etat/STOP", on_halt="flatten")
runner = LiveRunner(strategy, broker, config, send=True, state_path="etat/run.json", limits=limits)
```

| Limite | Effet |
|---|---|
| `max_loss` | Arrêt quand le capital a perdu cette fraction depuis le premier `step`. En comptes séparés, le capital est la somme des sous-comptes ; sinon celui du compte chez le broker, où un retrait compte comme une perte et un dépôt en masque une. |
| `max_order_value` | Un ordre qui ouvre ou ajoute plus que cette valeur est refusé en entier et noté dans `journal` avec son motif. Le runner continue. |
| `kill_file` | Arrêt dès que ce fichier existe (`touch etat/STOP`). |

Aucune limite n'empêche de réduire une position ; un retournement bloqué ferme la position
sans ouvrir l'autre côté. Il n'y a **aucune limite par défaut**.

Après un arrêt, `on_halt="reduce_only"` (défaut) laisse la stratégie sortir de ses positions
sans en ouvrir : elles restent exposées tant qu'elle ne sort pas. `"flatten"` ferme au marché
toute position des actifs du panel, y compris achetée à la main. Dans les deux cas, les ordres
d'ouverture du runner encore en attente sont annulés.

- L'arrêt est conservé dans `state_path` : ni un redémarrage ni la suppression du fichier ne le
  lèvent. Seul `runner.resume()` le fait ; la perte repart alors du capital du moment et la
  dernière consigne de la stratégie est reprise.
- Les limites ne sont vérifiées que pendant `step(data)` et `guard(data)`. Appeler `guard`
  entre deux barres, avec des prix à jour, sinon l'arrêt attend la prochaine clôture.
- `runner.halt("motif")` arrête depuis le code ; les fermetures partent au `guard` suivant.
- La perte finale peut dépasser `max_loss` : gap, délai entre deux contrôles, glissement. Si le
  processus ou le broker est en panne, rien n'est fermé : ce n'est pas un stop chez le broker.

`packages/noxa/tests/live/test_runner.py` vérifie la parité : la même stratégie, rejouée barre par
barre sur le broker papier, passe les mêmes ordres aux mêmes barres que `run_backtest`,
avec un capital final égal à quelques millièmes près. L'écart vient des quantités : le
runner les calcule sur la clôture, le moteur sur l'ouverture suivante.
`packages/noxa/tests/live/test_open_orders.py` couvre les ordres servis en retard ou en plusieurs fois,
`packages/noxa/tests/live/test_recovery.py` la reprise et les envois en erreur,
`packages/noxa/tests/live/test_risk.py` les garde-fous, tous hors ligne.

