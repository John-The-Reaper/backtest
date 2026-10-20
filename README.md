# data_manager

Couche commune d'acquisition de données de marché du projet Market Intelligence.

## Installation locale

```bash
uv sync --extra ibkr --extra dev
```

Les intégrations sont disponibles séparément avec les extras `ibkr`, `alpaca`,
`ccxt` et `yfinance`.

## OHLCV

L'API existante reste disponible :

```python
from data_manager import DataManager, YFinanceProvider

manager = DataManager(YFinanceProvider())
bars = manager.get("NVDA", "1d", "1an")
```

## Workflow local avec backtest et Codex

Ce dépôt est la source unique du paquet `market-data-manager` (import Python
`data_manager`). Le projet voisin `backtest` le référence en editable dans son
`pyproject.toml` ; son ancienne copie est archivée dans `backtest/legacy/`.

```bash
uv sync --extra dev
uv run python -c "import data_manager; print(data_manager.__file__)"
uv run --extra dev pytest -q
# Inclure les régressions CCXT sans accès réseau :
uv run --extra dev --extra ccxt pytest -q tests/test_ccxt_provider.py
```

Vérifier que le chemin affiché pointe dans ce dépôt. Ajouter les extras des
providers utilisés ; les scripts racine `test*.py` sont des expériences distinctes
de la suite offline `tests/`. `AGENTS.md` contient les conventions du projet.
Le skill à jour est dans `.agents/skills/data-manager/SKILL.md`, également exposé
au projet backtest et à l'ancien chemin `.claude/skills/data-manager/SKILL.md`
par des liens symboliques, pour conserver une seule version des instructions.

Les corrections de CCXT auto présentes dans l'ancienne copie backtest ont été
reportées ici : un exchange déjà compatible est réutilisé, et la source est
résolue pour chaque symbole avant toute lecture/écriture de cache. Les tests
offline vérifient le choix d'exchange et l'isolation des caches multi-symboles.

### eToro

`EToroProvider` utilise les endpoints de lecture de l'API publique eToro, sans SDK
supplémentaire. Deux identifiants sont nécessaires : clé publique de l'application
et clé utilisateur créée dans **Paramètres → Trading → API Key Management**.

Les conventions de variables d'environnement suivantes sont acceptées :

- `ETORO_API_KEY` (application) + `ETORO_USER_KEY` (utilisateur) ;
- `ETORO_PUBLIC_KEY` (application) + `ETORO_PRIVATE_KEY` (token utilisateur) ;
- `ETORO_PUBLIC_KEY` (application) + `ETORO_API_KEY` (utilisateur).

Si `ETORO_PUBLIC_KEY` existe, elle est prioritaire pour la clé d'application ;
pour la clé utilisateur, la priorité est `ETORO_USER_KEY`, puis `ETORO_PRIVATE_KEY`,
puis `ETORO_API_KEY` si une clé publique est définie. Les paramètres
explicites `api_key=` et `user_key=` priment sur les variables d'environnement.
Les variables doivent être exportées dans le shell qui lance Python ; le provider
ne charge pas automatiquement `.zshrc` ni `.env`.

```python
from data_manager import DataManager, EToroProvider

manager = DataManager(EToroProvider(side="bid"))
bars = manager.get("AAPL", "1d", "30d")
```

Pour utiliser l'environnement Python du projet et éviter l'ancienne copie du
paquet dans `backtest`, depuis `/home/faucheur/code/data_manager` :

```bash
uv run python examples/etoro_ohlcv.py AAPL --period 30d
uv run python examples/etoro_ohlcv.py AAPL --coverage
```

Intervalles acceptés : `1m`, `5m`, `10m`, `15m`, `30m`, `1h`, `4h`, `1d`, `1w`.
La résolution des tickers exige une correspondance exacte ; les identifiants
d'instrument sont conservés pendant la vie du provider. Les bougies sont paginées,
converties en OHLCV, triées et dédupliquées. Une réponse tronquée ou une pagination
bloquée lève `EToroDataError` avant l'écriture du cache. Un volume absent reste
`NaN`, sans volume zéro inventé.

`side="bid"` et `side="ask"` utilisent des caches distincts (`etoro_bid` et
`etoro_ask`). `both` est exclu car un DataFrame OHLCV représente un seul côté.
Ces séries sont les prix eToro du côté choisi ; vérifier leur adéquation au
backtest. L'historique réellement disponible dépend de l'instrument.
`provider.get_coverage("AAPL")` retourne les bornes disponibles par intervalle,
le nombre de bougies et la date de chargement (`loadedAt`). La plage demandée
n'est jamais décalée automatiquement si l'historique est ancien.

```python
provider = EToroProvider(side="ask")
coverage = provider.get_coverage("AAPL")
print(coverage["intervals"])  # firstCandle, lastCandle, candles, loadedAt
manager = DataManager(provider)
```

Validation réelle du **10 octobre 2026** : authentification avec
`ETORO_PUBLIC_KEY` + `ETORO_PRIVATE_KEY`, résolution AAPL (instrument 1001),
12 bougies journalières sur les 30 derniers jours, relecture identique du cache
Feather et pagination côté ask avec des pages de deux bougies. À cette date,
la dernière bougie journalière AAPL disponible était le **27 septembre 2026 à
21:00 UTC**, avec un `loadedAt` au 29 septembre : ce constat concerne cet
instrument et cet intervalle, pas l'ensemble des données eToro. Vérifier la
couverture avant d'interpréter une réponse récente vide.

Le provider expose aussi `get_rates(("BTC", "ETH"))` : snapshots bid/ask REST,
avec timestamp source, sans cache de bougies et sans profondeur négociable.
L'envoi d'ordres et le flux WebSocket eToro ne sont pas implémentés ; les bougies
historiques ne permettent pas de prouver une opportunité d'arbitrage exécutable.

Le pacing par défaut est de 0,6 s entre requêtes, partagé entre les copies du
provider créées par `get_many`. Les erreurs 429 et certains 5xx sont réessayés
jusqu'à trois fois, avec backoff et prise en compte de `Retry-After`.

Références officielles : [bougies historiques](https://api-portal.etoro.com/api-reference/data/get-price-candles-for-an-instrument),
[résolution des instruments](https://api-portal.etoro.com/api-reference/market-data/search-for-instruments),
[authentification](https://api-portal.etoro.com/core/getting-started/authentication).

### Comparaison bid/ask eToro / Coinbase (lecture seule)

Depuis ce dépôt, avec les clés eToro exportées dans le shell :

```bash
uv run python examples/etoro_coinbase_quotes.py --samples 12 --interval 3
```

L'outil compare BTC/USD et ETH/USD par snapshots REST demandés en parallèle :
`EToroProvider.get_rates` et `CoinbaseMarketDataClient.fetch_product_book`.
Coinbase utilise un endpoint public sans clé API. Chaque mesure affiche les
bid/ask et les deux directions achat/vente, en points de base (100 bps = 1 %).
Les frais inconnus restent inconnus ; aucun gain net n'est supposé sans les deux
commissions. Pour une estimation, renseigner les frais **par opération** réellement
applicables à chaque compte et un buffer de coûts, par exemple :

```bash
# Scénario illustratif seulement : 1 % eToro, 0,6 % Coinbase, buffer 0,1 %.
uv run python examples/etoro_coinbase_quotes.py --samples 12 --interval 3 \
  --etoro-fee-bps 100 --coinbase-fee-bps 60 --buffer-bps 10 \
  --output reports/ma-comparaison.jsonl
```

Le fichier JSONL est créé sans écraser un résultat existant. Il contient prix,
timestamps source/réception, quantités au meilleur prix Coinbase, hypothèses de
frais, écarts bruts/nets et erreurs. Les mesures dépassant `--max-age` (5 s par
défaut), `--max-skew` (2 s entre timestamps source), ou avec timestamp futur
(tolérance 1 s) sont marquées invalides et exclues du résumé des écarts.
Le programme retourne 2 en présence de mesures invalides/erreurs, 1 s'il ne peut
pas démarrer, 0 si toutes les mesures sont fraîches. Le REST public peut être
mis en cache : l'heure de réception ne remplace jamais le timestamp source.

**Les résultats sont indicatifs, jamais marqués exécutables** : profondeur eToro
inconnue, comptes/éligibilité non vérifiés, deux opérations non atomiques, et
rééquilibrage non testé. Le buffer est une hypothèse, pas un coût mesuré.
La comparaison est limitée à BTC/ETH cotés en USD ; une conversion eToro non
unitaire est rejetée. Aucun ordre n'est envoyé. Les restrictions de scalping et
d'exploitation de latence de l'API eToro restent applicables.

Première observation réelle le **10 octobre 2026, 10:05:42–10:06:17 UTC** :
12 mesures par actif, soit 24 comparaisons fraîches sur environ 35 s.
Dans le sens achat Coinbase → vente eToro, le meilleur écart brut observé était
de **0,563 bps sur BTC** et **0,913 bps sur ETH** ; aucun écart brut positif dans
l'autre sens. Les quelques écarts positifs restent indicatifs et ne démontrent
pas une exécution possible. Le scénario illustratif 100/60/10 bps ci-dessus
donne zéro estimation nette positive. Les frais réels du compte restent inconnus.
Traces : `reports/etoro-coinbase-quotes-2026-10-10.jsonl` et résumé
`reports/etoro-coinbase-quotes-2026-10-10-summary.json`.

Références : [rates eToro](https://api-portal.etoro.com/api-reference/market-data/get-instrument-market-rates),
[carnet public Coinbase Advanced](https://docs.cdp.coinbase.com/api-reference/advanced-trade-api/rest-api/public/get-public-product-book),
[conditions API eToro, partie V](https://www.etoro.com/wp-content/uploads/2026/03/Master_eToro_Builders_Economy_Terms_17-Feb-2026-clean_R.pdf).

## Options IBKR

IB Gateway doit être démarré, connecté et configuré pour accepter les clients
API. Le port par défaut est `4002` (paper) et peut être modifié avec
`IBKR_PORT`.

```bash
uv run data-manager-ibkr NVDA \
  --market-data-type delayed \
  --yfinance-fallback \
  --calculate-greeks \
  --min-days-to-expiry 1 \
  --max-expiries 1 \
  --strike-range-pct 0.05
```

Variables reconnues :

```text
IBKR_HOST
IBKR_PORT
IBKR_CLIENT_ID
IBKR_ACCOUNT
IBKR_READONLY
IBKR_MARKET_DATA_TYPE
IBKR_CONNECT_TIMEOUT
IBKR_SNAPSHOT_WAIT
IBKR_BATCH_SIZE
IBKR_QUALIFICATION_BATCH_SIZE
```

Les tests unitaires n'ont besoin ni de Gateway ni de connexion réseau :

```bash
uv run pytest
```

### Complément options Alpaca

`data_manager.options.AlpacaOptionsProvider` interroge la chaîne d'options
`feed=indicative` et les contrats Alpaca (paper puis live selon la clé), avec
pagination et sélection exacte des échéances, strikes et racines OCC.
`fill_missing_from_alpaca()` ne comble que l'IV et l'open interest laissés vides
par IBKR. Il exige une quote bilatérale et récente (±30 minutes) pour l'IV,
ainsi qu'une date « as-of » de cinq jours maximum pour l'OI. La date d'OI est
conservée dans `field_as_of_dates`, séparée des vrais horodatages dans
`field_observed_at`. Les cotations indicative modifiées et les Greeks Alpaca
ne sont pas copiés ; les Greeks manquants sont recalculés avec le spot IBKR.
Le dashboard l'active avec `options.alpaca_options_fallback: true` et les
variables `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY` (aliases `ALPACA_API_KEY`
et `ALPACA_SECRET_KEY`).

## News Alpaca

`data_manager.alpaca.AlpacaMarketDataClient.fetch_news()` récupère les articles
actions et crypto depuis l'API Alpaca, suit la pagination et retourne des
`NewsArticle` immuables avec identifiant, source, timestamps et symboles
normalisés. L'appel nécessite `APCA_API_KEY_ID` et `APCA_API_SECRET_KEY`.

### Fallback Yahoo

`--yfinance-fallback` complète uniquement les champs laissés vides par IBKR.
Les valeurs IBKR ne sont jamais écrasées. La provenance est conservée dans
`OptionSnapshot.field_sources`. Yahoo reste une source différée et best-effort :
les cotations `0/0`, les IV sans quote bilatérale et les derniers prix trop
anciens sont considérés comme impropres au calcul. L'heure observée par champ
est conservée dans `OptionSnapshot.field_observed_at`.

`--calculate-greeks` utilise Black-Scholes-Merton pour remplir les Greeks
manquants et produire une estimation conventionnelle du GEX. Le taux sans
risque et le rendement du dividende sont configurables ; les résultats calculés
sont marqués `calculated` et ne remplacent jamais une valeur fournisseur.
