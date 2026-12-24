# data_manager

Couche commune d'acquisition de données de marché du projet Market Intelligence.
Paquet Python `market-data-manager` (import `data_manager`) : normalisation, cache,
pacing et couverture. Les stratégies, simulations et analyses vivent dans `../backtest`.

- [Installation et vérification](#installation-et-vérification)
- [OHLCV](#ohlcv) — API commune, providers : Massive, Dukascopy, eToro, Coinbase
- [Options](#options) — IBKR, Alpaca, Yahoo, Cboe, crypto Deribit (REST, WebSocket, microstructure)
- [SEC EDGAR](#sec-edgar)
- [News et autres sources](#news-et-autres-sources)
- [Workflow local avec backtest et Codex](#workflow-local-avec-backtest-et-codex)

## Installation et vérification

```bash
uv sync --extra ibkr --extra dev
```

Les providers sont chargés à la demande : chaque intégration optionnelle a son extra.

| Extra | Contenu |
|---|---|
| `ibkr` | `ib_async` (IB Gateway) |
| `alpaca` | `alpaca-py` |
| `ccxt` | `ccxt` |
| `yfinance` | `yfinance` |
| `coinbase` | `coinbase-advanced-py`, `websockets` |
| `crypto-options` | `websockets` (flux Deribit) |
| `all` | `ibkr`, `alpaca`, `ccxt`, `yfinance`, `coinbase` (inclut `websockets`) |
| `dev` | `pytest`, `pytest-asyncio`, `ruff` |

Massive, Dukascopy, eToro, SEC, FRED, FMP, Finnhub, FINRA et Deribit REST n'exigent
aucun extra (HTTP standard).

Vérification :

```bash
uv run python -c "import data_manager; print(data_manager.__file__)"  # doit pointer ici
uv run --extra dev --extra all --extra crypto-options pytest -q       # suite offline complète
```

Sans les extras, les tests des providers correspondants échouent à la collecte
(par exemple `yfinance`). Les tests n'ont besoin d'aucun réseau ni Gateway.
Les scripts de démonstration réseau sont dans `examples/`.

## OHLCV

### API commune

`Provider.fetch(symbol, timeframe, start_ms, end_ms)` retourne `timestamp` en
millisecondes UTC et les colonnes OHLCV ; `DataManager` ajoute le cache Feather,
retourne un `DatetimeIndex` UTC avec les cinq colonnes OHLCV, et conserve l'identité
de la source dans le cache. Une absence de données, une erreur ou une pagination
tronquée n'est pas un succès, et une fenêtre demandée n'est jamais décalée.

Règles du cache OHLCV :

- **Barre non close.** Une barre dont la clôture (`timestamp` + durée du timeframe)
  est postérieure à l'instant présent est retournée à l'appelant mais jamais écrite :
  elle est redemandée à l'appel suivant. La dernière barre d'un cache existant est
  redemandée quand la plage s'étend, ce qui corrige une barre figée par une ancienne
  version. Une barre figée au milieu d'un ancien cache ne peut pas être détectée :
  en cas de doute, retélécharger dans un dossier neuf.
- **Trous internes.** Pour une source cotée en continu (`provider.continuous`, vrai
  pour `CCXTProvider`), deux barres espacées de plus d'un timeframe déclenchent une
  nouvelle demande de l'intervalle. Elle n'a lieu qu'une fois : l'intervalle vérifié
  est consigné dans `<cache>.feather.meta.json`, et un trou que la source ne comble
  pas reste visible dans les données. `fill_gaps=True` sur `get`/`get_many` étend la
  règle aux marchés à séances (où nuits et week-ends sont alors redemandés une fois),
  `fill_gaps=False` la désactive. Supprimer le fichier `.meta.json` force une
  nouvelle vérification.
- **Écriture atomique.** Le fichier est écrit à côté puis renommé : un arrêt en cours
  d'écriture laisse l'ancien cache intact. Il n'est pas réécrit quand rien n'a changé.
- Un timeframe au format inconnu (`timeframe_ms` renvoie `None`) garde l'ancien
  comportement : pas de filtre de barre non close, pas de détection de trous.

```python
from data_manager import DataManager, YFinanceProvider

manager = DataManager(YFinanceProvider())
bars = manager.get("NVDA", "1d", "1an")
```

Les corrections de CCXT auto présentes dans l'ancienne copie backtest ont été
reportées ici : un exchange déjà compatible est réutilisé, et la source est
résolue pour chaque symbole avant toute lecture/écriture de cache. Les tests
offline vérifient le choix d'exchange et l'isolation des caches multi-symboles.

| Provider | Marchés | Clé / extra |
|---|---|---|
| `YFinanceProvider` | actions, ETF (différé, best-effort) | extra `yfinance` |
| `CCXTProvider` | crypto, exchange explicite ou auto | extra `ccxt` |
| `IBKRProvider` | actions, forex, futures | extra `ibkr`, IB Gateway |
| `AlpacaProvider` | actions US | extra `alpaca`, `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY` |
| `MassiveProvider` | actions US, historique explicite | `MASSIVE_API_KEY` |
| `DukascopyProvider` | FX, métaux, CFD d'indices (BID) | aucune |
| `EToroProvider` | instruments eToro | clés eToro |

### Massive — actions US, historique explicite

```python
from data_manager import MassiveProvider
provider = MassiveProvider(adjusted=False)  # MASSIVE_API_KEY dans l'environnement
bars = provider.fetch("AAPL", "15m", 1792108800000, 1792195199999)
```

Provider REST sans nouveau SDK : 1m/15m/1h/1d ; 4h à agréger selon la séance,
pas par horloge UTC arbitraire. `timestamp` garde le début source en ms UTC,
y compris le minuit Eastern des daily. Le dashboard normalise séparément la
date de séance. Volumes non inventés ; réponses invalides, accès refusés,
pagination tronquée et doublons contradictoires lèvent `MassiveDataError`.
Pagination bornée, Bearer hors URL, retries 429/5xx bornés, intervalle 13 s
partagé entre copies/instances de même clé **dans un processus**. Ne pas
lancer plusieurs processus/machines sur la même clé sans coordination.
Caches distincts split-adjusted/unadjusted ; ce flag n'inclut pas les dividendes.
L'accès historique n'établit pas un droit au temps réel. Le plan Basic annonce
2 ans / EOD / 5 requêtes par minute ; vérifier son propre compte.
Références : https://massive.com/docs/rest/stocks/aggregates/custom-bars et
https://massive.com/pricing?product=stocks.

Test hors réseau : `uv run --extra dev pytest -q tests/test_massive_provider.py`.

### Dukascopy — FX, métaux, CFD d'indices (BID)

```python
from data_manager import DukascopyProvider

provider = DukascopyProvider()
bars = provider.fetch("EURUSD", "5m", start_ms, end_ms)  # 1m agrégé en 5m
```

Flux public `datafeed.dukascopy.com`, sans clé : bougies **BID** (pas mid ; l'écart
bid/ask n'est pas dans ces fichiers), FX coté presque 24 h/24, historique FX depuis
environ 2003. Intervalles `Nm` (agrégés depuis les fichiers 1 min, un par jour UTC),
`Nh` et `Nd` (agrégés depuis les fichiers 1 h, un par mois). Les minutes sans
transaction (volume nul, prix précédent reporté) sont retirées, comme une barre
absente chez Alpaca. Les barres agrégées (`5m`, `4h`, `3d`…) suivent une grille UTC
ancrée sur l'époque, identique quelle que soit la plage demandée ; un fichier absent
(HTTP 404 : week-end, jour férié) donne zéro barre, les autres erreurs HTTP/réseau
lèvent `DukascopyError` après retries.

Les prix sont publiés en entiers : le diviseur par symbole est dans la table
`POINTS` (FX, JPY, métaux, indices principaux). Un symbole inconnu lève
`DukascopyError` ; passer `points={"SYMBOLE": diviseur}` seulement après avoir
vérifié le niveau de prix. Les diviseurs fournis ont été contrôlés le 2026-11-15
contre les niveaux de marché du 2024-03-06. Pacing 0,4 s entre requêtes.

Test hors réseau : `uv run --extra dev pytest -q tests/test_dukascopy_provider.py`.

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

#### Comparaison bid/ask eToro / Coinbase (lecture seule)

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

### Coinbase

`CoinbaseMarketDataClient.fetch_candles(product_id, start, end, granularity=300)`
lit une page publique Exchange, maximum 300 buckets, bornes UTC conscientes
`[start,end)`. Tri/déduplication/validation OHLCV et filtrage des bornes ;
aucune interpolation. Le caller gère pagination et cadence. `fetch_daily_candles`
reste le wrapper quotidien compatible. Aucune clé requise.

## Options

### IBKR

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

Les tests unitaires n'ont besoin ni de Gateway ni de connexion réseau.
`IBKRProvider(request_timeout=120)` fixe le délai d'une requête historique ; au-delà,
`IBKRDataError` est levée au lieu de renvoyer un historique tronqué comme un succès.
Limites connues du téléchargement OHLCV IBKR : voir `KNOWN_ISSUES.md`.

#### Fallback Yahoo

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

### Cboe

`ExternalOptionChainSnapshot.provenance` et `OptionChainSnapshot.provenance`
conservent le timestamp global brut, le numéro de séquence et les clocks de
requête/réception. `fetched_at` est pris après la réponse. Le timestamp global
non qualifié n'est jamais affecté aux champs gamma/OI comme heure de marché.
Ces métadonnées optionnelles n'ajoutent aucun appel fournisseur.

### Options crypto — POC Deribit BTC/ETH

API publique de production, sans clé ni nouvel extra :

```python
from data_manager.options import DeribitOptionsClient

client = DeribitOptionsClient()
contracts = client.discover("BTC")  # métadonnées actives, inverse uniquement
snapshot = client.snapshot(contracts[0])  # un contrat, pas une chaîne complète
print(snapshot.contract.key, snapshot.market_at, snapshot.open_interest_base)
```

Client synchrone (`asyncio.to_thread` côté async), pacing <= 1 requête/s/client,
timeout 15 s, aucun retry automatique ni fallback. Une erreur HTTP/RPC ou de
contrat lève `CryptoOptionsError`, pas une chaîne vide réussie. Les instances
concurrentes ne partagent pas leur quota : orchestration requise avant production.

`CryptoOptionContract` / `CryptoOptionSnapshot` sont séparés des modèles actions :
prime et règlement en BTC/ETH, strike/index/forward en USD, OI/volume 24h en
coin, taille de contrat lue dans les métadonnées (pas 100). OI contrats = OI coin
/ taille ; IV normalisée en fraction. `greeks_native` garde les valeurs du venue,
sans assimilation à un inventaire dealer ou à des Greeks de prime en coin.
`market_at`, `fetched_at`, `discovered_at`, version, qualité et `freshness(now=...)`
sont explicites ; inconnus restent `None`, OI nul reste zéro.

Probe bornée BTC/ETH (C/P proches ATM, deux tours, 12 appels maximum) :

```sh
uv run python examples/crypto_options_poc.py             # plan sans réseau
uv run python examples/crypto_options_poc.py --execute   # JSON sur stdout
uv run --extra dev pytest -q tests/test_crypto_options.py  # offline
```

#### Flux WebSocket (M5b)

Extra `crypto-options` (websockets 12–13, déjà présent avec Coinbase) :

```python
from data_manager.options import DeribitOptionsClient, DeribitOptionsStream
import asyncio

async def observe():
    contracts = await asyncio.to_thread(DeribitOptionsClient().discover, "BTC")
    async for tick in DeribitOptionsStream().ticks(contracts):
        print(tick.snapshot.market_at, tick.snapshot.open_interest_base)
        break  # exemple borné ; fermer/canceller le générateur à la fin
```

Une session `ticks()` : tickers complets publics `agg2`, batches de 200 canaux,
ACKs vérifiés, heartbeat/test et files bornées. Maximum 2 000 contrats par socket,
un seul actif ; dépassement = erreur, pas de troncature. `CryptoOptionTick` expose
le snapshot normalisé et `raw` original pour replay. Même normalisation que REST,
avec provenance `endpoint="ticker.agg2"`. Aucun ancien message n'est fusionné pour
compléter une notification manquante. Un événement de cycle de vie ou une panne
termine la session : reconnexion, rediscovery/backoff, invalidation du cache et
persistance restent chez l'appelant. Pas de reconnexion automatique cachée.

#### Microstructure (POC)

`options.crypto_microstructure.DeribitOptionsMicrostructureClient` réutilise le
transport public cadencé, expose trades taker et snapshots top-book BTC/ETH
inverse, avec timestamps/unités/provenance. Aucun flux dealer inféré.
`examples/crypto_options_microstructure_poc.py` est sans réseau par défaut ;
`--execute --output fichier.json` effectue au plus dix appels et n'écrit pas en DB.
Ce POC ne constitue ni un tape continu, ni un historique DOM sans trous.

Pas de DB, worker, UI, GEX ni archive historique dans le package. OKX n'est
pas un fallback : accès à qualifier séparément. La politique Deribit privilégie
les abonnements WebSocket pour une collecte permanente ; un appel public
accessible ne prouve aucun droit de redistribution.
Références : [ticker](https://docs.deribit.com/api-reference/market-data/public-ticker),
[contrats](https://support.deribit.com/hc/en-us/articles/31424939096093-Inverse-Options),
[collecte](https://docs.deribit.com/articles/options-data-collection-best-practices).

## SEC EDGAR

Sans clé ; la SEC exige un User-Agent déclaré (à renseigner avec un contact réel) et
au plus 10 requêtes/s.

- `SecFundamentalsClient` : états financiers officiels (bilan, résultat, flux).
- `SecOwnershipClient` : activité des initiés par émetteur — Formulaires 3/4/5 et
  amendements (`InsiderFiling`, `InsiderTransaction`, `InsiderHolding`), avis
  Form 144 (`Form144Notice`) et 8-K (`MaterialEvent`), via `fetch_insider_activity(
  symbols, since=...)` qui ignore les `known_accessions` déjà ingérés. Les lignes
  dérivées (options, RSU, collars) ne sont jamais des transactions de marché même
  codées P ou S : n'agréger que `table_kind == "non_derivative"`. `fetch_insider_transactions`
  reste la vue historique (Form 4 non dérivés). Pacing process-wide à 8 requêtes/s.
- `data_manager.sec.edgar_feed.EdgarFeedClient` : flux de marché entier (index
  quotidien `form.AAAAMMJJ.idx` et liste Atom en direct) des dépôts d'initiés, à
  rapprocher des émetteurs via `fetch_entries`. Non exporté par `data_manager.sec`.
- `SecFilingsClient` : index des dépôts d'une société avec l'**heure d'acceptation**
  exacte en UTC.

```python
from datetime import date
from data_manager.sec import SecFilingsClient

client = SecFilingsClient(user_agent="MonProjet moi@exemple.fr")
rows = client.filings("JPM", forms={"8-K"}, since=date(2018, 1, 1))
# [{"symbol", "cik", "form", "accession", "filing_date", "accepted_at", "items"}, ...]
```

Source : `data.sec.gov/submissions` et ses fichiers de pagination (`filings.files`).
`accepted_at` est l'heure d'acceptation du dépôt, pas forcément celle du communiqué
correspondant. Une réponse inattendue lève `SecFilingsError`. Le User-Agent par
défaut est un exemple : le remplacer.

Test hors réseau : `uv run --extra dev pytest -q tests/test_sec_filings.py`.

## News et autres sources

- **News Alpaca** : `data_manager.alpaca.AlpacaMarketDataClient.fetch_news()` récupère
  les articles actions et crypto, suit la pagination et retourne des `NewsArticle`
  immuables avec identifiant, source, timestamps et symboles normalisés. Nécessite
  `APCA_API_KEY_ID` et `APCA_API_SECRET_KEY`.
- **`news`** : normalisation multi-sources (Alpaca, Yahoo, SEC).

Autres modules : voir le docstring du module et les tests correspondants pour le
détail. `fred`, `fmp` et `finnhub` reçoivent leur clé en argument (`api_key`) du
constructeur ; elle n'est pas lue dans l'environnement.

| Module | Contenu |
|---|---|
| `fred` | séries et calendrier économiques FRED (clé) |
| `fmp` | Financial Modeling Prep (clé) |
| `finnhub` | résultats et recommandations d'analystes (clé) |
| `finra` | données de transparence de marché publiques |
| `derivatives` | futures perpétuels multi-exchanges : instantané (OI, funding) et historique de funding |
| `etf` | flux quotidiens d'ETF institutionnels (Farside), `dated_flows` pour un backtest |
| `onchain` | MVRV, réserves, adresses (CoinMetrics), stablecoins, TVL, DEX (DefiLlama), Fear & Greed |
| `fundamentals` | fondamentaux best-effort (Yahoo) |
| `ownership` | actionnariat et positions short (Yahoo) |

### Historique de funding

```python
from data_manager.derivatives import CCXTFundingProvider, FundingManager

funding = FundingManager(CCXTFundingProvider("binance"), data_dir="data")
btc = funding.get("BTC/USDT", "2022-03-28", "2024-12-31")   # ou funding.get("BTC/USDT", "3mois")
many = funding.get_many(["BTC/USDT", "ETH/USDT"], "2024-01-01", "2024-06-01")
```

`get` rend un DataFrame indexé par l'heure de règlement (UTC), colonne `funding_rate` :
à cet instant, les positions longues paient ce taux fois leur notionnel aux positions
courtes (taux négatif : l'inverse). `BTC/USDT` désigne le perpétuel linéaire
`BTC/USDT:USDT` ; un symbole de contrat ccxt est pris tel quel. L'extra `ccxt` est requis.

- **Intervalle** : il dépend du contrat et peut changer (8 h, 4 h, 1 h). Il n'est jamais
  supposé : seuls les règlements publiés par la source sont conservés.
- **Pagination** : une page pleine fait vérifier la plage avant son premier règlement et
  celle après son dernier, pour ne pas tronquer en silence une source qui pagine dans
  l'autre sens. Au-delà de 2 000 requêtes pour une plage, `FundingTruncated` est levée.
- **Cache** : un fichier `<symbole>_funding_<source>.feather` et un `.meta.json` qui
  retient les plages déjà demandées. Une plage sans règlement (avant la cotation du
  contrat) n'est pas redemandée ; la dernière heure l'est toujours.
- **Validation** : pagination et cache sont testés hors ligne avec une fausse source
  (`tests/test_funding.py`). Aucune validation réseau n'a été faite ; les tailles de
  page de Bybit et OKX viennent de leur documentation, non d'un essai.

### Séries on-chain datées

```python
import asyncio
from data_manager.onchain import OnchainClient, dated_rows

rows = dated_rows(asyncio.run(OnchainClient().coinmetrics("btc")))
rows["btc.CapMVRVCur"]   # timestamp, available_at, value
```

`available_at` est le premier instant où la valeur est utilisable. Les délais sont dans
`onchain/history.py`, avec les mesures dont ils viennent ; une série sans délai mesuré est
refusée, et une valeur encore provisoire est écartée. Sans clé ni cache : chaque appel
retélécharge tout l'historique, tel que la source le publie aujourd'hui.
Vérifié en réseau le 2026-12-24 : BTC depuis 2010 et ETH depuis 2015 pour le MVRV, stablecoins
et TVL depuis 2017, flux ETF depuis le 2024-01-11. Fear & Greed n'a pas répondu ce jour-là
depuis cette machine. CoinMetrics refuse SOL sans abonnement (403).

## Workflow local avec backtest et Codex

Ce dépôt est la source unique du paquet `market-data-manager`. Le projet voisin
`backtest` le référence en editable dans son `pyproject.toml` ; son ancienne copie
est archivée dans `backtest/legacy/` et ne doit pas être importée.

Vérifier que le chemin affiché par la commande d'installation pointe dans ce dépôt
et ajouter les extras des providers utilisés. `AGENTS.md` contient les conventions
du projet. Le skill à jour est dans `.agents/skills/data-manager/SKILL.md`,
également exposé au projet backtest et à l'ancien chemin
`.claude/skills/data-manager/SKILL.md` par des liens symboliques, pour conserver
une seule version des instructions.

```bash
# Régressions CCXT sans accès réseau :
uv run --extra dev --extra ccxt pytest -q tests/test_ccxt_provider.py
```
