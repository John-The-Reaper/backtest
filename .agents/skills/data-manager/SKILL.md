---
name: data-manager
description: Acquérir et vérifier des données de marché avec le paquet local data_manager, intégrer un provider ou diagnostiquer son cache et sa couverture. Utiliser aussi pour l'acquisition nécessaire à backtest ; la logique de stratégie reste dans backtest.
---

# Acquisition avec data_manager

## Trouver le bon paquet

`data_manager` est packagé sous le nom de distribution `market-data-manager`.
Dans `backtest`, `uv` le référence en editable depuis `../data_manager`.
Avant un diagnostic d'import, vérifier dans l'environnement du projet :

```bash
uv run python -c "import data_manager; print(data_manager.__file__)"
```

Ne pas importer `manager` directement ni utiliser la copie archivée sous
`backtest/legacy/data_manager`. Le README du paquet décrit les extras optionnels.
L'environnement qui lance Python doit déjà disposer des variables nécessaires ;
ne pas supposer que le provider charge `.zshrc` ou `.env`.

## OHLCV

```python
from data_manager import DataManager, CCXTProvider

dm = DataManager(CCXTProvider("binance"), data_dir="data")
bars = dm.get("BTC/USDT", "1h", "2024-01-01", "2024-02-01")
```

Préciser source/exchange, symbole, timeframe et période. Préférer des dates fixes
pour reproduire un backtest ; une durée relative est utile pour observer le récent.
Ne pas confondre BTC/USD, BTC/USDT et BTC/USDC.

- `Provider.fetch(symbol, timeframe, start_ms, end_ms)` retourne un DataFrame
  avec `timestamp` entier en millisecondes UTC, puis open/high/low/close/volume.
- `DataManager.get` retourne OHLCV avec DatetimeIndex UTC.
- `get_many` retourne un dictionnaire symbole → DataFrame. Les providers à
  `fetch_many` utilisent le batch ; les autres peuvent être copiés pour les workers.
  Lire leur gestion de connexion/pacing avant de multiplier les workers.
- `start` avec `end=None` représente une durée ; avec `end`, c'est une borne de date.

## Choisir et vérifier l'intégration

Lire le provider/client existant avant de créer une abstraction. OHLCV relève des
providers ; options, comptes et streams disposent de clients spécifiques.
Pour les nouveaux endpoints, vérifier la documentation officielle actuelle :
authentification, unités, devise, timestamps, pagination et quotas.
Réutiliser les transports et erreurs existants lorsque leur contrat convient.

Tester hors réseau les schémas, erreurs, pagination et invariants qui peuvent
changer le résultat. Une validation réelle doit préciser ce qui a été observé,
sans déduire disponibilité générale ou négociabilité d'un simple HTTP 200.

## Cache et couverture

Le cache Feather sépare symbole, timeframe et source. Il complète les bornes et,
pour une source continue (`provider.continuous`, ex. CCXT) ou avec `fill_gaps=True`,
redemande une fois chaque trou interne ; les intervalles déjà vérifiés sont dans
`<cache>.feather.meta.json`. Une barre non close est retournée mais jamais écrite.
En CCXT auto, résoudre l'exchange pour le symbole avant de choisir le fichier de cache.
Si un feed ou un mode d'ajustement change sans modifier le nom de source,
utiliser un dossier de cache distinct plutôt que mélanger les séries.
Avant une suppression de cache, identifier le fichier et préserver les données
utiles ; un nouveau dossier suffit souvent pour vérifier un problème.

Contrôler tri/doublons, dates min/max, fuseau, trous et valeurs absentes.
Pour eToro, `get_coverage` expose la disponibilité historique ; `get_rates`
fournit les snapshots bid/ask et leurs timestamps, sans profondeur négociable.
Ne pas inventer un volume zéro, décaler la période ou convertir une erreur en
résultat vide présenté comme réussi.

L'historique de funding des perpétuels passe par `derivatives.FundingManager` et
`CCXTFundingProvider` : un fichier par symbole et source, plages déjà demandées dans
le `.meta.json`, dernière heure toujours redemandée. L'intervalle de funding n'est pas
supposé. Ce chemin n'est testé que hors ligne : une première utilisation réseau doit
vérifier dates min/max, nombre de règlements et écarts entre règlements.

## Comparaison de cotations

Réutiliser `data_manager.quote_comparison` et
`examples/etoro_coinbase_quotes.py` pour les snapshots BTC/ETH en USD.
Conserver timestamps source/réception et controles age/skew. Les frais inconnus
restent inconnus. Sans profondeur eToro ni validation d'exécution, les estimations
restent indicatives et `executable` reste faux.

## Terminer un changement

Depuis le paquet : `uv run --extra dev pytest -q`, avec l'extra du provider si
nécessaire, puis Ruff sur les fichiers modifiés. Mettre à jour README/exemple
et `../backtest/doc.html` lorsque leur API ou comportement documenté change.
Rapporter ce qui est testé offline, observé en réel et encore non vérifié.
