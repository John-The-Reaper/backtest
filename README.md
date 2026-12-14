# backtest-lib : recherche et backtest quantitatifs multi-actifs

Bibliothèque personnelle pour tester vite une idée de stratégie sur un univers
d'actifs (crypto, actions), sans workflow lourd ni résultat opaque :

- **données** : panel OHLCV aligné, avec rapport de couverture et de qualité ;
- **simulation** : tout l'univers en un seul appel d'un noyau numba compilé, délai d'exécution et coûts explicites ;
- **validation** : balayage de paramètres, Sharpe déflaté, walk-forward hors échantillon ;
- **recherche de paires** : cointégration, demi-vie, Hurst, hedge ratio glissant ou Kalman, backtest deux jambes ;
- **traçabilité** : chaque run dans son dossier, avec hypothèses, empreinte des données et rapport.

L'acquisition des données reste dans le paquet voisin [`../data_manager`](../data_manager).

## Installation

Placer `backtest` et `data_manager` côte à côte, puis depuis `backtest` :

```bash
uv sync --locked --group research
uv run --locked python -c "import data_manager; print(data_manager.__file__)"
uv run --locked --group research pytest -q
```

Python 3.12 et `uv.lock` fixent l'environnement. `market-data-manager` est installé
en editable depuis `../data_manager` : le chemin affiché doit pointer dans ce dossier
voisin, jamais dans `legacy/`. Le groupe `research` ajoute statsmodels (tests de
cointégration) ; sans lui, `uv sync --locked` suffit pour simuler.

## Démarrage rapide

```python
from data_manager import CCXTProvider, DataManager
from backtest_lib import BacktestConfig, MarketData, run_backtest, save_run
from backtest_lib.strategies import LeadSpreadReversion

manager = DataManager(CCXTProvider("binance"), data_dir="data")
data = MarketData.from_manager(
    manager, ["BTC/USDT", "ETH/USDT", "SOL/USDT"], "1h", "2022-03-28", "2024-12-31"
)
print(data.failures)      # symboles en échec, jamais passés sous silence
print(data.coverage())    # trous, doublons, volumes nuls, rendements extrêmes

strategy = LeadSpreadReversion(lead="BTC/USDT", window=12, entry=2.0, stop=4.0)
config = BacktestConfig(init_cash=100.0, fees=0.001, slippage=0.0005, execution="next_open")
result = run_backtest(data, strategy, config)

print(result.summary())     # Sharpe, Sortino, drawdown, PSR, alpha/bêta, trades, rotation, frais
print(result.per_asset())
save_run(result)            # backtests/runs/<date>_<stratégie>_<empreinte>/
```

Ou sans écrire de code, à partir d'un fichier d'expérience :

```bash
uv run --locked backtest strategies
```

```bash
uv run --locked backtest coverage experiments/zscore_lead_spread_crypto.toml
```

```bash
uv run --locked backtest run experiments/zscore_lead_spread_crypto.toml
```

`python backtest_zscore_crypto.py` lance cette même expérience (réseau requis pour
télécharger les données manquantes).

## Hypothèses de simulation

Elles sont portées par `BacktestConfig`, affichées par `result.assumptions()` et
écrites dans le manifeste et le rapport de chaque run.

| Paramètre | Défaut | Sens |
|---|---|---|
| `execution` | `next_open` | Signal connu à la clôture de `t`, exécuté à l'ouverture de `t+1`. `next_close` : clôture de `t+1`. `same_close` : même barre (optimiste, comportement de l'ancien moteur). |
| `fees`, `fixed_fees` | 0.001, 0 | Frais proportionnels et fixes par ordre. |
| `slippage` | 0.0005 | Glissement défavorable sur le prix d'exécution. |
| `portfolio` | `independent` | Un compte par actif doté de `init_cash`. `shared` : un seul compte, cash partagé (obligatoire pour les stratégies à poids cibles). |
| `calendar` | `crypto` | Annualisation 365 j / 24 h ; `equity` : 252 j / 6,5 h. |
| `sl_stop`, `tp_stop` | aucun | Stops en fraction de la clôture de la barre d'entrée, comptes `independent` seulement. Testés sur l'ouverture, le haut et le bas de chaque barre suivante, stop-loss d'abord ; exécutés au niveau du stop, ou à l'ouverture si elle l'a déjà franchi, sans glissement (optimiste). Les signaux de la barre d'un stop sont ignorés. |
| `engine` | `native` | Noyau numba de `backtest_lib/kernel.py`. `vectorbt` : moteur de référence, mêmes résultats, plus lent. |
| `benchmark` | `equal_weight` | Univers négocié équipondéré ; ou un symbole, ou `None`. |

### Moteur

Le moteur par défaut est un noyau numba parallèle (une colonne par cœur) qui
reproduit les règles de vectorbt : entrée avec tout le cash, sortie de toute la
position, retournement sur signal opposé, poids cibles sur un compte à cash partagé
avec les ventes avant les achats. `tests/test_kernel.py` vérifie que les ordres, le
capital, les trades et les métriques sont ceux de vectorbt pour chaque stratégie du
registre, avec ou sans cotations manquantes, stops compris. vectorbt n'est plus importé au
démarrage ; `result.portfolio` le charge à la demande et rejoue la simulation pour
un audit.

`result.orders`, `result.asset_value` et `result.sim` (tableaux numpy : positions,
cash, ordres) donnent le détail. `metrics.summary` calcule toutes les métriques en
une passe compilée ; les fonctions individuelles (`sharpe`, `max_drawdown`, etc.)
restent la référence et sont comparées dans les tests. `run_sweep` passe par
`simulate_returns`, qui ne conserve que la courbe de capital.

La CVaR compte dans la queue un rendement égal à la VaR à 1e-9 près : avec des
stops, beaucoup de pertes sont identiques à un arrondi près.

Deux écarts volontaires. Le z-score (`research.stats.zscore`) vaut NaN sur une
fenêtre constante, alors que pandas y laisse parfois un 0 dû à l'arrondi. Un trade
encore ouvert sur un actif sans dernière cotation est valorisé au dernier prix connu
(vectorbt le laisse à NaN).

Un ordre de moins de 1e-8 unité est rejeté, comme dans vectorbt. Dans un compte
partagé, les ventes passent avant les achats ; si le cash ne suffit pas à tous les
achats, ils sont servis du plus petit au plus gros et le dernier est partiel.

### Mesures contre vectorbt

`benchmarks/bench_vs_vectorbt.py` donne les mêmes entrées aux deux moteurs, vérifie
qu'ils passent le même nombre d'ordres et finissent au même capital, puis les
chronomètre à chaud. Sur 36 symboles × 24 000 barres 1 h (Apple M5 Pro, 15 cœurs),
des signaux ou des poids jusqu'aux ordres exécutés :

| Mode | Ordres | Noyau | vectorbt | Facteur |
|---|---|---|---|---|
| Signaux long, comptes indépendants | 41 322 | 2,2 ms | 31 ms | ×14 |
| Signaux long/short | 83 300 | 3,1 ms | 29 ms | ×9 |
| Signaux long/short avec stops | 102 571 | 3,9 ms | 32 ms | ×8 |
| Signaux, compte partagé | 83 300 | 8,1 ms | 70 ms | ×9 |
| Poids cibles, rééquilibrage périodique | 10 056 | 1,9 ms | 66 ms | ×35 |
| Poids cibles, un ordre par actif à chaque barre (sans frais) | 863 100 | 24 ms | 75 ms | ×3 |

Avec la courbe de capital, l'écart va de ×7 à ×63, car vectorbt la reconstruit à
part. Le noyau reste devant sur 5 × 2 000, 400 × 5 000 et 36 × 240 000 barres (de ×4
à ×61 sur la simulation). De bout en bout (`benchmarks/bench_engines.py`), un run
avec résumé et tableau par actif prend 9 ms et un balayage de 12 combinaisons 42 ms,
contre 126 ms et 1,6 s pour vectorbt appelé directement avec quatre métriques.

Le rapport complet, avec manifoldbt, la mise à l'échelle, les balayages et le
démarrage à froid, est dans `benchmarks/rapport_benchmark.pdf`. Il se régénère
avec `bench_full_native.py`, `bench_full_mbt.py` (dans un environnement séparé où
manifoldbt est installé : ce n'est pas une dépendance du projet) puis
`make_report.py`, qui lit les mesures de `benchmarks/results/`.

La première exécution après une installation ou une modification de `kernel.py`
compile le noyau (une dizaine de secondes) ; le résultat est mis en cache.

Non modélisés : coût d'emprunt des ventes à découvert, funding des perpétuels,
impact de marché, exécution partielle. Un résultat est une simulation historique,
pas une performance attendue.

## Stratégies

Une stratégie est une dataclass : ses champs sont ses paramètres, `generate(data)`
renvoie des `Signals` (entrées/sorties booléennes) ou des `Weights` (poids cibles).
La valeur à la ligne `t` est ce que l'on sait à la clôture de `t` ; la stratégie ne
décale jamais ses sorties, c'est le moteur qui applique le délai d'exécution.

| Stratégie | Sortie | Idée |
|---|---|---|
| `ZScoreReversion` | signaux | Retour à la moyenne du z-score du prix, long et short optionnel. |
| `LeadSpreadReversion` | signaux | Z-score du spread log(suiveur / lead), une seule jambe négociée. |
| `MovingAverageCross` | signaux | Croisement de moyennes mobiles. |
| `BollingerRocReversion` | signaux | Bandes de Bollinger élargies par l'ATR, filtre ROC, long/short. |
| `PairsSpread` | poids | Pairs trading deux jambes, hedge ratio glissant, Kalman ou statique. |
| `CrossSectionalMomentum` | poids | Momentum en coupe transversale long/short, rééquilibré périodiquement. |

```python
from dataclasses import dataclass
from backtest_lib import MarketData, Signals, Strategy

@dataclass(frozen=True)
class Breakout(Strategy):
    window: int = 48

    @property
    def warmup(self) -> int:
        return self.window + 1

    def generate(self, data: MarketData) -> Signals:
        high = data.close.rolling(self.window).max().shift(1)   # barres passées seulement
        low = data.close.rolling(self.window).min().shift(1)
        return Signals(entries=data.close > high, exits=data.close < low)
```

## Balayage et validation hors échantillon

```python
from backtest_lib import run_sweep, walk_forward

grid = {"window": [12, 24, 48, 96], "entry": [1.5, 2.0, 2.5]}
sweep = run_sweep(data, strategy, grid, config)
print(sweep.ranked().head())
print(sweep.best_params(), sweep.deflated_sharpe())

wf = walk_forward(data, strategy, grid, config, train_bars=4320, test_bars=1440)
print(wf.folds)      # paramètres retenus, métrique d'entraînement et de test par pli
print(wf.summary())  # performance hors échantillon
```

Le meilleur résultat d'un balayage est biaisé par la sélection : `deflated_sharpe()`
donne la probabilité que ce Sharpe soit réel compte tenu du nombre d'essais. Seul le
walk-forward (paramètres choisis sur le passé, appliqués à la suite) mesure une
performance hors échantillon.

## Recherche de paires

```python
from backtest_lib.research import PairScanConfig, scan_pairs
from backtest_lib.strategies import PairsSpread

scan = scan_pairs(data.close, PairScanConfig(train_frac=0.6, min_abs_corr=0.5))
top = scan[scan.eligible].head(5)                       # sélection sur l'entraînement seul
test = data.between(scan.attrs["train_end"], None)      # période jamais vue
strategy = PairsSpread(pairs=tuple(zip(top.y, top.x)), window=60, hedge_window=360)
result = run_backtest(test, strategy, BacktestConfig(portfolio="shared"))
```

`scan_pairs` teste la cointégration (Engle-Granger sur log-prix), corrige les tests
multiples et garde les paires exclues avec leur raison. `backtest_lib.research`
expose aussi `half_life`, `hurst_exponent`, `variance_ratio`, `adf_pvalue`,
`rolling_hedge_ratio` et `kalman_hedge_ratio`.

Le skill `.agents/skills/quantitative-pairs-research/` garde son propre prototype
(`analyze_pairs.py`, snapshots avec empreintes, rapport) ; son pont
`run_library_backtest.py` utilise encore l'ancien moteur.

## Sorties d'un run

`backtests/runs/<date UTC>_<nom>_<empreinte>/` (hors Git) contient :

- `manifest.json` : stratégie, paramètres, hypothèses, description et empreinte des données, symboles en échec, versions, révision Git ;
- `summary.json`, `per_asset.csv`, `equity.csv`, `trades.csv`, `coverage.csv` ;
- `report.md` et ses graphiques (capital contre benchmark, drawdown, distribution, rendements mensuels, Sharpe glissant, vues par actif) ;
- `sweep.csv`, `sweep_summary.json`, `walk_forward_folds.csv`, `walk_forward_summary.json` si l'expérience les demande.

L'empreinte couvre paramètres, hypothèses et données : deux expériences différentes
n'écrivent jamais au même endroit, et un dossier existant n'est jamais réécrit.

## Organisation du dépôt

| Chemin | Rôle |
|---|---|
| `backtest_lib/` | Bibliothèque : `data`, `strategy`, `strategies/`, `engine`, `metrics`, `sweep`, `walkforward`, `research/`, `report`, `store`, `experiment`, `cli`. |
| `experiments/` | Fichiers d'expérience TOML. |
| `tests/` | Suite offline (données synthétiques, aucun réseau, aucun ordre). |
| `broker/` | Exécution d'ordres paper ou réels, non reliée au backtest. |
| `backtest_vectorbt.py`, `backtest_analysis.py`, `strategies/` | Ancien moteur, conservé pour les scripts et le skill existants. Un actif par processus, signal exécuté sur la même barre, cache qui ne distingue ni paramètres ni période : préférer `backtest_lib`. |
| `legacy/data_manager` | Ancienne copie archivée du gestionnaire de données ; ne pas l'importer. |

`AGENTS.md` décrit les conventions pour les agents ; `doc.html` est la référence d'API.

## Execution live (paper / real)

Le package [`broker/`](broker/) ajoute une couche d'execution d'ordres reels, totalement decouplee du backtest. Une interface unique (`Broker`) pour les 3 brokers supportes :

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

Voir [`examples/live_broker_demo.py`](examples/live_broker_demo.py).

### Smart entry (marches illiquides)

Pour entrer en position au meilleur prix possible sans rester pendu indefiniment, chaque broker expose `smart_buy` / `smart_sell` :

```python
bro.smart_buy("AAPL", 10, max_wait_s=10, steps=3, allow_market_fallback=True)
```

- **IBKR** : utilise le type d'ordre natif `MIDPRICE` (execution au mid NBBO ou mieux), puis fallback `MARKET` au bout de `max_wait_s` si pas rempli.
- **Binance / Saxo** : *climbing limit* — lit le quote, poste un LIMIT au mid, grimpe en `steps` paliers vers l'ask (BUY) ou le bid (SELL), avec fallback `MARKET` final.

Si `allow_market_fallback=False`, leve `InvalidOrder` si la quantite restante n'est pas remplie dans le temps imparti (utile pour ne jamais payer le spread complet).

**Pre-market / after-hours IBKR** : passer `outside_rth=True` au `smart_buy`/`smart_sell`. Sur IBKR, ca bypass le MIDPRICE natif (qu'IBKR refuse hors RTH) et utilise le climb LIMIT generique avec le flag `outsideRth=True` propage a chaque ordre. Le fallback final devient LIMIT cross-spread au lieu de MARKET (que IBKR refuse aussi en extended hours). Sur Binance/Saxo, le flag est ignore (crypto 24/7 / pas d'equivalent direct OpenAPI Saxo V1).

## Limites actuelles

- le coût d'emprunt des shorts, le funding et l'impact de marché ne sont pas modélisés ;
- les ordres sont supposés exécutés en totalité au prix de la barre (pas de carnet, pas d'exécution partielle) ;
- pas de calendrier de marché : sur actions, les trous de `coverage()` incluent nuits et week-ends ;
- `scan_pairs` teste les paires une à une (environ 25 paires par seconde sur 3 600 barres) ;
- côté données : crypto spot uniquement via ccxt, pas d'historique de funding ni d'univers point-in-time, cache du `data_manager` qui ne comble pas les trous internes et peut figer une barre non close ;
- brokers : market + limit seulement, pas de flux de fills, aucun pont automatique entre une stratégie et l'envoi d'ordres.
