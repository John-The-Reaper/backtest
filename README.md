# backtest-lib : recherche et backtest quantitatifs multi-actifs

Bibliothèque personnelle pour tester vite une idée de stratégie sur un univers
d'actifs (crypto, actions), sans workflow lourd ni résultat opaque :

- **données** : panel OHLCV aligné, avec rapport de couverture et de qualité ;
- **simulation sur barres** : tout l'univers en un seul appel d'un noyau numba compilé, délai d'exécution et coûts explicites ; signaux, poids cibles, ou ordres explicites (limite, stop, stop suiveur, levier, funding) ;
- **simulation sur carnet d'ordres** : ordres limites avec file d'attente, ordres au marché qui consomment la profondeur, latence, frais maker/taker ;
- **indicateurs** : 76 indicateurs compilés (moyennes, canaux, oscillateurs, volume, volatilité, statistiques glissantes, coupe transversale) ;
- **validation** : balayage de paramètres réparti sur les cœurs, Sharpe déflaté, walk-forward hors échantillon ;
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
voisin. Le groupe `research` ajoute statsmodels (tests de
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

Cette expérience télécharge les données manquantes : réseau requis.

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
| `sl_stop`, `tp_stop` | aucun | Stops en fraction de la clôture de la barre d'entrée, comptes `independent` seulement. Testés sur l'ouverture, le haut et le bas de chaque barre suivante, stop-loss d'abord ; exécutés au niveau du stop, ou à l'ouverture si elle l'a déjà franchi, sans glissement (optimiste). Les signaux de la barre d'un stop sont ignorés. Avec le moteur d'ordres, la règle change : voir plus bas. |
| `engine` | `native` | Noyau numba de `src/backtest_lib/simulation/kernel.py`. `vectorbt` : moteur de référence, mêmes résultats, plus lent. `orders` : moteur d'ordres général, pris d'office dès qu'une stratégie ou une hypothèse le demande. |
| `benchmark` | `equal_weight` | Univers négocié équipondéré ; ou un symbole, ou `None`. Un actif compte de sa première à sa dernière clôture connue ; le mouvement à travers une barre manquante est compté à la barre de reprise, comme pour les positions. |

Hypothèses propres au moteur d'ordres (en fixer une suffit à le sélectionner) :

| Paramètre | Défaut | Sens |
|---|---|---|
| `maker_fees` | `fees` | Frais des exécutions passives : ordres limite et take-profit. Les ordres au marché, les stops et les stop-loss paient `fees`. |
| `asset_fees`, `asset_slippage` | aucun | Frais et glissement propres à certains symboles, `{symbole: valeur}`. |
| `leverage` | 1.0 | Exposition brute maximale en multiple du capital du compte. Un ordre qui la dépasserait est rogné ; un ordre qui réduit une position passe toujours. |
| `allow_short` | `True` | `False` : une vente ne dépasse jamais la position détenue. |
| `limit_fill` | `touch` | Un ordre limite est servi dès que la barre touche son prix (optimiste). `through` : seulement si elle le traverse. |
| `borrow_rate` | 0 | Coût annuel d'emprunt des titres vendus à découvert, prélevé à chaque barre sur le notionnel short. |
| `trail_stop` | aucun | Stop suiveur, en fraction du meilleur prix atteint depuis l'entrée. |
| `max_participation` | aucun | Part maximale du volume d'une barre que nos exécutions prennent sur un actif. Sans elle, tout ordre est servi en entier, quel que soit le volume. |
| `unfilled` | `carry` | Ce que le volume n'a pas permis de servir reste en attente jusqu'à être servi, remplacé ou annulé. `cancel` : abandonné. |
| `market_impact`, `impact_window` | 0, aucun | Impact de marché des exécutions agressives, loi en racine carrée : `m = market_impact x sqrt(quantité / volume de la barre)`, multiplié par la volatilité des rendements par barre sur `impact_window` barres si elle est donnée. Achat à `prix x (1 + m)`, vente à `prix / (1 + m)`. |

`run_backtest(..., trade_from=date)` ne négocie qu'à partir de `date` : les barres
d'avant servent au warm-up des indicateurs. `summary()` et `per_asset()` ne comptent
alors que les barres à partir de cette date (rendement annualisé, Sharpe, exposition,
rotation, benchmark), comme un balayage lancé avec le même `trade_from` ; `equity` et
`returns` gardent tout l'historique.

Le funding des perpétuels se donne avec les données : `data.with_funding(taux)`, une
matrice de taux par barre (positif : les longs paient les shorts), appliquée au
notionnel signé de chaque position. L'historique réel se charge avec le panel :

```python
from data_manager.derivatives import CCXTFundingProvider, FundingManager

funding = FundingManager(CCXTFundingProvider("binance"), data_dir="data")
data = MarketData.from_manager(manager, symbols, "1h", "2022-03-28", "2024-12-31", funding=funding)
print(data.funding_failures)   # symboles sans funding : comptés à zéro, jamais passés sous silence
```

Dans une expérience TOML : `funding = true` dans `[data]`, avec `provider = "ccxt"` et
un `exchange` explicite. Un règlement survenu à `T` est payé par la position tenue à
`T` : il est posé sur la première barre qui s'ouvre à `T` ou après, et le moteur
l'applique à la position d'ouverture de cette barre, avant ses ordres. C'est exact
quand les règlements tombent sur des ouvertures de barres (1 h, 4 h, 8 h) ; sur des
barres plus longues, un règlement en cours de barre porte sur la position de la barre
suivante. `with_funding_events` fait la même pose à partir de règlements horodatés.
Le funding est celui du contrat perpétuel de même sous-jacent, alors que les prix du
panel sont ceux du spot : la base entre les deux n'est pas modélisée.

### Moteur

Le moteur par défaut est un noyau numba parallèle (une colonne par cœur) qui
reproduit les règles de vectorbt : entrée avec tout le cash, sortie de toute la
position, retournement sur signal opposé, poids cibles sur un compte à cash partagé
avec les ventes avant les achats. `tests/simulation/test_kernel.py` vérifie que les ordres, le
capital, les trades et les métriques sont ceux de vectorbt pour chaque stratégie du
registre, avec ou sans cotations manquantes, stops compris. vectorbt n'est plus importé au
démarrage ; `result.portfolio` le charge à la demande et rejoue la simulation pour
un audit.

Les matrices sont rangées colonne par colonne en mémoire (ordre Fortran, celui de
pandas) : chaque noyau parcourt un actif à la fois sur une plage contiguë. Chaque
noyau parallèle existe aussi en variante série sans verrou de l'interpréteur
(`src/backtest_lib/threads.py`), que les balayages utilisent pour répartir les
combinaisons, et non plus les actifs, sur les cœurs.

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
| Signaux long, comptes indépendants | 41 322 | 0,9 ms | 29 ms | ×32 |
| Signaux long/short | 83 300 | 1,2 ms | 27 ms | ×23 |
| Signaux long/short avec stops | 102 571 | 1,3 ms | 30 ms | ×23 |
| Signaux, compte partagé | 83 300 | 6,8 ms | 66 ms | ×10 |
| Poids cibles, rééquilibrage périodique | 10 056 | 2,2 ms | 64 ms | ×29 |
| Poids cibles, un ordre par actif à chaque barre (sans frais) | 863 100 | 25 ms | 72 ms | ×3 |

Avec la courbe de capital, l'écart va de ×7 à ×65, car vectorbt la reconstruit à
part. Le noyau reste devant sur 5 × 2 000, 400 × 5 000 et 36 × 240 000 barres (de ×3
à ×39 sur la simulation). De bout en bout (`benchmarks/bench_full_native.py`), un run
avec résumé et tableau par actif prend 6,6 ms et un balayage de 12, 48 ou 192
combinaisons 10, 29 ou 103 ms, contre 129 ms et 1,8, 6,9 ou 27 s pour vectorbt appelé
directement avec quatre métriques. Ces écarts tiennent en bonne partie aux 15 cœurs :
sur un seul, l'avance sur la simulation va de ×3 à ×26 (×4 à ×6 pour les signaux en
comptes indépendants).

### Mesures des autres modules

`benchmarks/bench_general.py` mesure le reste sur le même panel, à chaud
(`benchmarks/results/general.json`).

| Simulation seule | Ordres | Noyau rapide | Moteur d'ordres |
|---|---|---|---|
| Signaux long | 41 322 | 1,0 ms | 1,6 ms |
| Signaux long/short | 24 737 | 1,2 ms | 2,0 ms |
| Signaux long/short avec stops (règles de stop différentes) | 85 007 / 87 864 | 1,5 ms | 2,7 ms |
| Ordres limite valables 6 barres, stop et objectif | 14 466 | n/a | 6,0 ms |
| Règle compilée avec sortie au temps | 41 738 | n/a | 1,7 ms |
| Signaux, stop suiveur, emprunt, levier 2 | 73 855 | n/a | 3,4 ms |
| Momentum en coupe, compte partagé à levier 1 | 17 438 | n/a | 65 ms |

- **Moteur d'ordres** : sans stop, il passe exactement les ordres du noyau rapide. Le
  compte partagé est son chemin lent : il n'est pas réparti sur les cœurs.
- **Capacité** : mesure ponctuelle, hors de ce script. Avec un plafond réglé pour mordre
  sur plus de la moitié des ordres, les signaux long passent de 1,5 à 5,0 ms (trois fois
  plus d'exécutions, le reste étant reporté) ; avec l'impact pondéré par la volatilité,
  8,0 ms. La construction de portefeuille complète (`PortfolioStrategy`, covariance
  complète) ajoute environ 40 ms à la stratégie de base ; PBO, test de réalité, CPCV et
  bootstrap prennent chacun moins de 0,1 s sur 192 combinaisons de 5 000 barres.
- **Indicateurs** : de 2 à 32 fois plus rapides que leur équivalent pandas sur treize
  indicateurs mesurés (moyenne mobile ×8, z-score ×30, médiane glissante ×32, RSI ×2).
  `cs_rank`, qui délègue à pandas, est un peu plus lent que l'appel direct (×0,8).
- **Balayages** : 192 combinaisons en 103 ms sur 15 threads contre 277 ms sur un seul
  (119 contre 385 ms avec stops). Avec le moteur d'ordres en comptes indépendants, les
  threads n'apportent rien (511 contre 568 ms) et le balayage reste par défaut sur un
  thread, la simulation étant déjà répartie par actif.
- **Carnet d'ordres** : 1 000 000 d'instantanés et 2 000 000 de transactions rejoués
  avec un teneur de marché à 5 ms de latence en 0,74 s (réveil toutes les 100 ms,
  6,0 millions d'événements, 354 000 exécutions) ou 0,23 s (réveil toutes les secondes).

Le rapport complet, avec manifoldbt, la mise à l'échelle, les balayages et le
démarrage à froid, est dans `benchmarks/rapport_benchmark.pdf`. Il se régénère
avec `bench_full_native.py`, `bench_full_mbt.py` (dans un environnement séparé où
manifoldbt est installé : ce n'est pas une dépendance du projet) puis
`make_report.py`, qui lit les mesures de `benchmarks/results/`.

La première exécution après une installation ou une modification de `kernel.py` ou
d'`order_engine.py` compile le noyau (une dizaine de secondes) ; le résultat est mis en
cache. Une règle `OrderRule` propre est compilée avec sa boucle à chaque nouveau
processus (quelques secondes).

Sur barres, l'impact de marché et l'exécution partielle ne sont pas modélisés ; le
coût d'emprunt et le funding ne le sont que par le moteur d'ordres. Un résultat est
une simulation historique, pas une performance attendue.

### Moteur d'ordres

Le noyau rapide ne connaît que deux gestes : tout investir ou tout vendre sur un
signal, et viser un poids. `src/backtest_lib/simulation/order_engine.py` simule des ordres explicites,
un ordre en attente par actif (un nouvel ordre remplace le précédent) :

| | |
|---|---|
| Types | au marché, limite, stop, stop-limite, annulation ; durée de validité en barres (`valid_for`). |
| Tailles | `units`, `value`, `percent` du capital, ou cibles `target_units`, `target_value`, `target_percent`. |
| Sorties attachées | stop-loss, take-profit et stop suiveur, par ordre ou par défaut depuis la configuration. |
| Comptes | un par actif (`independent`) ou un seul (`shared`, les ordres qui réduisent passent avant ceux qui augmentent). |
| Coûts | frais taker et maker, frais et glissement par actif, coût d'emprunt, funding, impact de marché. |
| Capacité | plafond de participation au volume de la barre, exécution partielle, reste reporté ou abandonné. |
| Risque | levier maximal, vente à découvert interdite sur demande, liquidation quand le capital d'un compte tombe à zéro. |

Une stratégie y accède de deux façons. `Orders` décrit les ordres par des matrices,
comme des signaux :

```python
from backtest_lib import Orders, indicators as ind

def generate(self, data):
    creux = data.close <= ind.rolling_min(data.close, 48)
    return Orders(
        size=creux.astype(float).where(creux) * 0.5, size_type="target_percent",
        limit=data.close * 0.99, valid_for=6,      # limite 1 % sous la clôture, 6 barres
        sl_stop=0.03, tp_stop=0.04,
    )
```

`OrderRule` passe une fonction compilée, appelée à la clôture de chaque barre pour
chaque actif avec l'état de sa position : c'est la voie pour une règle qui dépend de
la position en cours (sortie au temps, renforts, taille selon le capital).

```python
from numba import njit
from backtest_lib import OrderRule, indicators as ind, order_engine as oe

@njit
def sortie_au_temps(i, col, position, cash, equity, entry, held, open_, high, low, close, z):
    if position == 0.0:
        return oe.market(1.0, oe.TARGET_PERCENT) if z[i, col] < -2.0 else oe.no_order()
    if held >= 24 or z[i, col] >= 0.0:           # `held` : barres depuis l'entrée
        return oe.close_position()
    return oe.no_order()

def generate(self, data):
    return OrderRule(sortie_au_temps, (ind.zscore(data.close, 12),))
```

Règles d'exécution, différentes de celles du noyau rapide sur deux points signalés
dans `result.assumptions()` :

- un ordre au marché émis à la clôture de `t` s'exécute selon `execution` ; un ordre
  limite ou stop est actif à partir de la barre `t+1` et testé sur son ouverture, son
  haut et son bas. Une barre qui ouvre au-delà du prix sert l'ordre à l'ouverture ;
- les stops attachés se calculent sur le **prix d'exécution de l'entrée** (et non sur
  la clôture de la barre d'entrée) ; le stop-loss paie le glissement et les frais
  taker, le take-profit les frais maker. Si une barre touche les deux, le stop-loss
  est retenu ;
- en compte partagé à levier 1, l'exposition brute ne dépasse pas le capital : un
  portefeuille long/short à 100 % de chaque côté y est rogné, alors que le noyau
  rapide finance les achats par le produit des ventes à découvert. Monter `leverage`
  pour retrouver ce comportement. Les hypothèses d'un run en compte partagé sur le
  noyau rapide le disent : `levier maximal : non plafonné`.

`tests/simulation/test_order_engine.py` vérifie que ce moteur passe exactement les mêmes ordres
que le noyau rapide (donc que vectorbt) sur les stratégies à signaux, et en compte
partagé quand le levier ne rogne rien ; chaque règle a son scénario calculé à la main.

### Capacité et impact de marché

Par défaut un ordre est servi en entier, quelle que soit sa taille : un backtest donne
alors le même rendement à 1 000 ou à 100 millions de capital. Deux hypothèses rendent
le résultat dépendant de la taille ; en fixer une sélectionne le moteur d'ordres.

```python
from backtest_lib import BacktestConfig, run_backtest
from backtest_lib.evaluation.capacity import capacity_curve, participation

result = run_backtest(data, strategy, config)
print(participation(result))   # part du volume des barres prise par les ordres, par actif

sized = BacktestConfig(init_cash=10_000, max_participation=0.05,
                       market_impact=1.0, impact_window=168)
print(capacity_curve(data, strategy, sized, [1e3, 1e4, 1e5, 1e6]))
```

- **Plafond** (`max_participation`) : les exécutions d'un actif sur une barre ne
  dépassent pas cette part de son volume. Le reste attend les barres suivantes
  (`unfilled="carry"`) : une cible garde sa cible, une quantité devient le reste à
  négocier, un ordre au marché reste au marché. Avec `unfilled="cancel"`, il est abandonné.
- **Stops** : un stop-loss déclenché mais servi en partie laisse un ordre au marché
  pour le reste, même si le prix repasse le niveau. Un take-profit servi en partie
  attend que son niveau soit de nouveau touché.
- **Impact** (`market_impact`) : les ordres au marché, les stops et les stop-loss
  paient `m = market_impact x sqrt(quantité / volume)`, en plus du glissement. Avec
  `impact_window`, `m` est multiplié par la volatilité des rendements par barre connue
  à la barre précédente : c'est la loi usuelle `Y x sigma x sqrt(Q / V)`, avec `Y` de
  l'ordre de 1. Les ordres limite et les take-profits ne paient pas d'impact mais
  comptent dans le plafond.
- **Barre sans volume** : elle ne sert aucun ordre dès qu'une des deux hypothèses est fixée.
- **Hors modèle** : la liquidation d'un compte épuisé échappe au plafond et à l'impact.

`participation(result)` se lit sur n'importe quel run, même sans plafond : c'est le
premier diagnostic. `capacity_curve` rejoue la stratégie à plusieurs capitaux
(`init_cash`, donc par actif en comptes séparés). Avec l'impact seul le rendement
baisse quand le capital monte ; avec un plafond, un gros capital n'arrive plus à
s'investir et son rendement tend vers zéro, ce qui se lit dans `mean_gross_exposure`.

Le volume est celui des barres du panel, donc celui de la place dont elles viennent.
Le coefficient d'impact est une hypothèse à calibrer, pas une mesure ; l'exécution
reste au prix d'exécution de la barre, alors qu'un ordre réparti sur la barre serait
servi autour de son prix moyen.

## Stratégies

Une stratégie est une dataclass : ses champs sont ses paramètres, `generate(data)`
renvoie des `Signals` (entrées/sorties booléennes), des `Weights` (poids cibles), des
`Orders` ou une `OrderRule` (voir le moteur d'ordres).
La valeur à la ligne `t` est ce que l'on sait à la clôture de `t` ; la stratégie ne
décale jamais ses sorties, c'est le moteur qui applique le délai d'exécution.

| Stratégie | Sortie | Idée |
|---|---|---|
| `ZScoreReversion` | signaux | Retour à la moyenne du z-score du prix, long et short optionnel. Le long sort quand le z-score remonte à `exit`, le short quand il redescend à `-exit` : `allow_short` ne change pas la jambe longue. |
| `LeadSpreadReversion` | signaux | Z-score du spread log(suiveur / lead), une seule jambe négociée. |
| `MovingAverageCross` | signaux | Croisement de moyennes mobiles. |
| `BollingerRocReversion` | signaux | Bandes de Bollinger élargies par l'ATR, filtre ROC, long/short. |
| `PairsSpread` | poids | Pairs trading deux jambes, hedge ratio glissant, Kalman ou statique. |
| `CrossSectionalMomentum` | poids | Momentum en coupe transversale long/short, rééquilibré périodiquement. |
| `PortfolioStrategy` | poids | Enveloppe : applique une construction de portefeuille à n'importe quelle stratégie ci-dessus (voir plus bas). |

```python
from dataclasses import dataclass
from backtest_lib import MarketData, Signals, Strategy, indicators as ind

@dataclass(frozen=True)
class Breakout(Strategy):
    window: int = 48

    @property
    def warmup(self) -> int:
        return self.window + 1

    def generate(self, data: MarketData) -> Signals:
        canal = ind.donchian(data.high, data.low, self.window)
        # le canal de la barre précédente : la barre courante ne se compare pas à elle-même
        return Signals(
            entries=data.close > canal.upper.shift(1),
            exits=data.close < canal.lower.shift(1),
        )
```

## Construction de portefeuille

`src/backtest_lib/portfolio.py` sépare le signal du dimensionnement. `PortfolioStrategy`
enveloppe une stratégie à signaux ou à poids et applique, dans cet ordre : poids tenus
de la base, pondération en inverse de la volatilité, neutralité (dollar ou bêta),
ciblage de volatilité, lissage, plafonds (par actif, net, brut).

```python
from backtest_lib import BacktestConfig, run_backtest, run_sweep
from backtest_lib.portfolio import PortfolioStrategy
from backtest_lib.strategies import CrossSectionalMomentum

strategy = PortfolioStrategy(
    CrossSectionalMomentum(lookback=48, top=0.25),
    neutral="beta",              # bêta nul contre l'univers équipondéré
    target_vol=0.30,             # volatilité annualisée visée
    max_leverage=2.0, max_weight=0.4, max_gross=2.0,
    risk_window=168, vol_band=0.1,
)
config = BacktestConfig(portfolio="shared", leverage=3.0)
result = run_backtest(data, strategy, config)
sweep = run_sweep(data, strategy, {"base__lookback": [24, 48, 96], "target_vol": [0.2, 0.3]}, config)
```

Les paramètres de la stratégie de base se lisent et se balaient avec le préfixe
`base__`. Dans un fichier d'expérience, la base se déclare dans `[strategy.base]`.
Les mêmes briques existent en fonctions sur des matrices de poids, toutes causales :
`target_volatility`, `inverse_volatility`, `dollar_neutral`, `beta_neutral`,
`cap_weights`, `cap_net`, `cap_gross`, `smooth_weights`, `signals_to_weights`.

- **Risque estimé** : covariance des rendements par barre, exponentielle ou glissante,
  moments non centrés. `covariance="diagonal"` ignore les corrélations : plus rapide,
  mais la volatilité réalisée s'écarte alors de la cible.
- **Actif sans historique** : poids nul tant que son risque ou son bêta n'est pas estimable.
- **Levier** : le noyau rapide ne plafonne pas l'exposition brute, il rogne seulement
  par le cash. Pour simuler un ciblage avec levier, fixer `BacktestConfig(leverage=L)`
  avec `L` nettement au-dessus de `max_leverage` et de `max_gross` : au plafond, des
  ordres ne sont pas servis et le portefeuille perd sa couverture.
- **Entre deux rééquilibrages** : plafonds et neutralité portent sur les consignes
  émises, pas sur les poids qui dérivent avec les prix.
- **Rotation** : `rebalance="every_bar"` avec un ciblage de volatilité émet des ordres à
  chaque barre ; `vol_band` ou `rebalance_tolerance` la limitent.

## Indicateurs

`backtest_lib.indicators` fournit 76 indicateurs compilés. Chacun prend des `Series`
ou des `DataFrame` (lignes = barres, colonnes = symboles) et renvoie le même format ;
les indicateurs à plusieurs sorties renvoient un tuple nommé (`bollinger(...).upper`).

| Famille | Fonctions |
|---|---|
| Moyennes | `sma`, `ema`, `rma` (Wilder), `wma`, `dema`, `tema`, `hma`, `kama`, `vwma`, `rolling_median` |
| Dispersion et canaux | `rolling_std`, `rolling_var`, `zscore`, `bollinger`, `keltner`, `donchian`, `true_range`, `atr`, `natr`, `ulcer_index` |
| Momentum et oscillateurs | `roc`, `momentum`, `rsi`, `stochastic`, `stoch_rsi`, `macd`, `ppo`, `cci`, `williams_r`, `adx`, `aroon`, `trix`, `tsi`, `cmo`, `ultimate_oscillator`, `efficiency_ratio` |
| Volume | `obv`, `rolling_vwap`, `mfi`, `cmf`, `ad_line`, `chaikin_oscillator`, `force_index` |
| Volatilité | `realized_vol`, `parkinson`, `garman_klass`, `rogers_satchell`, `yang_zhang` |
| Statistiques glissantes | `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `rolling_argmax`, `rolling_argmin`, `rolling_corr`, `rolling_cov`, `rolling_beta`, `rolling_skew`, `rolling_kurt`, `rolling_rank`, `rolling_quantile`, `rolling_mad`, `rolling_slope`, `rolling_r2`, `ewm_std`, `returns`, `log_returns`, `drawdown` |
| Coupe transversale | `cs_rank`, `cs_zscore`, `cs_demean`, `cs_scale`, `cs_winsorize` |
| Signaux | `crossover`, `crossunder`, `bars_since` |

Conventions, vérifiées par `tests/test_indicators.py` sur tout le registre
`indicators.INDICATORS` :

- **causalité** : la valeur à la ligne `t` n'utilise que les barres jusqu'à `t`, et
  rien n'est décalé. Tronquer l'entrée ne change aucune valeur passée ;
- **fenêtres** : NaN tant que la fenêtre n'est pas pleine, et dès qu'elle contient un
  NaN, comme `pandas.rolling` ;
- **moyennes exponentielles** (`ema`, `rma`, et donc MACD, RSI, ATR, ADX) : première
  valeur égale à la première observation, comme pandas avec `adjust=False`, et non
  la moyenne simple de TA-Lib. Les premières barres diffèrent donc de TA-Lib ;
- **fenêtre constante** : un rapport dont le dénominateur est une dispersion nulle
  (z-score, %B, corrélation, stochastique, CCI) vaut NaN, là où pandas laisse un
  résidu d'arrondi ;
- `roc` est en pourcentage ; `cs_rank` va de 0 à 1 inclus.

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

`src/backtest_lib/evaluation/validation.py` mesure ce que vaut le meilleur d'un balayage, à partir
des rendements par barre que le balayage conserve :

```python
from backtest_lib import run_backtest, validation as v

pbo = v.probability_of_backtest_overfitting(sweep, n_blocks=16)
print(pbo.summary())          # PBO, pente hors échantillon / en échantillon, probabilité de perte

print(v.reality_check(sweep, method="spa").p_value)   # la meilleure combinaison bat-elle zéro ?

cv = v.purged_cross_validation(data, strategy, grid, config, purge=48, n_groups=6, n_test_groups=2)
print(cv.summary())           # plusieurs chemins hors échantillon, paramètres choisis hors test

best = run_backtest(data, strategy.replace(**sweep.best_params()), config)
print(v.bootstrap_backtest(best, n_boot=5000).table)  # intervalles de confiance des métriques
```

| Outil | Ce qu'il mesure | Limite |
|---|---|---|
| `probability_of_backtest_overfitting` | Fréquence à laquelle le meilleur en échantillon finit sous la médiane hors échantillon (CSCV). 0,5 : la sélection ne vaut pas mieux qu'un tirage au sort. | Mesure la stabilité du classement, pas une performance déployable. |
| `reality_check` | p-valeur de « la meilleure combinaison ne bat pas le benchmark », corrigée du nombre d'essais (White, ou SPA de Hansen). | Porte sur le rendement moyen par barre, pas sur le Sharpe. |
| `purged_cross_validation` | Paramètres choisis sur les blocs d'entraînement, mesure sur les blocs de test, avec purge et embargo (CPCV). | Chaque combinaison est simulée une fois sur toute la période : `purge` doit couvrir l'horizon de détention. |
| `bootstrap_backtest`, `bootstrap_metrics` | Intervalles de confiance du Sharpe, du rendement annualisé, de la volatilité et du drawdown (bootstrap stationnaire par blocs). | Sur le meilleur d'un balayage, l'intervalle reste biaisé par la sélection. |
| `metrics.minimum_track_record_length` | Nombre de barres nécessaire pour qu'un Sharpe soit significatif. | Infini si le Sharpe ne dépasse pas la référence. |

Les combinaisons sont réparties sur un thread par cœur (`workers=` pour en changer),
avec les mêmes résultats qu'en séquentiel. Une stratégie qui appelle ses propres
noyaux numba `parallel=True` doit déclarer `thread_safe = False` : numba arrête le
processus quand deux threads entrent ensemble dans un tel noyau. Par précaution, le
balayage reste sur un thread s'il trouve un noyau parallèle dans le module de la
stratégie, ainsi qu'avec `engine="vectorbt"`. Il y reste aussi, sauf `workers=`
explicite, avec le moteur d'ordres en comptes indépendants, où les threads ne font
rien gagner.

## Carnet d'ordres

`backtest_lib.simulation.lob` rejoue un carnet à profondeur fixe (instantanés L2) et le flux
des transactions d'un symbole, et simule des ordres au niveau de la file d'attente.
Les données sont à fournir (`BookData.from_frames`, `from_parquet`) : le
`data_manager` ne télécharge pas d'historique de carnet. `synthetic_book` en
fabrique un pour les tests ; il ne contient pas de sélection adverse et ne dit rien
de la rentabilité d'une stratégie.

```python
from backtest_lib import BookConfig, BookData, lob, run_book

data = BookData.from_frames(book, trades, symbol="BTC/USDT", tick_size=0.1)
config = BookConfig(maker_fee=0.0, taker_fee=0.0004,
                    entry_latency="5ms", cancel_latency="5ms", wake_interval="100ms")
result = run_book(data, lob.market_maker(size=0.01, skew_ticks_per_unit=2.0), config)
print(result.summary())       # PnL, frais, part maker, glissement des ordres au marché...
print(result.assumptions())
```

| Règle | Modèle |
|---|---|
| Ordre exécutable à l'arrivée | Il consomme l'échelle opposée affichée, niveau par niveau, frais taker. La liquidité prise ne revient qu'à l'instantané suivant. `GTC`, `IOC`, `POST_ONLY`. |
| Ordre qui repose | File devant lui : la taille affichée à son prix, plus nos ordres plus anciens au même prix. |
| Transaction à notre prix | Elle brûle d'abord la file ; seul l'excédent nous sert, frais maker. Une transaction au travers de notre prix nous sert directement. |
| Nouvel instantané | La file avance si la taille affichée a baissé, jamais ne recule. Si le prix opposé traverse strictement le nôtre, l'ordre est exécuté. |
| Latence | Un ordre arrive `entry_latency` après son émission, une annulation `cancel_latency` après ; entre-temps l'ordre peut être servi. |

Stratégies fournies : `market_maker`, `twap` (au marché ou passif) et
`scheduled_orders`, qui rejoue contre le carnet les ordres d'une stratégie sur
barres pour mesurer leur glissement réel. Une stratégie propre est une fonction
`@njit` qui, à chaque réveil, lit le carnet et ses ordres vivants et écrit ses
cotations cibles (`BookStrategy`). `run_book_sweep` balaie une grille en threads.

Limites du modèle, rappelées par `assumptions()` : le carnet rejoué est exogène (nos
ordres ne le déplacent pas et n'y figurent pas), la file au-delà de la profondeur
visible vaut zéro (optimiste), pas d'ordres cachés ni de stops, un seul symbole,
aucune limite de trésorerie ni marge, latence fixe.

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
n'écrivent jamais au même endroit, et un dossier existant n'est jamais réécrit. Deux
runs identiques lancés dans la même seconde reçoivent chacun leur dossier (suffixe
`-2`, `-3`...).

Un run s'écrit dans `<dossier>.partial` et ne prend son nom qu'une fois tous ses
fichiers écrits, balayage et walk-forward compris : un dossier sans ce suffixe est
complet, et un `.partial` qui traîne vient d'un processus interrompu. `backtest run`
calcule tout avant d'écrire : si le balayage ou le walk-forward échoue, aucun dossier
ne reste. Une grille vide, ou `[walk_forward]` sans `[sweep.grid]`, est refusée à la
lecture du fichier. Le nom d'une expérience ne garde que lettres, chiffres, `.`, `-`
et `_` dans le nom du dossier.

## Organisation du dépôt

```
backtest/
├── src/
│   ├── backtest_lib/        la bibliothèque
│   │   ├── data.py          panel de marché (MarketData), chargement, funding
│   │   ├── strategy.py      contrat d'une stratégie : Signals, Weights, Orders
│   │   ├── indicators.py    indicateurs compilés
│   │   ├── portfolio.py     construction de portefeuille
│   │   ├── strategies/      stratégies fournies
│   │   ├── simulation/      engine (run_backtest), kernel (noyau rapide),
│   │   │                    order_engine (ordres explicites), lob (carnet d'ordres)
│   │   ├── evaluation/      metrics, report, sweep, walkforward, validation, capacity
│   │   ├── research/        recherche de paires : stats, hedge, pairs
│   │   ├── runs/            experiment (fichier TOML), store (enregistrement des runs)
│   │   ├── cli.py           commande `backtest`
│   │   └── threads.py       noyaux numba par colonne et balayages en threads
│   ├── broker/              exécution d'ordres paper ou réels, non reliée au backtest
│   └── legacy_engine/       ancien moteur, gardé pour le skill de recherche de paires
├── tests/                   suite offline, rangée comme la bibliothèque
├── experiments/             fichiers d'expérience TOML
├── benchmarks/              scripts de mesure, résultats et rapport PDF
├── docs/                    référence d'API (doc.html) et présentation
├── examples/                démonstration du broker en paper
└── .agents/skills/          skills d'acquisition de données et de recherche de paires
```

Tout s'importe depuis la racine du paquet, quel que soit le sous-dossier :
`from backtest_lib import run_backtest, metrics, validation, lob`. Les chemins complets
(`backtest_lib.simulation.engine`, `backtest_lib.evaluation.sweep`...) ne servent que
pour les fonctions internes.

`data/`, `data_repo/` et `backtests/` sont des données et des sorties locales, hors de
Git. `legacy_engine` simule un actif par processus, exécute le signal sur la barre qui
le produit et son cache ne distingue ni paramètres ni période : préférer `backtest_lib`.

`AGENTS.md` décrit les conventions pour les agents ; [docs/doc.html](docs/doc.html) est la référence d'API.

## Execution live (paper / real)

Le package [`broker`](src/broker/) ajoute une couche d'execution d'ordres reels, totalement decouplee du backtest. Une interface unique (`Broker`) pour les 3 brokers supportes :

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

- sur barres, la capacité (plafond de volume, impact de marché), le coût d'emprunt et le funding ne sont pris en compte que par le moteur d'ordres, et seulement si on les renseigne ; par défaut un ordre est servi en entier ;
- le coefficient d'impact est une hypothèse non calibrée, et le volume est celui de la seule place dont viennent les barres ;
- la validation croisée purgée simule chaque combinaison une fois sur toute la période : elle n'a pas été testée avec le moteur d'ordres, le compte partagé ou le funding ;
- le moteur d'ordres tient un seul ordre en attente par actif ;
- le simulateur sur carnet traite un symbole à la fois, sur un carnet exogène, et le `data_manager` ne fournit pas d'historique de carnet ;
- pas de calendrier de marché : sur actions, les trous de `coverage()` incluent nuits et week-ends ;
- `scan_pairs` teste les paires une à une (environ 25 paires par seconde sur 3 600 barres) ;
- côté données : prix crypto spot uniquement via ccxt (le funding vient du perpétuel, pas ses prix), pas d'historique de carnet, pas d'univers point-in-time ; l'historique de funding n'a été testé que hors ligne ;
- brokers : market + limit seulement, pas de flux de fills, aucun pont automatique entre une stratégie et l'envoi d'ordres.
