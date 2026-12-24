# Simulation sur barres

Hypothèses, noyau rapide, moteur d'ordres et modèle de capacité. Un résultat est une
simulation historique, pas une performance attendue.

[Retour au README](../README.md)

## Hypothèses de simulation

Elles sont portées par `BacktestConfig`, affichées par `result.assumptions()` et
écrites dans le manifeste et le rapport de chaque run.

| Paramètre | Défaut | Sens |
|---|---|---|
| `execution` | `next_open` | Signal connu à la clôture de `t`, exécuté à l'ouverture de `t+1`. `next_close` : clôture de `t+1`. `same_close` : même barre (optimiste). |
| `fees`, `fixed_fees` | 0.001, 0 | Frais proportionnels et fixes par ordre. |
| `slippage` | 0.0005 | Glissement défavorable sur le prix d'exécution. |
| `portfolio` | `independent` | Un compte par actif doté de `init_cash`. `shared` : un seul compte, cash partagé (obligatoire pour les stratégies à poids cibles). |
| `position_size` | 1 / N | Compte partagé avec des signaux : fraction du capital par position. N est le nombre d'actifs négociés, qu'ils reçoivent un signal ou non : la taille ne dépend pas de la suite du panel. |
| `calendar` | `crypto` | Annualisation 365 j / 24 h ; `equity` : 252 j / 6,5 h. |
| `sl_stop`, `tp_stop` | aucun | Stop-loss et take-profit en fraction du prix d'entrée. Ils passent par le moteur d'ordres (`stop_model="orders"`) : niveau calculé sur le prix d'exécution de l'entrée, stop-loss testé dès le reste de la barre d'entrée (le take-profit à partir de la barre suivante, l'ordre des prix dans une barre étant inconnu), stop-loss avant take-profit, glissement et frais taker sur le stop, frais maker sur le take-profit. |
| `stop_model` | `orders` | `vectorbt` : convention du noyau rapide et de vectorbt, gardée pour comparer les deux moteurs. Niveau sur la clôture de la barre d'entrée, rien sur cette barre, stop exécuté sans glissement : optimiste. Comptes `independent` seulement. |
| `delisting` | `close` | Un actif dont les cotations s'arrêtent avant la fin du panel est fermé à la première barre sans cotation, au dernier prix connu, avec glissement et frais taker ; plus aucun ordre n'y est servi et le capital est libéré. La fin n'est donc connue qu'en constatant l'absence de cotation. `hold` : la position reste ouverte, valorisée à son dernier prix indéfiniment (optimiste). Un tel panel passe par le moteur d'ordres. |
| `delisting_loss` | 0 | Perte appliquée au dernier prix lors de cette fermeture (0,5 = moitié du prix perdue). |
| `engine` | `native` | Noyau numba de `src/backtest_lib/simulation/kernel.py`. `vectorbt` : moteur de référence, mêmes résultats, plus lent, installé seulement avec les outils de développement (`uv sync --locked`, sans `--no-dev`). `orders` : moteur d'ordres général, pris d'office dès qu'une stratégie ou une hypothèse le demande. |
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
| `maintenance_margin` | 0 | Marge de maintenance en fraction de l'exposition brute. En compte séparé, la position est liquidée au prix où le capital atteint ce seuil dans la barre, ou à l'ouverture après un gap, avant un stop-loss plus éloigné ; en compte partagé, à la clôture. Le compte garde la marge restante. 0 : liquidation quand le capital tombe à zéro. |
| `liquidation_fee` | 0 | Frais de liquidation, en fraction du notionnel liquidé, en plus des frais taker. |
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

## Données autres que les prix

`data.with_extra(nom, lignes)` ajoute une série datée au panel (on-chain, flux d'ETF, macro...).
La stratégie la lit dans `data.extra[nom]`, une matrice barres × symboles comme `data.close` :

```python
import asyncio
from data_manager.etf import FarsideETFFlowClient, dated_flows
from data_manager.onchain import OnchainClient, dated_rows

client = OnchainClient()
btc = dated_rows(asyncio.run(client.coinmetrics("btc")))
eth = dated_rows(asyncio.run(client.coinmetrics("eth")))
flows = dated_flows(asyncio.run(FarsideETFFlowClient().fetch_bitcoin_flows()))

# une série par symbole, ou une seule pour tout le panel
data = data.with_extra("mvrv", {"BTC/USDT": btc["btc.CapMVRVCur"], "ETH/USDT": eth["eth.CapMVRVCur"]})
data = data.with_extra("flux_etf", flows, max_age="5D")

class PasCher(Strategy):
    def generate(self, data):
        entrees = data.extra["mvrv"] < 1.0
        return Signals(entrees, ~entrees)
```

Chaque ligne a trois colonnes : `timestamp` (la date décrite), `available_at` (l'instant de
publication, obligatoire) et `value`. La ligne `t` ne montre que ce qui est publié à la clôture
de la barre `t`. Une révision compte à partir de sa propre publication. Avant la première
valeur, c'est NaN ; avec `max_age`, une source arrêtée redevient NaN au lieu de rester figée.
La clôture est l'ouverture plus le timeframe : pour des actions en journalier, elle tombe à
minuit UTC, après la séance. Une valeur publiée entre les deux serait donc vue trop tôt avec
`execution="same_close"`.

`dated_rows` et `dated_flows` posent `available_at` avec un délai :

| Série | Utilisable après | D'où vient le délai |
|---|---|---|
| MVRV, réserves des plateformes, adresses, transactions (CoinMetrics) | 36 h | mesuré : publié entre 24 et 30 h |
| stablecoins, TVL (DefiLlama) | 36 h | mesuré : stable à 0,1 % près dès 30 h |
| volume DEX (DefiLlama) | 48 h | mesuré : encore 9 % d'écart à 30 h |
| Fear & Greed | 6 h | mesuré : publié en moins de 20 min |
| flux des ETF Bitcoin (Farside) | 39 h | supposé, avec marge |

Le délai part du début du jour décrit. Les mesures portent sur une semaine (29 novembre au
7 décembre 2026). Les sources ne donnent que l'historique **tel qu'il est aujourd'hui** : les
réserves des plateformes et la TVL peuvent avoir été corrigées longtemps après, quand de
nouvelles adresses ou de nouveaux protocoles ont été rattachés. Un résultat qui repose sur
elles est à confirmer en papier. Les séries entrent dans l'empreinte du run, mais ne se
déclarent pas encore dans un fichier TOML.

## Noyau rapide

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

La première exécution après une installation ou une modification de `kernel.py` ou
d'`order_engine.py` compile le noyau (une dizaine de secondes) ; le résultat est mis en
cache. Une règle `OrderRule` propre est compilée avec sa boucle à chaque nouveau
processus (deux à trois secondes). La définir au niveau du module, pas dans `generate` :
une fonction recréée à chaque appel serait recompilée à chaque fois.

## Moteur d'ordres

Le noyau rapide ne connaît que deux gestes : tout investir ou tout vendre sur un
signal, et viser un poids. `src/backtest_lib/simulation/order_engine.py` simule des ordres explicites,
jusqu'à quatre ordres en attente par actif, un par emplacement (un nouvel ordre remplace
celui de son emplacement) :

| | |
|---|---|
| Types | au marché, limite, stop, stop-limite, annulation ; durée de validité en barres (`valid_for`). |
| Plusieurs ordres | quatre emplacements par actif, traités dans l'ordre où la barre les atteint (marché et ouverture d'abord, puis distance du prix à l'ouverture) ; groupes OCO : un ordre exécuté annule les autres de son groupe. |
| Tailles | `units`, `value`, `percent` du capital, ou cibles `target_units`, `target_value`, `target_percent`. |
| Sorties attachées | stop-loss, take-profit et stop suiveur, par ordre ou par défaut depuis la configuration. |
| Comptes | un par actif (`independent`) ou un seul (`shared`, les ordres qui réduisent passent avant ceux qui augmentent). |
| Coûts | frais taker et maker, frais et glissement par actif, coût d'emprunt, funding, impact de marché. |
| Capacité | plafond de participation au volume de la barre, exécution partielle, reste reporté ou abandonné. |
| Risque | levier maximal, vente à découvert interdite sur demande, marge de maintenance et liquidation dans la barre, fermeture des actifs qui cessent d'être cotés. |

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

`OrderSlots` met plusieurs `Orders` en attente à la fois, un par emplacement, avec des
groupes OCO. Entrée sur cassure des deux côtés, la première déclenchée annule l'autre :

```python
from backtest_lib import Orders, OrderSlots, indicators as ind

def generate(self, data):
    haut, bas = ind.rolling_max(data.high, 24), ind.rolling_min(data.low, 24)
    achat = Orders(size=data.close * 0 + 1.0, stop=haut, valid_for=1)
    vente = Orders(size=data.close * 0 - 1.0, stop=bas, valid_for=1)
    return OrderSlots((achat, vente), oco=(1, 1))
```

`OrderRule` passe une fonction compilée, appelée à la clôture de chaque barre pour
chaque actif avec l'état de sa position : c'est la voie pour une règle qui dépend de
la position en cours (sortie au temps, renforts, taille selon le capital). Avec
`orders_per_bar=n` (au plus 4), elle renvoie un tuple de `n` ordres, chacun dans
l'emplacement donné par son argument `slot` (`oe.limit(1.0, 95.0, slot=0, oco=1)`).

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

#### Mémoire, stops déplacés et gain réalisé

Avec `memory=k`, la règle garde `k` nombres par actif d'une barre à l'autre et reçoit deux
arguments de plus, avant les siens : `realized`, le gain réalisé cumulé de l'actif (net des
frais payés et du financement), et `memory`, à zéro au départ. `oe.set_exits(sl, tp, trail)`
change les sorties de la position ouverte. Exemple : stop ramené au prix d'entrée après 3 %
de gain, et 24 barres de pause après une perte :

```python
from numba import njit
from backtest_lib import OrderRule, indicators as ind, order_engine as oe

@njit
def prudente(i, col, position, cash, equity, entry, held, open_, high, low, close,
             realized, memory, z, pause):
    if realized < memory[col, 0]:                # le dernier trade a perdu
        memory[col, 1] = i + pause
    memory[col, 0] = realized
    if position > 0.0:
        if close[i, col] > entry * 1.03:
            return oe.set_exits(sl=entry)        # 3 % de gain : stop au prix d'entrée
        return oe.no_order()
    if i < memory[col, 1] or z[i, col] > -2.0:
        return oe.no_order()
    return oe.market(1.0, oe.PERCENT, sl=0.03, tp=0.08)

def generate(self, data):
    return OrderRule(prudente, (ind.zscore(data.close, 12), 24), memory=2)
```

- `set_exits` prend des **prix** pour `sl` et `tp`, une fraction pour `trail` ; NaN (défaut)
  laisse la sortie en place, `np.inf` la retire. Le changement vaut à partir de la barre
  suivante ; un prix déjà franchi sort à l'ouverture. Il marche aussi sans `memory`.
- En compte partagé, la règle est appelée actif par actif, dans l'ordre des colonnes, et voit
  la mémoire de tous : `memory[:, 0].sum()` compte par exemple les positions ouvertes, et
  `col == 0` marque le début d'une barre. Les premiers actifs sont donc servis d'abord ;
  pour choisir les meilleurs, les classer quand `col == 0`.
- En comptes séparés, chaque actif ne voit que ses propres cases.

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

## Capacité et impact de marché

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
