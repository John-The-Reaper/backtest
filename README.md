# backtest-lib

Recherche et backtest quantitatifs multi-actifs : tester vite une idée de stratégie sur
un univers d'actifs (crypto, actions), avec des hypothèses explicites et un résultat
que l'on peut retracer.

| | |
|---|---|
| **Simulation** | 36 symboles × 24 000 barres en 0,9 ms, soit 33 fois plus vite que vectorbt, avec les mêmes ordres |
| **Run complet** | indicateurs, simulation et métriques en 6,6 ms |
| **Balayage** | 192 combinaisons de paramètres en 103 ms |
| **Contenu** | 7 stratégies, 76 indicateurs compilés, moteur d'ordres, carnet d'ordres, validation |
| **Tests** | 1 000 tests hors ligne, sans réseau ni ordre réel |

Mesures sur un Apple M5 Pro à 15 cœurs ; le détail et les réserves sont dans
[Benchmarks](#benchmarks).

## Sommaire

- [Ce que fait la bibliothèque](#ce-que-fait-la-bibliothèque)
- [Installation](#installation)
- [Démarrage rapide](#démarrage-rapide)
- [Procédures](#procédures)
- [Benchmarks](#benchmarks)
- [Documentation](#documentation)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Limites](#limites)

## Ce que fait la bibliothèque

- **Données** : panel OHLCV aligné, avec rapport de couverture et de qualité. L'acquisition
  reste dans le paquet voisin [`../data_manager`](../data_manager).
- **Simulation sur barres** : tout l'univers en un seul appel d'un noyau numba compilé,
  délai d'exécution et coûts explicites. Une stratégie émet des signaux, des poids
  cibles ou des ordres explicites (limite, stop, stop suiveur, levier, funding).
- **Capacité** : plafond de participation au volume, exécution partielle, impact de marché.
- **Simulation sur carnet d'ordres** : ordres limites avec file d'attente, ordres au
  marché qui consomment la profondeur, latence, frais maker et taker.
- **Indicateurs** : 76 indicateurs compilés et causaux (moyennes, canaux, oscillateurs,
  volume, volatilité, statistiques glissantes, coupe transversale).
- **Validation** : balayage réparti sur les cœurs, walk-forward hors échantillon,
  probabilité de surapprentissage, test de réalité, validation croisée purgée, bootstrap.
- **Recherche de paires** : cointégration, demi-vie, Hurst, ratio de couverture glissant
  ou Kalman, backtest à deux jambes.
- **Traçabilité** : chaque run dans son dossier, avec ses hypothèses, l'empreinte de ses
  données et son rapport.

## Installation

**Prérequis** : macOS ou Linux, [`uv`](https://docs.astral.sh/uv/), et les deux dépôts
`backtest` et `data_manager` placés côte à côte dans le même dossier.

1. Installer l'environnement, depuis `backtest` :

   ```bash
   uv sync --locked --group research
   ```

2. Vérifier que les données viennent bien du paquet voisin :

   ```bash
   uv run --locked python -c "import data_manager; print(data_manager.__file__)"
   ```

   Le chemin affiché doit se terminer par `data_manager/__init__.py`, dans le dossier voisin.

3. Lancer les tests :

   ```bash
   uv run --locked --group research pytest -q
   ```

   Résultat attendu : `1180 passed, 6 skipped`. Le premier lancement compile les noyaux
   numba et prend environ quatre minutes ; les suivants, un peu plus d'une minute.

Python 3.12 et `uv.lock` fixent l'environnement. Le groupe `research` ajoute statsmodels
pour les tests de cointégration ; sans lui, `uv sync --locked` suffit pour simuler.

## Démarrage rapide

Ce premier exemple télécharge les prix depuis Binance : il demande le réseau.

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

print(result.summary())      # Sharpe, Sortino, drawdown, alpha et bêta, trades, rotation, frais
print(result.per_asset())
print(result.assumptions())  # les hypothèses du run, à joindre à tout résultat
save_run(result)             # backtests/runs/<date>_<stratégie>_<empreinte>/
```

Un signal connu à la clôture d'une barre est exécuté à l'ouverture de la suivante. La
stratégie ne décale jamais ses sorties : seul le moteur applique ce délai.

## Procédures

### 1. Lancer une expérience depuis un fichier

Une expérience est un fichier TOML qui fixe symboles, dates, source, stratégie,
paramètres, capital, frais, glissement et exécution.

1. Copier le modèle [`experiments/zscore_lead_spread_crypto.toml`](experiments/zscore_lead_spread_crypto.toml)
   et l'adapter. La liste des stratégies et de leurs paramètres s'obtient avec :

   ```bash
   uv run --locked backtest strategies
   ```

2. Contrôler les données avant de simuler :

   ```bash
   uv run --locked backtest coverage experiments/zscore_lead_spread_crypto.toml
   ```

   Lire les trous, les doublons et les symboles en échec avant d'interpréter quoi que ce soit.

3. Lancer le run :

   ```bash
   uv run --locked backtest run experiments/zscore_lead_spread_crypto.toml
   ```

4. Ouvrir `report.md` dans le dossier créé sous `backtests/runs/`.

Le modèle fourni télécharge ses données (réseau requis). Avec `provider = "files"`, une
expérience lit des fichiers locaux sans réseau. Format du fichier et contenu d'un run :
[docs/runs.md](docs/runs.md).

### 2. Écrire une stratégie

1. Créer une dataclass dans `src/backtest_lib/strategies/`. Ses champs sont ses
   paramètres ; `generate` reçoit tout le panel et renvoie des `Signals`, des `Weights`,
   des `Orders` ou une `OrderRule`.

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

2. La ligne `t` ne contient que ce qui est connu à la clôture de `t`. Ne pas décaler les
   sorties pour simuler un délai : c'est le rôle de `BacktestConfig.execution`.
3. L'ajouter à `REGISTRY` dans `src/backtest_lib/strategies/__init__.py` : elle devient
   utilisable depuis un fichier d'expérience.
4. Lancer le test d'invariance au futur, qui parcourt tout le registre :

   ```bash
   uv run --locked --group research pytest -q tests/simulation/test_engine.py
   ```

Stratégies fournies, construction de portefeuille et indicateurs :
[docs/strategies.md](docs/strategies.md).

### 3. Chercher des paramètres sans se tromper

Le meilleur résultat d'un balayage est choisi sur les données qui le mesurent : il est
biaisé. Cette procédure dit ce qu'il vaut vraiment.

Avant de balayer, vérifier que le signal bat les mêmes signaux placés au hasard :
`timing.forward_returns` (sans simulation) et `timing.random_timing` (sur un run), décrits
dans [docs/validation.md](docs/validation.md).

```python
from backtest_lib import run_sweep, validation as v, walk_forward

grid = {"window": [12, 24, 48, 96], "entry": [1.5, 2.0, 2.5]}

sweep = run_sweep(data, strategy, grid, config)                    # 1. balayer
print(sweep.ranked().head())

pbo = v.probability_of_backtest_overfitting(sweep, n_blocks=16)    # 2. mesurer le surapprentissage
print(pbo.summary())
print(v.reality_check(sweep, method="spa").p_value)

wf = walk_forward(data, strategy, grid, config,                    # 3. mesurer hors échantillon
                  train_bars=4320, test_bars=1440)
print(wf.summary())
```

1. **Balayer** la grille. Le classement obtenu est dans l'échantillon.
2. **Mesurer le surapprentissage.** Une probabilité de surapprentissage proche de 0,5
   signifie que choisir la meilleure combinaison ne vaut pas mieux qu'un tirage au sort.
   Une p-valeur élevée au test de réalité signifie qu'aucune combinaison ne bat zéro.
3. **Mesurer hors échantillon.** Seul le walk-forward, qui choisit les paramètres sur le
   passé et les applique à la suite, donne une performance hors échantillon.
4. **Ne retenir un jeu de paramètres** que si les trois mesures concordent.

Tous les outils et leurs limites : [docs/validation.md](docs/validation.md).

### 4. Vérifier qu'un résultat tient quand le capital monte

Par défaut un ordre est servi en entier, quelle que soit sa taille : le rendement est
alors le même à 1 000 ou à 100 millions de capital.

```python
from backtest_lib import BacktestConfig, run_backtest
from backtest_lib.evaluation.capacity import capacity_curve, participation

result = run_backtest(data, strategy, config)
print(participation(result))   # 1. part du volume des barres prise par les ordres, par actif

sized = BacktestConfig(init_cash=10_000, max_participation=0.05,
                       market_impact=1.0, impact_window=168)
print(capacity_curve(data, strategy, sized, [1e3, 1e4, 1e5, 1e6]))   # 2. rendement selon le capital
```

1. Lire `participation(result)` : c'est le premier diagnostic, disponible sur tout run.
2. Rejouer la stratégie à plusieurs capitaux avec un plafond de participation et un
   impact de marché. Le coefficient d'impact est une hypothèse à calibrer, pas une mesure.

Détail du modèle : [docs/simulation.md](docs/simulation.md#capacité-et-impact-de-marché).

### 5. Vérifier une modification avant de la commiter

1. Lancer toute la suite :

   ```bash
   uv run --locked --group research pytest -q
   ```

2. Passer Ruff sur la bibliothèque et les tests :

   ```bash
   uv run --locked ruff check src/backtest_lib tests
   ```

   `broker` est du code plus ancien, laissé tel quel : ne pas le reformater au passage.

3. Après un changement du noyau, vérifier qu'il passe toujours les mêmes ordres que vectorbt :

   ```bash
   uv run --locked python benchmarks/bench_vs_vectorbt.py
   ```

   Le script s'arrête si les deux moteurs ne passent pas le même nombre d'ordres ou ne
   finissent pas au même capital.

4. Mettre à jour ce README et le guide concerné dans `docs/` si une API ou un
   comportement documenté a changé.

Les règles complètes (causalité des indicateurs, égalité entre moteurs, runs jamais
réécrits) sont dans [AGENTS.md](AGENTS.md).

### 6. Refaire les benchmarks

Les mesures sont enregistrées dans `benchmarks/results/` ; le rapport et le graphique
se régénèrent à partir de ces fichiers, sans rien saisir à la main.

1. Mesurer `backtest_lib` et vectorbt (plusieurs minutes) :

   ```bash
   uv run --locked --group research python benchmarks/bench_full_native.py benchmarks/results/native.json /tmp/bench
   ```

2. Mesurer les autres modules (moteur d'ordres, indicateurs, balayages, carnet) :

   ```bash
   uv run --locked --group research python benchmarks/bench_general.py benchmarks/results/general.json
   ```

3. Mesurer manifoldbt, dans un environnement séparé où il est installé : ce n'est pas
   une dépendance du projet.

   ```bash
   python benchmarks/bench_full_mbt.py benchmarks/results/manifoldbt.json /tmp/bench
   ```

4. Régénérer le rapport PDF, puis le graphique de ce README :

   ```bash
   uv run --locked --group research python benchmarks/make_report.py benchmarks/results benchmarks/rapport_benchmark.pdf
   ```

   ```bash
   uv run --locked --group research python benchmarks/make_readme_chart.py benchmarks/results docs/img/benchmark_echelle.png
   ```

5. Reporter dans ce README les chiffres qui ont changé.

Fermer les autres programmes et empêcher la mise en veille pendant les mesures : une
machine qui s'endort fausse les temps.

## Benchmarks

**Conditions.** Apple M5 Pro, 15 cœurs, Python 3.12, numba 0.68, pandas 3.0, vectorbt
1.1.2, manifoldbt 0.36.1 (édition Community). Panel synthétique de 36 symboles × 24 000
barres 1 h (marches aléatoires). Signal connu à la clôture, exécuté à l'ouverture
suivante ; frais 10 bps, glissement 5 bps, 100 de capital par actif. Temps à chaud, en
médiane, noyaux déjà compilés.

![Un run complet selon la longueur du panel](docs/img/benchmark_echelle.png)

### Simulation seule, contre vectorbt

Les deux moteurs reçoivent les mêmes signaux ou les mêmes poids. Ils passent le même
nombre d'ordres et finissent au même capital, sinon le script s'arrête.

| Mode | Ordres | backtest_lib | vectorbt | Facteur |
|---|---:|---:|---:|---:|
| Signaux long, comptes indépendants | 41 322 | 0,9 ms | 29,9 ms | ×33 |
| Signaux long/short | 83 300 | 1,1 ms | 27,9 ms | ×25 |
| Signaux long/short avec stops | 102 571 | 1,3 ms | 31,6 ms | ×25 |
| Signaux, compte partagé | 83 300 | 6,8 ms | 66,7 ms | ×10 |
| Poids cibles, rééquilibrage périodique | 10 056 | 2,1 ms | 64,3 ms | ×31 |
| Poids cibles, un ordre par actif à chaque barre | 863 100 | 24,4 ms | 76,6 ms | ×3 |

Avec la courbe de capital et trois métriques, l'écart va de ×7 à ×48, car vectorbt les
reconstruit à part.

### Run complet

Des prix en mémoire jusqu'aux métriques, indicateurs compris.

| Mode | backtest_lib | manifoldbt | vectorbt |
|---|---:|---:|---:|
| Signaux long | 6,6 ms | 76,9 ms | 129 ms |
| Signaux long/short | 7,4 ms | 71,2 ms | 125 ms |
| Signaux long/short avec stops | 8,9 ms | 99,5 ms | 136 ms |
| Poids en coupe, un ordre par actif à chaque barre | 61,0 ms | 168 ms | 255 ms |

- **manifoldbt** : chaque run inclut 20 ms d'attente imposée par son édition gratuite.
  Sans elle, `backtest_lib` reste 2,4 à 9 fois plus rapide selon le mode.
- **vectorbt** : appelé directement, avec quatre métriques seulement.

### Selon la taille du panel

Run complet « signaux long », à chaud.

| Panel | backtest_lib | manifoldbt | vectorbt |
|---|---:|---:|---:|
| 36 × 2 000 | 2,2 ms | 29,9 ms | 16,2 ms |
| 36 × 8 000 | 3,4 ms | 45,1 ms | 47,6 ms |
| 36 × 24 000 | 6,4 ms | 77,6 ms | 135 ms |
| 36 × 80 000 | 16,2 ms | 161 ms | 503 ms |
| 36 × 240 000 | 44,1 ms | 395 ms | 1,63 s |
| 5 × 8 000 | 2,2 ms | 27,7 ms | 30,1 ms |
| 150 × 8 000 | 8,1 ms | 112 ms | 123 ms |
| 400 × 8 000 | 18,4 ms | 254 ms | 295 ms |

### Balayage de paramètres

| Combinaisons | backtest_lib | manifoldbt | vectorbt |
|---:|---:|---:|---:|
| 12 | 10 ms | 5,06 s | 1,75 s |
| 48 | 29 ms | 5,15 s | 6,88 s |
| 192 | 103 ms | 5,47 s | 27,4 s |

Les cinq secondes de manifoldbt sont une attente de son édition gratuite, pas du
calcul : un balayage d'une seule combinaison prend 5,03 s. Une mesure séparée, hors
attente, lui donnait environ 0,36 s pour 192 combinaisons.

`backtest_lib` répartit les combinaisons sur les cœurs : 192 combinaisons prennent
103 ms sur 15 threads contre 277 ms sur un seul.

### Démarrage à froid

De l'import au premier résultat, dans un processus neuf.

| | Imports | Premier run | Total |
|---|---:|---:|---:|
| manifoldbt | 0,77 s | 0,08 s | 0,88 s |
| backtest_lib | 0,66 s | 0,74 s | 1,48 s |
| vectorbt | 3,45 s | 1,49 s | 5,16 s |

C'est la seule mesure où `backtest_lib` n'est pas premier.

### Autres modules

| Moteur d'ordres, simulation seule | Ordres | Noyau rapide | Moteur d'ordres |
|---|---:|---:|---:|
| Signaux long | 41 322 | 1,0 ms | 1,6 ms |
| Signaux long/short | 24 737 | 1,2 ms | 2,0 ms |
| Signaux long/short avec stops | 85 007 et 87 864 | 1,5 ms | 2,7 ms |
| Ordres limite valables 6 barres, stop et objectif | 14 466 | n/a | 6,0 ms |
| Règle compilée avec sortie au temps | 41 738 | n/a | 1,7 ms |
| Signaux, stop suiveur, emprunt, levier 2 | 73 855 | n/a | 3,4 ms |
| Momentum en coupe, compte partagé à levier 1 | 17 438 | n/a | 65 ms |

Sans stop, le moteur d'ordres passe exactement les ordres du noyau rapide. Avec stops,
les deux moteurs n'appliquent pas la même règle, d'où deux nombres d'ordres. Le compte
partagé est son chemin lent : il n'est pas réparti sur les cœurs.

| Indicateur | backtest_lib | pandas | Facteur |
|---|---:|---:|---:|
| `sma(20)` | 0,5 ms | 3,6 ms | ×8 |
| `ema(20)` | 0,5 ms | 3,0 ms | ×6 |
| `zscore(20)` | 0,4 ms | 12,1 ms | ×30 |
| `rsi(14)` | 3,9 ms | 8,7 ms | ×2 |
| `macd(12, 26, 9)` | 2,0 ms | 9,5 ms | ×5 |
| `rolling_median(21)` | 3,7 ms | 120 ms | ×32 |
| `rolling_corr(50)` | 2,0 ms | 30,2 ms | ×15 |
| `cs_rank` | 10,1 ms | 7,9 ms | ×0,8 |

Quatorze indicateurs sont mesurés ; les six autres vont de ×3 à ×29. `cs_rank` délègue
à pandas et reste un peu plus lent que l'appel direct.

**Carnet d'ordres.** 1 000 000 d'instantanés et 2 000 000 de transactions rejoués avec
un teneur de marché à 5 ms de latence : 0,74 s avec un réveil toutes les 100 ms (6,0
millions d'événements, 354 000 exécutions), 0,23 s avec un réveil par seconde.

### Ce que ces mesures ne disent pas

- **Le parallélisme compte pour beaucoup.** Sur un seul cœur, l'avance sur vectorbt en
  simulation seule tombe entre ×3 et ×26, et entre ×4 et ×6 pour les signaux en comptes
  indépendants.
- **Même charge, pas mêmes fonctionnalités.** vectorbt et manifoldbt sont des moteurs
  plus généraux. Le noyau rapide ne connaît que deux gestes : le signal tout-ou-rien et
  le poids cible.
- **Résultats comparables avec manifoldbt dans un seul mode.** Avec les poids cibles,
  les trois moteurs donnent le même rendement (10,3313 %). Dans les modes à signaux,
  manifoldbt tient un compte unique et ses rendements ne se comparent pas.
- **Données synthétiques, une seule machine.** Ces temps mesurent le calcul, pas une
  performance de marché. Sur une machine à peu de cœurs, l'écart se réduit.
- **Mesures de manifoldbt plus anciennes.** Elles datent de la version 0.36.1 gratuite
  et n'ont pas été refaites depuis les dernières optimisations de `backtest_lib`.
- **Un écart de z-score sur le plus long panel.** À 36 × 240 000 barres, les deux
  moteurs diffèrent de 28 ordres sur 406 000 : 52 signaux sur 8,6 millions séparent
  notre z-score de celui de pandas, et le recalcul direct donne raison au nôtre.

Le rapport complet est dans [benchmarks/rapport_benchmark.pdf](benchmarks/rapport_benchmark.pdf).

## Documentation

| Guide | Contenu |
|---|---|
| [docs/simulation.md](docs/simulation.md) | Hypothèses de simulation, funding, noyau rapide, moteur d'ordres, capacité et impact |
| [docs/strategies.md](docs/strategies.md) | Stratégies fournies, construction de portefeuille, indicateurs, recherche de paires |
| [docs/validation.md](docs/validation.md) | Signal face au hasard, balayage, walk-forward, surapprentissage, bootstrap |
| [docs/carnet-ordres.md](docs/carnet-ordres.md) | Simulation au niveau de la file d'attente |
| [docs/runs.md](docs/runs.md) | Fichier d'expérience, commandes, contenu d'un run |
| [docs/broker.md](docs/broker.md) | Envoi d'ordres paper ou réels (Binance, IBKR, Saxo) |
| [docs/doc.html](docs/doc.html) | Référence d'API complète |
| [AGENTS.md](AGENTS.md) | Conventions du projet |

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
│   │   ├── evaluation/      metrics, report, sweep, walkforward, timing, validation, capacity
│   │   ├── research/        recherche de paires : stats, hedge, pairs
│   │   ├── runs/            experiment (fichier TOML), store (enregistrement des runs)
│   │   ├── live/            LiveRunner (stratégie barre par barre contre un broker), PaperBroker
│   │   ├── cli.py           commande `backtest`
│   │   └── threads.py       noyaux numba par colonne et balayages en threads
│   └── broker/              exécution d'ordres paper ou réels (Binance, IBKR, Saxo)
├── tests/                   suite hors ligne, rangée comme la bibliothèque
├── experiments/             fichiers d'expérience TOML
├── benchmarks/              scripts de mesure, résultats et rapport PDF
├── docs/                    guides, référence d'API et présentation
├── examples/                démonstration du broker en paper
└── .agents/skills/          skill d'acquisition de données (lien vers data_manager)
```

Tout s'importe depuis la racine du paquet, quel que soit le sous-dossier :
`from backtest_lib import run_backtest, metrics, validation, lob`. Les chemins complets
(`backtest_lib.simulation.engine`, `backtest_lib.evaluation.sweep`...) ne servent que
pour les fonctions internes.

`data/`, `data_repo/` et `backtests/` sont des données et des sorties locales, hors de
Git.

## Limites

Un résultat est une simulation historique, pas une performance attendue.

- sur barres, la capacité (plafond de volume, impact de marché), le coût d'emprunt et le funding ne sont pris en compte que par le moteur d'ordres, et seulement si on les renseigne ; par défaut un ordre est servi en entier ;
- le coefficient d'impact est une hypothèse non calibrée, et le volume est celui de la seule place dont viennent les barres ;
- la validation croisée purgée simule chaque combinaison une fois sur toute la période : elle n'a pas été testée avec le moteur d'ordres, le compte partagé ou le funding ;
- le moteur d'ordres tient au plus quatre ordres en attente par actif ;
- la liquidation dans la barre ne vaut qu'en compte séparé : un compte partagé est liquidé à la clôture ;
- le simulateur sur carnet traite un symbole à la fois, sur un carnet exogène, et le `data_manager` ne fournit pas d'historique de carnet ;
- pas de calendrier de marché : sur actions, les trous de `coverage()` incluent nuits et week-ends ;
- `scan_pairs` teste les paires une à une (environ 25 paires par seconde sur 3 600 barres) ;
- côté données : prix crypto spot uniquement via ccxt (le funding vient du perpétuel, pas ses prix), pas d'historique de carnet, pas d'univers point-in-time ; l'historique de funding n'a été testé que hors ligne ;
- brokers : market + limit seulement, pas de flux de fills ; `LiveRunner` ne relie au broker que les stratégies `Signals` et `Weights`, avec `execution="next_open"`.
