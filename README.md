<p>
  <img src="docs/img/noxa.svg" width="96" alt="Logo de Noxa">
  <a href="packages/luce/README.md"><img src="docs/img/luce.svg" width="96" alt="Logo de Luce"></a>
</p>

# Noxa

> Replay the market. Trust what survives.

Recherche et backtest quantitatifs multi-actifs en Python. Deux paquets dans un seul dépôt :

| Paquet | Rôle | Seul ? |
|---|---|---|
| **Noxa** (`import noxa`) | Simuler une stratégie, la valider, la passer en paper ou en réel | utilise Luce |
| **Luce** (`import luce`) | Récupérer, normaliser et mettre en cache les données de marché | oui |

## Ce que fait Noxa

- **Simulation sur barres** : tout l'univers en un appel d'un noyau numba, avec délai
  d'exécution et coûts explicites. Une stratégie émet des signaux, des poids ou des ordres.
- **Carnet d'ordres** : ordres limites avec file d'attente, profondeur, latence, frais
  maker et taker.
- **Capacité** : plafond de participation au volume et impact de marché.
- **Indicateurs** : 76 indicateurs compilés, sans regard vers le futur.
- **Validation** : balayages, walk-forward, probabilité de surapprentissage, test de réalité.
- **Recherche de paires**, construction de portefeuille, exécution par broker (Binance, IBKR,
  Saxo).
- **Traçabilité** : chaque run garde ses hypothèses et l'empreinte de ses données.

Ce que fait Luce : [packages/luce/README.md](packages/luce/README.md).

## Installation

Il faut macOS ou Linux et [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/John-The-Reaper/noxa.git
```

```bash
cd noxa && uv sync --locked --group research
```

Pour ajouter Luce seul à un autre projet, sans le moteur de backtest :

```bash
uv add "luce[ccxt] @ git+https://github.com/John-The-Reaper/noxa#subdirectory=packages/luce"
```

## Démarrage rapide

Ce premier exemple télécharge les prix depuis Binance : il demande le réseau.

```python
from luce import CCXTProvider, DataManager
from noxa import BacktestConfig, MarketData, run_backtest, save_run
from noxa.strategies import LeadSpreadReversion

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

## Benchmarks

<!-- benchmarks:début -->
![Temps par moteur](docs/img/benchmark_moteurs.png)

36 actifs × 24 000 barres horaires, mêmes signaux pour tous (Apple M5 Pro, 15 cœurs) :

| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |
|---|---:|---:|---:|---|
| **noxa** | 1,83 ms |  | 41 322 | référence |
| noxa, un seul cœur | 5,94 ms | ×3,2 | 41 322 | identique |
| quantwave | 28,6 ms | non comparable | 41 322 | différent, négocie une quantité fixe, sans réinvestir |
| manifoldbt | 31,6 ms | ×17 | 41 322 | proche, écart 0,43 % : investit 100 % du capital, frais en plus, donc un léger levier |
| vectorbt | 40,0 ms | ×22 | 41 322 | identique |
| raptorbt | 48,6 ms | ×27 | 41 322 | identique |
| fast-trade | 146 ms | ×80 | 41 322 | proche, écart 0,14 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| polars-backtest | 155 ms | ×85 | 41 322 | proche, écart 0,14 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| backtesting.py | 1,49 s | ×813 | 41 322 | identique |
| nautilus_trader | 15,2 s | ×8 316 | 41 322 | identique |
| backtrader | 21,3 s | ×11 644 | 41 322 | identique |
| bt | 43,7 s | ×23 900 | 41 322 | identique |

Ces épreuves sont les nôtres. Dans [le banc d'essai conçu par manifoldbt](benchmarks/manifoldbt_suite/README.md), indicateurs compris, c'est lui qui devance Noxa sur plusieurs épreuves.
<!-- benchmarks:fin -->

Méthode, tableaux complets et réserves : [benchmarks/README.md](benchmarks/README.md).

## Documentation

| Guide | Contenu |
|---|---|
| [docs/procedures.md](docs/procedures.md) | Lancer une expérience, écrire une stratégie, choisir des paramètres, vérifier un changement |
| [docs/simulation.md](docs/simulation.md) | Hypothèses, funding, noyau rapide, moteur d'ordres, capacité et impact |
| [docs/strategies.md](docs/strategies.md) | Stratégies fournies, portefeuille, indicateurs, recherche de paires |
| [docs/validation.md](docs/validation.md) | Signal face au hasard, walk-forward, surapprentissage |
| [docs/carnet-ordres.md](docs/carnet-ordres.md) | Simulation au niveau de la file d'attente |
| [docs/runs.md](docs/runs.md) | Fichier d'expérience, commandes, contenu d'un run |
| [docs/broker.md](docs/broker.md) | Ordres paper ou réels |
| [docs/limites.md](docs/limites.md) | Ce que la simulation ne prend pas en compte |
| [packages/luce/README.md](packages/luce/README.md) | Sources de données de Luce |
| [AGENTS.md](AGENTS.md) | Conventions du projet |

## Organisation

```
noxa/
├── packages/
│   ├── noxa/          src/noxa, tests, examples, experiments
│   │   └── src/noxa/  data, strategy, indicators, portfolio, strategies/, simulation/,
│   │                  evaluation/, research/, runs/, live/, broker/, cli
│   └── luce/          src/luce, tests, examples
├── benchmarks/        comparaison avec les moteurs existants
├── docs/              guides
└── .agents/skills/    skill d'acquisition de données
```

Un résultat est une simulation historique, pas une performance attendue : lire
[docs/limites.md](docs/limites.md).
