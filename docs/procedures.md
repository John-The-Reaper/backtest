# Procédures

[Retour au README](../README.md)

## 1. Lancer une expérience depuis un fichier

Une expérience est un fichier TOML qui fixe symboles, dates, source, stratégie,
paramètres, capital, frais, glissement et exécution.

1. Copier le modèle [`packages/noxa/experiments/zscore_lead_spread_crypto.toml`](../packages/noxa/experiments/zscore_lead_spread_crypto.toml)
   et l'adapter. La liste des stratégies et de leurs paramètres s'obtient avec :

   ```bash
   uv run --locked noxa strategies
   ```

2. Contrôler les données avant de simuler :

   ```bash
   uv run --locked noxa coverage packages/noxa/experiments/zscore_lead_spread_crypto.toml
   ```

   Lire les trous, les doublons et les symboles en échec avant d'interpréter quoi que ce soit.

3. Lancer le run :

   ```bash
   uv run --locked noxa run packages/noxa/experiments/zscore_lead_spread_crypto.toml
   ```

4. Ouvrir `report.md` dans le dossier créé sous `backtests/runs/`.

Le modèle fourni télécharge ses données (réseau requis). Avec `provider = "files"`, une
expérience lit des fichiers locaux sans réseau. Format du fichier et contenu d'un run :
[docs/runs.md](runs.md).

## 2. Écrire une stratégie

1. Créer une dataclass dans `packages/noxa/src/noxa/strategies/`. Ses champs sont ses
   paramètres ; `generate` reçoit tout le panel et renvoie des `Signals`, des `Weights`,
   des `Orders` ou une `OrderRule`.

   ```python
   from dataclasses import dataclass
   from noxa import MarketData, Signals, Strategy, indicators as ind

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
3. L'ajouter à `REGISTRY` dans `packages/noxa/src/noxa/strategies/__init__.py` : elle devient
   utilisable depuis un fichier d'expérience.
4. Lancer le test d'invariance au futur, qui parcourt tout le registre :

   ```bash
   uv run --locked --group research pytest -q packages/noxa/tests/simulation/test_engine.py
   ```

Stratégies fournies, construction de portefeuille et indicateurs :
[docs/strategies.md](strategies.md).

## 3. Chercher des paramètres sans se tromper

Le meilleur résultat d'un balayage est choisi sur les données qui le mesurent : il est
biaisé. Cette procédure dit ce qu'il vaut vraiment.

Avant de balayer, vérifier que le signal bat les mêmes signaux placés au hasard :
`timing.forward_returns` (sans simulation) et `timing.random_timing` (sur un run), décrits
dans [docs/validation.md](validation.md).

```python
from noxa import run_sweep, validation as v, walk_forward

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

Tous les outils et leurs limites : [docs/validation.md](validation.md).

## 4. Vérifier qu'un résultat tient quand le capital monte

Par défaut un ordre est servi en entier, quelle que soit sa taille : le rendement est
alors le même à 1 000 ou à 100 millions de capital.

```python
from noxa import BacktestConfig, run_backtest
from noxa.evaluation.capacity import capacity_curve, participation

result = run_backtest(data, strategy, config)
print(participation(result))   # 1. part du volume des barres prise par les ordres, par actif

sized = BacktestConfig(init_cash=10_000, max_participation=0.05,
                       market_impact=1.0, impact_window=168)
print(capacity_curve(data, strategy, sized, [1e3, 1e4, 1e5, 1e6]))   # 2. rendement selon le capital
```

1. Lire `participation(result)` : c'est le premier diagnostic, disponible sur tout run.
2. Rejouer la stratégie à plusieurs capitaux avec un plafond de participation et un
   impact de marché. Le coefficient d'impact est une hypothèse à calibrer, pas une mesure.

Détail du modèle : [docs/simulation.md](simulation.md#capacité-et-impact-de-marché).

## 5. Vérifier une modification avant de la commiter

1. Lancer toute la suite :

   ```bash
   uv run --locked --group research pytest -q
   ```

2. Passer Ruff sur la bibliothèque et les tests :

   ```bash
   uv run --locked ruff check packages/noxa benchmarks
   ```

3. Après un changement du noyau, vérifier qu'il passe toujours les mêmes ordres que vectorbt :

   ```bash
   uv run --locked python benchmarks/bench_vs_vectorbt.py
   ```

   Le script s'arrête si les deux moteurs ne passent pas le même nombre d'ordres ou ne
   finissent pas au même capital.

   Pour refaire la comparaison avec les autres moteurs, suivre
   [benchmarks/README.md](../benchmarks/README.md) : `run_all.py` mesure, `make_report.py`
   réécrit les tableaux.

4. Mettre à jour le README et le guide concerné dans `docs/` si une API ou un
   comportement documenté a changé.

Les règles complètes (causalité des indicateurs, égalité entre moteurs, runs jamais
réécrits) sont dans [AGENTS.md](../AGENTS.md).
