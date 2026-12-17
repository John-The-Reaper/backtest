# Balayage et validation hors échantillon

[Retour au README](../README.md)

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
