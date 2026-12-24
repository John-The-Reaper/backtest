# Balayage et validation hors échantillon

[Retour au README](../README.md)

## Le signal vaut-il mieux que le hasard ?

À regarder avant tout balayage : si le signal ne fait pas mieux que le hasard, régler ses
paramètres n'y changera rien.

```python
from backtest_lib import run_backtest, timing

# 1. sans simulation : que fait le prix après chaque signal d'entrée ?
print(timing.forward_returns(data, strategy.generate(data), horizons=(1, 4, 24)))

# 2. avec simulation : le run bat-il les mêmes signaux placés au hasard ?
result = run_backtest(data, strategy, config)
print(timing.random_timing(result, n_random=500).table)
```

`forward_returns` donne, par sens et par horizon (en barres), le rendement moyen après un
signal (`mean`), celui des mêmes actifs à n'importe quel moment (`baseline`) et l'écart
(`excess`). `random_timing` donne la valeur du run (`observed`), ce que font les tirages au
hasard (`random_median`, quantiles à 5 et 95 %) et la p-valeur de chaque métrique.

Le hasard est le même dans les deux cas : la suite des signaux est décalée dans le temps, en
boucle. Leur nombre, leur durée et leur regroupement ne changent pas, seul leur lien avec
les prix est rompu. `p_value` est la part des décalages qui font au moins aussi bien : 0,03
veut dire que 3 % y arrivent.

À savoir avant de conclure :

- `forward_returns` est brut de frais : `mean` doit aussi dépasser un aller-retour ;
- chaque horizon est un test de plus. Sur vingt lignes sans aucun effet, une passe en moyenne
  sous 0,05 ; choisir l'horizon avant de regarder ;
- la p-valeur ne corrige pas le choix des paramètres : pour le meilleur d'un balayage,
  utiliser `reality_check`, plus bas ;
- une p-valeur élevée ne prouve pas l'absence d'effet, surtout avec peu de trades ;
- `random_timing` accepte les stratégies à `Signals` ou à `Weights`, pas les ordres à prix
  explicites ; `forward_returns` ne lit que les `Signals` et ignore les stops ;
- ces mesures lisent le futur : ne jamais s'en servir dans une stratégie.

## Balayage et walk-forward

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
