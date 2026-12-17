# backtest — instructions de projet

## Responsabilité et imports

Le code est sous `src/`. La bibliothèque `src/backtest_lib/` est rangée par rôle :

- à la racine du paquet : panel de données (`data`), contrat des stratégies (`strategy`),
  indicateurs (`indicators`), construction de portefeuille (`portfolio`), `threads`, `cli` ;
- `strategies/` : stratégies fournies ;
- `simulation/` : `engine` (run_backtest), noyau numba rapide `kernel`, moteur d'ordres
  général `order_engine`, carnet d'ordres `lob` ;
- `evaluation/` : `metrics`, `report`, `sweep`, `walkforward`, validation contre le
  surapprentissage (`validation`), capacité (`capacity`) ;
- `research/` : recherche de paires ;
- `runs/` : `experiment` (fichier TOML) et `store` (enregistrement des runs).

Un nouveau module va dans le sous-paquet de son rôle, jamais à la racine du dépôt ; son
nom public s'ajoute à `_EXPORTS` ou `_SUBMODULES` de `src/backtest_lib/__init__.py`.
Les tests suivent le même rangement (`tests/simulation/`, `tests/evaluation/`...).
`src/broker/` exécute des ordres. `src/legacy_engine/` est l'ancien moteur, gardé pour
le skill de recherche de paires : ne pas y ajouter de fonctionnalités. L'acquisition de
données appartient au paquet voisin `../data_manager` ; l'utiliser comme dépendance
editable, sans réintroduire de copie locale.

## Environnement et vérification

```bash
uv sync --locked --group research
uv run --locked python -c "import data_manager; print(data_manager.__file__)"
uv run --locked --group research pytest -q
```

Python 3.12 est fixé dans `.python-version`. Le chemin importé doit pointer dans
`../data_manager`. Le lock inclut les outils de développement.
Après un changement de dépendances, mettre à jour `uv.lock` avec `uv lock`.
Passer Ruff sur les fichiers modifiés ; ne pas reformater les modifications d'autrui.
`test.py` (brouillon local, hors de Git), `examples/` et les scripts des skills peuvent
appeler le réseau, ouvrir des graphiques ou envoyer des ordres : ne pas les assimiler à
la suite offline `tests/`.

## Expériences

Pour acquérir des données, consulter `.agents/skills/data-manager/SKILL.md`.
Pour une recherche de paires, de cointégration ou une expérimentation de stratégie,
utiliser `.agents/skills/quantitative-pairs-research/SKILL.md`. L'environnement de
recherche s'installe avec `uv sync --locked --group research` ; son diagnostic est
`uv run --locked --group research python .agents/skills/quantitative-pairs-research/scripts/check_environment.py`.
Pour une simulation, expliciter symboles, dates UTC, timeframe, source, stratégie,
paramètres, capital, frais, glissement et hypothèse de prix d'exécution.
Vérifier couverture et alignement des données avant d'interpréter la performance.
Surveiller le warm-up, les valeurs futures et le moment où le signal devient connu.

Une stratégie renvoie à la ligne `t` ce qui est connu à la clôture de `t` et ne
décale jamais ses sorties : seul le moteur applique le délai (`BacktestConfig.execution`).
Toute nouvelle stratégie passe le test d'invariance au futur de `tests/simulation/test_engine.py`.
Toute modification de `simulation/kernel.py` garde l'égalité avec vectorbt de
`tests/simulation/test_kernel.py`.
Toute modification de `simulation/order_engine.py` garde l'égalité avec le noyau rapide de
`tests/simulation/test_order_engine.py` (signaux sans stop) ; sans `max_participation` ni
`market_impact`, le modèle de capacité ne doit rien changer (`tests/evaluation/test_capacity.py`).
Une transformation de poids de `portfolio.py` est causale et le prouve par un test de
troncature. Un noyau qui parcourt les actifs se
déclare avec `threads.column_kernel` et alloue ses matrices colonne par colonne
(`np.empty((n_cols, n_bars)).T`) ; une stratégie qui appelle ses propres noyaux numba
`parallel=True` déclare `thread_safe = False`, sinon un balayage en threads arrête le
processus. Un nouvel indicateur est causal et passe `tests/test_indicators.py`.
Enregistrer les runs avec `save_run` ou `backtest run <expérience.toml>` : chaque
dossier de `backtests/runs/` porte une empreinte des paramètres, des hypothèses et
des données, et n'est jamais réécrit. Un dossier `.partial` est un run interrompu : ne
pas le lire comme un run. Avec `trade_from`, `summary()` et `per_asset()` ne comptent
que les barres à partir de cette date. Le meilleur résultat d'un balayage est dans
l'échantillon ; seul `walk_forward` donne une performance hors échantillon. Avant de
retenir le meilleur d'un balayage, donner sa probabilité de surapprentissage
(`validation.probability_of_backtest_overfitting`) ou la p-valeur de `reality_check`.
Un résultat sans `max_participation` ni `market_impact` ne dit rien de sa tenue quand le
capital monte : le signaler, ou joindre `capacity.participation(result)`.
Avec l'ancien moteur seulement, le cache des portefeuilles ne distingue ni
paramètres ni période : `reload=True` et un dossier de sorties propre.
Ne pas présenter une ancienne simulation comme un nouveau run.
Rapporter résultats et benchmark avec leurs hypothèses ; distinguer historique,
simulation, paper et exécution réelle. Un échec d'actif ne doit pas disparaître
du compte rendu. Les conventions locales ne donnent pas d'autorisation d'envoyer
des ordres via `src/broker/`.

Après changement d'API ou de comportement documenté, actualiser `README.md`, le
guide concerné de `docs/` (`simulation.md`, `strategies.md`, `validation.md`,
`carnet-ordres.md`, `runs.md`, `broker.md`) et `docs/doc.html` selon le périmètre. Un
chiffre de benchmark du README vient de `benchmarks/results/`, jamais d'une saisie à la main. Garder les expériences simples et reproductibles.
