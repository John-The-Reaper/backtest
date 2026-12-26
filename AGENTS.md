# noxa — instructions de projet

## Responsabilité et imports

Deux paquets : `packages/noxa` (backtest) et `packages/luce` (données). Noxa dépend de
Luce ; Luce n'importe jamais Noxa (`packages/noxa/tests/test_environment.py`). Sauf mention
contraire, les chemins `tests/` et de modules ci-dessous sont relatifs à `packages/noxa`.

La bibliothèque `packages/noxa/src/noxa/` est rangée par rôle :

- à la racine du paquet : panel de données (`data`), contrat des stratégies (`strategy`),
  indicateurs (`indicators`), construction de portefeuille (`portfolio`), `threads`, `cli` ;
- `strategies/` : stratégies fournies ;
- `simulation/` : `engine` (run_backtest), noyau numba rapide `kernel`, moteur d'ordres
  général `order_engine`, carnet d'ordres `lob` ;
- `evaluation/` : `metrics`, `report`, `sweep`, `walkforward`, validation contre le
  surapprentissage (`validation`), signal face au
  hasard (`timing`), capacité (`capacity`) ;
- `research/` : recherche de paires ;
- `live/` : exécution barre par barre contre un broker (`runner`), broker simulé (`paper`),
  garde-fous (`risk`) ;
- `runs/` : `experiment` (fichier TOML) et `store` (enregistrement des runs).

Un nouveau module va dans le sous-paquet de son rôle, jamais à la racine du dépôt ; son
nom public s'ajoute à `_EXPORTS` ou `_SUBMODULES` de `noxa/__init__.py`.
Les tests suivent le même rangement (`tests/simulation/`, `tests/evaluation/`...).
`noxa.broker` exécute des ordres. Acquisition, normalisation, couverture, pacing et cache
des données restent dans Luce.

## Environnement et vérification

```bash
uv sync --locked --group research
uv run --locked python -c "import luce; print(luce.__file__)"
uv run --locked --group research pytest -q
```

Python 3.12 est fixé dans `.python-version`. Un seul `uv.lock`, à la racine ; il inclut les
outils de développement.
Après un changement de dépendances, mettre à jour `uv.lock` avec `uv lock`.
Passer Ruff sur les fichiers modifiés ; ne pas reformater les modifications d'autrui.
`test.py` (brouillon local, hors de Git) et `examples/` peuvent
appeler le réseau, ouvrir des graphiques ou envoyer des ordres : ne pas les assimiler à
la suite offline `tests/`.

## Expériences

Pour acquérir des données, consulter `.agents/skills/luce/SKILL.md`.
Pour une recherche de paires ou de cointégration, utiliser `noxa.research`
(`scan_pairs`, sélection sur l'entraînement seul) et `PairsSpread` : voir
`docs/strategies.md`. L'environnement de recherche s'installe avec
`uv sync --locked --group research`.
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
Enregistrer les runs avec `save_run` ou `noxa run <expérience.toml>` : chaque
dossier de `backtests/runs/` porte une empreinte des paramètres, des hypothèses et
des données, et n'est jamais réécrit. Un dossier `.partial` est un run interrompu : ne
pas le lire comme un run. Avec `trade_from`, `summary()` et `per_asset()` ne comptent
que les barres à partir de cette date. Le meilleur résultat d'un balayage est dans
l'échantillon ; seul `walk_forward` donne une performance hors échantillon. Avant de
retenir le meilleur d'un balayage, donner sa probabilité de surapprentissage
(`validation.probability_of_backtest_overfitting`) ou la p-valeur de `reality_check`.
Un résultat sans `max_participation` ni `market_impact` ne dit rien de sa tenue quand le
capital monte : le signaler, ou joindre `capacity.participation(result)`.
Ne pas présenter une ancienne simulation comme un nouveau run.
Rapporter résultats et benchmark avec leurs hypothèses ; distinguer historique,
simulation, paper et exécution réelle. Un échec d'actif ne doit pas disparaître
du compte rendu. Les conventions locales ne donnent pas d'autorisation d'envoyer
des ordres via `noxa.broker`.

Après changement d'API ou de comportement documenté, actualiser `README.md`, le
guide concerné de `docs/` (`simulation.md`, `strategies.md`, `validation.md`,
`carnet-ordres.md`, `runs.md`, `broker.md`, `limites.md`) selon le périmètre. Un
chiffre de benchmark vient de `benchmarks/results/`, jamais d'une saisie à la main.
Garder les expériences simples et reproductibles.

## Luce

Le README de Luce décrit les intégrations ; lire le module concerné pour son comportement
exact, plutôt que supposer un SDK ou un schéma commun à tous les providers.

`Provider.fetch` retourne timestamp en millisecondes UTC et OHLCV ; `DataManager`
retourne un DatetimeIndex UTC et les cinq colonnes OHLCV. Conserver l'identité de
la source dans le cache, y compris lorsque CCXT choisit l'exchange automatiquement.
Une absence de données, une erreur ou une pagination tronquée ne vaut pas succès.
Ne pas décaler silencieusement une fenêtre demandée pour masquer un historique ancien.

Préférer les tests offline avec transport/faux provider pour les changements de
normalisation, pagination, cache ou gestion d'erreurs. Distinguer ces tests d'une
validation réseau réelle. Pour celle-ci, rapporter période, couverture, freshness
et limites observées. Ne pas afficher les secrets dans les logs ou les rapports.

Actualiser les exemples concernés et `packages/luce/README.md` quand une API publique change.
