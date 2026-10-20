# backtest — instructions de projet

## Responsabilité et imports

Ce projet possède les stratégies (`strategies/`), la simulation vectorbt
(`backtest_vectorbt.py`) et l'analyse (`backtest_analysis.py`). L'acquisition de
données appartient au paquet voisin `../data_manager` ; l'utiliser comme dépendance
editable, sans réintroduire de copie locale. `legacy/data_manager` conserve
l'ancienne copie, y compris ses modifications locales ; ne pas l'importer.

## Environnement et vérification

```bash
uv sync --locked
uv run --locked python -c "import data_manager; print(data_manager.__file__)"
uv run --locked pytest -q
```

Python 3.12 est fixé dans `.python-version`. Le chemin importé doit pointer dans
`../data_manager`, jamais dans `legacy/`. Le lock inclut les outils de développement.
Après un changement de dépendances, mettre à jour `uv.lock` avec `uv lock`.
Passer Ruff sur les fichiers modifiés ; ne pas reformater les modifications d'autrui.
`test.py` et les scripts racine peuvent appeler le réseau ou ouvrir des graphiques :
ne pas les assimiler à la suite offline `tests/`.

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

Le cache des portefeuilles existant ne distingue pas encore les paramètres ou
la période. Utiliser `reload=True` et un dossier de sorties propre pour comparer
des expériences. Ne pas présenter une ancienne simulation comme un nouveau run.
Rapporter résultats et benchmark avec leurs hypothèses ; distinguer historique,
simulation, paper et exécution réelle. Un échec d'actif ne doit pas disparaître
du compte rendu. Les conventions locales ne donnent pas d'autorisation d'envoyer
des ordres via `broker/`.

Après changement d'API ou de comportement documenté, actualiser `README.md` et
`doc.html` selon le périmètre. Garder les expériences simples et reproductibles.
