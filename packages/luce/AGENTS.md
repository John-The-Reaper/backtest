# data_manager — instructions de projet

## Responsabilité

Ce dossier est la source du paquet Python `market-data-manager` (import
`data_manager`). Acquisition, normalisation, couverture, pacing et cache restent
ici. `../backtest` contient les stratégies, simulations et analyses ; sa copie
historique de ce paquet est archivée sous `legacy/` et ne doit pas être importée.

## Environnement et vérification

Exécuter les commandes depuis ce dossier, avec l'environnement du projet :

```bash
uv sync --extra dev
uv run python -c "import data_manager; print(data_manager.__file__)"
uv run --extra dev pytest -q
```

Pour une intégration optionnelle, ajouter l'extra correspondant (`--extra ccxt`,
`--extra ibkr`, etc.). Le chemin importé doit pointer dans ce dossier.
Passer Ruff sur les fichiers modifiés ; ne pas reformater tout le projet.
Les scripts de démonstration réseau sont dans `examples/` ; seule la suite offline `tests/` fait foi.

## Acquisition et changements d'API

Utiliser le skill `.agents/skills/data-manager/SKILL.md` pour les tâches
d'acquisition, d'intégration de provider ou de diagnostic de cache.
Pour les recherches quantitatives/paires et simulations, le skill partagé
`.agents/skills/quantitative-pairs-research/SKILL.md` renvoie au projet backtest.
Le README décrit les intégrations ; lire le module concerné pour son comportement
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

Actualiser les exemples concernés et `README.md` quand une API publique change.
La référence HTML commune est `../backtest/doc.html` ; vérifier ses ancres et
les exemples Python si elle est modifiée.
