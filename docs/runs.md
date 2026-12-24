# Expériences et runs

Un fichier d'expérience fixe tout ce qui rend un run reproductible. Un run enregistré
porte ses hypothèses et l'empreinte de ses données, et n'est jamais réécrit.

[Retour au README](../README.md)

## Fichier d'expérience

Modèle complet : [`experiments/zscore_lead_spread_crypto.toml`](../experiments/zscore_lead_spread_crypto.toml).
Une section ou une clé inconnue est refusée à la lecture.

| Section | Clés | Règle |
|---|---|---|
| racine | `name` | Nom du run ; par défaut, le nom du fichier. |
| `[data]` | `provider`, `symbols`, `timeframe` | Obligatoires. `provider` vaut `ccxt`, `yfinance` ou `files`. |
| `[data]` | `start`, `end` | Dates UTC, obligatoires sauf avec `files`. Avec ou sans guillemets. |
| `[data]` | `exchange`, `data_dir`, `max_workers`, `adjusted`, `funding` | `exchange` pour ccxt ; `data_dir` vaut `data` par défaut ; `adjusted` pour yfinance ; `funding = true` demande ccxt et un `exchange`. |
| `[data.files]` | `"SYMBOLE" = "chemin"` | Avec `provider = "files"` : un fichier Feather, Parquet ou CSV par symbole, lu sans réseau. |
| `[strategy]` | `name` | Une stratégie de `backtest strategies`. |
| `[strategy.params]` | paramètres de la stratégie | Ceux affichés par `backtest strategies`. |
| `[strategy.base]` | `name`, `[strategy.base.params]` | Stratégie de base d'une enveloppe `PortfolioStrategy`. |
| `[backtest]` | `init_cash`, `fees`, `slippage`, `execution` | Obligatoires : les coûts et l'exécution ne sont jamais laissés par défaut. |
| `[backtest]` | autres champs de `BacktestConfig` | Voir [simulation.md](simulation.md). |
| `[sweep]`, `[sweep.grid]` | `metric`, une liste de valeurs par paramètre | Facultatif. Une liste vide est refusée. |
| `[walk_forward]` | `train_bars`, `test_bars`, `anchored` | Facultatif ; exige `[sweep.grid]`. |
| `[output]` | `root` | Dossier des runs, `backtests/runs` par défaut. |

Les chemins (`data_dir`, `[data.files]`, `root`) sont relatifs au dossier d'où la
commande est lancée : lancer `backtest` depuis la racine du dépôt.

## Commandes

| Commande | Effet |
|---|---|
| `uv run --locked backtest strategies` | Liste les stratégies et leurs paramètres. |
| `uv run --locked backtest coverage <expérience.toml>` | Charge les données et affiche leur couverture, sans simuler. |
| `uv run --locked backtest run <expérience.toml>` | Simule, puis balaie et valide si le fichier le demande, et enregistre le run. |
| `uv run --locked backtest run <expérience.toml> --no-tearsheet` | Même chose, sans les graphiques. |

## Sorties d'un run

`backtests/runs/<date UTC>_<nom>_<empreinte>/` (hors Git) contient :

- `manifest.json` : stratégie, paramètres, hypothèses, début de la période négociée (`trade_from`), description et empreinte des données, symboles en échec, versions, révision Git ;
- `summary.json`, `per_asset.csv`, `equity.csv`, `trades.csv`, `coverage.csv` ;
- `report.md` et ses graphiques (capital contre benchmark, drawdown, distribution, rendements mensuels, Sharpe glissant, vues par actif) ;
- `sweep.csv`, `sweep_summary.json`, `walk_forward_folds.csv`, `walk_forward_summary.json` si l'expérience les demande.

L'empreinte couvre paramètres, hypothèses, données et `trade_from` : deux expériences différentes
n'écrivent jamais au même endroit, et un dossier existant n'est jamais réécrit. Deux
runs identiques lancés dans la même seconde reçoivent chacun leur dossier (suffixe
`-2`, `-3`...).

Un run s'écrit dans `<dossier>.partial` et ne prend son nom qu'une fois tous ses
fichiers écrits, balayage et walk-forward compris : un dossier sans ce suffixe est
complet, et un `.partial` qui traîne vient d'un processus interrompu. `backtest run`
calcule tout avant d'écrire : si le balayage ou le walk-forward échoue, aucun dossier
ne reste. Une grille vide, ou `[walk_forward]` sans `[sweep.grid]`, est refusée à la
lecture du fichier. Le nom d'une expérience ne garde que lettres, chiffres, `.`, `-`
et `_` dans le nom du dossier.
