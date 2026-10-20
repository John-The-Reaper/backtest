---
name: quantitative-pairs-research
description: Étudier une stratégie quantitative ou des paires cointégrées avec data_manager et le moteur backtest local. Acquérir un snapshot reproductible, profiler les prix, sélectionner en train, évaluer hors échantillon et rejouer les stratégies vectorbt existantes avec coûts et décalage des signaux explicites.
---

# Recherche quantitative avec les bibliothèques locales

Communiquer en français. Utiliser `data_manager` pour les données et `backtest`
pour les stratégies/simulations. Ce skill est la version adaptée de `skill.zip` ;
il conserve la méthodologie de recherche et ses scripts statistiques, sans les
confondre avec une capacité de trading réelle.

## Choisir le bon parcours

- **Installation ou problème d'environnement** : lire
  [local-libraries.md](references/local-libraries.md), lancer le diagnostic ci-dessous.
- **Acquisition / problème de cache** : consulter le skill voisin `data-manager`
  via `../data-manager/SKILL.md` et utiliser `scripts/acquire_prices.py`.
- **Données existantes** : lire [data-contract.md](references/data-contract.md),
  profiler avec `scripts/profile_data.py`. Préserver le fichier et sa provenance.
- **Cointégration / recherche de paires** : lire
  [methodology.md](references/methodology.md), puis `scripts/analyze_pairs.py`.
- **Stratégie du moteur existant** : lire la section moteur de
  [local-libraries.md](references/local-libraries.md), puis
  `scripts/run_library_backtest.py` sur un snapshot enregistré.
- **Rapport** : suivre [report-template.md](references/report-template.md) en
  proportion de la question ; conclure avec les preuves, limites et décision.
  [analysis-playbook.md](references/analysis-playbook.md) complète les diagnostics.

## Environnement commun local / VPS

Les deux projets sont voisins : `code/data_manager` et `code/backtest`.
Le skill est versionné dans `backtest/.agents/skills/quantitative-pairs-research` ;
le projet data_manager pointe dessus par lien symbolique. Se placer dans
`backtest` avant les commandes. Éviter Python global et les installations pip ad hoc.

```bash
uv sync --locked --group research
SKILL=.agents/skills/quantitative-pairs-research
uv run --locked --group research python "$SKILL/scripts/check_environment.py"
MPLBACKEND=Agg uv run --locked --group research pytest -q tests "$SKILL/tests"
```

`research` ajoute statsmodels au lock de backtest. Les dépendances pandas/NumPy/
PyArrow sont celles du projet : ne pas installer les anciennes bornes du ZIP qui
excluaient pandas 3 et PyArrow 25+. Le diagnostic est en lecture seule et ne révèle
pas les valeurs des variables d'environnement. Il ne teste pas les accès réseau.

## Acquisition reproductible

Fixer univers, provider/exchange, devise commune vérifiée, dates UTC, timeframe,
convention d'ajustement, calendrier et livrables. Préférer des bornes absolues.
Adapter les symboles/dates de cet exemple à la demande :

```bash
uv run --locked --group research python "$SKILL/scripts/acquire_prices.py" \
  --provider yfinance --symbols KO PEP --currency USD \
  --start 2020-01-01 --end 2025-01-01 --timeframe 1d \
  --outdir backtests/research/ko-pep-001/input
```

Yahoo utilise `YFinanceProvider(adjusted=True)` par défaut. Pour CCXT, imposer
`--provider ccxt --exchange binance --symbols BTC/USDT ETH/USDT --currency USDT`.
D'autres providers existent dans la bibliothèque ; lire leur contrat et les
réutiliser au lieu d'introduire un second client de téléchargement dans le skill.

L'export conserve chaque OHLCV en Parquet, les closes alignés **sans remplissage**
dans `prices.csv`, et `data_manifest.json` avec couverture, source et SHA-256.
Une devise déclarée n'est pas une devise vérifiée automatiquement. Un échec écrit
un manifeste `error`, ne constitue pas un dataset complet et ne doit pas être analysé.
Chaque acquisition/simulation prend un nouveau dossier ; aucun résultat précédent
n'est écrasé. Les caches et sorties restent hors Git (`data/`, `backtests/`).

## Recherche de paires

```bash
uv run --locked --group research python "$SKILL/scripts/profile_data.py" \
  --input backtests/research/ko-pep-001/input/prices.csv \
  --date-column date --outdir backtests/research/ko-pep-001/profile
uv run --locked --group research python "$SKILL/scripts/analyze_pairs.py" \
  --input backtests/research/ko-pep-001/input/prices.csv \
  --outdir backtests/research/ko-pep-001/pairs \
  --fee-bps 2 --slippage-bps 3 --borrow-bps-year 150 --bars-per-year 252
```

Les frais illustratifs ci-dessus sont des **hypothèses par jambe et opération**,
pas les frais constatés d'un compte. Le programme exige frais et glissement.
Adapter l'annualisation au marché/timeframe : 252 n'est pas adapté aux cryptos 24/7.

Découper chronologiquement avant sélection, régression, normalisation ou tuning.
Le prototype fourni utilise train/holdout, Engle-Granger, FDR et alpha/bêta/moyenne/
écart-type gelés hors échantillon. L'orientation alphabétique est fixée avant test.
Une p-value de cointégration ne prouve ni I(1) ni rentabilité. Ne pas choisir les
paires sur leur Sharpe OOS, ni assouplir les critères pour obtenir une paire.

Le prototype comptabilise deux jambes avec des quantités figées entre entrée et
sortie, signal close[t], exécution close[t+1], puis mark-to-market. Il reste
exploratoire : ni moteur de marge réel ni validation d'emprunt, financement ou
exécution. Des prix ajustés sont des proxies de recherche, pas des prix de fill
nécessairement négociables. Prévoir validation/tuning distincts, holdout final
intouché et walk-forward avant toute conclusion robuste.

Les sorties comprennent candidats exclus et raisons, p/q, diagnostics,
transactions et séries OOS, échecs de backtest, rapport et configuration avec
empreinte d'entrée. Aucune paire éligible est un résultat valide. Une paire
sélectionnée mais non simulable produit un état d'erreur explicite (code 2),
sans modifier la sélection à partir de ses trous OOS.

## Moteur backtest et limites des stratégies actuelles

`PairsTradingStrategy` et `ZScorePairsStrategy` utilisent un actif de référence
pour les signaux, mais `TradingSimulator` négocie seulement le follower. Ne pas
présenter leur résultat comme un portefeuille long/short à deux jambes.

`scripts/run_library_backtest.py` utilise les classes existantes, `reload=True`,
un nouveau dossier de portefeuilles, et un adaptateur qui décale entrées/sorties
d'une barre : signal close[t], fill close[t+1]. Il vérifie les empreintes du
snapshot. Ses paramètres JSON exigent `capital_initial`, `fees`, `slippage_base`
et `timeframe`, avec les frais/glissement **en fractions** (0.001 = 10 bps).
Lire [local-libraries.md](references/local-libraries.md) pour la commande complète.

Le wrapper ne change pas le moteur partagé, ne corrige pas toute sa logique
financière et ne convertit pas le prototype deux jambes en stratégie de production.
`BacktestAnalyzer` consomme le `summary.json` du moteur ; il ne doit pas consommer
le `pair_backtests.csv` du prototype comme si les deux schémas étaient identiques.
Inspecter tout remplissage de valeurs dans l'analyseur avant usage décisionnel.

## Discipline de travail

- Inspecter `git status` avant de modifier ; préserver les changements concurrents.
- Garder acquisition et normalisation dans data_manager ; recherche/stratégies
  dans backtest. Ne pas importer la copie sous `legacy/`.
- Rapporter coverage, prix ajustés, fuseau, trous, split train/test, coûts, timing,
  benchmark adapté, limites et reproductibilité. Ne pas inventer de résultats.
- Ne pas sélectionner sur des informations futures, remplir silencieusement des
  prix manquants ou cacher les actifs en erreur. Documenter les calendriers et
  les biais de survivance ; une liste actuelle n'est pas un univers point-in-time.
- Un smoke test synthétique vérifie la plomberie et certaines invariantes,
  pas un edge. La validation des outils est distincte d'un résultat de marché.
- Respecter le périmètre autorisé. Aucun script de ce skill n'envoie d'ordre,
  ne lit un compte broker ni n'affiche une clé. Les permissions du skill ne
  valent pas autorisation de trading ou publication externe.
