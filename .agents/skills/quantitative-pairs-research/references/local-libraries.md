# Intégration aux bibliothèques du workspace

## Sources et chemins

Local : `~/code/data_manager` et `~/code/backtest`. VPS : mêmes chemins relatifs
sous le home de `debian`. Le nom de distribution est `market-data-manager`,
l'import est `data_manager`. Backtest le référence en editable via uv.
Les deux skills sont accessibles depuis les deux projets par liens symboliques.
Le code source des données est data_manager ; ne pas importer `legacy/`.

Depuis backtest :

```bash
uv sync --locked --group research
SKILL=.agents/skills/quantitative-pairs-research
uv run --locked --group research python "$SKILL/scripts/check_environment.py"
```

Le diagnostic vérifie chemins, environnement, packages et instructions sans
réseau, lecture de secrets, installation ou changement de configuration.

## API d'acquisition

`DataManager(provider, data_dir=...)` : `get(symbol, timeframe, start, end)` et
`get_many(symbols, timeframe, start, end, max_workers=...)`. Les DataFrames exposent
un DatetimeIndex UTC et open/high/low/close/volume. Les providers exposent en interne
timestamp ms UTC. Le cache ne comble pas tous les trous internes.

Pour actions Yahoo : `YFinanceProvider(adjusted=True)` distingue son cache des
prix non ajustés. Les prix ajustés restent des proxies, soumis aux révisions et
aux conventions du fournisseur. Pour crypto : `CCXTProvider(exchange)` explicite,
avec même devise de cotation et même calendrier. Pas de mélange USD/USDT/USDC.
IBKR/Alpaca et les autres providers restent disponibles dans la bibliothèque :
les utiliser selon leurs permissions, contrats et limites plutôt que contourner
l'acquisition commune. Aucune connexion broker n'est nécessaire au smoke test.

## Simulation avec le moteur existant

Les quatre classes existantes sont dans `strategies/`. Le wrapper prend un
snapshot produit par `acquire_prices.py` et une configuration JSON explicite :

```json
{
  "window": 48,
  "z_score_entry": 2.0,
  "z_score_exit": 0.0,
  "capital_initial": 10000,
  "fees": 0.001,
  "slippage_base": 0.0005,
  "timeframe": "1d"
}
```

Enregistrer cette configuration dans un fichier choisi pour l'expérience,
puis depuis backtest :

```bash
MPLBACKEND=Agg uv run --locked --group research python \
  "$SKILL/scripts/run_library_backtest.py" \
  --manifest backtests/research/ko-pep-001/input/data_manifest.json \
  --outdir backtests/research/ko-pep-001/library \
  --symbol KO --reference PEP --strategy zscore-pairs \
  --params backtests/research/ko-pep-001/params.json
```

`--strategy` accepte `zscore`, `moving-average`, `pairs-like`, `zscore-pairs`.
Les deux derniers nécessitent une référence distincte et tradent une seule jambe.
La config ci-dessus est illustrative ; ne pas présenter ces coûts comme vérifiés.
L'adaptateur décale les signaux d'une barre, sans changer les indicateurs du module.
Les trous de calendrier restent à inspecter : une barre suivante n'est pas
nécessairement la séance suivante attendue. Utiliser des instruments comparables.

Le wrapper appelle `TradingSimulator.run_simulation(..., reload=True)`, avec son
propre dossier de portefeuilles. Le cache partagé n'identifie pas encore paramètres
ou périodes ; la création exclusive de dossiers évite une réutilisation ambiguë.
Il exporte `summary.json`, `summary_equity_curves.csv` et `run_config.json`.
Les portefeuilles pickle sont propres à cette expérience ; ne pas charger de
pickles non fiables.

`BacktestAnalyzer(summary_path=..., graphs_dir=..., out_csv=..., out_json=...).run()`
lit le résumé du moteur et peut créer les graphiques. Choisir des sorties dans le
même dossier de run et `MPLBACKEND=Agg` sur VPS. L'analyseur existant utilise
certains remplissages ffill/bfill et statistiques globales ; les auditer avant de
les interpréter. Le prototype statistique a un schéma distinct et son propre rapport.

## Tests et démonstration sans réseau

```bash
MPLBACKEND=Agg uv run --locked --group research pytest -q tests "$SKILL/tests"
uv run --locked --group research python "$SKILL/scripts/make_demo_data.py" \
  --output backtests/research/demo-001/prices.csv
uv run --locked --group research python "$SKILL/scripts/analyze_pairs.py" \
  --input backtests/research/demo-001/prices.csv \
  --outdir backtests/research/demo-001/analysis --fee-bps 2 --slippage-bps 3
```

Ces données sont synthétiques. Les tests couvrent notamment l'isolation train/OOS,
le coût des opérations, la conservation des positions, la validation des inputs,
le décalage des signaux, le replay par le moteur et les empreintes du snapshot.
Ils ne valident pas une stratégie rentable, les accès réels ou un modèle d'exécution.
