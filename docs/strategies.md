# Stratégies, portefeuille et indicateurs

[Retour au README](../README.md)

## Stratégies

Une stratégie est une dataclass : ses champs sont ses paramètres, `generate(data)`
renvoie des `Signals` (entrées/sorties booléennes), des `Weights` (poids cibles), des
`Orders` ou une `OrderRule` (voir [le moteur d'ordres](simulation.md#moteur-dordres)).
La valeur à la ligne `t` est ce que l'on sait à la clôture de `t` ; la stratégie ne
décale jamais ses sorties, c'est le moteur qui applique le délai d'exécution.

| Stratégie | Sortie | Idée |
|---|---|---|
| `ZScoreReversion` | signaux | Retour à la moyenne du z-score du prix, long et short optionnel. Le long sort quand le z-score remonte à `exit`, le short quand il redescend à `-exit` : `allow_short` ne change pas la jambe longue. |
| `LeadSpreadReversion` | signaux | Z-score du spread log(suiveur / lead), une seule jambe négociée. |
| `MovingAverageCross` | signaux | Croisement de moyennes mobiles. |
| `BollingerRocReversion` | signaux | Bandes de Bollinger élargies par l'ATR, filtre ROC, long/short. |
| `PairsSpread` | poids | Pairs trading deux jambes, hedge ratio glissant, Kalman ou statique. |
| `CrossSectionalMomentum` | poids | Momentum en coupe transversale long/short, rééquilibré périodiquement. |
| `PortfolioStrategy` | poids | Enveloppe : applique une construction de portefeuille à n'importe quelle stratégie ci-dessus (voir plus bas). |

```python
from dataclasses import dataclass
from backtest_lib import MarketData, Signals, Strategy, indicators as ind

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

## Construction de portefeuille

`src/backtest_lib/portfolio.py` sépare le signal du dimensionnement. `PortfolioStrategy`
enveloppe une stratégie à signaux ou à poids et applique, dans cet ordre : poids tenus
de la base, pondération en inverse de la volatilité, neutralité (dollar ou bêta),
ciblage de volatilité, lissage, plafonds (par actif, net, brut).

```python
from backtest_lib import BacktestConfig, run_backtest, run_sweep
from backtest_lib.portfolio import PortfolioStrategy
from backtest_lib.strategies import CrossSectionalMomentum

strategy = PortfolioStrategy(
    CrossSectionalMomentum(lookback=48, top=0.25),
    neutral="beta",              # bêta nul contre l'univers équipondéré
    target_vol=0.30,             # volatilité annualisée visée
    max_leverage=2.0, max_weight=0.4, max_gross=2.0,
    risk_window=168, vol_band=0.1,
)
config = BacktestConfig(portfolio="shared", leverage=3.0)
result = run_backtest(data, strategy, config)
sweep = run_sweep(data, strategy, {"base__lookback": [24, 48, 96], "target_vol": [0.2, 0.3]}, config)
```

Les paramètres de la stratégie de base se lisent et se balaient avec le préfixe
`base__`. Dans un fichier d'expérience, la base se déclare dans `[strategy.base]`.
Les mêmes briques existent en fonctions sur des matrices de poids, toutes causales :
`target_volatility`, `inverse_volatility`, `dollar_neutral`, `beta_neutral`,
`cap_weights`, `cap_net`, `cap_gross`, `smooth_weights`, `signals_to_weights`.

- **Risque estimé** : covariance des rendements par barre, exponentielle ou glissante,
  moments non centrés. `covariance="diagonal"` ignore les corrélations : plus rapide,
  mais la volatilité réalisée s'écarte alors de la cible.
- **Actif sans historique** : poids nul tant que son risque ou son bêta n'est pas estimable.
- **Levier** : le noyau rapide ne plafonne pas l'exposition brute, il rogne seulement
  par le cash. Pour simuler un ciblage avec levier, fixer `BacktestConfig(leverage=L)`
  avec `L` nettement au-dessus de `max_leverage` et de `max_gross` : au plafond, des
  ordres ne sont pas servis et le portefeuille perd sa couverture.
- **Entre deux rééquilibrages** : plafonds et neutralité portent sur les consignes
  émises, pas sur les poids qui dérivent avec les prix.
- **Rotation** : `rebalance="every_bar"` avec un ciblage de volatilité émet des ordres à
  chaque barre ; `vol_band` ou `rebalance_tolerance` la limitent.

## Indicateurs

`backtest_lib.indicators` fournit 76 indicateurs compilés. Chacun prend des `Series`
ou des `DataFrame` (lignes = barres, colonnes = symboles) et renvoie le même format ;
les indicateurs à plusieurs sorties renvoient un tuple nommé (`bollinger(...).upper`).

| Famille | Fonctions |
|---|---|
| Moyennes | `sma`, `ema`, `rma` (Wilder), `wma`, `dema`, `tema`, `hma`, `kama`, `vwma`, `rolling_median` |
| Dispersion et canaux | `rolling_std`, `rolling_var`, `zscore`, `bollinger`, `keltner`, `donchian`, `true_range`, `atr`, `natr`, `ulcer_index` |
| Momentum et oscillateurs | `roc`, `momentum`, `rsi`, `stochastic`, `stoch_rsi`, `macd`, `ppo`, `cci`, `williams_r`, `adx`, `aroon`, `trix`, `tsi`, `cmo`, `ultimate_oscillator`, `efficiency_ratio` |
| Volume | `obv`, `rolling_vwap`, `mfi`, `cmf`, `ad_line`, `chaikin_oscillator`, `force_index` |
| Volatilité | `realized_vol`, `parkinson`, `garman_klass`, `rogers_satchell`, `yang_zhang` |
| Statistiques glissantes | `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `rolling_argmax`, `rolling_argmin`, `rolling_corr`, `rolling_cov`, `rolling_beta`, `rolling_skew`, `rolling_kurt`, `rolling_rank`, `rolling_quantile`, `rolling_mad`, `rolling_slope`, `rolling_r2`, `ewm_std`, `returns`, `log_returns`, `drawdown` |
| Coupe transversale | `cs_rank`, `cs_zscore`, `cs_demean`, `cs_scale`, `cs_winsorize` |
| Signaux | `crossover`, `crossunder`, `bars_since` |

Conventions, vérifiées par `tests/test_indicators.py` sur tout le registre
`indicators.INDICATORS` :

- **causalité** : la valeur à la ligne `t` n'utilise que les barres jusqu'à `t`, et
  rien n'est décalé. Tronquer l'entrée ne change aucune valeur passée ;
- **fenêtres** : NaN tant que la fenêtre n'est pas pleine, et dès qu'elle contient un
  NaN, comme `pandas.rolling` ;
- **moyennes exponentielles** (`ema`, `rma`, et donc MACD, RSI, ATR, ADX) : première
  valeur égale à la première observation, comme pandas avec `adjust=False`, et non
  la moyenne simple de TA-Lib. Les premières barres diffèrent donc de TA-Lib ;
- **fenêtre constante** : un rapport dont le dénominateur est une dispersion nulle
  (z-score, %B, corrélation, stochastique, CCI) vaut NaN, là où pandas laisse un
  résidu d'arrondi ;
- `roc` est en pourcentage ; `cs_rank` va de 0 à 1 inclus.

## Recherche de paires

```python
from backtest_lib.research import PairScanConfig, scan_pairs
from backtest_lib.strategies import PairsSpread

scan = scan_pairs(data.close, PairScanConfig(train_frac=0.6, min_abs_corr=0.5))
top = scan[scan.eligible].head(5)                       # sélection sur l'entraînement seul
test = data.between(scan.attrs["train_end"], None)      # période jamais vue
strategy = PairsSpread(pairs=tuple(zip(top.y, top.x)), window=60, hedge_window=360)
result = run_backtest(test, strategy, BacktestConfig(portfolio="shared"))
```

`scan_pairs` teste la cointégration (Engle-Granger sur log-prix), corrige les tests
multiples et garde les paires exclues avec leur raison. `backtest_lib.research`
expose aussi `half_life`, `hurst_exponent`, `variance_ratio`, `adf_pvalue`,
`rolling_hedge_ratio` et `kalman_hedge_ratio`.

Le skill `.agents/skills/quantitative-pairs-research/` garde son propre prototype
(`analyze_pairs.py`, snapshots avec empreintes, rapport) ; son pont
`run_library_backtest.py` utilise encore l'ancien moteur.
