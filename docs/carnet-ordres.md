# Simulation sur carnet d'ordres

[Retour au README](../README.md)

`backtest_lib.simulation.lob` rejoue un carnet à profondeur fixe (instantanés L2) et le flux
des transactions d'un symbole, et simule des ordres au niveau de la file d'attente.
Les données sont à fournir (`BookData.from_frames`, `from_parquet`) : le
`data_manager` ne télécharge pas d'historique de carnet. `synthetic_book` en
fabrique un pour les tests ; il ne contient pas de sélection adverse et ne dit rien
de la rentabilité d'une stratégie.

```python
from backtest_lib import BookConfig, BookData, lob, run_book

data = BookData.from_frames(book, trades, symbol="BTC/USDT", tick_size=0.1)
config = BookConfig(maker_fee=0.0, taker_fee=0.0004,
                    entry_latency="5ms", cancel_latency="5ms", wake_interval="100ms")
result = run_book(data, lob.market_maker(size=0.01, skew_ticks_per_unit=2.0), config)
print(result.summary())       # PnL, frais, part maker, glissement des ordres au marché...
print(result.assumptions())
```

| Règle | Modèle |
|---|---|
| Ordre exécutable à l'arrivée | Il consomme l'échelle opposée affichée, niveau par niveau, frais taker. La liquidité prise ne revient qu'à l'instantané suivant. `GTC`, `IOC`, `POST_ONLY`. |
| Ordre qui repose | File devant lui : la taille affichée à son prix, plus nos ordres plus anciens au même prix. |
| Transaction à notre prix | Elle brûle d'abord la file ; seul l'excédent nous sert, frais maker. Une transaction au travers de notre prix nous sert directement. |
| Nouvel instantané | La file avance si la taille affichée a baissé, jamais ne recule. Si le prix opposé traverse strictement le nôtre, l'ordre est exécuté. |
| Latence | Un ordre arrive `entry_latency` après son émission, une annulation `cancel_latency` après ; entre-temps l'ordre peut être servi. |

Stratégies fournies : `market_maker`, `twap` (au marché ou passif) et
`scheduled_orders`, qui rejoue contre le carnet les ordres d'une stratégie sur
barres pour mesurer leur glissement réel. Une stratégie propre est une fonction
`@njit` qui, à chaque réveil, lit le carnet et ses ordres vivants et écrit ses
cotations cibles (`BookStrategy`). `run_book_sweep` balaie une grille en threads.

Limites du modèle, rappelées par `assumptions()` : le carnet rejoué est exogène (nos
ordres ne le déplacent pas et n'y figurent pas), la file au-delà de la profondeur
visible vaut zéro (optimiste), pas d'ordres cachés ni de stops, un seul symbole,
aucune limite de trésorerie ni marge, latence fixe.
