# Limites

[Retour au README](../README.md)

Un résultat est une simulation historique, pas une performance attendue.

- sur barres, la capacité (plafond de volume, impact de marché), le coût d'emprunt et le funding ne sont pris en compte que par le moteur d'ordres, et seulement si on les renseigne ; par défaut un ordre est servi en entier ;
- le coefficient d'impact est une hypothèse non calibrée, et le volume est celui de la seule place dont viennent les barres ;
- la validation croisée purgée simule chaque combinaison une fois sur toute la période : elle n'a pas été testée avec le moteur d'ordres, le compte partagé ou le funding ;
- le moteur d'ordres tient au plus quatre ordres en attente par actif ;
- la liquidation dans la barre ne vaut qu'en compte séparé : un compte partagé est liquidé à la clôture ;
- le simulateur sur carnet traite un symbole à la fois, sur un carnet exogène, et Luce ne fournit pas d'historique de carnet ;
- pas de calendrier de marché : sur actions, les trous de `coverage()` incluent nuits et week-ends ;
- `scan_pairs` teste les paires une à une (environ 25 paires par seconde sur 3 600 barres) ;
- côté données : prix crypto spot uniquement via ccxt (le funding vient du perpétuel, pas ses prix), pas d'historique de carnet, pas d'univers point-in-time ; l'historique de funding n'a été testé que hors ligne ;
- brokers : market + limit seulement, pas de flux de fills ; `LiveRunner` ne relie au broker que les stratégies `Signals` et `Weights`, avec `execution="next_open"`.
