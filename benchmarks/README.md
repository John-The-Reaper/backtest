# Benchmarks

<!-- Fichier généré par make_report.py : ne pas le modifier à la main. -->

Noxa face à 12 moteurs existants, sur les mêmes données et les mêmes signaux. Mesuré le 2026-12-26 sur Apple M5 Pro, 15 cœurs, Darwin 27.2.1.

![Temps par moteur](../docs/img/benchmark_moteurs.png)

## Méthode

- **Données** : marches aléatoires synthétiques, identiques pour tous. L'ouverture d'une barre vaut
  la clôture précédente, donc tous les moteurs exécutent au même prix.
- **Règles** : signal connu à la clôture, exécuté à l'ouverture suivante ; frais 10 pb et glissement
  5 pb, tout le capital investi. En coupe : exécution à la clôture suivante, sans glissement.
- **Ce qui est chronométré** : la simulation seule, jusqu'au capital final et au nombre d'ordres.
  Les signaux sont calculés à l'avance et la conversion des données est mesurée à part.
- **Temps à chaud** : médiane de 3 à 30 répétitions après un premier appel, une épreuve par
  processus, un processus à la fois.
- **Contrôle** : le capital final de chaque moteur est comparé à celui de Noxa, actif par actif.
  « Identique » : écart sous 0,001 %. « Proche » : sous 1 %. Au-delà, aucun facteur n'est affiché.
- **Mode d'emploi de chaque moteur** : les moteurs à un seul actif sont lancés en boucle sur les 36
  actifs ; seuls Noxa et vectorbt prennent tout le panel en un appel. Noxa utilise tous les cœurs ;
  l'épreuve des 36 actifs montre aussi son temps sur un seul.

Limites :

- Les moteurs événementiels (nautilus_trader, backtrader, zipline, backtesting.py) font bien plus
  que rejouer des signaux : types d'ordres, comptes, passage au réel. Leur lenteur en est le prix.
- **manifoldbt** est mesuré dans son édition gratuite, attente imposée déduite. Son éditeur
  précise que ces temps ne sont pas la vitesse du moteur et demande l'édition Pro pour un
  benchmark : lire ses chiffres comme un ordre de grandeur.
- Ces épreuves sont les nôtres. Dans [le banc d'essai de manifoldbt](manifoldbt_suite/README.md),
  indicateurs compris, manifoldbt devance Noxa sur plusieurs épreuves.
- Une seule machine, et des adaptateurs écrits par les auteurs de Noxa. Corrections bienvenues :
  chaque adaptateur tient dans un fichier de [engines/](engines/).

Moteurs écartés : Hikyuu (télécharge et importe du code distant au premier import), LEAN (Docker),
vectorbt PRO (payant), Fastback.jl (Julia), rust_bt (absent de PyPI).

Pour refaire les mesures, sur secteur et sans autre calcul en cours :

```bash
uv run --locked python benchmarks/run_all.py
```

```bash
uv run --locked python benchmarks/make_report.py
```

## Un actif, 24 000 barres

Signaux longs sur un seul actif.

| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |
|---|---:|---:|---:|---|
| **noxa** | 0,43 ms |  | 1 164 | référence |
| manifoldbt | 0,61 ms | ×1,4 | 1 164 | proche, écart 0,18 % : investit 100 % du capital, frais en plus, donc un léger levier |
| quantwave | 0,83 ms | non comparable | 1 164 | différent, négocie une quantité fixe, sans réinvestir |
| raptorbt | 1,51 ms | ×3,5 | 1 164 | identique |
| fast-trade | 3,85 ms | ×8,9 | 1 164 | proche, écart 0,13 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| polars-backtest | 4,37 ms | ×10 | 1 164 | proche, écart 0,13 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| vectorbt | 12,9 ms | ×30 | 1 164 | identique |
| backtesting.py | 42,4 ms | ×98 | 1 164 | identique |
| nautilus_trader | 395 ms | ×915 | 1 164 | identique |
| backtrader | 588 ms | ×1 363 | 1 164 | identique |
| bt | 1,21 s | ×2 813 | 1 164 | identique |

## 36 actifs, 24 000 barres

Les mêmes signaux sur 36 comptes indépendants.

| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |
|---|---:|---:|---:|---|
| **noxa** | 1,83 ms |  | 41 322 | référence |
| noxa, un seul cœur | 5,94 ms | ×3,2 | 41 322 | identique |
| quantwave | 28,6 ms | non comparable | 41 322 | différent, négocie une quantité fixe, sans réinvestir |
| manifoldbt | 31,6 ms | ×17 | 41 322 | proche, écart 0,43 % : investit 100 % du capital, frais en plus, donc un léger levier |
| vectorbt | 40,0 ms | ×22 | 41 322 | identique |
| raptorbt | 48,6 ms | ×27 | 41 322 | identique |
| fast-trade | 146 ms | ×80 | 41 322 | proche, écart 0,14 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| polars-backtest | 155 ms | ×85 | 41 322 | proche, écart 0,14 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| backtesting.py | 1,49 s | ×813 | 41 322 | identique |
| nautilus_trader | 15,2 s | ×8 316 | 41 322 | identique |
| backtrader | 21,3 s | ×11 644 | 41 322 | identique |
| bt | 43,7 s | ×23 900 | 41 322 | identique |

## Long/short avec stops, 36 actifs

Retournement à ±2 écarts-types, stop à 2 %, objectif à 3 %. Chaque moteur a ses propres règles de stop : Noxa applique ici celles de vectorbt.

| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |
|---|---:|---:|---:|---|
| **noxa** | 2,01 ms |  | 85 018 | référence |
| vectorbt | 40,0 ms | ×20 | 85 018 | identique |
| manifoldbt | 85,8 ms | non comparable | 87 508 | différent, autres règles de stop |
| backtesting.py | 2,64 s | non comparable | 95 748 | différent, autres règles de stop |

## Portefeuille en coupe, 36 actifs, 2 520 jours

Compte partagé, 12 meilleurs actifs à parts égales, rééquilibrés tous les cinq jours.

| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |
|---|---:|---:|---:|---|
| **noxa** | 0,59 ms |  | 7 875 | référence |
| polars-backtest | 2,10 ms | ×3,5 | — | proche, écart 0,03 % : frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f) |
| vectorbt | 10,0 ms | ×17 | 7 875 | identique |
| bt | 296 ms | ×499 | 7 875 | proche, écart 0,01 % : frais compris dans le montant de chaque ordre au lieu de s'y ajouter |
| zipline-reloaded | 1,33 s | ×2 233 | 7 874 | proche, écart 0,02 % : titres entiers, prix à trois décimales, quantités calculées la veille |
| backtrader | 1,68 s | ×2 831 | 7 875 | identique |

## Carnet d'ordres

Teneur de marché sur 200 000 instantanés de profondeur 5 et leurs transactions, latence 5 ms, réveil toutes les 100 ms. La colonne Ordres compte les exécutions.

| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |
|---|---:|---:|---:|---|
| **noxa** | 155 ms |  | 117 741 | référence |
| hftbacktest | 187 ms | non comparable | 131 207 | différent, autre estimation de la file d'attente |

## Selon la longueur de l'historique

36 actifs, signaux longs. « Trop lent » : plus de cinq minutes pour l'épreuve, qui compte au moins quatre passages.

| Moteur | 2 000 barres | 24 000 barres | 80 000 barres | 240 000 barres |
|---|---:|---:|---:|---:|
| noxa | 0,44 ms | 1,83 ms | 5,30 ms | 14,1 ms |
| quantwave | 9,60 ms | 28,6 ms | 82,5 ms | 259 ms |
| manifoldbt | 16,7 ms | 31,6 ms | 100 ms | 297 ms |
| vectorbt | 4,41 ms | 40,0 ms | 136 ms | 468 ms |
| raptorbt | 4,05 ms | 48,6 ms | 163 ms | 505 ms |
| fast-trade | 69,4 ms | 146 ms | 279 ms | 710 ms |
| polars-backtest | 10,4 ms | 155 ms | 1,01 s | 7,24 s |
| backtesting.py | 206 ms | 1,49 s | 4,83 s | 14,3 s |
| nautilus_trader | 1,01 s | 15,2 s | 79,0 s | trop lent |
| backtrader | 1,78 s | 21,3 s | trop lent | trop lent |
| bt | 868 ms | 43,7 s | trop lent | trop lent |

## Balayage de paramètres

36 actifs × 24 000 barres, calcul de l'indicateur compris. Noxa, vectorbt et raptorbt donnent les mêmes rendements. manifoldbt tient un compte commun aux 36 actifs, et son temps est donné sans l'attente d'environ cinq secondes de l'édition gratuite, qui refuse par ailleurs de répéter 192 combinaisons (256 par session).

| Moteur | 12 combinaisons | 48 | 192 |
|---|---:|---:|---:|
| noxa | 9,29 ms | 28,0 ms | 104 ms |
| raptorbt | 134 ms | 390 ms | 1,36 s |
| vectorbt | 653 ms | 2,56 s | 10,4 s |
| manifoldbt | 30,0 ms | 168 ms | — |

## Premier run et mémoire

36 actifs × 24 000 barres, processus neuf, imports non compris. Les noyaux de Noxa sont déjà dans le cache de numba ; sinon, il faut quelques secondes de compilation.

| Moteur | Préparation des données | Premier run | Mémoire maximale |
|---|---:|---:|---:|
| manifoldbt | 444 ms | 33,3 ms | 249 Mo |
| quantwave | 23,6 ms | 33,5 ms | 188 Mo |
| raptorbt | 8,27 ms | 50,2 ms | 132 Mo |
| polars-backtest | 45,2 ms | 179 ms | 180 Mo |
| noxa | 31,4 ms | 366 ms | 399 Mo |
| noxa, un seul cœur | 32,4 ms | 392 ms | 399 Mo |
| fast-trade | 23,7 ms | 463 ms | 311 Mo |
| vectorbt | 2,65 ms | 1,30 s | 712 Mo |
| backtesting.py | 10,8 ms | 1,54 s | 220 Mo |
| nautilus_trader | 457 ms | 14,6 s | 574 Mo |
| backtrader | 27,4 ms | 21,4 s | 270 Mo |
| bt | 42,6 ms | 44,6 s | 287 Mo |

## Versions

- backtesting.py 0.6.6
- backtrader 1.9.78.123
- bt 1.4.1
- fast-trade 3.0.0
- hftbacktest 2.4.4
- manifoldbt 0.37.0
- nautilus_trader 1.231.0
- noxa 0.3.0
- polars-backtest 0.1.7
- quantwave 0.13.2
- raptorbt 1.2.0
- vectorbt 1.2.3
- zipline-reloaded 3.2.1
