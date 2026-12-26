# Noxa dans le banc d'essai de manifoldbt

<!-- Fichier généré par make_table.py : ne pas le modifier à la main. -->

Les [tests sur barres de manifoldbt](https://github.com/manifoldbt/manifoldbt/tree/master/benchmarks/vs_vectorbt), conçus par un concurrent, avec Noxa ajouté. Ils chronomètrent toute la stratégie : indicateurs, simulation et lecture des résultats.

**Sur les 13 mesures aux résultats identiques, manifoldbt est plus rapide sur 7, Noxa sur 2, et 4 sont trop serrées ou trop instables pour conclure.** Les mesures avec stops ne comptent pas, car une règle y diffère. Noxa devance raptorbt, vectorbt et nautilus_trader sur toutes les lignes ci-dessous. En gras, le meilleur temps de chaque ligne.

| Épreuve | Barres | noxa | manifoldbt | raptorbt | vectorbt | nautilus_trader |
|---|---:|---:|---:|---:|---:|---:|
| Croisement de moyennes 30/150 | 100 000 | **1,66 ms ~** | 1,78 ms | 3,83 ms | 54,3 ms | 1,63 s ~ |
| Croisement de moyennes 30/150 | 1 000 000 | **7,89 ms** | 12,7 ms | 38,7 ms | 711 ms | — |
| Croisement de moyennes 30/150 | 10 000 000 | **98,5 ms** | 169 ms | 450 ms | 9,15 s | — |
| Le même, avec Sharpe, Sortino, volatilité et perte maximale | 100 000 | 3,38 ms | **1,70 ms** | 3,75 ms | 254 ms ~ | 1,63 s |
| Le même, avec Sharpe, Sortino, volatilité et perte maximale | 1 000 000 | 23,0 ms | **11,5 ms** | 40,5 ms | 2,76 s | — |
| Le même, avec Sharpe, Sortino, volatilité et perte maximale | 10 000 000 | 266 ms | **167 ms** | 467 ms | 38,3 s | — |
| EMA 12/26 et RSI, frais 5 pb | 100 000 | 4,56 ms | **2,20 ms** | — | 60,5 ms | 3,16 s |
| EMA 12/26 et RSI, frais 5 pb | 1 000 000 | 31,6 ms | **17,0 ms** | — | 758 ms ~ | — |
| Croisement, frais 5 pb et glissement 2 pb | 100 000 | 1,76 ms | **1,69 ms ~** | — | 55,7 ms | 1,69 s |
| Croisement, frais 5 pb et glissement 2 pb | 1 000 000 | **11,0 ms** | 11,5 ms ~ | — | 763 ms ~ | — |
| Croisement, frais 5 pb et glissement 2 pb | 10 000 000 | **110 ms ~** | 133 ms ~ | — | 9,76 s | — |
| Cinq actifs dans un seul compte, frais 5 pb | 100 000 | 14,4 ms | **6,70 ms** | — | 69,1 ms | 14,3 s |
| Cinq actifs dans un seul compte, frais 5 pb | 1 000 000 | 135 ms | **52,7 ms** | — | 880 ms | — |
| Croisement 10/50, stop 0,15 % et objectif 0,30 % | 100 000 | **1,79 ms †** | 2,49 ms ~ | 4,04 ms † | 55,5 ms † | 3,44 s † |
| Croisement 10/50, stop 0,15 % et objectif 0,30 % | 1 000 000 | **11,0 ms †** | 20,3 ms ~ | 43,3 ms † | 830 ms ~ † | — |
| Croisement 10/50, stop 0,15 % et objectif 0,30 % | 10 000 000 | **133 ms ~ †** | 259 ms ~ | 459 ms ~ † | 10,6 s † | — |

Médiane de 5 passages alternés entre moteurs. « ~ » : mesure instable, à prendre comme un ordre de grandeur. « — » : épreuve impossible pour ce moteur, ou trop longue.

« † » : mêmes entrées et mêmes prix, mais une règle diffère quand la position rouvre sur la barre où un stop l'a fermée. manifoldbt calcule la nouvelle taille avec le prix de clôture, Noxa avec l'argent vraiment récupéré, vectorbt attend la barre suivante, raptorbt le croisement suivant.

## Démarrage

| | noxa | manifoldbt | raptorbt | vectorbt | nautilus_trader |
|---|---:|---:|---:|---:|---:|
| Processus neuf jusqu'au premier résultat | 1,36 s | 668 ms | 655 ms | 5,00 s | 1,50 s |

Les noyaux de Noxa sont déjà dans le cache de numba. Au tout premier lancement après l'installation, il faut ajouter quelques secondes de compilation.

## Méthode et modifications

- **Mêmes résultats d'abord** : leur contrôle compare capital final, nombre de trades et frais, à 1e-9 du capital près. Sans accord, aucun temps n'est publié. Noxa passe ce contrôle partout, sauf la règle ci-dessus.
- **Attente retirée** : l'édition gratuite de manifoldbt dort 20 à 26 ms à chaque run. Nous la retirons, d'après le profil que le moteur fournit. L'éditeur demande quand même l'édition Pro pour un benchmark : ses temps restent indicatifs.
- **EMA et RSI** : ceux de Noxa démarrent autrement, ce qui change un trade au début. L'épreuve les calcule donc avec pandas, comme leur adaptateur vectorbt, ce qui ralentit Noxa.
- **Versions** : celles que leur banc d'essai fixe, plus anciennes que dans [notre comparatif](../README.md) pour vectorbt et raptorbt.
- **Séries courtes** : sur 10 000 barres, un essai rapide place Noxa derrière manifoldbt et raptorbt, car chaque run a un coût fixe de l'ordre de la milliseconde.
- **Balayages non mesurés** : ils demandent une licence manifoldbt.
- **Conditions** : d'autres calculs, sans rapport, occupaient une partie des cœurs du Mac pendant la mesure.

Le code du banc d'essai appartient à ses auteurs (licence Apache 2.0). Nos changements sont dans [harness.patch](harness.patch), notre adaptateur dans [engine_noxa.py](engine_noxa.py).

```bash
benchmarks/manifoldbt_suite/run.sh
```

Mesuré le 2026-12-26 sur Apple M5 Pro. manifoldbt 0.37.0, vectorbt 0.28.4, raptorbt 0.9.0, noxa 0.3.0, nautilus_trader 1.231.0.
