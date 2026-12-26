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
