# Problèmes connus

Constatés le 2026-10-29 avec pandas 3.0.5, ib_async 2.1.0 et IB Gateway (compte
live, API en lecture seule), en téléchargeant du forex 1 min via `IBKRProvider`.

Déjà corrigés dans le paquet, avec tests hors Gateway (`tests/test_ibkr_provider.py`,
`tests/test_alpaca_timestamps.py`) : timestamps en secondes sous pandas 3, durée
`"N D"` lue par IBKR comme N sessions, timeout IBKR pris pour « pas de données »
(désormais `IBKRDataError` ; délai réglable par `request_timeout`).
Reste ouvert, ci-dessous, un point de performance ; le contournement historique
vit dans `../reverse/fetch_forex_ibkr.py` (`ForexIBKRProvider`).

## 1. IBKR : tranches 1 min d'un jour, très lentes (performance)

- **Où** : `providers/ibkr_provider.py`, `_CHUNK_DAYS["1m"] = 1`. Non modifié : à valider avec IB Gateway avant de changer la taille des requêtes.
- **Mesures** (EURUSD MIDPOINT) : `"86400 S"` = 1 440 bougies en 2,6 s puis 42 s ;
  `"10 D"` = 14 250 bougies en 42 s ; 4 requêtes `"86400 S"` simultanées sur
  4 paires = 18 s au total. Le coût est surtout l'attente en file, pas la taille.
- **Impact** : ~130 jours x 17 paires en tranches d'un jour = ~2 200 requêtes,
  soit environ un jour de téléchargement.
- **Piste** : tranches de 10 jours en 1 min (`"11 D"`, cf. point 2) et une
  connexion par processus pour paralléliser les symboles. Constaté : 3 semaines
  x 2 paires en 3,5 min, couverture complète (seuls trous : les week-ends).
