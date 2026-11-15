# Problèmes connus

Constatés le 2026-10-29 avec pandas 3.0.5, ib_async 2.1.0 et IB Gateway (compte
live, API en lecture seule), en téléchargeant du forex 1 min via `IBKRProvider`.
Non corrigés dans le paquet : le contournement vit dans
`../reverse/fetch_forex_ibkr.py` (`ForexIBKRProvider`).

## 1. Timestamps en secondes au lieu de millisecondes (pandas >= 3)

- **Où** : `providers/ibkr_provider.py` (`_fetch_chunk`),
  `providers/alpaca_provider.py` (`fetch`).
- **Cause** : `pd.to_datetime(...).astype("int64") // 1_000_000` suppose une
  résolution en nanosecondes. pandas 3 crée ces dates en microsecondes, donc la
  division donne des secondes.
- **Impact** : le filtre `start_ms <= timestamp <= end_ms` de `fetch()` écarte
  toutes les bougies, et `DataManager.get` lève « Aucune donnee ». Un cache écrit
  avec ce bug contient des secondes : il faut le supprimer.
- **Vérifié** : IBKR en réel (`1785465360` au lieu de `1785465360000`) ; Alpaca
  hors ligne sur un horodatage ISO8601. eToro (`Timestamp.value`, toujours en ns)
  n'est a priori pas concerné.
- **Correctif** :
  ```python
  df["timestamp"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ms").astype("int64")
  ```

## 2. IBKR : `"N D"` veut dire N sessions, pas N x 24 h

- **Où** : `providers/ibkr_provider.py`, `_build_duration`.
- **Cause** : pour une plage d'exactement 24 h, `delta_s < 86400` est faux et la
  durée devient `"1 D"`. IBKR l'interprète comme une session de trading et renvoie
  seulement la session en cours à `endDateTime`.
- **Impact** : sur les marchés 24 h (forex, métaux, futures), une tranche d'un jour
  finissant à minuit UTC ne contient que ~3 h (165 bougies 1 min au lieu de 1 425),
  sans erreur. Les tranches multi-jours en `"N D"` peuvent aussi perdre la fin de
  la session partielle en début de tranche.
- **Correctif** : demander en secondes jusqu'à 24 h incluses (`<= 86400` ->
  `"86400 S"`), et au-delà une session de plus que de jours calendaires
  (`f"{days + 1} D"`) ; le surplus est déjà filtré et dédoublonné par `fetch()`.

## 3. IBKR : un timeout est pris pour « pas de données »

- **Où** : `providers/ibkr_provider.py`, `_fetch_chunk` (`ib.reqHistoricalData`
  sans `timeout`) et la boucle de `fetch` (`empty_streak`).
- **Cause** : ib_async coupe à 60 s par défaut et renvoie alors une liste vide.
  `fetch` la compte comme une tranche vide et s'arrête après `_MAX_EMPTY_CHUNKS`.
- **Impact** : historique tronqué présenté comme un succès. Observé : 3 semaines
  demandées, 1 jour reçu, « 2/2 paires récupérées ». IBKR met les requêtes en file
  (~40-60 s chacune une fois le throttling enclenché), donc le cas est fréquent.
- **Correctif** : `reqHistoricalDataAsync(..., timeout=0)` sous
  `asyncio.wait_for(..., délai long)` et lever une erreur au timeout ; vérifier
  la couverture obtenue face à la plage demandée.

## 4. IBKR : tranches 1 min d'un jour, très lentes (performance)

- **Où** : `providers/ibkr_provider.py`, `_CHUNK_DAYS["1m"] = 1`.
- **Mesures** (EURUSD MIDPOINT) : `"86400 S"` = 1 440 bougies en 2,6 s puis 42 s ;
  `"10 D"` = 14 250 bougies en 42 s ; 4 requêtes `"86400 S"` simultanées sur
  4 paires = 18 s au total. Le coût est surtout l'attente en file, pas la taille.
- **Impact** : ~130 jours x 17 paires en tranches d'un jour = ~2 200 requêtes,
  soit environ un jour de téléchargement.
- **Piste** : tranches de 10 jours en 1 min (`"11 D"`, cf. point 2) et une
  connexion par processus pour paralléliser les symboles. Constaté : 3 semaines
  x 2 paires en 3,5 min, couverture complète (seuls trous : les week-ends).
