# Premiers pas Rust / Python

Exemple pédagogique du guide `guide-rust-python.pdf`. Ce module est indépendant
et ne remplace aucune fonction de production de DataManager.

Depuis ce dossier, avec Rust installé et Python 3.11+ :

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.9.4,<2'
cargo test
maturin develop --release
python demo.py
```

Après modification du Rust : relancer `maturin develop --release` et redémarrer
le processus Python ou le noyau du notebook.

- `src/lib.rs` : GEX, gamma, calcul par lot, pont PyO3 et tests Rust.
- `demo.py` : appel du module et comparaison numérique sur 27 cas.
- `integration.py` : adaptateur pour les chaînes du projet DataManager.
  Pour l'utiliser, installer aussi le projet dans le même environnement :
  `python -m pip install -e /home/faucheur/code/data_manager`.
  Cet adaptateur retourne des couples `(option, gex)`, pas un `GEXSummary` complet.

Les fonctions d'exercice attendent des nombres finis. La préparation des données,
les dates, les modèles et la provenance des champs restent côté Python.

Vérifié avec Rust 1.93.1, Python 3.13.5, PyO3 0.27.2 et Maturin 1.15.0.
Deux tests Rust et le script demo.py passent. Le gamma a aussi été comparé à
`data_manager.options.greeks.black_scholes` sur 54 cas (calls et puts), et
l'adaptateur au calcul Python pour calls, puts, gamma absent et open interest nul.
Aucun benchmark de performance n'a été réalisé.

Sources officielles :
- https://doc.rust-lang.org/book/
- https://pyo3.rs/v0.27.2/getting-started
- https://www.maturin.rs/tutorial
