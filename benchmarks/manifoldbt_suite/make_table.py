"""Écrit le README de ce dossier depuis `results.json` : aucun chiffre n'est saisi à la main."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOISE = 0.15  # seuil du banc d'essai : au-delà, un écart ne prouve rien
ENGINES = ["noxa", "manifoldbt", "raptorbt", "vectorbt", "nautilus_trader"]
TITLES = {
    "sma_cross": "Croisement de moyennes 30/150",
    "sma_cross_metrics": "Le même, avec Sharpe, Sortino, volatilité et perte maximale",
    "ema_rsi_fees": "EMA 12/26 et RSI, frais 5 pb",
    "sma_cross_costs": "Croisement, frais 5 pb et glissement 2 pb",
    "multi_asset": "Cinq actifs dans un seul compte, frais 5 pb",
    "bracket_sl_tp": "Croisement 10/50, stop 0,15 % et objectif 0,30 %",
}


def number(value, digits=1):
    return f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def duration(seconds):
    if seconds >= 1:
        return f"{number(seconds, 1 if seconds >= 10 else 2)} s"
    ms = seconds * 1e3
    return f"{number(ms, 0 if ms >= 100 else 1 if ms >= 10 else 2)} ms"


def main():
    data = json.loads((HERE / "results.json").read_text())
    env = data["environment"]
    names = [n for n in ENGINES if n in data["engines"]]
    head = f"| Épreuve | Barres | {' | '.join(names)} |\n|---|---:|" + "---:|" * len(names)
    lines, notes, score = [], False, {"noxa": 0, "manifoldbt": 0, "égalité": 0}
    for row in sorted(
        data["results"], key=lambda r: (list(TITLES).index(r["workload"]), r["bars"])
    ):
        times = {n: row["timings"][n]["median_s"] for n in names if n in (row["timings"] or {})}
        best = min(times, key=times.get)
        if row["parity"]["noxa"]["status"] == "exact":
            ours, theirs = times["noxa"], times["manifoldbt"]
            shaky = any(
                row["timings"][n]["iqr_over_median"] > NOISE for n in ("noxa", "manifoldbt")
            )
            tie = shaky or max(ours, theirs) / min(ours, theirs) < 1 + NOISE
            score["égalité" if tie else "noxa" if ours < theirs else "manifoldbt"] += 1
        cells = []
        for n in names:
            if n not in times:
                cells.append("—")
                continue
            text = duration(times[n])
            if row["timings"][n]["iqr_over_median"] > NOISE:
                text += " ~"
            if row["parity"].get(n, {}).get("status") == "documented":
                text, notes = text + " †", True
            cells.append(f"**{text}**" if n == best else text)
        lines.append(
            f"| {TITLES[row['workload']]} | {number(row['bars'], 0)} | {' | '.join(cells)} |"
        )
    cold = data["cold_start"]["median_s"]
    parts = [
        "# Noxa dans le banc d'essai de manifoldbt\n",
        "<!-- Fichier généré par make_table.py : ne pas le modifier à la main. -->\n",
        (
            "Les [tests sur barres de manifoldbt](https://github.com/manifoldbt/manifoldbt/tree/master/benchmarks/vs_vectorbt),"
            " conçus par un concurrent, avec Noxa ajouté. Ils chronomètrent toute la stratégie : indicateurs,"
            " simulation et lecture des résultats.\n"
        ),
        (
            f"**Sur les {sum(score.values())} mesures aux résultats identiques, manifoldbt est plus rapide sur"
            f" {score['manifoldbt']}, Noxa sur {score['noxa']}, et {score['égalité']} sont trop serrées ou"
            f" trop instables pour conclure.** Les mesures avec stops ne comptent pas, car une règle y diffère."
            " Noxa devance raptorbt, vectorbt et nautilus_trader sur toutes les lignes ci-dessous. En gras, le meilleur"
            " temps de chaque ligne.\n"
        ),
        head + "\n" + "\n".join(lines) + "\n",
        (
            "Médiane de "
            + str(data["reps"])
            + " passages alternés entre moteurs. « ~ » : mesure instable, à prendre"
            " comme un ordre de grandeur. « — » : épreuve impossible pour ce moteur, ou trop longue.\n"
        ),
        (
            "« † » : mêmes entrées et mêmes prix, mais une règle diffère quand la position rouvre sur la barre"
            " où un stop l'a fermée. manifoldbt calcule la nouvelle taille avec le prix de clôture, Noxa avec l'argent"
            " vraiment récupéré, vectorbt attend la barre suivante, raptorbt le croisement suivant.\n"
        )
        if notes
        else "",
        "## Démarrage\n",
        f"| | {' | '.join(names)} |\n|---|"
        + "---:|" * len(names)
        + f"\n| Processus neuf jusqu'au premier résultat | {' | '.join(duration(cold[n]) for n in names)} |"
        + "\n",
        (
            "Les noyaux de Noxa sont déjà dans le cache de numba. Au tout premier lancement après"
            " l'installation, il faut ajouter quelques secondes de compilation.\n"
        ),
        "## Méthode et modifications\n",
        (
            "- **Mêmes résultats d'abord** : leur contrôle compare capital final, nombre de trades et frais, à 1e-9 du"
            " capital près. Sans accord, aucun temps n'est publié. Noxa passe ce contrôle partout, sauf la règle ci-dessus.\n"
            "- **Attente retirée** : l'édition gratuite de manifoldbt dort 20 à 26 ms à chaque run. Nous la"
            " retirons, d'après le profil que le moteur fournit. L'éditeur demande quand même l'édition Pro pour un"
            " benchmark : ses temps restent indicatifs.\n"
            "- **EMA et RSI** : ceux de Noxa démarrent autrement, ce qui change un trade au début. L'épreuve les"
            " calcule donc avec pandas, comme leur adaptateur vectorbt, ce qui ralentit Noxa.\n"
            "- **Versions** : celles que leur banc d'essai fixe, plus anciennes que dans"
            " [notre comparatif](../README.md) pour vectorbt et raptorbt.\n"
            "- **Séries courtes** : sur 10 000 barres, un essai rapide place Noxa derrière manifoldbt et raptorbt,"
            " car chaque run a un coût fixe de l'ordre de la milliseconde.\n"
            "- **Balayages non mesurés** : ils demandent une licence manifoldbt.\n"
            "- **Conditions** : d'autres calculs, sans rapport, occupaient une partie des cœurs du Mac pendant la mesure.\n"
        ),
        (
            "Le code du banc d'essai appartient à ses auteurs (licence Apache 2.0). Nos changements sont dans"
            " [harness.patch](harness.patch), notre adaptateur dans [engine_noxa.py](engine_noxa.py).\n"
        ),
        "```bash\nbenchmarks/manifoldbt_suite/run.sh\n```\n",
        f"Mesuré le {data['generated_at'][:10]} sur {env['cpu']}. ",
    ]
    engines = env["versions"]
    parts[-1] += ", ".join(f"{k} {v}" for k, v in engines.items() if k in names) + ".\n"
    (HERE / "README.md").write_text("\n".join(p for p in parts if p))


if __name__ == "__main__":
    main()
