"""Écrit `benchmarks/README.md`, le résumé du README racine et le graphique, depuis `results/`.

    uv run --locked python benchmarks/make_report.py

Aucun chiffre n'est saisi à la main. Un facteur de vitesse n'est donné que si le moteur arrive au
même résultat que Noxa, à moins de 1 % près.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHART = ROOT / "docs/img/benchmark_moteurs.png"
SAME, CLOSE = 1e-5, 0.01
ONE_CORE = "noxa, un seul cœur"

# pourquoi le résultat d'un moteur s'écarte, vérifié sur les ordres ou par un calcul à part
CAUSES = {
    "polars_backtest": "frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f)",
    "fast_trade": "frais retenus sur le montant (1 - f) au lieu d'un prix majoré 1 / (1 + f)",
    "manifoldbt": "investit 100 % du capital, frais en plus, donc un léger levier",
    "zipline": "titres entiers, prix à trois décimales, quantités calculées la veille",
    "bt": "frais compris dans le montant de chaque ordre au lieu de s'y ajouter",
    "nautilus_trader": "glissement compté dans les frais",
    "backtesting": "glissement compté dans les frais, titres entiers",
}
DIFFERENT = {
    "quantwave": "négocie une quantité fixe, sans réinvestir",
    "hftbacktest": "autre estimation de la file d'attente",
    "manifoldbt": "autres règles de stop",
    "backtesting": "autres règles de stop",
}
TABLES = [
    ("un_actif", "Un actif, 24 000 barres", "Signaux longs sur un seul actif."),
    ("panel_24000", "36 actifs, 24 000 barres", "Les mêmes signaux sur 36 comptes indépendants."),
    ("stops", "Long/short avec stops, 36 actifs",
     ("Retournement à ±2 écarts-types, stop à 2 %, objectif à 3 %. Chaque moteur a ses propres"
     " règles de stop : Noxa applique ici celles de vectorbt.")),
    ("coupe", "Portefeuille en coupe, 36 actifs, 2 520 jours",
     "Compte partagé, 12 meilleurs actifs à parts égales, rééquilibrés tous les cinq jours."),
    ("carnet", "Carnet d'ordres",
     ("Teneur de marché sur 200 000 instantanés de profondeur 5 et leurs transactions, latence 5 ms,"
     " réveil toutes les 100 ms. La colonne Ordres compte les exécutions.")),
]  # fmt: skip


NAMES = {"backtesting": "backtesting.py", "fast_trade": "fast-trade", "bt": "bt",
         "polars_backtest": "polars-backtest", "zipline": "zipline-reloaded"}  # fmt: skip


def number(value, digits=1):
    text = f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")
    return text


def duration(ms):
    if ms >= 1000:
        return f"{number(ms / 1000, 1 if ms >= 10_000 else 2)} s"
    return f"{number(ms, 0 if ms >= 100 else 1 if ms >= 10 else 2)} ms"


def factor(value):
    return f"×{number(value, 0 if value >= 10 else 1)}"


def net(row):
    """Temps à chaud, attente imposée par l'édition gratuite déduite."""
    return row["chaud_ms"] - row["attente_ms"]


def verdict(name, row, reference):
    """`identique`, `proche` ou `différent`, avec l'écart le plus grand et sa cause."""
    ours, theirs = np.array(reference["final"]), np.array(row["final"])
    if name == "hftbacktest" or ours.shape != theirs.shape:
        return "différent", DIFFERENT.get(name, "")
    gap = np.abs(theirs / ours - 1).max()
    if gap <= SAME:
        return "identique", ""
    if gap <= CLOSE:
        return "proche", f"écart {number(gap * 100, 2)} % : {CAUSES.get(name, 'non expliqué')}"
    return "différent", DIFFERENT.get(name, f"écart {number(gap * 100, 0)} %, non expliqué")


def ranking(results, case):
    rows = [(name, r[case]) for name, r in results.items() if case in r]
    return sorted(rows, key=lambda pair: net(pair[1]) if "chaud_ms" in pair[1] else 1e12)


def table(results, case):
    reference = results["noxa"][case]
    lines = ["| Moteur | À chaud | Noxa plus rapide de | Ordres | Résultat |",
             "|---|---:|---:|---:|---|"]  # fmt: skip
    for name, row in ranking(results, case):
        if "échec" in row:
            lines.append(f"| {name} | — | — | — | {row['échec']} |")
            continue
        same, why = verdict(name, row, reference)
        speed = "" if name == "noxa" else factor(net(row) / net(reference))
        if same == "différent":
            speed = "non comparable"
        orders = "—" if row["ordres"] is None else number(row["ordres"], 0)
        label = "référence" if name == "noxa" else same + (f", {why}" if why else "")
        shown = f"**{name}**" if name == "noxa" else NAMES.get(name, name)
        lines.append(f"| {shown} | {duration(net(row))} | {speed} | {orders} | {label} |")
    return "\n".join(lines)


def scaling(results):
    cases = [c for c in ("panel_2000", "panel_24000", "panel_80000", "panel_240000")
             if c in results["noxa"]]  # fmt: skip
    heads = [f"{number(int(c.split('_')[1]), 0)} barres" for c in cases]
    lines = [f"| Moteur | {' | '.join(heads)} |", "|---|" + "---:|" * len(cases)]
    for name, _ in ranking(results, "panel_24000"):
        if name == ONE_CORE:
            continue
        cells = []
        for case in cases:
            row = results[name].get(case, {})
            cells.append(duration(net(row)) if "chaud_ms" in row else "trop lent")
        lines.append(f"| {NAMES.get(name, name)} | {' | '.join(cells)} |")
    return "\n".join(lines)


def sweeps(results):
    lines = ["| Moteur | 12 combinaisons | 48 | 192 |", "|---|---:|---:|---:|"]
    for name, _ in ranking(results, "balayage_192"):
        rows = results[name]
        wait = rows.get("balayage_1", {}).get("chaud_ms", 0.0)
        cells = []
        for n in (12, 48, 192):
            row = rows.get(f"balayage_{n}", {})
            cells.append(duration(max(net(row) - wait, 0)) if "chaud_ms" in row else "—")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def cold(results):
    """Processus neuf : imports, préparation et trois mesures ; seul le premier run est isolé."""
    lines = ["| Moteur | Préparation des données | Premier run | Mémoire maximale |",
             "|---|---:|---:|---:|"]  # fmt: skip
    rows = [
        (n, r["panel_24000"]) for n, r in results.items() if "froid_ms" in r.get("panel_24000", {})
    ]
    for name, row in sorted(rows, key=lambda pair: pair[1]["froid_ms"] - pair[1]["attente_ms"]):
        first = row["froid_ms"] - row["attente_ms"]
        lines.append(f"| {NAMES.get(name, name)} | {duration(row['préparation_ms'])} | {duration(first)} |"
                     f" {number(row['mémoire_mo'], 0)} Mo |")  # fmt: skip
    return "\n".join(lines)


def chart(results):
    rows = [(n, net(r)) for n, r in ranking(results, "panel_24000")
            if "chaud_ms" in r and verdict(n, r, results["noxa"]["panel_24000"])[0] != "différent"]  # fmt: skip
    ink, muted, rule, accent, neutral = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#8f8e88"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.7), dpi=180, facecolor="white")
    for y, (name, ms) in enumerate(rows):
        color = accent if name.startswith("noxa") else neutral
        ax.plot(ms, y, "o", color=color, markersize=9, zorder=3)
        ax.annotate(duration(ms), (ms, y), xytext=(9, 0), textcoords="offset points", va="center",
                    color=ink, fontweight="bold" if name == "noxa" else "normal")  # fmt: skip
    ax.set_yticks(range(len(rows)), [NAMES.get(name, name) for name, _ in rows], color=ink)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xscale("log")
    ax.set_xlim(rows[0][1] / 1.6, rows[-1][1] * 4)
    ticks = [10.0**k for k in range(-1, 7) if rows[0][1] / 1.6 <= 10.0**k <= rows[-1][1] * 4]
    ax.set_xticks(
        ticks, [duration(t).replace(",00", "").replace(",0", "") for t in ticks], color=muted
    )
    ax.minorticks_off()
    ax.grid(axis="x", color=rule, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Temps d'une simulation : 36 actifs × 24 000 barres", loc="left", color=ink,
                 fontweight="bold", pad=22)  # fmt: skip
    ax.text(0, 1.02, "Mêmes signaux, mêmes ordres. Échelle logarithmique : chaque graduation vaut ×10.",
            transform=ax.transAxes, color=muted, fontsize=9, va="bottom")  # fmt: skip
    fig.tight_layout()
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, facecolor="white")


def main():
    files = [json.loads(p.read_text()) for p in sorted((HERE / "results").glob("*.json"))]
    files = [f for f in files if "moteur" in f]
    results = {f["moteur"]: f["résultats"] for f in files}
    count = len(results) - 1
    box = next(f["machine"] for f in files if f["moteur"] == "noxa")
    dates = sorted({f["machine"]["date"] for f in files})
    versions = {
        name: next(r["version"] for r in rows.values() if "version" in r)
        for name, rows in results.items()
    }
    if "panel_24000_un_cœur" in results["noxa"]:
        results[ONE_CORE] = {"panel_24000": results["noxa"]["panel_24000_un_cœur"]}
    chart(results)
    parts = [
        "# Benchmarks\n",
        "<!-- Fichier généré par make_report.py : ne pas le modifier à la main. -->\n",
        (
            f"Noxa face à {count} moteurs existants, sur les mêmes données et les mêmes"
            f" signaux. Mesuré le {' et le '.join(dates)} sur {box['processeur']},"
            f" {box['cœurs']} cœurs, {box['système']}.\n"
        ),
        "![Temps par moteur](../docs/img/benchmark_moteurs.png)\n",
        "## Méthode\n",
        (HERE / "METHODE.md").read_text().strip() + "\n",
    ]
    for case, title, text in TABLES:
        if case in results["noxa"]:
            parts += [f"## {title}\n", text + "\n", table(results, case) + "\n"]
    parts += [
        "## Selon la longueur de l'historique\n",
        "36 actifs, signaux longs. « Trop lent » : plus de cinq minutes pour l'épreuve, qui compte au moins quatre passages.\n",
        scaling(results) + "\n",
        "## Balayage de paramètres\n",
        (
            "36 actifs × 24 000 barres, calcul de l'indicateur compris. Noxa, vectorbt et raptorbt"
            " donnent les mêmes rendements. manifoldbt tient un compte commun aux 36 actifs, et son"
            " temps est donné sans l'attente d'environ cinq secondes de l'édition gratuite, qui refuse par ailleurs de répéter 192 combinaisons (256 par session).\n"
        ),
        sweeps(results) + "\n",
        "## Premier run et mémoire\n",
        (
            "36 actifs × 24 000 barres, processus neuf, imports non compris. Les noyaux de Noxa sont"
            " déjà dans le cache de numba ; sinon, il faut quelques secondes de compilation.\n"
        ),
        cold(results) + "\n",
        "## Versions\n",
        "\n".join(f"- {NAMES.get(name, name)} {version}" for name, version in versions.items())
        + "\n",
    ]
    (HERE / "README.md").write_text("\n".join(parts))

    readme = ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- benchmarks:début -->", "<!-- benchmarks:fin -->"
    summary = (
        f"\n![Temps par moteur](docs/img/benchmark_moteurs.png)\n\n"
        f"36 actifs × 24 000 barres horaires, mêmes signaux pour tous ({box['processeur']},"
        f" {box['cœurs']} cœurs) :\n\n{table(results, 'panel_24000')}\n"
        "\nCes épreuves sont les nôtres. Dans [le banc d'essai conçu par manifoldbt]"
        "(benchmarks/manifoldbt_suite/README.md), indicateurs compris, c'est lui qui devance Noxa sur"
        " plusieurs épreuves.\n"
    )
    head, rest = text.split(start)
    readme.write_text(head + start + summary + end + rest.split(end)[1])


if __name__ == "__main__":
    main()
