"""Trace le graphique du README à partir des mesures de `benchmarks/results/`.

    uv run --locked --group research python benchmarks/make_readme_chart.py benchmarks/results docs/img/benchmark_echelle.png

Un run complet (indicateurs, simulation, métriques) selon la longueur du panel, pour
backtest_lib, manifoldbt et vectorbt. Tout point vient des deux fichiers JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Mêmes couleurs par moteur que le rapport PDF (`make_report.py`).
LIB, VBT, MBT = "#257de0", "#f47230", "#00b894"
INK, MUTED, RULE, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
SYMBOLS = 36


def duration(ms: float) -> str:
    return f"{ms / 1000:g} s".replace(".", ",") if ms >= 1000 else f"{ms:g} ms".replace(".", ",")


def bars(n: float) -> str:
    return f"{n / 1000:g} k".replace(".", ",")


def build(results: Path, out: Path) -> None:
    native = json.loads((results / "native.json").read_text())
    mbt = json.loads((results / "manifoldbt.json").read_text())
    rows = sorted(
        (r for r in native["échelle"] if r["symboles"] == SYMBOLS), key=lambda r: r["barres"]
    )
    other = {r["barres"]: r["chaud_ms"] for r in mbt["échelle"] if r["symboles"] == SYMBOLS}
    x = [r["barres"] for r in rows]
    series = [
        ("vectorbt", VBT, [r["vectorbt"]["chaud_ms"] for r in rows]),
        ("manifoldbt", MBT, [other[n] for n in x]),
        ("backtest_lib", LIB, [r["backtest_lib"]["chaud_ms"] for r in rows]),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200, facecolor=SURFACE)
    fig.subplots_adjust(left=0.085, right=0.80, top=0.80, bottom=0.13)
    for name, color, y in series:
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2,
            marker="o",
            markersize=6.5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            clip_on=False,
            zorder=3,
        )
        weight = "bold" if name == "backtest_lib" else "normal"
        ax.annotate(
            f"{name}  {duration(round(y[-1], -2 if y[-1] >= 1000 else 0 if y[-1] >= 100 else 1))}",
            (x[-1], y[-1]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontweight=weight,
            fontsize=10,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([bars(n) for n in x])
    ticks = [1, 10, 100, 1000]
    ax.set_yticks(ticks)
    ax.set_yticklabels([duration(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(1, 3000)
    ax.set_xlim(x[0] / 1.15, x[-1] * 1.15)
    ax.grid(axis="y", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    ax.set_xlabel("Barres par symbole (36 symboles)", color=MUTED, labelpad=6)

    machine = native["machine"]
    fig.text(
        0.085,
        0.935,
        "Un run complet selon la longueur du panel",
        color=INK,
        fontsize=13,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.085,
        0.865,
        f"Indicateurs, simulation et métriques, à chaud. Échelles logarithmiques. "
        f"{machine['processeur']}, {machine['cœurs']} cœurs.",
        color=MUTED,
        fontsize=9.5,
        va="center",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(out, {name: [round(v, 1) for v in y] for name, _, y in series})


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
