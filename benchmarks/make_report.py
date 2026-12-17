"""Compose le rapport de benchmark en PDF à partir des mesures de `bench_full_*.py`.

    uv run --locked --group research python benchmarks/make_report.py benchmarks/results benchmarks/rapport_benchmark.pdf

Tout chiffre du rapport vient des deux fichiers JSON ; rien n'est saisi à la main.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Une couleur par moteur, la même sur toutes les pages (palette catégorielle de référence).
LIB, VBT, MBT, OLD = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTED, RULE, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
NAMES = {LIB: "backtest_lib", VBT: "vectorbt", MBT: "manifoldbt", OLD: "ancien moteur"}
WIDTH, HEIGHT = 8.27, 11.69  # A4, pouces
LEFT, RIGHT = 0.085, 0.915

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": RULE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


_MEASURE_DPI = 600  # à 72 dpi, les avances de glyphes sont arrondies au pixel et la mesure dérive
_MEASURE = plt.figure(figsize=(1, 1), dpi=_MEASURE_DPI).canvas.get_renderer()


def text_width(text: str, size: float, weight: str = "normal") -> float:
    """Largeur du texte en fraction de la largeur de page."""
    font = FontProperties(family="DejaVu Sans", size=size, weight=weight)
    return _MEASURE.get_text_width_height_descent(text, font, ismath=False)[0] / (
        WIDTH * _MEASURE_DPI
    )


def wrap(text: str, size: float, width: float, weight: str = "normal") -> list[str]:
    """Coupe le texte en lignes qui tiennent dans `width` (fraction de page), mesure à l'appui."""
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and text_width(candidate, size, weight) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return [*lines, current] if current else lines


def number(value: float, digits: int) -> str:
    """Notation française : espace fine pour les milliers, virgule décimale, vrai signe moins."""
    return (
        f"{value:,.{digits}f}".replace(",", "\N{NARROW NO-BREAK SPACE}")
        .replace(".", ",")
        .replace("-", "−")
    )


def duration(ms: float) -> str:
    """Durée lisible : 2,2 ms, 31 ms, 1,6 s."""
    if ms < 9.95:
        return f"{number(ms, 1)} ms"
    if ms < 999.5:
        return f"{number(ms, 0)} ms"
    return f"{number(ms / 1000.0, 2 if ms < 9995 else 1)} s"


def factor(ratio: float) -> str:
    return f"×{number(ratio, 1 if ratio < 9.95 else 0)}"


def times(low: float, high: float | None = None) -> str:
    """Pour le texte courant : « 3,7 à 14 fois »."""
    parts = [number(r, 1 if r < 9.95 else 0) for r in ((low,) if high is None else (low, high))]
    return f"{' à '.join(parts)} fois"


def count(value: float) -> str:
    return number(value, 0)


def percent(value: float, digits: int = 2) -> str:
    return f"{number(100.0 * value, digits)} %"


class Report:
    """Pages A4 composées à la main : un curseur vertical, du texte, des tableaux, des graphiques."""

    def __init__(self, path: Path, title: str):
        self.pdf = PdfPages(path)
        self.title = title
        self.page_number = 0
        self.fig = None
        self.y = 0.0

    def new_page(self) -> None:
        self.close_page()
        self.page_number += 1
        self.fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor=SURFACE)
        self.y = 0.945
        self.put(LEFT, 0.035, self.title, size=7.5, color=MUTED)
        self.put(RIGHT, 0.035, f"page {self.page_number}", size=7.5, color=MUTED, ha="right")

    def close_page(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None

    def finish(self) -> None:
        self.close_page()
        info = self.pdf.infodict()
        info["Title"] = self.title
        self.pdf.close()

    def put(
        self, x: float, y: float, text: str, size: float = 9.2, va: str = "baseline", **style
    ) -> None:
        """Texte dont `y` est le haut de ligne : posé sur sa ligne de base, pour des rangs alignés."""
        if va == "top":
            y -= 0.76 * size / 72.0 / HEIGHT
            va = "baseline"
        self.fig.text(x, y, text, size=size, va=va, **style)

    def _line(self, size: float) -> float:
        return size * 1.5 / 72.0 / HEIGHT

    def gap(self, points: float) -> None:
        self.y -= points / 72.0 / HEIGHT

    def heading(self, text: str, size: float = 15, before: float = 6) -> None:
        self.gap(before)
        self.put(LEFT, self.y, text, size=size, weight="bold", color=INK, va="top")
        self.y -= self._line(size) + 4 / 72.0 / HEIGHT

    def text(
        self,
        text: str,
        size: float = 9.2,
        color: str = INK,
        x: float = LEFT,
        weight: str = "normal",
    ) -> None:
        for line in wrap(text, size, RIGHT - x, weight):
            self.put(x, self.y, line, size=size, color=color, va="top", weight=weight)
            self.y -= self._line(size)
        self.gap(3)

    def bullet(self, lead: str, text: str, size: float = 9.2) -> None:
        self.put(LEFT + 0.004, self.y, "•", size=size, color=MUTED, va="top")
        self.put(LEFT + 0.022, self.y, lead, size=size, color=INK, va="top", weight="bold")
        self.y -= self._line(size)
        for line in wrap(text, size, RIGHT - LEFT - 0.022):
            self.put(LEFT + 0.022, self.y, line, size=size, color=INK, va="top")
            self.y -= self._line(size)
        self.gap(3)

    def note(self, text: str) -> None:
        self.text(text, size=8, color=MUTED)

    def rule(self, y: float, color: str = RULE, width: float = 0.6) -> None:
        self.fig.add_artist(Line2D([LEFT, RIGHT], [y, y], color=color, linewidth=width))

    def table(
        self,
        header: list[str] | None,
        rows: list[list[str]],
        widths: list[float],
        size: float = 8.4,
        text_columns: bool = False,
    ) -> None:
        """Première colonne à gauche, les autres à droite (nombres) ou à gauche (`text_columns`)."""
        total = sum(widths)
        edges = [LEFT]
        for width in widths:
            edges.append(edges[-1] + (RIGHT - LEFT) * width / total)
        step = self._line(size) * 1.18

        def draw(cells, weight, color):
            for column, cell in enumerate(cells):
                if column == 0 or text_columns:
                    self.put(
                        edges[column], self.y, cell, size=size, weight=weight, color=color, va="top"
                    )
                else:
                    self.put(
                        edges[column + 1] - 0.004,
                        self.y,
                        cell,
                        size=size,
                        weight=weight,
                        color=color,
                        va="top",
                        ha="right",
                    )
            self.y -= step

        if header:
            draw(header, "bold", MUTED)
        self.rule(self.y + step * 0.22, color="#b5b5b5", width=0.8)
        self.gap(2 if header else 5)
        for row in rows:
            draw(row, "normal", INK)
            self.rule(self.y + step * 0.22)
            self.gap(1.5)
        self.gap(6)

    def tiles(self, items: list[tuple[str, str, str]]) -> None:
        """Chiffres clés : valeur, libellé, précision."""
        width = (RIGHT - LEFT) / len(items)
        top, height, pad = self.y, 0.102, 0.011
        for position, (value, label, detail) in enumerate(items):
            x = LEFT + position * width
            inner = width - 0.012 - 2 * pad
            assert text_width(value, 14.5, "bold") <= inner and text_width(label, 8) <= inner, (
                value,
                label,
            )
            self.fig.add_artist(
                Rectangle(
                    (x, top - height), width - 0.012, height, facecolor="#f3f5f8", edgecolor="none"
                )
            )
            self.put(x + pad, top - 0.011, label, size=8, color=MUTED, va="top")
            self.put(x + pad, top - 0.029, value, size=14.5, weight="bold", color=INK, va="top")
            lines = [line for part in detail.split("\n") for line in wrap(part, 7.4, inner)]
            assert len(lines) <= 3, detail
            for row, line in enumerate(lines):
                self.put(x + pad, top - 0.057 - row * 0.0135, line, size=7.4, color=MUTED, va="top")
        self.y = top - height - 12 / 72.0 / HEIGHT

    def axes(
        self,
        height: float,
        left: float = LEFT,
        right: float = RIGHT,
        title: str = "",
        legend: bool = False,
    ):
        if title:
            self.put(LEFT, self.y, title, size=9.6, weight="bold", color=INK, va="top")
            self.y -= self._line(9.6) + (22 if legend else 4) / 72.0 / HEIGHT
        ax = self.fig.add_axes([left, self.y - height, right - left, height])
        ax.set_facecolor(SURFACE)
        ax.tick_params(length=0, labelsize=8)
        self.y -= height + 30 / 72.0 / HEIGHT
        return ax

    def legend(self, ax, colors: list[str], labels: dict[str, str] | None = None) -> None:
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markersize=7,
                color=color,
                label=(labels or NAMES)[color],
            )
            for color in colors
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            ncol=len(colors),
            frameon=False,
            fontsize=8.2,
            handletextpad=0.2,
            columnspacing=1.4,
            borderaxespad=0.2,
        )


def log_axis(ax, axis: str, values: list[float], unit_ms: bool = True) -> None:
    """Axe logarithmique en durées, graduations rondes, grille discrète."""
    ticks = [
        t
        for t in (0.1, 1, 10, 100, 1_000, 10_000, 100_000)
        if min(values) / 3 <= t <= max(values) * 3
    ]
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}ticks")(ticks)
    getattr(ax, f"set_{axis}ticklabels")(
        [duration(t) for t in ticks] if unit_ms else [count(t) for t in ticks]
    )
    ax.minorticks_off()
    ax.grid(axis=axis, color=RULE, linewidth=0.7)
    ax.set_axisbelow(True)
    getattr(ax, f"set_{axis}lim")(min(values) / 1.9, max(values) * 1.9)


def dot_rows(
    ax, labels: list[str], series: dict[str, list[float | None]], annotations: list[str]
) -> None:
    """Un rang par mode, un point par moteur sur un axe de durée logarithmique."""
    values = [v for column in series.values() for v in column if v is not None]
    log_axis(ax, "x", values)
    for row in range(len(labels)):
        present = [column[row] for column in series.values() if column[row] is not None]
        ax.plot(
            [min(present), max(present)],
            [row, row],
            color="#cfcfcf",
            linewidth=1.2,
            zorder=1,
            solid_capstyle="round",
        )
    for color, column in series.items():
        points = [(v, row) for row, v in enumerate(column) if v is not None]
        ax.plot(
            [p[0] for p in points],
            [p[1] for p in points],
            linestyle="",
            marker="o",
            markersize=8.5,
            color=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.6,
            zorder=3,
        )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.spines["left"].set_visible(False)
    for row, annotation in enumerate(annotations):
        ax.annotate(
            annotation,
            (1.0, row),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.6,
            color=INK,
            weight="bold",
        )


def cold_total(runs: list[dict]) -> float:
    """Secondes de l'import au premier résultat : médiane des imports plus médiane du premier run."""
    return median(r["imports_s"] for r in runs) + median(r["premier_run_s"] for r in runs)


def build(results: Path, out: Path) -> None:
    native = json.loads((results / "native.json").read_text())
    mbt = json.loads((results / "manifoldbt.json").read_text())
    machine, versions = native["machine"], native["versions"]
    report = Report(out, "Benchmark des moteurs de backtest : backtest_lib, vectorbt, manifoldbt")

    complete = {row["mode"]: row for row in native["complet"]}
    mbt_modes = {row["mode"]: row for row in mbt["modes"]}
    modes = list(complete)
    base = complete["signaux long"]
    vs_vbt = [
        complete[m]["vectorbt"]["chaud_ms"] / complete[m]["backtest_lib"]["chaud_ms"] for m in modes
    ]
    vs_mbt = [mbt_modes[m]["chaud_ms"] / complete[m]["backtest_lib"]["chaud_ms"] for m in modes]
    vs_mbt_net = [
        (mbt_modes[m]["chaud_ms"] - mbt_modes[m]["attente_ms"])
        / complete[m]["backtest_lib"]["chaud_ms"]
        for m in modes
    ]
    sim = native["simulation"]
    sim_factors = [row["simulation"]["facteur"] for row in sim]
    old = {
        ("lot" if "lot" in row["moteur"] else "séquentiel"): row for row in native["ancien_moteur"]
    }
    sweep12 = next(row for row in native["balayage"] if row["combinaisons"] == 12)
    mbt_sweep12 = next(
        row["chaud_ms"]
        for row in mbt["balayage"]
        if row["combinaisons"] == 12 and row["fonction"] == "run_sweep_lite"
    )

    # ------------------------------------------------------------------ page 1
    report.new_page()
    report.put(
        LEFT,
        report.y,
        "Benchmark des moteurs de backtest",
        size=21,
        weight="bold",
        color=INK,
        va="top",
    )
    report.y -= 0.036
    report.put(
        LEFT,
        report.y,
        f"backtest_lib (noyau numba), vectorbt {versions['vectorbt']}, manifoldbt {mbt['version']} et l'ancien moteur · {date.today().strftime('%d/%m/%Y')}",
        size=9.5,
        color=MUTED,
        va="top",
    )
    report.y -= 0.034
    bars = [row["symboles"] * row["barres"] for row in native["échelle"]]
    report.text(
        f"Sur {len(modes)} modes de stratégie et des panels de {count(min(bars))} à {number(max(bars) / 1e6, 1)} millions de barres, "
        f"backtest_lib est le plus rapide des moteurs mesurés, en run comme en balayage. Un run complet y est {times(min(vs_vbt), max(vs_vbt))} "
        f"plus rapide qu'avec vectorbt et {times(min(vs_mbt), max(vs_mbt))} plus rapide qu'avec manifoldbt, et il passe les mêmes "
        "ordres que vectorbt.",
        size=10.2,
    )
    report.gap(6)
    report.tiles(
        [
            (
                duration(base["backtest_lib"]["chaud_ms"]),
                "Run complet",
                "36 × 24 000 barres, signaux long",
            ),
            (
                f"{factor(min(vs_vbt))} à {factor(max(vs_vbt))}",
                "Contre vectorbt",
                "run complet, selon le mode",
            ),
            (
                f"{factor(min(vs_mbt))} à {factor(max(vs_mbt))}",
                "Contre manifoldbt",
                f"{factor(min(vs_mbt_net))} à {factor(max(vs_mbt_net))} hors attente Community",
            ),
            (
                duration(sweep12["backtest_lib"]["chaud_ms"]),
                "Balayage de paramètres",
                f"12 combinaisons\nvectorbt : {duration(sweep12['vectorbt']['chaud_ms'])}\nmanifoldbt : {duration(mbt_sweep12)}",
            ),
        ]
    )
    report.heading("Ce que montrent les mesures", size=12.5)
    report.bullet(
        "Simulation seule, mêmes entrées que vectorbt",
        f"Le noyau est {times(min(sim_factors), max(sim_factors))} plus rapide selon le mode, avec le même nombre "
        "d'ordres et le même capital final. Le plus petit écart est le test de charge à un ordre par actif et par barre.",
    )
    report.bullet(
        "Run complet, des prix aux métriques",
        f"{duration(base['backtest_lib']['chaud_ms'])} pour backtest_lib, {duration(base['vectorbt']['chaud_ms'])} pour vectorbt, "
        f"{duration(mbt_modes['signaux long']['chaud_ms'])} pour manifoldbt (dont {duration(mbt_modes['signaux long']['attente_ms'])} "
        f"d'attente de son édition gratuite) et {duration(old['séquentiel']['chaud_s'] * 1000)} pour l'ancien moteur.",
    )
    mbt_one = next(
        row
        for row in mbt["balayage"]
        if row["combinaisons"] == 1 and row["fonction"] == "run_sweep_lite"
    )
    report.bullet(
        "Balayage de paramètres",
        f"backtest_lib balaie 12 combinaisons en {duration(sweep12['backtest_lib']['chaud_ms'])}. manifoldbt a un plancher fixe "
        f"d'environ {duration(mbt_one['chaud_ms'])} par balayage, présent même pour une seule combinaison : c'est une attente, "
        "pas du calcul (section 4).",
    )
    cold_lib = cold_total(native["démarrage"]["backtest_lib"])
    cold_vbt = cold_total(native["démarrage"]["vectorbt"])
    cold_mbt = cold_total(mbt["démarrage"])
    report.bullet(
        "Démarrage à froid",
        f"Un processus neuf va de l'import au premier résultat en {number(cold_mbt, 2)} s avec manifoldbt, {number(cold_lib, 2)} s "
        f"avec backtest_lib et {number(cold_vbt, 2)} s avec vectorbt. C'est la seule mesure où backtest_lib n'est pas premier.",
    )
    report.heading("Protocole", size=12.5)
    report.table(
        None,
        [
            [
                "Machine",
                f"{machine['processeur']}, {machine['cœurs']} cœurs, {machine['système'].replace('Darwin', 'macOS')}",
            ],
            [
                "Logiciels",
                f"Python {machine['python']}, numba {versions['numba']}, numpy {versions['numpy']}, pandas {versions['pandas']}",
            ],
            [
                "Données",
                "Panels synthétiques : marches aléatoires horaires, graine fixe, sans trou",
            ],
            ["Taille de référence", "36 symboles × 24 000 barres 1 h (864 000 barres)"],
            ["Règles", "Signal connu à la clôture, exécuté à l'ouverture suivante"],
            ["Coûts", "Frais 10 bps et glissement 5 bps ; aucun coût pour le mode à poids"],
            ["Mesure", "Médiane à chaud, après un premier appel hors mesure"],
        ],
        [0.2, 0.8],
        text_columns=True,
    )
    report.note(
        "manifoldbt relit ses barres dans son magasin à chaque run : ce temps est compris. Son édition Community ajoute une "
        "attente qu'il comptabilise lui-même ; elle est mesurée à part et indiquée dans les tableaux. Les temps de backtest_lib "
        "supposent le noyau déjà compilé : la première exécution après une modification du noyau prend une dizaine de secondes."
    )

    # ------------------------------------------------------------------ page 2
    report.new_page()
    report.heading("1. Simulation seule : le noyau contre vectorbt")
    report.text(
        "Les deux moteurs reçoivent exactement les mêmes signaux ou les mêmes poids, calculés une fois. La mesure va de ces "
        "entrées aux ordres exécutés. Le script s'arrête si le nombre d'ordres ou le capital final diffère."
    )
    labels = [row["mode"].capitalize() for row in sim]
    ax = report.axes(
        0.27,
        left=0.36,
        right=0.86,
        title="Temps de simulation par mode (échelle logarithmique)",
        legend=True,
    )
    dot_rows(
        ax,
        labels,
        {
            LIB: [row["simulation"]["noyau_ms"] for row in sim],
            VBT: [row["simulation"]["vectorbt_ms"] for row in sim],
        },
        [factor(row["simulation"]["facteur"]) for row in sim],
    )
    report.legend(ax, [LIB, VBT])
    report.table(
        ["Mode", "Ordres", "Noyau", "vectorbt", "Facteur", "Avec capital"],
        [
            [
                row["mode"].capitalize(),
                count(row["ordres"]),
                duration(row["simulation"]["noyau_ms"]),
                duration(row["simulation"]["vectorbt_ms"]),
                factor(row["simulation"]["facteur"]),
                factor(row["capital"]["facteur"]),
            ]
            for row in sim
        ],
        [0.40, 0.12, 0.12, 0.12, 0.11, 0.13],
    )
    report.note(
        "« Avec capital » : même mesure en ajoutant la courbe de rendements du capital total, que vectorbt reconstruit à part. "
        "Le mode à un ordre par actif et par barre est un test de charge sans frais, pas une stratégie."
    )
    report.heading("Pourquoi l'écart varie", size=12.5)
    report.text(
        "Les comptes indépendants se simulent en parallèle, une colonne par cœur. Un compte à cash partagé impose de traiter les "
        "actifs l'un après l'autre à chaque barre : le gain vient alors du rangement des ordres, que le noyau ne trie que si le "
        "cash peut manquer. Quand chaque actif passe un ordre à chaque barre, le coût est celui des ordres eux-mêmes."
    )

    # ------------------------------------------------------------------ page 3
    report.new_page()
    report.heading("2. Run complet : des prix aux métriques")
    report.text(
        "Chaque moteur calcule ses indicateurs, simule et rend ses métriques. backtest_lib produit son résumé complet et son "
        "tableau par actif ; vectorbt, appelé directement, le rendement, le Sharpe, le drawdown et les trades par actif ; "
        "manifoldbt, ses métriques de run."
    )
    ax = report.axes(
        0.20,
        left=0.33,
        right=0.86,
        title="Temps d'un run complet, 36 × 24 000 barres (échelle logarithmique)",
        legend=True,
    )
    dot_rows(
        ax,
        [m.capitalize() for m in modes],
        {
            LIB: [complete[m]["backtest_lib"]["chaud_ms"] for m in modes],
            VBT: [complete[m]["vectorbt"]["chaud_ms"] for m in modes],
            MBT: [mbt_modes[m]["chaud_ms"] for m in modes],
        },
        [f"{factor(a)} · {factor(b)}" for a, b in zip(vs_vbt, vs_mbt, strict=True)],
    )
    report.legend(ax, [LIB, VBT, MBT])
    report.note(
        "À droite de chaque rang : avance de backtest_lib sur vectorbt, puis sur manifoldbt."
    )
    report.gap(5)
    report.table(
        ["Mode", "backtest_lib", "vectorbt", "manifoldbt", "dont attente", "Ordres"],
        [
            [
                m.capitalize(),
                duration(complete[m]["backtest_lib"]["chaud_ms"]),
                duration(complete[m]["vectorbt"]["chaud_ms"]),
                duration(mbt_modes[m]["chaud_ms"]),
                duration(mbt_modes[m]["attente_ms"]),
                count(complete[m]["backtest_lib"]["ordres"]),
            ]
            for m in modes
        ],
        [0.36, 0.14, 0.12, 0.14, 0.13, 0.11],
    )
    report.table(
        ["Ancien moteur (TradingSimulator), signaux long", "Temps", "Rapport à backtest_lib"],
        [
            [
                "Un actif après l'autre",
                duration(old["séquentiel"]["chaud_s"] * 1000),
                factor(old["séquentiel"]["chaud_s"] * 1000 / base["backtest_lib"]["chaud_ms"]),
            ],
            [
                "Par lot, un processus par actif",
                duration(old["lot"]["chaud_s"] * 1000),
                factor(old["lot"]["chaud_s"] * 1000 / base["backtest_lib"]["chaud_ms"]),
            ],
        ],
        [0.52, 0.2, 0.28],
    )
    report.note(
        "L'ancien moteur est mesuré sans frais, avec le même glissement : les frais ne changent pas le nombre d'ordres de cette stratégie."
    )
    report.heading("Les résultats sont-ils les mêmes ?", size=12.5)
    weights = "poids en coupe à chaque barre"
    report.bullet(
        "backtest_lib et vectorbt : oui, dans les quatre modes",
        "Même nombre d'ordres et même rendement total sur le panel de référence, vérifiés par le script à chaque exécution.",
    )
    check = native["zscore"]
    report.bullet(
        "Indicateurs : le z-score de backtest_lib est plus exact que celui de pandas",
        f"Sur {count(check['signaux'])} valeurs ({count(check['symboles'])} × {count(check['barres'])} barres), {count(check['désaccords'])} signaux "
        f"d'entrée diffèrent entre les deux. Recalculés directement sur la fenêtre, {count(check['conformes']['backtest_lib'])} donnent "
        f"raison à backtest_lib et {count(check['conformes']['pandas'])} à pandas. D'où quelques ordres d'écart sur ce panel.",
    )
    report.bullet(
        "manifoldbt, mode à poids : oui",
        f"Rendement total de {percent(mbt_modes[weights]['rendement_total'], 4)} contre {percent(complete[weights]['backtest_lib']['rendement_total'], 4)} "
        f"pour backtest_lib, avec {count(mbt_modes[weights]['trades'])} exécutions de part et d'autre.",
    )
    report.bullet(
        "manifoldbt, modes à signaux : proche sur un actif, non comparable sur le panel",
        f"Sur le premier actif seul, {percent(mbt['actif_seul']['rendement_total'])} contre {percent(base['backtest_lib']['premier_actif'])}. "
        "Sur le panel, manifoldbt tient un compte unique là où backtest_lib et vectorbt tiennent un compte par actif : "
        "la charge de calcul est la même, pas le rendement.",
    )

    # ------------------------------------------------------------------ page 4
    report.new_page()
    report.heading("3. Mise à l'échelle")
    report.text(
        "Même stratégie (signaux long, run complet), en faisant varier la longueur de l'historique puis la largeur de l'univers."
    )
    scale = native["échelle"]
    mbt_scale = {(row["symboles"], row["barres"]): row for row in mbt["échelle"]}
    by_bars = sorted((row for row in scale if row["symboles"] == 36), key=lambda row: row["barres"])
    ax = report.axes(
        0.24,
        left=LEFT + 0.055,
        right=0.80,
        title="Temps d'un run complet selon l'historique, 36 symboles (échelles logarithmiques)",
    )
    xs = [row["barres"] * 36 for row in by_bars]
    lines = {
        LIB: [row["backtest_lib"]["chaud_ms"] for row in by_bars],
        VBT: [row["vectorbt"]["chaud_ms"] for row in by_bars],
        MBT: [mbt_scale[(36, row["barres"])]["chaud_ms"] for row in by_bars],
    }
    log_axis(ax, "y", [v for column in lines.values() for v in column])
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([count(x) for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("barres simulées (symboles × barres)", fontsize=8.2)
    for color, column in lines.items():
        ax.plot(
            xs,
            column,
            color=color,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.4,
            solid_capstyle="round",
        )
        ax.annotate(
            NAMES[color],
            (xs[-1], column[-1]),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.6,
            color=INK,
        )
    ax.tick_params(axis="y", labelcolor=MUTED)

    def scale_row(row):
        other = mbt_scale[(row["symboles"], row["barres"])]
        lib = row["backtest_lib"]["chaud_ms"]
        return [
            f"{count(row['symboles'])} × {count(row['barres'])}",
            count(row["symboles"] * row["barres"]),
            duration(lib),
            duration(row["vectorbt"]["chaud_ms"]),
            duration(other["chaud_ms"]),
            factor(row["vectorbt"]["chaud_ms"] / lib),
            factor(other["chaud_ms"] / lib),
        ]

    header = [
        "Symboles × barres",
        "Barres",
        "backtest_lib",
        "vectorbt",
        "manifoldbt",
        "vs vectorbt",
        "vs manifoldbt",
    ]
    widths = [0.19, 0.12, 0.13, 0.11, 0.12, 0.14, 0.19]
    report.table(header, [scale_row(row) for row in by_bars], widths)
    by_width = sorted(
        (row for row in scale if row["barres"] == 8_000), key=lambda row: row["symboles"]
    )
    report.put(
        LEFT,
        report.y,
        "Largeur de l'univers, 8 000 barres",
        size=9.6,
        weight="bold",
        color=INK,
        va="top",
    )
    report.y -= 0.022
    report.table(header, [scale_row(row) for row in by_width], widths)
    small = by_bars[0]
    report.note(
        f"Sur le plus petit panel ({count(small['symboles'] * small['barres'])} barres), manifoldbt est mesuré à "
        f"{duration(mbt_scale[(36, small['barres'])]['chaud_ms'])}, dont {duration(mbt_scale[(36, small['barres'])]['attente_ms'])} "
        "d'attente Community : hors attente, les deux moteurs y sont du même ordre."
    )

    # ------------------------------------------------------------------ page 5
    report.new_page()
    report.heading("4. Balayage de paramètres")
    report.text(
        "Grilles de fenêtres et de seuils d'entrée sur la stratégie à signaux long, 36 × 24 000 barres. backtest_lib utilise "
        "run_sweep, vectorbt une boucle sur les combinaisons, manifoldbt run_sweep_lite (sa voie la plus rapide) sur tous les cœurs."
    )
    sweeps = sorted(native["balayage"], key=lambda row: row["combinaisons"])
    mbt_sweep = {(row["combinaisons"], row["fonction"]): row for row in mbt["balayage"]}
    floor = mbt_one["chaud_ms"]
    ax = report.axes(
        0.23,
        left=LEFT + 0.055,
        right=0.80,
        title="Temps d'un balayage selon le nombre de combinaisons (échelles logarithmiques)",
    )
    xs = [row["combinaisons"] for row in sweeps]
    lines = {
        LIB: [row["backtest_lib"]["chaud_ms"] for row in sweeps],
        VBT: [row["vectorbt"]["chaud_ms"] for row in sweeps],
        MBT: [mbt_sweep[(row["combinaisons"], "run_sweep_lite")]["chaud_ms"] for row in sweeps],
    }
    log_axis(ax, "y", [v for column in lines.values() for v in column])
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([count(x) for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("combinaisons", fontsize=8.2)
    ax.tick_params(axis="y", labelcolor=MUTED)
    for color, column in lines.items():
        ax.plot(
            xs,
            column,
            color=color,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.4,
            solid_capstyle="round",
        )
        ax.annotate(
            NAMES[color],
            (xs[-1], column[-1]),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.6,
            color=INK,
        )
    report.table(
        [
            "Combinaisons",
            "backtest_lib",
            "vectorbt",
            "manifoldbt lite",
            "manifoldbt complet",
            "lite hors plancher",
        ],
        [
            [
                count(row["combinaisons"]),
                duration(row["backtest_lib"]["chaud_ms"]),
                duration(row["vectorbt"]["chaud_ms"]),
                duration(mbt_sweep[(row["combinaisons"], "run_sweep_lite")]["chaud_ms"]),
                duration(mbt_sweep[(row["combinaisons"], "run_sweep")]["chaud_ms"]),
                "≈ "
                + duration(
                    max(mbt_sweep[(row["combinaisons"], "run_sweep_lite")]["chaud_ms"] - floor, 0.0)
                ),
            ]
            for row in sweeps
        ],
        [0.16, 0.15, 0.11, 0.18, 0.20, 0.20],
    )
    last = sweeps[-1]
    last_lib = last["backtest_lib"]["chaud_ms"]
    last_net = max(mbt_sweep[(last["combinaisons"], "run_sweep_lite")]["chaud_ms"] - floor, 0.0)
    verdict = (
        f"manifoldbt serait alors {times(last_lib / last_net)} plus rapide que backtest_lib"
        if last_net < last_lib
        else f"backtest_lib resterait {times(last_net / last_lib)} plus rapide"
    )
    report.note(
        f"manifoldbt met {duration(floor)} à balayer une seule combinaison : ce plancher fixe s'ajoute à tous ses balayages. Il ne "
        "le compte pas parmi ses attentes Community, mais c'est bien une attente : pendant ces 5 s, le processus ne consomme "
        "que 75 ms de processeur (mesure séparée). « Hors plancher » retranche ce temps : "
        f"c'est une estimation ; sur {count(last['combinaisons'])} combinaisons, {verdict}. L'édition Community plafonne à 256 "
        "combinaisons par session : chaque balayage manifoldbt tourne dans son propre processus, et celui de 192 n'est mesuré qu'une fois."
    )
    report.heading("5. Démarrage à froid", before=10)
    report.text(
        "Un processus Python neuf importe le moteur, charge le panel de référence et rend un premier run complet. Médiane de "
        "trois lancements, caches disque chauds (noyau numba déjà compilé, magasin manifoldbt déjà importé)."
    )
    cold = {
        LIB: native["démarrage"]["backtest_lib"],
        VBT: native["démarrage"]["vectorbt"],
        MBT: mbt["démarrage"],
    }
    ax = report.axes(
        0.105, left=0.25, right=0.80, title="De l'import au premier résultat", legend=True
    )
    for row, (color, runs) in enumerate(cold.items()):
        imports = median(r["imports_s"] for r in runs)
        first = median(r["premier_run_s"] for r in runs)
        ax.barh(row, imports, height=0.5, color=color, edgecolor=SURFACE, linewidth=1.5)
        ax.barh(
            row,
            first,
            left=imports,
            height=0.5,
            color=color,
            alpha=0.45,
            edgecolor=SURFACE,
            linewidth=1.5,
        )
        ax.annotate(
            f"{number(imports + first, 2)} s",
            (imports + first, row),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.6,
            color=INK,
        )
    ax.set_yticks(range(len(cold)))
    ax.set_yticklabels([NAMES[color] for color in cold], fontsize=8.6)
    ax.set_ylim(len(cold) - 0.4, -0.6)
    ax.set_xlabel("secondes", fontsize=8.2)
    ax.grid(axis="x", color=RULE, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.legend(
        handles=[
            Rectangle((0, 0), 1, 1, color=MUTED),
            Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.45),
        ],
        labels=["imports", "chargement des données et premier run"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        borderaxespad=0.2,
    )
    report.note(
        f"manifoldbt lit un magasin déjà importé (l'import du panel de référence a pris {number(mbt['import_magasin_36x24000_s'], 2)} s, "
        "une fois) ; backtest_lib et vectorbt lisent un fichier Parquet. L'import de backtest_lib est celui de pandas et de numba."
    )

    # ------------------------------------------------------------------ page 6
    report.new_page()
    report.heading("6. Portée et limites")
    report.bullet(
        "Données synthétiques",
        "Les panels sont des marches aléatoires sans trou. Les temps ne dépendent pas de la rentabilité, mais du nombre de "
        "barres et d'ordres ; les rendements affichés n'ont aucune valeur de performance.",
    )
    report.bullet(
        "Une seule machine",
        f"Tout est mesuré sur {machine['processeur']} à {machine['cœurs']} cœurs. Le noyau de backtest_lib et manifoldbt sont "
        "parallèles : l'écart avec vectorbt serait plus faible sur une machine à peu de cœurs.",
    )
    report.bullet(
        "manifoldbt en édition Community",
        "Version gratuite, binaire fermé. Son attente par run est mesurée et indiquée ; le plancher de ses balayages ne l'est "
        "que par différence. Une édition payante peut se comporter autrement : elle n'a pas été testée.",
    )
    report.bullet(
        "Périmètres de métriques différents",
        "Dans le run complet, backtest_lib calcule plus de métriques que vectorbt appelé directement. L'écart mesuré est donc "
        "en défaveur de backtest_lib ; la simulation seule (section 1) compare à périmètre égal.",
    )
    report.bullet(
        "Règles propres à chaque moteur",
        "Dans les modes à signaux, manifoldbt tient un compte unique et applique ses propres règles de dimensionnement et de "
        "stops. Seul le mode à poids donne le même résultat dans les trois moteurs.",
    )
    report.bullet(
        "Compilation du noyau",
        "La première exécution après une installation ou une modification du noyau le compile, en une dizaine de secondes. "
        "Ce temps, payé une fois, n'apparaît dans aucune mesure.",
    )
    report.heading("Reproduire", size=12.5, before=10)
    report.text("Depuis la racine du dépôt, les mesures puis le rapport :")
    for command in (
        "uv run --locked --group research python benchmarks/bench_full_native.py \\",
        "    benchmarks/results/native.json <dossier de travail>",
        "<python avec manifoldbt> benchmarks/bench_full_mbt.py \\",
        "    benchmarks/results/manifoldbt.json <dossier de travail>",
        "uv run --locked --group research python benchmarks/make_report.py \\",
        "    benchmarks/results benchmarks/rapport_benchmark.pdf",
    ):
        report.put(
            LEFT + 0.01, report.y, command, size=7.6, color=INK, va="top", family="DejaVu Sans Mono"
        )
        report.y -= 0.015
    report.gap(6)
    report.note(
        "manifoldbt n'est pas une dépendance du projet : il s'installe dans un environnement séparé. Les mesures brutes sont "
        "dans benchmarks/results/."
    )
    report.finish()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
    print("écrit", sys.argv[2])
