"""Rapport quantitatif : graphiques PNG et tableaux Markdown à partir d'objets pandas.

Fonctions pures, sans dépendance à vectorbt ni au moteur. Les figures sont créées via l'API
orientée objet (``Figure`` + ``FigureCanvasAgg``) : aucun backend global n'est forcé, rien ne
s'ouvre et aucune figure ne reste en mémoire. Les dates sont affichées en UTC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

__all__ = [
    "metrics_table_markdown",
    "plot_asset_bars",
    "plot_drawdown",
    "plot_equity",
    "plot_metrics_heatmap",
    "plot_monthly_returns",
    "plot_returns_distribution",
    "plot_risk_scatter",
    "plot_rolling_sharpe",
    "plot_sweep_heatmap",
    "write_tearsheet",
]

# --- Palette et style (définis une seule fois) ---
COLOR_MAIN = "#1f4e79"
COLOR_BENCH = "#7f7f7f"
COLOR_GAIN = "#2e8b57"
COLOR_LOSS = "#c0392b"
COLOR_GRID = "#d9d9d9"
CMAP_DIVERGING = "RdYlGn"
CMAP_SEQUENTIAL = "viridis"
DPI = 140
MAX_LEGEND = 15  # au-delà, pas de légende
MAX_ANNOT_CELLS = 600  # au-delà, pas d'annotation de cellules
_PCT_HINTS = ("return", "drawdown", "vol", "cagr", "win_rate", "rate")


# --- Utilitaires internes ---
def _figure(width: float = 10.0, height: float = 5.0) -> Figure:
    """Crée une figure hors pyplot (aucun état global, aucune fenêtre)."""
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    return fig


def _save(fig: Figure, path: str | Path) -> Path:
    """Écrit la figure en PNG (dpi 140), crée le dossier parent, renvoie le chemin."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    return out


def _style(ax, *, grid_axis: str = "both") -> None:
    """Style sobre : grille légère, cadre haut/droite masqué."""
    ax.grid(True, axis=grid_axis, color=COLOR_GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _utc_naive(index: pd.Index) -> pd.Index:
    """Index temporel converti en UTC puis rendu naïf (pour matplotlib)."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("L'index doit être un DatetimeIndex.")  # noqa: TRY004
    if index.tz is None:
        return index
    return index.tz_convert("UTC").tz_localize(None)


def _date_axis(ax) -> None:
    """Axe des dates lisible (format concis)."""
    loc = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_xlabel("Date (UTC)")


def _series(obj: pd.Series, name: str) -> pd.Series:
    """Série numérique sans NaN ; ValueError si vide ou entièrement NaN."""
    if not isinstance(obj, pd.Series):
        raise ValueError(f"{name} doit être une pd.Series.")  # noqa: TRY004
    clean = pd.to_numeric(obj, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        raise ValueError(f"{name} est vide ou entièrement NaN : rien à tracer.")
    return clean.sort_index() if isinstance(clean.index, pd.DatetimeIndex) else clean


def _frame(obj: pd.DataFrame, name: str) -> pd.DataFrame:
    """DataFrame non vide ; ValueError si vide ou entièrement NaN."""
    if not isinstance(obj, pd.DataFrame) or obj.empty or obj.isna().all().all():
        raise ValueError(f"{name} est vide ou entièrement NaN : rien à tracer.")
    return obj


def _need_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes absentes : {missing} (disponibles : {list(df.columns)}).")


def _is_pct(column: str) -> bool:
    """Colonne exprimée en fraction à afficher en pourcentage."""
    return any(h in column.lower() for h in _PCT_HINTS)


def _fmt_cell(value: float, pct: bool) -> str:
    if pd.isna(value):
        return ""
    if pct:
        return f"{value:.1%}"
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.2f}"


def _row_height(n: int) -> float:
    """Hauteur de figure adaptée au nombre de lignes."""
    return float(min(max(3.5, 0.3 * n + 1.8), 40.0))


# --- Séries temporelles ---
def plot_equity(
    equity: pd.Series | pd.DataFrame,
    path: str | Path,
    *,
    benchmark: pd.Series | None = None,
    title: str = "Courbe de capital",
    log_scale: bool = False,
) -> Path:
    """Courbe de capital. DataFrame : une courbe par colonne normalisée à 1."""
    fig = _figure(10, 5)
    ax = fig.add_subplot(111)
    if isinstance(equity, pd.DataFrame):
        frame = _frame(equity, "equity").dropna(axis=1, how="all").sort_index()
        # Normalisation à 1 sur la première valeur valide de chaque colonne
        first = frame.apply(lambda c: c.dropna().iloc[0])
        norm = frame / first
        x = _utc_naive(norm.index)
        many = norm.shape[1] > MAX_LEGEND
        for col in norm.columns:
            ax.plot(
                x,
                norm[col].to_numpy(),
                linewidth=0.8 if many else 1.2,
                alpha=0.6 if many else 0.9,
                label=None if many else str(col),
            )
        ax.set_ylabel("Capital normalisé (départ = 1)")
        if not many:
            ax.legend(loc="best", fontsize=8, frameon=False)
    else:
        eq = _series(equity, "equity")
        ax.plot(
            _utc_naive(eq.index), eq.to_numpy(), color=COLOR_MAIN, linewidth=1.5, label="Stratégie"
        )
        if benchmark is not None:
            bench = _series(benchmark, "benchmark")
            bench = bench * (eq.iloc[0] / bench.iloc[0])  # même point de départ
            ax.plot(
                _utc_naive(bench.index),
                bench.to_numpy(),
                color=COLOR_BENCH,
                linewidth=1.2,
                label="Benchmark",
            )
            ax.legend(loc="best", frameon=False)
        ax.set_ylabel("Capital")
    if log_scale:
        ax.set_yscale("log")
    ax.set_title(title)
    _date_axis(ax)
    _style(ax)
    return _save(fig, path)


def plot_drawdown(equity: pd.Series, path: str | Path, *, title: str = "Drawdown") -> Path:
    """Aire sous l'eau (drawdown en %)."""
    eq = _series(equity, "equity")
    dd = eq / eq.cummax() - 1.0
    fig = _figure(10, 3.8)
    ax = fig.add_subplot(111)
    x = _utc_naive(dd.index)
    ax.fill_between(x, dd.to_numpy(), 0.0, color=COLOR_LOSS, alpha=0.35, linewidth=0)
    ax.plot(x, dd.to_numpy(), color=COLOR_LOSS, linewidth=0.9)
    worst = dd.idxmin()
    ax.annotate(
        f"Max : {dd.min():.1%}",
        xy=(_utc_naive(pd.DatetimeIndex([worst]))[0], dd.min()),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=9,
        color=COLOR_LOSS,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Drawdown")
    ax.set_title(title)
    _date_axis(ax)
    _style(ax)
    return _save(fig, path)


def plot_returns_distribution(returns: pd.Series, path: str | Path, *, bins: int = 60) -> Path:
    """Histogramme des rendements par barre, moyenne, médiane et VaR 5 %."""
    r = _series(returns, "returns")
    fig = _figure(9, 4.8)
    ax = fig.add_subplot(111)
    ax.hist(r.to_numpy(), bins=bins, color=COLOR_MAIN, alpha=0.75, edgecolor="white")
    stats = [
        (r.mean(), COLOR_GAIN, "-", f"Moyenne {r.mean():.3%}"),
        (r.median(), COLOR_BENCH, "--", f"Médiane {r.median():.3%}"),
        (r.quantile(0.05), COLOR_LOSS, ":", f"VaR 5 % {r.quantile(0.05):.3%}"),
    ]
    for value, color, style, label in stats:
        ax.axvline(value, color=color, linestyle=style, linewidth=1.6, label=label)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    ax.set_xlabel("Rendement par barre")
    ax.set_ylabel("Fréquence")
    ax.set_title("Distribution des rendements")
    ax.legend(frameon=False, fontsize=9)
    _style(ax, grid_axis="y")
    return _save(fig, path)


def plot_monthly_returns(returns: pd.Series, path: str | Path) -> Path:
    """Heatmap année × mois des rendements composés, annotée en %."""
    r = _series(returns, "returns")
    if not isinstance(r.index, pd.DatetimeIndex):
        raise ValueError("returns doit avoir un DatetimeIndex.")  # noqa: TRY004
    r.index = _utc_naive(r.index)
    monthly = (1.0 + r).resample("ME").prod() - 1.0
    if len(monthly) < 2:
        raise ValueError("Au moins 2 mois de données sont nécessaires pour la heatmap mensuelle.")
    table = (
        monthly.groupby([monthly.index.year, monthly.index.month])
        .first()
        .unstack(level=1)
        .reindex(columns=range(1, 13))
    )
    vmax = max(float(np.nanmax(np.abs(table.to_numpy()))), 1e-9)
    fig = _figure(11, _row_height(len(table)) * 0.8 + 1)
    ax = fig.add_subplot(111)
    im = ax.imshow(
        table.to_numpy(),
        cmap=CMAP_DIVERGING,
        aspect="auto",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
    )
    ax.set_xticks(
        range(12),
        ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"],
    )
    ax.set_yticks(range(len(table)), [str(y) for y in table.index])
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, format=PercentFormatter(1.0, decimals=0), label="Rendement mensuel")
    ax.set_title("Rendements mensuels (composés, UTC)")
    ax.set_xlabel("Mois")
    ax.set_ylabel("Année")
    return _save(fig, path)


def plot_rolling_sharpe(returns: pd.Series, path: str | Path, *, window: int, ppy: float) -> Path:
    """Sharpe glissant annualisé (sans taux sans risque) sur ``window`` barres."""
    r = _series(returns, "returns")
    if window < 2:
        raise ValueError("window doit être >= 2.")
    if window > len(r):
        raise ValueError(f"Fenêtre de Sharpe ({window}) supérieure à la longueur ({len(r)}).")
    roll = r.rolling(window)
    sharpe = (roll.mean() / roll.std(ddof=1).replace(0.0, np.nan) * np.sqrt(ppy)).dropna()
    if sharpe.empty:
        raise ValueError("Sharpe glissant indéfini (volatilité nulle).")
    fig = _figure(10, 3.8)
    ax = fig.add_subplot(111)
    ax.plot(_utc_naive(sharpe.index), sharpe.to_numpy(), color=COLOR_MAIN, linewidth=1.2)
    ax.axhline(0.0, color=COLOR_BENCH, linewidth=0.8)
    ax.axhline(
        float(sharpe.mean()),
        color=COLOR_GAIN,
        linestyle="--",
        linewidth=1.0,
        label=f"Moyenne {sharpe.mean():.2f}",
    )
    ax.set_ylabel("Sharpe annualisé")
    ax.set_title(f"Sharpe glissant ({window} barres)")
    ax.legend(frameon=False, fontsize=9)
    _date_axis(ax)
    _style(ax)
    return _save(fig, path)


# --- Comparaison entre actifs ---
def plot_asset_bars(
    metrics: pd.DataFrame, path: str | Path, *, column: str = "total_return"
) -> Path:
    """Barres horizontales triées d'une métrique par actif (vert/rouge selon le signe)."""
    _frame(metrics, "metrics")
    _need_columns(metrics, [column])
    vals = pd.to_numeric(metrics[column], errors="coerce").dropna().sort_values()
    if vals.empty:
        raise ValueError(f"La colonne {column!r} est entièrement NaN.")
    pct = _is_pct(column)
    fig = _figure(9, _row_height(len(vals)))
    ax = fig.add_subplot(111)
    colors = [COLOR_GAIN if v >= 0 else COLOR_LOSS for v in vals]
    ax.barh([str(i) for i in vals.index], vals.to_numpy(), color=colors)
    if len(vals) <= 40:
        for k, v in enumerate(vals):
            ax.annotate(
                _fmt_cell(v, pct),
                xy=(v, k),
                xytext=(4 if v >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                ha="left" if v >= 0 else "right",
            )
    ax.axvline(0.0, color="black", linewidth=0.8)
    if pct:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", labelsize=8 if len(vals) > 25 else 9)
    ax.margins(x=0.12)
    ax.set_xlabel(column)
    ax.set_ylabel("Actif")
    ax.set_title(f"{column} par actif")
    _style(ax, grid_axis="x")
    return _save(fig, path)


def plot_risk_scatter(
    metrics: pd.DataFrame,
    path: str | Path,
    *,
    x: str = "max_drawdown",
    y: str = "sharpe",
    color: str = "total_return",
) -> Path:
    """Nuage risque/rendement par actif, coloré par ``color``."""
    _frame(metrics, "metrics")
    _need_columns(metrics, [x, y, color])
    df = metrics[[x, y, color]].apply(pd.to_numeric, errors="coerce").dropna()
    if df.empty:
        raise ValueError("Aucun actif avec des valeurs complètes pour x, y et color.")
    fig = _figure(9, 6)
    ax = fig.add_subplot(111)
    cvals = df[color].to_numpy()
    vmax = max(float(np.abs(cvals).max()), 1e-9)
    kwargs = (
        {"cmap": CMAP_DIVERGING, "vmin": -vmax, "vmax": vmax}
        if (cvals.min() < 0 < cvals.max())
        else {"cmap": CMAP_SEQUENTIAL}
    )
    sc = ax.scatter(df[x], df[y], c=cvals, s=60, edgecolor="black", linewidth=0.5, **kwargs)
    if len(df) <= 25:
        for name, row in df.iterrows():
            ax.annotate(
                str(name), (row[x], row[y]), xytext=(5, 4), textcoords="offset points", fontsize=8
            )
    cbar = fig.colorbar(sc, ax=ax, label=color)
    if _is_pct(color):
        cbar.formatter = PercentFormatter(1.0, decimals=0)
        cbar.update_ticks()
    if _is_pct(x):
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if _is_pct(y):
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Risque / rendement : {y} vs {x}")
    _style(ax)
    return _save(fig, path)


def plot_metrics_heatmap(
    metrics: pd.DataFrame, path: str | Path, *, columns: list[str] | None = None
) -> Path:
    """Heatmap actifs × métriques : couleur min-max par colonne, valeurs réelles annotées."""
    _frame(metrics, "metrics")
    if columns is None:
        columns = list(metrics.select_dtypes("number").columns)
    if not columns:
        raise ValueError("Aucune colonne numérique à afficher.")
    _need_columns(metrics, columns)
    df = metrics[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError("Toutes les métriques sont NaN.")
    lo, hi = df.min(), df.max()
    span = (hi - lo).replace(0.0, np.nan)
    norm = ((df - lo) / span).fillna(0.5)  # colonne constante : couleur neutre
    fig = _figure(max(6.0, 1.3 * len(columns) + 2.5), _row_height(len(df)))
    ax = fig.add_subplot(111)
    im = ax.imshow(norm.to_numpy(), cmap=CMAP_DIVERGING, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    ax.set_yticks(range(len(df)), [str(i) for i in df.index], fontsize=8 if len(df) > 25 else 9)
    if df.size <= MAX_ANNOT_CELLS:
        pct = [_is_pct(c) for c in columns]
        for (i, j), v in np.ndenumerate(df.to_numpy()):
            ax.text(j, i, _fmt_cell(v, pct[j]), ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, label="Rang relatif (min-max par colonne)")
    cbar.set_ticks([0, 1], labels=["min", "max"])
    ax.set_title("Métriques par actif")
    return _save(fig, path)


def plot_sweep_heatmap(
    sweep: pd.DataFrame,
    path: str | Path,
    *,
    x: str,
    y: str,
    metric: str = "sharpe",
    agg: str = "mean",
) -> Path:
    """Heatmap d'un balayage de paramètres : pivot ``y`` × ``x`` de ``metric`` agrégée."""
    _frame(sweep, "sweep")
    _need_columns(sweep, [x, y, metric])
    data = sweep[[x, y, metric]].copy()
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    grid = data.pivot_table(index=y, columns=x, values=metric, aggfunc=agg)
    if grid.empty or grid.isna().all().all():
        raise ValueError(f"La métrique {metric!r} est entièrement NaN dans le balayage.")
    vals = grid.to_numpy(dtype=float)
    vmax = max(float(np.nanmax(np.abs(vals))), 1e-9)
    fig = _figure(max(6.0, 0.9 * grid.shape[1] + 3), max(4.0, 0.6 * grid.shape[0] + 2))
    ax = fig.add_subplot(111)
    im = ax.imshow(
        vals,
        cmap=CMAP_DIVERGING,
        aspect="auto",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
    )
    ax.set_xticks(range(grid.shape[1]), [str(c) for c in grid.columns], rotation=30, ha="right")
    ax.set_yticks(range(grid.shape[0]), [str(i) for i in grid.index])
    if grid.size <= MAX_ANNOT_CELLS:
        for (i, j), v in np.ndenumerate(vals):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label=f"{metric} ({agg})")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Balayage : {metric} ({agg}) selon {y} et {x}")
    return _save(fig, path)


# --- Markdown ---
def _md_cell(value: object, floatfmt: str) -> str:
    if isinstance(value, (float, np.floating)):
        return "" if pd.isna(value) else format(float(value), floatfmt)
    if value is None or value is pd.NA or value is pd.NaT:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def metrics_table_markdown(metrics: pd.DataFrame | pd.Series, *, floatfmt: str = ".3f") -> str:
    """Tableau Markdown (sans tabulate). Une Series donne deux colonnes Métrique | Valeur."""
    if isinstance(metrics, pd.Series):
        header = ["Métrique", "Valeur"]
        rows = [[str(k), _md_cell(v, floatfmt)] for k, v in metrics.items()]
    else:
        header = [str(metrics.index.name or "Actif"), *[str(c) for c in metrics.columns]]
        rows = [
            [str(idx), *[_md_cell(v, floatfmt) for v in vals]]
            for idx, vals in zip(metrics.index, metrics.to_numpy().tolist(), strict=True)
        ]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


# --- Rapport complet ---
def write_tearsheet(
    outdir: str | Path,
    *,
    equity: pd.Series,
    returns: pd.Series,
    summary: pd.Series,
    per_asset: pd.DataFrame | None = None,
    benchmark: pd.Series | None = None,
    ppy: float,
    title: str = "Backtest",
    assumptions: dict | None = None,
) -> Path:
    """Écrit les graphiques et ``report.md`` dans ``outdir`` ; renvoie le chemin de report.md.

    Un graphique impossible est sauté et listé avec sa raison dans le rapport.
    """
    _series(equity, "equity")  # échec explicite si vide
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    window = max(20, min(len(returns) // 4, round(ppy / 4)))
    jobs: list[tuple[str, str, object]] = [
        ("Courbe de capital", "equity.png", lambda p: plot_equity(equity, p, benchmark=benchmark)),
        ("Drawdown", "drawdown.png", lambda p: plot_drawdown(equity, p)),
        (
            "Distribution des rendements",
            "returns_distribution.png",
            lambda p: plot_returns_distribution(returns, p),
        ),
        ("Rendements mensuels", "monthly_returns.png", lambda p: plot_monthly_returns(returns, p)),
        (
            "Sharpe glissant",
            "rolling_sharpe.png",
            lambda p: plot_rolling_sharpe(returns, p, window=window, ppy=ppy),
        ),
    ]
    if per_asset is not None and not per_asset.empty:
        jobs += [
            ("Rendement par actif", "asset_bars.png", lambda p: plot_asset_bars(per_asset, p)),
            ("Risque / rendement", "risk_scatter.png", lambda p: plot_risk_scatter(per_asset, p)),
            (
                "Heatmap des métriques",
                "metrics_heatmap.png",
                lambda p: plot_metrics_heatmap(per_asset, p),
            ),
        ]
    produced: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    for label, filename, fn in jobs:
        try:
            fn(out / filename)
            produced.append((label, filename))
        except ValueError as exc:  # raison visible dans le rapport
            skipped.append((label, str(exc)))

    lines = [f"# {title}", "", "## Hypothèses", ""]
    if assumptions:
        lines += [f"- {k} : {v}" for k, v in assumptions.items()]
    else:
        lines.append("- Aucune hypothèse renseignée.")
    lines += ["", "## Métriques globales", "", metrics_table_markdown(summary), ""]
    if per_asset is not None and not per_asset.empty:
        lines += ["## Métriques par actif", "", metrics_table_markdown(per_asset), ""]
    lines += ["## Graphiques", ""]
    lines += [f"### {label}\n\n![{label}]({fn})\n" for label, fn in produced]
    if skipped:
        lines += ["## Graphiques non produits", ""]
        lines += [f"- {label} : {reason}" for label, reason in skipped]
        lines.append("")
    report = out / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
