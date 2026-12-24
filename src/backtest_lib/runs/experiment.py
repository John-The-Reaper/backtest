"""Expériences décrites par un fichier TOML.

Un fichier d'expérience fixe tout ce qui doit l'être pour qu'un run soit
reproductible : symboles, dates UTC, timeframe, source, stratégie, paramètres,
capital, frais, glissement et hypothèse d'exécution.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ..data import MarketData, read_ohlcv_file
from ..evaluation import report
from ..evaluation.sweep import SweepResult, run_sweep
from ..evaluation.walkforward import WalkForwardResult, walk_forward
from ..simulation.engine import BacktestConfig, BacktestResult, run_backtest
from ..strategies import REGISTRY
from ..strategy import Strategy
from .store import jsonable, save_run

PROVIDERS = ("ccxt", "yfinance", "files")
# clés lues dans chaque section ; [strategy] et [backtest] se vérifient à leur construction
_KEYS = {
    "data": {
        "provider",
        "symbols",
        "timeframe",
        "start",
        "end",
        "files",
        "exchange",
        "data_dir",
        "max_workers",
        "adjusted",
        "funding",
    },
    "sweep": {"metric", "grid"},
    "walk_forward": {"train_bars", "test_bars", "anchored"},
    "output": {"root"},
}


@dataclass
class Experiment:
    """Contenu validé d'un fichier d'expérience."""

    name: str
    data: dict[str, Any]
    strategy: Strategy
    config: BacktestConfig
    sweep: dict[str, Any] = field(default_factory=dict)
    walk_forward: dict[str, Any] = field(default_factory=dict)
    output_root: Path = Path("backtests") / "runs"
    path: Path | None = None

    @classmethod
    def from_toml(cls, path: str | Path) -> Experiment:
        path = Path(path)
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
        return cls.from_dict(raw, path=path)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], path: Path | None = None) -> Experiment:
        unknown = set(raw) - {
            "name",
            "data",
            "strategy",
            "backtest",
            "sweep",
            "walk_forward",
            "output",
        }
        if unknown:
            raise ValueError(f"Sections inconnues dans l'expérience : {sorted(unknown)}")
        for section in ("data", "strategy", "backtest"):
            if section not in raw:
                raise ValueError(f"Section [{section}] obligatoire")
        for section, keys in _KEYS.items():
            unknown = set(raw.get(section, {})) - keys
            if unknown:
                raise ValueError(
                    f"Clés inconnues dans [{section}] : {sorted(unknown)} (attendues : {sorted(keys)})"
                )
        data = dict(raw["data"])
        for key in ("provider", "symbols", "timeframe"):
            if key not in data:
                raise ValueError(f"[data] {key} est obligatoire")
        if data["provider"] not in PROVIDERS:
            raise ValueError(f"[data] provider doit être dans {PROVIDERS}")
        if data["provider"] != "files":
            for key in ("start", "end"):
                if key not in data:
                    raise ValueError(f"[data] {key} est obligatoire (date UTC explicite)")
        for key in ("start", "end"):
            # une date TOML sans guillemets arrive en `date` : on garde sa forme ISO
            if isinstance(data.get(key), date):
                data[key] = data[key].isoformat()
            elif key in data and not isinstance(data[key], str):
                raise ValueError(f"[data] {key} doit être une date UTC, pas {data[key]!r}")
        if data.get("funding") and (data["provider"] != "ccxt" or not data.get("exchange")):
            raise ValueError(
                '[data] funding = true demande provider = "ccxt" et un exchange explicite'
            )
        # les hypothèses de coût et d'exécution ne sont jamais laissées aux valeurs par défaut
        for key in ("init_cash", "fees", "slippage", "execution"):
            if key not in raw["backtest"]:
                raise ValueError(f"[backtest] {key} doit être explicite")
        # ces erreurs coûteraient sinon une simulation complète avant d'apparaître
        sweep = dict(raw.get("sweep", {}))
        grid = sweep.get("grid") or {}
        empty = [key for key, values in grid.items() if not list(values)]
        if empty:
            raise ValueError(f"[sweep.grid] sans valeur pour : {sorted(empty)}")
        if raw.get("walk_forward") and not grid:
            raise ValueError("[walk_forward] exige une grille [sweep.grid]")
        return cls(
            name=str(raw.get("name") or (path.stem if path else "experiment")),
            data=data,
            strategy=build_strategy(raw["strategy"]),
            config=BacktestConfig(**raw["backtest"]),
            sweep=sweep,
            walk_forward=dict(raw.get("walk_forward", {})),
            output_root=Path(raw.get("output", {}).get("root", Path("backtests") / "runs")),
            path=path,
        )

    def load_data(self) -> MarketData:
        return load_data(self.data)


def build_strategy(spec: dict[str, Any]) -> Strategy:
    """Instancie une stratégie du registre à partir de `{name, params}`.

    Une enveloppe (`PortfolioStrategy`) reçoit sa stratégie de base dans une sous-section
    `[strategy.base]` de même forme (`name`, `[strategy.base.params]`), lue récursivement.
    """
    name = spec.get("name")
    if name not in REGISTRY:
        raise ValueError(f"Stratégie inconnue : {name!r}. Disponibles : {sorted(REGISTRY)}")
    unknown = set(spec) - {"name", "params", "base"}
    if unknown:
        raise ValueError(f"Clés inconnues dans [strategy] : {sorted(unknown)}")
    params = dict(spec.get("params", {}))
    if "pairs" in params:
        params["pairs"] = tuple(tuple(pair) for pair in params["pairs"])
    if "base" in spec:
        if "base" in params:
            raise ValueError("base se déclare dans [strategy.base], pas dans les paramètres")
        params["base"] = build_strategy(spec["base"])
    return REGISTRY[name](**params)


def load_data(spec: dict[str, Any]) -> MarketData:
    """Charge le panel décrit par la section `[data]`."""
    symbols = list(spec["symbols"])
    timeframe = spec["timeframe"]
    if spec["provider"] == "files":
        files = spec.get("files", {})
        frames, failures = {}, {}
        for symbol in symbols:
            if symbol not in files:
                failures[symbol] = "aucun fichier déclaré dans [data.files]"
                continue
            try:
                frames[symbol] = read_ohlcv_file(files[symbol])
            except (OSError, ValueError, TypeError) as exc:
                failures[symbol] = f"{type(exc).__name__}: {exc}"
        if not frames:
            raise ValueError(f"Aucun symbole chargé. Échecs : {failures}")
        data = MarketData.from_frames(frames, timeframe, source="files", failures=failures)
        if "start" in spec or "end" in spec:
            data = data.between(spec.get("start"), spec.get("end"))
        return data

    from data_manager import DataManager

    if spec["provider"] == "ccxt":
        from data_manager import CCXTProvider

        provider = CCXTProvider(spec.get("exchange"))
    else:
        from data_manager import YFinanceProvider

        provider = YFinanceProvider(adjusted=bool(spec.get("adjusted", False)))
    data_dir = spec.get("data_dir", "data")
    manager = DataManager(provider, data_dir=data_dir)
    funding = None
    if spec.get("funding"):
        # funding du contrat perpétuel de même sous-jacent, sur le même exchange
        from data_manager.derivatives import CCXTFundingProvider, FundingManager

        funding = FundingManager(CCXTFundingProvider(spec["exchange"]), data_dir=data_dir)
    return MarketData.from_manager(
        manager,
        symbols,
        timeframe,
        spec["start"],
        spec["end"],
        max_workers=int(spec.get("max_workers", 1)),
        funding=funding,
    )


@dataclass
class ExperimentOutput:
    """Ce qu'a produit `run_experiment` (les parties non demandées valent None)."""

    outdir: Path
    result: BacktestResult
    sweep: SweepResult | None = None
    walk_forward: WalkForwardResult | None = None


def run_experiment(
    experiment: Experiment, data: MarketData | None = None, *, tearsheet: bool = True
) -> ExperimentOutput:
    """Charge les données, simule, puis balaye / valide si l'expérience le demande.

    Tout est calculé avant la première écriture : si le balayage ou le walk-forward
    échoue, aucun dossier de run ne reste derrière.
    """
    data = data if data is not None else experiment.load_data()
    result = run_backtest(data, experiment.strategy, experiment.config)
    output = ExperimentOutput(outdir=Path(), result=result)

    grid = experiment.sweep.get("grid")
    metric = experiment.sweep.get("metric", "sharpe")
    sweep_summary: dict[str, Any] = {}
    if grid:
        output.sweep = run_sweep(data, experiment.strategy, grid, experiment.config, metric=metric)
        sweep_summary = {
            "n_trials": output.sweep.n_trials,
            "metric": metric,
            "best_params": output.sweep.best_params(),
            "best_metric": float(output.sweep.table[metric].max()),
            "deflated_sharpe": output.sweep.deflated_sharpe(),
            "avertissement": "sélection dans l'échantillon : ce n'est pas une performance attendue",
        }
    if experiment.walk_forward:
        if not grid:
            raise ValueError("[walk_forward] exige une grille [sweep.grid]")
        output.walk_forward = walk_forward(
            data,
            experiment.strategy,
            grid,
            experiment.config,
            metric=metric,
            **experiment.walk_forward,
        )

    def write_validation(outdir: Path) -> None:
        if output.sweep is not None:
            output.sweep.table.to_csv(outdir / "sweep.csv")
            (outdir / "sweep_summary.json").write_text(_dumps(sweep_summary), encoding="utf-8")
            if tearsheet and len(grid) >= 2:
                x, y = list(grid)[:2]
                report.plot_sweep_heatmap(
                    output.sweep.table, outdir / "sweep_heatmap.png", x=x, y=y, metric=metric
                )
        if output.walk_forward is not None:
            folds = output.walk_forward.folds.copy()
            folds["params"] = folds["params"].map(lambda p: _dumps(p, indent=None))
            folds.to_csv(outdir / "walk_forward_folds.csv")
            oos = output.walk_forward.summary()
            (outdir / "walk_forward_summary.json").write_text(
                _dumps(oos.to_dict()), encoding="utf-8"
            )
            pd.DataFrame(
                {"returns": output.walk_forward.returns, "equity": output.walk_forward.equity}
            ).to_csv(outdir / "walk_forward_equity.csv")
            if tearsheet:
                report.plot_equity(
                    output.walk_forward.equity,
                    outdir / "walk_forward_equity.png",
                    title="Capital hors échantillon (walk-forward)",
                )

    extra = {
        "experiment": {"name": experiment.name, "file": experiment.path, "data": experiment.data}
    }
    output.outdir = save_run(
        result,
        experiment.output_root,
        name=experiment.name,
        tearsheet=tearsheet,
        extra=extra,
        extras=write_validation,
    )
    return output


def _dumps(payload: Any, indent: int | None = 2) -> str:
    import json

    return json.dumps(jsonable(payload), indent=indent, ensure_ascii=False)
