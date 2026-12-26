"""Enregistrement reproductible d'un run.

Chaque run va dans son propre dossier, nommé d'après la date UTC, la stratégie et
une empreinte des paramètres, des hypothèses et des données. Deux expériences
différentes ne peuvent donc pas se recouvrir, et un dossier existant n'est jamais
réécrit : il n'y a plus de cache de portefeuilles à invalider.

Un run s'écrit dans `<dossier>.partial` et ne prend son nom définitif qu'une fois tous
ses fichiers écrits : un dossier sans ce suffixe est donc toujours complet.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..evaluation import report
from ..simulation.engine import BacktestResult


def jsonable(value: Any) -> Any:
    """Convertit récursivement vers des types sérialisables en JSON."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, date)):  # `date` couvre aussi `datetime`
        return value.isoformat()
    if isinstance(value, (pd.Timedelta, Path)):
        return str(value)
    if value is pd.NaT:
        return None
    return value


def run_hash(result: BacktestResult) -> str:
    """Empreinte de ce qui définit un run : stratégie, paramètres, hypothèses, données."""
    payload = {
        "strategy": result.strategy.name,
        "params": jsonable(result.strategy.params()),
        "config": jsonable(result.config.to_dict()),
        "data": result.data.fingerprint(),
    }
    if result.trade_from is not None:  # absent sinon : l'empreinte des anciens runs reste valable
        payload["trade_from"] = _trade_from(result)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _trade_from(result: BacktestResult) -> str | None:
    """Première date négociable en UTC, None si tout le panel est négocié."""
    if result.trade_from is None:
        return None
    return pd.to_datetime(result.trade_from, utc=True).isoformat()


def environment() -> dict[str, Any]:
    """Versions et révision Git, pour pouvoir rejouer le run."""
    versions = {}
    for package in ("backtest-lib", "vectorbt", "pandas", "numpy", "numba", "market-data-manager"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "packages": versions, "git": _git_state()}


def _git_state() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
                cwd=Path(__file__).resolve().parent,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def save_run(
    result: BacktestResult,
    root: str | Path = Path("backtests") / "runs",
    *,
    name: str | None = None,
    tearsheet: bool = True,
    extra: dict[str, Any] | None = None,
    extras: Callable[[Path], None] | None = None,
) -> Path:
    """Écrit le run dans `root/<date>_<nom>_<empreinte>/` et renvoie ce dossier.

    Contenu : `manifest.json` (hypothèses, paramètres, données, versions),
    `summary.json`, `per_asset.csv`, `equity.csv`, `trades.csv`, `coverage.csv` et,
    avec `tearsheet`, `report.md` et ses graphiques. `extras(dossier)` y ajoute ses
    propres fichiers (balayage, walk-forward) avant que le dossier ne prenne son nom.

    Un run existant n'est jamais écrasé : un second run identique dans la même seconde
    reçoit le suffixe `-2`, `-3`... Si l'écriture échoue, rien ne reste sous le nom
    définitif.
    """
    digest = run_hash(result)
    created = datetime.now(UTC)
    # le nom vient parfois d'un fichier d'expérience : il ne doit pas sortir de `root`
    label = re.sub(r"[^\w.-]+", "_", name or result.strategy.name) or "run"
    base = f"{created:%Y%m%dT%H%M%SZ}_{label}_{digest[:8]}"
    Path(root).mkdir(parents=True, exist_ok=True)
    for attempt in itertools.count(1):
        outdir = Path(root) / (base if attempt == 1 else f"{base}-{attempt}")
        staging = outdir.with_name(outdir.name + ".partial")
        if outdir.exists():
            continue
        try:
            staging.mkdir()
        except FileExistsError:
            continue
        break
    try:
        _write_run(result, staging, outdir.name, digest, created, label, tearsheet, extra)
        if extras is not None:
            extras(staging)
        staging.rename(outdir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return outdir


def _write_run(
    result: BacktestResult,
    outdir: Path,
    run_id: str,
    digest: str,
    created: datetime,
    label: str,
    tearsheet: bool,
    extra: dict[str, Any] | None,
) -> None:
    summary = result.summary()
    per_asset = result.per_asset()
    manifest = {
        "run_id": run_id,
        "run_hash": digest,
        "created_utc": created.isoformat(),
        "kind": "simulation",
        "strategy": {"name": result.strategy.name, "params": result.strategy.params()},
        "config": result.config.to_dict(),
        "data": result.data.describe(),
        "trade_from": _trade_from(result),
        "untraded_symbols": result.untraded,
        "environment": environment(),
        **(extra or {}),
    }
    _write_json(outdir / "manifest.json", manifest)
    _write_json(outdir / "summary.json", summary.to_dict())
    per_asset.to_csv(outdir / "per_asset.csv")
    result.trades.to_csv(outdir / "trades.csv", index=False)
    result.data.coverage().to_csv(outdir / "coverage.csv")
    curves = pd.DataFrame(
        {"equity": result.equity, "returns": result.returns, "gross_exposure": result.exposure}
    )
    if result.benchmark_returns is not None:
        curves["benchmark_returns"] = result.benchmark_returns
    curves.to_csv(outdir / "equity.csv")

    if tearsheet:
        report.write_tearsheet(
            outdir,
            equity=result.equity,
            returns=result.returns,
            summary=summary,
            per_asset=per_asset,
            benchmark=_benchmark_equity(result),
            ppy=result.ppy,
            title=f"{label} ({result.data.timeframe})",
            assumptions=result.assumptions(),
        )


def _benchmark_equity(result: BacktestResult) -> pd.Series | None:
    if result.benchmark_returns is None:
        return None
    return (1.0 + result.benchmark_returns).cumprod().rename("benchmark")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
