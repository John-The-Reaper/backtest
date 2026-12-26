"""Ligne de commande : `backtest run|coverage|strategies`."""

from __future__ import annotations

import argparse
import dataclasses
import sys

import pandas as pd

from .runs.experiment import Experiment, run_experiment
from .strategies import REGISTRY

_HEADLINE = [
    "total_return",
    "cagr",
    "volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "psr",
    "n_trades",
    "win_rate",
    "turnover",
    "total_fees",
    "benchmark_total_return",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backtest", description="Simulations quantitatives")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="exécute une expérience TOML et enregistre le run")
    run.add_argument("experiment")
    run.add_argument("--no-tearsheet", action="store_true", help="n'écrit pas les graphiques")
    coverage = commands.add_parser("coverage", help="charge les données et affiche leur couverture")
    coverage.add_argument("experiment")
    commands.add_parser("strategies", help="liste les stratégies et leurs paramètres")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    if args.command == "strategies":
        for name, cls in sorted(REGISTRY.items()):
            fields = ", ".join(
                f"{f.name}=<requis>"
                if f.default is dataclasses.MISSING
                else f"{f.name}={f.default!r}"
                for f in dataclasses.fields(cls)
            )
            print(f"{name}({fields})")
            print(f"    {(cls.__doc__ or '').strip().splitlines()[0]}")
        return 0

    experiment = Experiment.from_toml(args.experiment)
    data = experiment.load_data()
    _print_failures(data.failures)
    if data.funding_failures:
        print(
            f"ATTENTION : funding indisponible, compté à zéro, pour {len(data.funding_failures)} symbole(s) :"
        )
        for symbol, reason in data.funding_failures.items():
            print(f"  {symbol} : {reason}")
    if args.command == "coverage":
        print(data.coverage().to_string())
        return 0

    output = run_experiment(experiment, data, tearsheet=not args.no_tearsheet)
    print("Hypothèses")
    for key, value in output.result.assumptions().items():
        print(f"  {key} : {value}")
    summary = output.result.summary()
    print("\nRésultat (simulation historique, dans l'échantillon)")
    print(summary.reindex([k for k in _HEADLINE if k in summary.index]).to_string())
    if output.sweep is not None:
        print(f"\nBalayage : {output.sweep.n_trials} combinaisons")
        print(f"  meilleurs paramètres ({output.sweep.metric}) : {output.sweep.best_params()}")
        print(f"  Sharpe déflaté du meilleur : {output.sweep.deflated_sharpe():.3f}")
    if output.walk_forward is not None:
        print("\nWalk-forward (hors échantillon)")
        print(output.walk_forward.summary().to_string())
    print(f"\nRun enregistré dans {output.outdir}")
    return 0


def _print_failures(failures: dict[str, str]) -> None:
    if failures:
        print(f"ATTENTION : {len(failures)} symbole(s) en échec, exclus de la simulation :")
        for symbol, reason in failures.items():
            print(f"  {symbol} : {reason}")


if __name__ == "__main__":
    sys.exit(main())
