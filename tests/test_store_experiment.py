"""Enregistrement des runs, expériences TOML et ligne de commande."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from backtest_lib import BacktestConfig, run_backtest, save_run
from backtest_lib.cli import main
from backtest_lib.experiment import Experiment, run_experiment
from backtest_lib.store import run_hash
from backtest_lib.strategies import ZScoreReversion

TOML = """
name = "demo"

[data]
provider = "files"
symbols = ["A0/USD", "A1/USD", "GHOST/USD"]
timeframe = "1h"

[data.files]
"A0/USD" = "{a0}"
"A1/USD" = "{a1}"

[strategy]
name = "ZScoreReversion"
[strategy.params]
window = 12
entry = 1.5

[backtest]
init_cash = 1000.0
fees = 0.001
slippage = 0.0005
execution = "next_open"

[sweep]
metric = "sharpe"
[sweep.grid]
window = [8, 16]
entry = [1.0, 2.0]

[walk_forward]
train_bars = 600
test_bars = 300

[output]
root = "{root}"
"""


@pytest.fixture
def experiment_file(tmp_path, frames):
    paths = {}
    for key, symbol in (("a0", "A0/USD"), ("a1", "A1/USD")):
        paths[key] = tmp_path / f"{key}.feather"
        frames[symbol].reset_index().to_feather(paths[key])
    path = tmp_path / "demo.toml"
    path.write_text(TOML.format(root=tmp_path / "runs", **paths), encoding="utf-8")
    return path


def test_save_run_writes_a_self_describing_folder(tmp_path, data):
    config = BacktestConfig(init_cash=500.0, fees=0.002, slippage=0.001)
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), config)
    outdir = save_run(result, tmp_path)
    for name in (
        "manifest.json",
        "summary.json",
        "per_asset.csv",
        "equity.csv",
        "trades.csv",
        "coverage.csv",
        "report.md",
        "equity.png",
        "drawdown.png",
    ):
        assert (outdir / name).is_file(), name
    manifest = json.loads((outdir / "manifest.json").read_text())
    assert manifest["kind"] == "simulation" and manifest["run_hash"] == run_hash(result)
    assert manifest["strategy"] == {"name": "ZScoreReversion", "params": result.strategy.params()}
    assert manifest["config"]["fees"] == 0.002 and manifest["config"]["execution"] == "next_open"
    assert manifest["data"]["fingerprint"] == data.fingerprint()
    assert manifest["environment"]["packages"]["vectorbt"]
    assert outdir.name.endswith(run_hash(result)[:8])
    report = (outdir / "report.md").read_text()
    assert "exécution à l'ouverture de t+1" in report and "simulation historique" in report
    equity = pd.read_csv(outdir / "equity.csv", index_col=0)
    assert equity["equity"].iloc[-1] == pytest.approx(result.equity.iloc[-1])
    assert len(pd.read_csv(outdir / "trades.csv")) == len(result.trades)


def test_run_hash_separates_experiments(data):
    config = BacktestConfig()
    base = run_backtest(data, ZScoreReversion(window=12), config)
    assert run_hash(base) == run_hash(run_backtest(data, ZScoreReversion(window=12), config))
    assert run_hash(base) != run_hash(run_backtest(data, ZScoreReversion(window=13), config))
    assert run_hash(base) != run_hash(
        run_backtest(data, ZScoreReversion(window=12), BacktestConfig(fees=0.002))
    )
    assert run_hash(base) != run_hash(run_backtest(data.bars(0, 1000), ZScoreReversion(), config))


def test_experiment_runs_end_to_end_offline(experiment_file):
    experiment = Experiment.from_toml(experiment_file)
    assert experiment.strategy == ZScoreReversion(window=12, entry=1.5)
    output = run_experiment(experiment)
    assert output.result.data.symbols == ["A0/USD", "A1/USD"]
    assert "GHOST/USD" in output.result.data.failures  # l'actif en échec reste dans le compte rendu
    manifest = json.loads((output.outdir / "manifest.json").read_text())
    assert "GHOST/USD" in manifest["data"]["failures"] and manifest["experiment"]["name"] == "demo"
    assert "GHOST/USD" in (output.outdir / "report.md").read_text()
    sweep = json.loads((output.outdir / "sweep_summary.json").read_text())
    assert sweep["n_trials"] == 4 and set(sweep["best_params"]) == {"window", "entry"}
    for name in (
        "sweep.csv",
        "sweep_heatmap.png",
        "walk_forward_folds.csv",
        "walk_forward_summary.json",
        "walk_forward_equity.csv",
        "walk_forward_equity.png",
    ):
        assert (output.outdir / name).is_file(), name
    assert len(output.walk_forward.folds) == 3


def test_experiment_requires_explicit_assumptions(experiment_file):
    text = experiment_file.read_text()
    for line in ("fees = 0.001\n", 'execution = "next_open"\n'):
        broken = experiment_file.with_name("broken.toml")
        broken.write_text(text.replace(line, ""), encoding="utf-8")
        with pytest.raises(ValueError, match="doit être explicite"):
            Experiment.from_toml(broken)
    unknown = experiment_file.with_name("unknown.toml")
    unknown.write_text(text.replace('name = "ZScoreReversion"', 'name = "Nope"'), encoding="utf-8")
    with pytest.raises(ValueError, match="Stratégie inconnue"):
        Experiment.from_toml(unknown)


def test_cli_commands(experiment_file, capsys):
    assert main(["strategies"]) == 0
    assert "PairsSpread(" in capsys.readouterr().out
    assert main(["coverage", str(experiment_file)]) == 0
    out = capsys.readouterr().out
    assert "GHOST/USD" in out and "coverage_pct" in out
    assert main(["run", str(experiment_file), "--no-tearsheet"]) == 0
    out = capsys.readouterr().out
    assert "Hypothèses" in out and "Sharpe déflaté" in out and "Walk-forward" in out
