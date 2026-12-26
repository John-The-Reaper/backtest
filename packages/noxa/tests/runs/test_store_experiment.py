"""Enregistrement des runs, expériences TOML et ligne de commande."""

from __future__ import annotations

import datetime
import json
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from backtest_lib import BacktestConfig, run_backtest, save_run
from backtest_lib.cli import main
from backtest_lib.runs.experiment import Experiment, load_data, run_experiment
from backtest_lib.runs.store import jsonable, run_hash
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


def test_identical_runs_in_the_same_second_get_their_own_folder(tmp_path, data):
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), BacktestConfig())
    folders = [save_run(result, tmp_path, tearsheet=False) for _ in range(3)]
    assert len({folder.name for folder in folders}) == 3
    for folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["run_id"] == folder.name and (folder / "summary.json").is_file()
    assert not list(tmp_path.glob("*.partial"))


def test_a_run_name_cannot_leave_the_runs_folder(tmp_path, data):
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), BacktestConfig())
    root = tmp_path / "runs"
    outdir = save_run(result, root, name="x/../../evade", tearsheet=False)
    assert outdir.parent == root and "/" not in outdir.name
    assert [path.name for path in tmp_path.iterdir()] == ["runs"]


def test_a_failed_write_leaves_no_run_behind(tmp_path, data):
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), BacktestConfig())

    def broken(outdir):
        assert outdir.name.endswith(".partial") and (outdir / "manifest.json").is_file()
        raise RuntimeError("disque plein")

    with pytest.raises(RuntimeError, match="disque plein"):
        save_run(result, tmp_path, tearsheet=False, extras=broken)
    assert list(tmp_path.iterdir()) == []


def test_jsonable_accepts_plain_dates():
    payload = jsonable({"start": datetime.date(2024, 1, 2)})
    assert json.dumps(payload) == '{"start": "2024-01-02"}'


def test_experiment_errors_come_before_any_simulation(experiment_file, tmp_path):
    text = experiment_file.read_text()
    runs = tmp_path / "runs"

    def load(name, old, new):
        path = experiment_file.with_name(name)
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")
        return Experiment.from_toml(path)

    # walk-forward sans grille, grille vide : refusés à la lecture du fichier
    with pytest.raises(ValueError, match="exige une grille"):
        load("no_grid.toml", "[sweep.grid]\nwindow = [8, 16]\nentry = [1.0, 2.0]\n", "")
    with pytest.raises(ValueError, match="sans valeur pour : \\['window'\\]"):
        load("empty.toml", "window = [8, 16]", "window = []")
    with pytest.raises(ValueError, match="doit être une date UTC"):
        load("bad_date.toml", 'timeframe = "1h"', 'timeframe = "1h"\nstart = 20240102')
    # une date TOML sans guillemets est acceptée et finit en texte ISO dans le manifeste
    dated = load("dated.toml", 'timeframe = "1h"', 'timeframe = "1h"\nstart = 2024-01-10')
    assert dated.data["start"] == "2024-01-10"
    output = run_experiment(dated, tearsheet=False)
    manifest = json.loads((output.outdir / "manifest.json").read_text())
    assert manifest["experiment"]["data"]["start"] == "2024-01-10"
    assert output.result.data.index[0] >= pd.Timestamp("2024-01-10", tz="UTC")
    # si tous les fichiers échouent, le message dit lesquels et pourquoi
    spec = {"provider": "files", "symbols": ["A0/USD", "A1/USD"], "timeframe": "1h"}
    spec["files"] = {"A0/USD": str(tmp_path / "absent.feather")}
    with pytest.raises(ValueError, match="A0/USD.*FileNotFoundError.*A1/USD.*aucun fichier"):
        load_data(spec)
    assert not runs.exists() or all(not p.name.endswith(".partial") for p in runs.iterdir())


def test_a_failing_sweep_leaves_no_run_folder(experiment_file, tmp_path, monkeypatch):
    """Le balayage est calculé avant toute écriture : son échec ne laisse pas de run à moitié fait."""
    from backtest_lib import experiment as module

    def boom(*args, **kwargs):
        raise ValueError("Aucune combinaison n'a de métrique définie (pas de trade ?)")

    monkeypatch.setattr(module, "walk_forward", boom)
    with pytest.raises(ValueError, match="Aucune combinaison"):
        run_experiment(Experiment.from_toml(experiment_file), tearsheet=False)
    runs = tmp_path / "runs"
    assert not runs.exists() or list(runs.iterdir()) == []


def test_fingerprint_is_computed_once(data):
    assert data.fingerprint() is data.fingerprint()
    assert data.bars(0, 500).fingerprint() != data.fingerprint()


def test_start_of_trading_is_part_of_the_run(tmp_path, data):
    """`trade_from` change le résultat : il change l'empreinte et figure dans le manifeste."""
    whole = run_backtest(data, ZScoreReversion(window=12))
    late = run_backtest(data, ZScoreReversion(window=12), trade_from=data.index[100])
    later = run_backtest(data, ZScoreReversion(window=12), trade_from=data.index[200])
    assert len({run_hash(whole), run_hash(late), run_hash(later)}) == 3
    manifest = json.loads((save_run(late, tmp_path, tearsheet=False) / "manifest.json").read_text())
    assert manifest["trade_from"] == data.index[100].isoformat()
    assert str(data.index[100]) in late.assumptions()["négociation à partir de"]


@pytest.mark.parametrize(
    ("section", "line"),
    [
        ("data", 'strat = "2024-01-10"'),
        ("sweep", 'metrics = "cagr"'),
        ("walk_forward", "train_bar = 100"),
        ("output", 'rot = "x"'),
    ],
)
def test_misspelled_keys_are_refused(experiment_file, section, line):
    raw = tomllib.loads(experiment_file.read_text())
    raw.setdefault(section, {}).update(tomllib.loads(line))
    with pytest.raises(ValueError, match=rf"\[{section}\].*{line.split()[0]}"):
        Experiment.from_dict(raw)


def test_shipped_experiments_are_valid():
    for path in Path(__file__).parents[2].glob("experiments/*.toml"):
        Experiment.from_toml(path)
