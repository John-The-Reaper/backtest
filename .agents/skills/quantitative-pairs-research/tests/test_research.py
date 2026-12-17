"""Tests for temporal isolation, economics, input quality and basic discovery."""

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_pairs import backtest_pair, discover, load_prices, signals
from make_demo_data import main as demo_main
from profile_data import run as profile_run


def config():
    return argparse.Namespace(
        train_fraction=0.7,
        min_train=250,
        min_test=60,
        max_pairs=100,
        alpha=0.05,
        fdr_method="fdr_by",
        allow_non_i1=False,
        max_beta=8,
        min_half_life=0.5,
        max_half_life=60,
        top=3,
        entry_z=2.0,
        exit_z=0.5,
        stop_z=4.0,
        max_hold=30,
        fee_bps=2.0,
        slippage_bps=3.0,
        borrow_bps_year=100.0,
        bars_per_year=252,
        no_charts=True,
    )


class PairsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as temp:
            outfile = Path(temp) / "demo.csv"
            old = sys.argv
            try:
                sys.argv = ["make_demo_data.py", "--output", str(outfile)]
                demo_main()
            finally:
                sys.argv = old
            cls.prices = load_prices(outfile)

    def test_discovers_designed_pair(self):
        candidates, _diag, split = discover(self.prices, config())
        self.assertEqual(int(candidates.selected.sum()), 1)
        chosen = candidates[candidates.selected].iloc[0]
        self.assertEqual((chosen.a, chosen.b), ("AAA", "BBB"))
        self.assertLess(chosen.q_value, 0.05)
        self.assertGreater(chosen.beta, 0)
        self.assertGreater(split, 250)

    def test_test_period_shock_does_not_affect_train_selection(self):
        baseline, _, split = discover(self.prices, config())
        changed = self.prices.copy()
        changed.loc[changed.index[split:], "AAA"] *= 6
        altered, _, _ = discover(changed, config())
        pd.testing.assert_frame_equal(baseline, altered)

    def test_test_gap_does_not_affect_train_selection(self):
        baseline, _, split = discover(self.prices, config())
        changed = self.prices.copy()
        changed.iloc[split + 4, changed.columns.get_loc("AAA")] = np.nan
        altered, _, _ = discover(changed, config())
        pd.testing.assert_frame_equal(baseline, altered)
        with self.assertRaisesRegex(ValueError, "OOS data contain missing"):
            backtest_pair(changed, baseline[baseline.selected].iloc[0], split, config())

    def test_costs_reduce_oos_net_equity(self):
        candidates, _, split = discover(self.prices, config())
        chosen = candidates[candidates.selected].iloc[0]
        a = config()
        a.fee_bps, a.slippage_bps, a.borrow_bps_year = 0, 0, 0
        ts_free, _, stats_free = backtest_pair(self.prices, chosen, split, a)
        b = config()
        b.fee_bps, b.slippage_bps, b.borrow_bps_year = 15, 15, 100
        ts_cost, _, stats_cost = backtest_pair(self.prices, chosen, split, b)
        self.assertEqual(
            list(ts_free.executed_position_close), list(ts_cost.executed_position_close)
        )
        self.assertLess(stats_cost["oos_return"], stats_free["oos_return"])

    def test_signal_lag(self):
        z = np.array([-2.1, -2.1, 0.0, 0.0])
        out = signals(z, 2, 0.5, 4, 30)
        np.testing.assert_array_equal(out, [1, 1, 0, 0])

    def test_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "input.csv"
            self.prices.reset_index().to_csv(file, index=False)
            result = profile_run(file, Path(temp) / "profile", date_column="date")
            self.assertEqual(result["rows"], len(self.prices))
            self.assertTrue((Path(temp) / "profile" / "column_profile.csv").exists())

    def test_reject_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "dupe.csv"
            pd.DataFrame({"date": ["2023-01-01"] * 2, "A": [2, 3], "B": [4, 5]}).to_csv(
                file, index=False
            )
            with self.assertRaisesRegex(ValueError, "Duplicate timestamps"):
                load_prices(file)


if __name__ == "__main__":
    unittest.main()
