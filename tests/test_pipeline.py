import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data_loader import load_candles, validate
from src.evaluate import pick_trades, report, walk_forward
from src.features import FEATURES, add_outcomes, compute_features, select_breakouts
from src.model import TrapModel

with open("config.json", encoding="utf-8") as f:
    CFG = json.load(f)


def random_walk(n, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.0007, (n, 12))
    path = 60000 * np.exp(np.cumsum(steps.ravel())).reshape(n, 12)
    o = np.r_[60000, path[:-1, -1]]
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="15min"),
        "open": o, "high": np.maximum(path.max(1), o), "low": np.minimum(path.min(1), o),
        "close": path[:, -1], "volume": rng.uniform(100, 1000, n),
    })


class NoFutureData(unittest.TestCase):
    def test_features_do_not_change_when_the_future_changes(self):
        candles, cut = random_walk(1500), 1000
        changed = candles.copy()
        changed.loc[cut:, ["open", "high", "low", "close"]] *= 1.5
        changed.loc[cut:, "volume"] *= 9
        cols = FEATURES + ["level"]
        full = compute_features(candles, CFG)[cols].iloc[:cut]
        pd.testing.assert_frame_equal(full, compute_features(changed, CFG)[cols].iloc[:cut])
        pd.testing.assert_frame_equal(full, compute_features(candles.iloc[:cut], CFG)[cols])

    def test_outcomes_are_not_model_inputs(self):
        self.assertFalse({"is_trap", "fade_bps"} & set(FEATURES))

    def test_trade_enters_at_next_open(self):
        d = add_outcomes(compute_features(random_walk(900), CFG), CFG)
        i = select_breakouts(d, CFG).index[0]
        exit_close = d["close"][i + CFG["hold_bars"]]
        expected = -d["side"][i] * (exit_close / d["open"][i + 1] - 1) * 1e4
        self.assertAlmostEqual(d["fade_bps"][i], expected)

    def test_no_profit_on_random_prices(self):
        # Nothing can predict a random walk, so a profit here means future data leaked in.
        gross = []
        for seed in range(12):
            d = add_outcomes(compute_features(random_walk(20000, seed), CFG), CFG)
            trades = pick_trades(walk_forward(select_breakouts(d, CFG), CFG), CFG)
            gross.append(trades["fade_bps"])
        gross = pd.concat(gross)
        self.assertGreater(len(gross), 1000)
        self.assertLess(abs(gross.mean()), 4 * gross.std() / len(gross) ** 0.5)


class Pipeline(unittest.TestCase):
    def test_trap_label(self):
        d = compute_features(random_walk(900), CFG)
        out = add_outcomes(d, CFG)
        for i, row in select_breakouts(out, CFG).iterrows():
            later = d["close"].iloc[i + 1: i + 1 + CFG["reentry_bars"]]
            back = (later < row["level"]).any() if row["side"] == 1 else (later > row["level"]).any()
            self.assertEqual(row["is_trap"], int(back))

    def test_one_position_at_a_time(self):
        s = pd.DataFrame({"prob": 0.9, "threshold": 0.8, "fade_bps": 1.0}, index=[0, 5, 16, 17, 40])
        self.assertEqual(list(pick_trades(s, CFG).index), [0, 16, 40])

    def test_model_round_trip_and_report(self):
        d = add_outcomes(compute_features(random_walk(20000), CFG), CFG)
        events = select_breakouts(d, CFG)
        model = TrapModel.fit(events, CFG)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            model.save(path)
            np.testing.assert_allclose(TrapModel.load(path).predict(events), model.predict(events))
        self.assertIn("roc_auc", report(walk_forward(events, CFG), CFG))

    def test_loader_reads_files_and_rejects_gaps(self):
        c = random_walk(50)
        with tempfile.TemporaryDirectory() as tmp:
            for name, part, unit, header in (("a", c[:25], "ms", True), ("b", c[25:], "us", False)):
                part = part.assign(timestamp=part["timestamp"].astype(f"datetime64[{unit}]").astype("int64"))
                part.to_csv(os.path.join(tmp, name + ".csv"), index=False, header=header)
            loaded = load_candles(tmp)
        self.assertTrue((loaded["timestamp"].values == c["timestamp"].values).all())
        np.testing.assert_allclose(loaded["close"], c["close"])
        with self.assertRaises(ValueError):
            validate(c.drop(index=10).reset_index(drop=True), 15)


if __name__ == "__main__":
    unittest.main()
