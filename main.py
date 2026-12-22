"""Market Trap AI.

python main.py train   [folder]   walk-forward test, then save a model trained on all of it
python main.py test    <folder>   score the SAVED model on data it has never seen
python main.py predict [folder]   check the latest closed candle
"""
import json
import sys

import pandas as pd

from src.data_loader import load_candles
from src.evaluate import report, walk_forward
from src.features import add_outcomes, compute_features, select_breakouts
from src.model import TrapModel

MODEL = "models/trap_model.json"


def events_from(folder: str, cfg: dict) -> pd.DataFrame:
    features = compute_features(load_candles(folder, cfg["candle_minutes"]), cfg)
    return select_breakouts(add_outcomes(features, cfg), cfg)


def show_and_save(result: dict, path: str) -> None:
    print(json.dumps(result, indent=2))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved {path}")


def train(folder: str, cfg: dict) -> None:
    events = events_from(folder, cfg)
    show_and_save(report(walk_forward(events, cfg), cfg), "reports/walk_forward.json")
    TrapModel.fit(events, cfg).save(MODEL)
    print(f"Saved {MODEL}")


def test(folder: str, cfg: dict) -> None:
    model = TrapModel.load(MODEL)
    events = events_from(folder, cfg)
    start, end = map(pd.Timestamp, model.trained_on)
    if events["timestamp"].between(start, end).any():
        sys.exit(f"This folder overlaps the training data ({start} to {end}), so the test would not be fair.")
    scored = events.assign(prob=model.predict(events), threshold=model.threshold, majority=1)
    show_and_save(report(scored, cfg), "reports/unseen_data.json")


def predict(folder: str, cfg: dict) -> None:
    features = compute_features(load_candles(folder, cfg["candle_minutes"]), cfg)
    last = select_breakouts(features, cfg).loc[lambda d: d.index == features.index[-1]]
    print("Latest candle:", features["timestamp"].iloc[-1], "UTC, close", features["close"].iloc[-1])
    if last.empty:
        print("No breakout closed beyond the level on this candle.")
        return
    model = TrapModel.load(MODEL)
    p = float(model.predict(last)[0])
    up = last["side"].iloc[0] == 1
    print(f"Broke {'above' if up else 'below'} {last['level'].iloc[0]:.1f}. Trap probability: {p:.0%}")
    print("Confident trap signal (paper trade only)" if p >= model.threshold else "No confident signal")


if __name__ == "__main__":
    commands = {"train": train, "test": test, "predict": predict}
    args = sys.argv[1:]
    if not args or args[0] not in commands or (args[0] == "test" and len(args) < 2):
        sys.exit(__doc__)
    with open("config.json", encoding="utf-8") as f:
        config = json.load(f)
    commands[args[0]](args[1] if len(args) > 1 else "data/raw", config)
