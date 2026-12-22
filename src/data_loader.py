"""Load Binance kline files (.csv or .zip, with or without a header row)."""
from pathlib import Path

import pandas as pd

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _read(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, usecols=range(6), low_memory=False)
    raw.columns = COLUMNS
    if not str(raw.iloc[0, 0]).isdigit():
        raw = raw.iloc[1:]
    raw = raw.astype(float)
    # Binance spot files switched from milliseconds to microseconds in 2025.
    unit = "us" if raw["timestamp"].iloc[0] > 1e14 else "ms"
    raw["timestamp"] = pd.to_datetime(raw["timestamp"].astype("int64"), unit=unit)
    return raw


def load_candles(folder: str, candle_minutes: int = 15) -> pd.DataFrame:
    files = sorted(p for p in Path(folder).iterdir() if p.suffix in {".csv", ".zip"})
    if not files:
        raise FileNotFoundError(f"No .csv or .zip candle files in {folder}")
    df = pd.concat([_read(p) for p in files], ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    validate(df, candle_minutes)
    return df


def validate(df: pd.DataFrame, candle_minutes: int) -> None:
    """Stop on bad data instead of silently training on it."""
    if df.isna().any().any():
        raise ValueError("Missing values in the candle data")
    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate candles (is the same month there as .csv and .zip?)")
    steps = df["timestamp"].diff().dropna()
    gaps = steps[steps != pd.Timedelta(minutes=candle_minutes)]
    if len(gaps):
        raise ValueError(f"{len(gaps)} gap(s) in the data, first at {df['timestamp'][gaps.index[0]]}")
    body = df[["open", "close"]]
    if ((df["high"] < body.max(axis=1)) | (df["low"] > body.min(axis=1))).any():
        raise ValueError("A candle has a high/low that does not contain its open/close")
