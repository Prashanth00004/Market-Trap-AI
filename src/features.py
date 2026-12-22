"""Breakout features. Row i uses candles up to and including i, never later ones."""
import numpy as np
import pandas as pd

FEATURES = [
    # candle shape and activity
    "atr_ratio", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "volume_ratio", "vwap_dist_pct", "rsi_14",
    # time of day
    "in_active_killzone", "sin_hour", "cos_hour",
    # the level that was broken
    "high_touches", "low_touches", "side", "beyond_atr",
    # market context (momentum is signed: positive = same way as the breakout)
    "momentum_16", "momentum_96", "volatility_regime",
]


def _touches(values: pd.Series, extreme: pd.Series, lookback: int, tol: float) -> np.ndarray:
    """How many of the previous `lookback` candles sit within `tol` of the extreme."""
    out = np.zeros(len(values))
    if len(values) > lookback:
        windows = np.lib.stride_tricks.sliding_window_view(values.values, lookback)[:-1]
        ext = extreme.values[lookback:, None]
        out[lookback:] = (np.abs(windows - ext) / ext <= tol).sum(axis=1)
    return out


def compute_features(candles: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = candles.reset_index(drop=True).copy()
    lb, tol = cfg["lookback_bars"], cfg["equal_level_tolerance"]
    o, h, l, c, v = (d[k] for k in ("open", "high", "low", "close", "volume"))

    # shift(1): the level is set by earlier candles only
    top, bottom = h.shift(1).rolling(lb).max(), l.shift(1).rolling(lb).min()
    broke_up, broke_down = h > top, l < bottom
    # candles that break both sides are ambiguous and are ignored
    d["side"] = np.where(broke_up & ~broke_down, 1, np.where(broke_down & ~broke_up, -1, 0))
    d["level"] = np.where(d["side"] == 1, top, bottom)

    prev = c.shift(1)
    true_range = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = true_range.rolling(14).mean().replace(0, np.nan)
    rng = (h - l).replace(0, np.nan)
    d["atr_ratio"] = rng / atr
    d["body_ratio"] = (c - o).abs() / rng
    d["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    d["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    d["volume_ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
    vwap = ((h + l + c) / 3 * v).rolling(48).sum() / v.rolling(48).sum().replace(0, np.nan)
    d["vwap_dist_pct"] = c / vwap - 1
    delta = c.diff()
    gain, loss = delta.clip(lower=0).rolling(14).mean(), (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = 100 * gain / (gain + loss).replace(0, np.nan)

    hour = d["timestamp"].dt.hour
    zone = pd.Series(False, index=d.index)
    for start, end in cfg["killzones_utc"]:
        zone |= (hour >= start) & (hour < end) if start <= end else (hour >= start) | (hour < end)
    d["in_active_killzone"] = zone.astype(int)
    angle = 2 * np.pi * (hour + d["timestamp"].dt.minute / 60) / 24
    d["sin_hour"], d["cos_hour"] = np.sin(angle), np.cos(angle)

    d["high_touches"] = _touches(h, top, lb, tol)
    d["low_touches"] = _touches(l, bottom, lb, tol)
    d["beyond_atr"] = d["side"] * (c - d["level"]) / atr
    d["momentum_16"] = d["side"] * c.pct_change(16)
    d["momentum_96"] = d["side"] * c.pct_change(96)
    ret = c.pct_change()
    d["volatility_regime"] = ret.rolling(16).std() / ret.rolling(480).std().replace(0, np.nan)
    d[FEATURES] = d[FEATURES].fillna(0.0)
    return d


def select_breakouts(features: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Candles that broke ONE side and closed beyond it: is this breakout real or a trap?"""
    mask = (features["side"] != 0) & (features["beyond_atr"] >= 0)
    mask &= features.index >= cfg["warmup_bars"]
    return features[mask]


def add_outcomes(features: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add what happened NEXT. For training and scoring only, never as model inputs.

    is_trap     price closed back inside the level within `reentry_bars` candles
    fade_bps    profit before fees of trading against the breakout: enter at the
                next candle's open, exit at the close `hold_bars` candles later
    """
    d = features.copy()
    c = d["close"]
    back = pd.concat(
        [d["side"] * (c.shift(-k) - d["level"]) < 0 for k in range(1, cfg["reentry_bars"] + 1)], axis=1
    ).any(axis=1)
    d["is_trap"] = back.astype(int)
    d["fade_bps"] = -d["side"] * (c.shift(-cfg["hold_bars"]) / d["open"].shift(-1) - 1) * 1e4
    horizon = max(cfg["reentry_bars"], cfg["hold_bars"])
    return d.iloc[: len(d) - horizon]
