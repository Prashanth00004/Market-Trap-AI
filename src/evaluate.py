"""Walk-forward testing and scoring."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from src.model import TrapModel


def walk_forward(events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Score each month with a model trained only on earlier months."""
    month = events["timestamp"].dt.to_period("M")
    embargo = max(cfg["reentry_bars"], cfg["hold_bars"])
    parts = []
    for m in sorted(month.unique())[cfg["first_test_month_index"]:]:
        test = events[month == m]
        # embargo: training outcomes must be finished before the test month starts
        train = events[(month < m) & (events.index < test.index.min() - embargo)]
        model = TrapModel.fit(train, cfg)
        parts.append(test.assign(prob=model.predict(test), threshold=model.threshold,
                                 majority=int(train["is_trap"].mean() >= 0.5)))
    if not parts:
        raise ValueError("Not enough months of data for a walk-forward test")
    return pd.concat(parts)


def pick_trades(scored: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Confident signals, holding at most one position at a time."""
    keep, free_from = [], -1
    for i in scored.index[scored["prob"] >= scored["threshold"]]:
        if i >= free_from:
            keep.append(i)
            free_from = i + cfg["hold_bars"]
    trades = scored.loc[keep].copy()
    trades["net_bps"] = trades["fade_bps"] - cfg["round_trip_fee_bps"]
    return trades


def report(scored: pd.DataFrame, cfg: dict) -> dict:
    y, p = scored["is_trap"], scored["prob"]
    trades = pick_trades(scored, cfg)
    out = {
        "period": [str(scored["timestamp"].min()), str(scored["timestamp"].max())],
        "breakouts": len(scored),
        "trap_rate": round(float(y.mean()), 3),
        "roc_auc": round(float(roc_auc_score(y, p)), 3),
        "accuracy": round(float(accuracy_score(y, p >= 0.5)), 3),
        "accuracy_always_same_answer": round(float(accuracy_score(y, scored["majority"])), 3),
        "precision": round(float(precision_score(y, p >= 0.5, zero_division=0)), 3),
        "recall": round(float(recall_score(y, p >= 0.5, zero_division=0)), 3),
        "trades": len(trades),
    }
    if len(trades):
        net = trades["net_bps"]
        equity = np.r_[0.0, net.cumsum().values]
        by_day = net.groupby(trades["timestamp"].dt.date).agg(["sum", "size"]).values
        pick = np.random.default_rng(0).integers(0, len(by_day), (3000, len(by_day)))
        sums = by_day[pick].sum(axis=1)
        low, high = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
        out |= {
            "win_rate_after_fees": round(float((net > 0).mean()), 3),
            "avg_net_pct_per_trade": round(float(net.mean()) / 100, 3),
            "avg_net_pct_95ci": [round(float(low) / 100, 3), round(float(high) / 100, 3)],
            "max_drawdown_pct": round(float((np.maximum.accumulate(equity) - equity).max()) / 100, 2),
            "avg_net_pct_by_month": {
                str(m): round(float(g.mean()) / 100, 3)
                for m, g in net.groupby(trades["timestamp"].dt.to_period("M"))
            },
        }
    return out
