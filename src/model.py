"""Logistic regression trap model, saved as readable JSON."""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES


class TrapModel:
    def __init__(self, mean, scale, coef, intercept, threshold, trained_on=None):
        self.mean, self.scale, self.coef = (np.asarray(x, dtype=float) for x in (mean, scale, coef))
        self.intercept, self.threshold = float(intercept), float(threshold)
        self.trained_on = trained_on

    @classmethod
    def fit(cls, events: pd.DataFrame, cfg: dict) -> "TrapModel":
        scaler = StandardScaler().fit(events[FEATURES].values)
        lr = LogisticRegression(C=cfg["logistic_C"], max_iter=2000)
        with warnings.catch_warnings():
            # scikit-learn 1.10+ renames C to alpha; C works in every version we allow
            warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
            lr.fit(scaler.transform(events[FEATURES].values), events["is_trap"])
        span = [str(events["timestamp"].min()), str(events["timestamp"].max())]
        model = cls(scaler.mean_, scaler.scale_, lr.coef_[0], lr.intercept_[0], 1.0, span)
        # "confident" = the top share of scores seen in training
        model.threshold = float(np.quantile(model.predict(events), cfg["signal_quantile"]))
        return model

    def predict(self, events: pd.DataFrame) -> np.ndarray:
        z = (events[FEATURES].values - self.mean) / self.scale
        return 1 / (1 + np.exp(-(z @ self.coef + self.intercept)))

    def save(self, path: str) -> None:
        data = {
            "trained_on": self.trained_on, "features": FEATURES, "threshold": self.threshold,
            "intercept": self.intercept, "coef": self.coef.tolist(),
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TrapModel":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d["features"] != FEATURES:
            raise ValueError("The saved model uses different features; run `python main.py train`")
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d["threshold"], d["trained_on"])
