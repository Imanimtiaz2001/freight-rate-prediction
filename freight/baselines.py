"""Reference models that the structural model has to beat."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import EQUIPMENT, TARGET, quarter_end_gap
from .structural import ORIGIN, StructuralModel

LGB_PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=63, min_child_samples=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=7,
                  deterministic=True, force_row_wise=True, num_threads=2, verbose=-1)


def log_rpm(d: pd.DataFrame) -> np.ndarray:
    return np.log(d[TARGET].to_numpy(float) / d["distance"].to_numpy(float))


class LaneMedian:
    """Median rate per mile for the lane and equipment, falling back to distance bands."""

    bins = [0, 150, 300, 600, 1000, 1500, 2200, np.inf]

    def fit(self, d):
        rpm = d[TARGET] / d["distance"]
        band = pd.cut(d["distance"], self.bins, labels=False)
        self.lane = rpm.groupby([d["pickup"], d["delivery"], d["equipment"]]).median().to_dict()
        self.band = rpm.groupby([band, d["equipment"]]).median().to_dict()
        return self

    def predict(self, d):
        band = pd.cut(d["distance"], self.bins, labels=False)
        rpm = [self.lane.get((p, q, e), self.band[(b, e)])
               for p, q, e, b in zip(d["pickup"], d["delivery"], d["equipment"], band)]
        return np.array(rpm) * d["distance"].to_numpy(float)


class Boosted:
    """LightGBM on log rate per mile. `signal` adds quote_signal, `calendar` adds quarter-end."""

    def __init__(self, signal=False, calendar=False, rounds=600):
        self.signal, self.calendar, self.rounds = signal, calendar, rounds

    def features(self, d):
        x = pd.DataFrame({
            "log_distance": np.log(d["distance"]), "weight": d["weight"],
            "equipment": d["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}),
            "market_index": d["market_index"], "pickup_lat": d["pickup_lat"],
            "pickup_lon": d["pickup_lon"], "delivery_lat": d["delivery_lat"],
            "delivery_lon": d["delivery_lon"], "day": (d["date"] - ORIGIN).dt.days,
            "weekday": d["date"].dt.dayofweek})
        if self.calendar:
            x["quarter_end_gap"] = quarter_end_gap(d["date"])
        if self.signal:
            x["quote_signal"] = d["quote_signal"]
        return x

    def fit(self, d):
        self.model = lgb.train(LGB_PARAMS, lgb.Dataset(self.features(d), log_rpm(d)), self.rounds)
        return self

    def predict(self, d):
        return np.exp(self.model.predict(self.features(d))) * d["distance"].to_numpy(float)


class StructuralPlusBoost:
    """Structural model with LightGBM fitted to whatever it left unexplained."""

    def __init__(self, breaks, rounds=150):
        self.base, self.rounds = StructuralModel(breaks), rounds
        self.tree = Boosted(calendar=True)

    def features(self, d):
        return self.tree.features(d).drop(columns=["day"])   # no day: trees cannot extrapolate it

    def fit(self, d):
        self.base.fit(d)
        ok = self.base.inlier_
        left = log_rpm(d) - self.base.predict_log(d)
        params = {**LGB_PARAMS, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 200}
        self.model = lgb.train(params, lgb.Dataset(self.features(d)[ok], left[ok]), self.rounds)
        return self

    def predict(self, d):
        return self.base.predict(d) * np.exp(self.model.predict(self.features(d)))
