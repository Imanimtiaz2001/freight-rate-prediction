"""Structural (additive, penalised) model of log rate per mile.

    log(rate / mile) = distance curve + weight curve + equipment
                     + drift + market index + market regime
                     + quarter-end ramp (by equipment)
                     + pickup and delivery location value
                     + directional lane premium + noise

Each term exists because it was visible in the data, and each one has a defined
behaviour outside the training range. That is the point of the model: the loads
to be priced lie in two future months and include cities never seen in training.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import EQUIPMENT, TARGET, quarter_end_gap

ORIGIN = pd.Timestamp("2025-01-01")
DIST_KNOTS = np.log([120, 200, 350, 600, 1000, 1700, 2500])
WEIGHT_KNOTS = np.array([12, 16, 20, 24, 28, 32, 36, 40, 44], float)


def _hinges(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    return np.column_stack([x] + [np.maximum(x - k, 0.0) for k in knots])


def _kernel(a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
    """Matern-3/2 kernel on degrees, longitude scaled to match latitude distance."""
    scale = np.array([1.0, np.cos(np.radians(36.0))])
    r = np.sqrt((((a[:, None] - b[None]) * scale) ** 2).sum(-1)) * np.sqrt(3) / length
    return (1 + r) * np.exp(-r)


@dataclass
class StructuralModel:
    breaks: list = field(default_factory=list)   # market regime dates, label-free
    ramp_days: float = 38.0        # how long before quarter end prices start to move
    ramp_power: float = 1.5        # curvature of the ramp
    length: float = 8.0            # spatial smoothness, degrees
    surface_sd: float = 0.04       # prior sd of the smooth location surface
    city_sd: float = 0.005         # prior sd of a city's own deviation from it
    outlier_log: float = 0.4       # |log error| above which a label is corrupt
    lanes: bool = True

    # ---- design -----------------------------------------------------------
    def ramp(self, date: pd.Series) -> np.ndarray:
        gap = quarter_end_gap(date).to_numpy(float)
        return np.clip(1 - gap / self.ramp_days, 0, None) ** self.ramp_power

    def _fixed(self, d: pd.DataFrame) -> np.ndarray:
        n = len(d)
        ld = np.log(d["distance"].to_numpy(float))
        weight = d["weight"].fillna(self.weight_fill_).to_numpy(float) / 1000
        market = d["market_index"].to_numpy(float) - 1
        ramp = self.ramp(d["date"])
        terms = {"base": np.ones(n)}
        for i, col in enumerate(_hinges(ld - 6.8, DIST_KNOTS - 6.8).T):
            terms[f"distance_{i}"] = col
        for i, col in enumerate(_hinges(weight - 31, WEIGHT_KNOTS - 31).T):
            terms[f"weight_{i}"] = col
        terms["drift_per_year"] = (d["date"] - ORIGIN).dt.days.to_numpy(float) / 365
        terms["market"] = market
        terms["market_x_distance"] = market * (ld - 6.8)
        for name in EQUIPMENT:
            is_type = (d["equipment"] == name).to_numpy(float)
            terms[f"ramp {name}"] = is_type * ramp
            if name != EQUIPMENT[0]:
                terms[f"type {name}"] = is_type
        # Cumulative steps: a regime not seen in training simply inherits the last level.
        for b in self.breaks:
            terms[f"step {b.date()}"] = (d["date"] >= b).to_numpy(float)
        self.terms_ = list(terms)
        return np.column_stack(list(terms.values()))

    def effect(self, name: str) -> float:
        """Coefficient of a named fixed term, on the log scale."""
        return float(self.coef_[self.terms_.index(name)])

    def _location(self, d: pd.DataFrame) -> np.ndarray:
        blocks = []
        for side in ("pickup", "delivery"):
            xy = d[[f"{side}_lat", f"{side}_lon"]].to_numpy(float)
            uniq, inv = np.unique(xy, axis=0, return_inverse=True)
            blocks.append((_kernel(uniq, self.centres_, self.length) @ self.whiten_)[inv.ravel()])
        own = [d[side].to_numpy()[:, None] == self.cities_[None] for side in ("pickup", "delivery")]
        return np.hstack([blocks[0] + blocks[1], blocks[0] - blocks[1],
                          own[0].astype(float), own[1].astype(float)])

    def _design(self, d: pd.DataFrame) -> np.ndarray:
        return np.hstack([self._fixed(d), self._location(d)])

    # ---- fit / predict ----------------------------------------------------
    def fit(self, d: pd.DataFrame) -> "StructuralModel":
        self.weight_fill_ = float(d["weight"].median())
        places = pd.concat([d[[s, f"{s}_lat", f"{s}_lon"]].set_axis(["c", "lat", "lon"], axis=1)
                            for s in ("pickup", "delivery")]).drop_duplicates("c").sort_values("c")
        self.cities_ = places["c"].to_numpy()
        self.centres_ = places[["lat", "lon"]].to_numpy(float)
        gram = _kernel(self.centres_, self.centres_, self.length)
        self.whiten_ = np.linalg.inv(np.linalg.cholesky(gram + 1e-6 * np.eye(len(gram)))).T

        x = self._design(d)
        y = np.log(d[TARGET].to_numpy(float) / d["distance"].to_numpy(float))
        n_city = len(self.cities_)
        n_fixed = x.shape[1] - 4 * n_city
        # Prior sd per column. Fixed effects are effectively unpenalised.
        prior = np.concatenate([np.full(n_fixed, 10.0), np.full(n_city, self.surface_sd),
                                np.full(n_city, self.surface_sd / 4), np.full(2 * n_city, self.city_sd)])
        keep = np.abs(y - np.median(y)) < 1.0
        noise = 0.02
        for _ in range(6):
            a = x[keep]
            lhs = a.T @ a + np.diag(noise ** 2 / prior ** 2)
            self.coef_ = np.linalg.solve(lhs, a.T @ y[keep])
            error = y - x @ self.coef_
            new = np.abs(error) < self.outlier_log
            noise = float(error[new].std())
            if (new == keep).all():
                break
            keep = new
        self.inlier_ = keep
        self.noise_ = noise
        self.lane_: dict = {}
        if self.lanes:
            self._fit_lanes(d.loc[keep], error[keep])
        return self

    def _fit_lanes(self, d: pd.DataFrame, error: np.ndarray) -> None:
        """Empirical-Bayes lane premium: sum(error) / (n + noise/lane variance)."""
        group = pd.Series(error, index=d.index).groupby([d["pickup"], d["delivery"]])
        size, mean = group.size(), group.mean()
        within = float(((error - group.transform("mean")) ** 2).sum() / (len(d) - len(size)))
        between = float(((mean ** 2 - within / size) * size).sum() / size.sum())
        self.lane_shrink_ = within / max(between, 1e-7)
        self.lane_noise_ = within ** 0.5
        self.lane_sd_ = max(between, 0) ** 0.5
        self.lane_ = (group.sum() / (size + self.lane_shrink_)).to_dict()

    def predict_log(self, d: pd.DataFrame) -> np.ndarray:
        base = self._design(d) @ self.coef_
        if self.lane_:
            base = base + np.array([self.lane_.get(k, 0.0) for k in zip(d["pickup"], d["delivery"])])
        return base

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(d)) * d["distance"].to_numpy(float)
