"""Time-ordered validation: every fold trains on the past and scores the future."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TARGET

# Two model-selection folds, then a final holdout that is scored after the choice is fixed.
# Each window is two months long, the same horizon as the November-December loads.
SELECTION = {"Fold 1 (May-Jun)": ("2025-05-01", "2025-07-01"),
             "Fold 2 (Jul-Aug)": ("2025-07-01", "2025-09-01")}
HOLDOUT = {"Holdout (Sep-Oct)": ("2025-09-01", "2025-11-01")}


def split(d: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = d[d["date"] < start]
    test = d[(d["date"] >= start) & (d["date"] < end)]
    assert train["date"].max() < test["date"].min()
    return train, test


def corrupt_labels(d: pd.DataFrame, reference: np.ndarray) -> np.ndarray:
    """Labels off by more than a factor of 1.5 from a reference price.

    Real loads sit within about 10% of it and corrupt ones start beyond a factor of
    two, so any cut in the empty gap between them flags the same rows.
    """
    return np.abs(np.log(d[TARGET].to_numpy(float) / reference)) > 0.4


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "MAPE": 100 * np.abs(error / actual).mean(),
            "Bias": 100 * error.sum() / actual.sum(),
            "R2": 1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum()}
