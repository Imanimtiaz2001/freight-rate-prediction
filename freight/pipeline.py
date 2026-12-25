"""The one place that wires data, cleaning and the chosen model together."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data import DATA, city_coordinates, clean, daily_market_index, load, market_breaks
from .structural import StructuralModel

# Chosen on the two selection folds only: the shortest ramp within 0.01 MAPE points of
# the best score, because the optimum is flat (scripts/validate.py prints the comparison).
RAMP = dict(ramp_days=45.0, ramp_power=2.0)


@dataclass
class Prepared:
    train: pd.DataFrame
    validation: pd.DataFrame
    december: pd.DataFrame
    daily_index: pd.Series
    breaks: list


def prepare(data: Path = DATA) -> Prepared:
    train, validation = load(data / "train_test.csv"), load(data / "validation.csv")
    december = load(data / "december_chart_inputs.csv")
    coords = city_coordinates(train, validation)
    daily = daily_market_index(train, validation)
    return Prepared(clean(train, coords, daily), clean(validation, coords, daily),
                    clean(december, coords, daily), daily, market_breaks(daily))


def final_model(breaks: list) -> StructuralModel:
    return StructuralModel(breaks=breaks, **RAMP)
