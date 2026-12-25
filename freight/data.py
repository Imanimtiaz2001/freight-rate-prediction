"""Loading, schema checks and label-free cleaning.

Nothing in this module looks at `posted_rate`, so every step can be applied to
training, validation and December rows alike without leaking the target.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = "posted_rate"
EQUIPMENT = ("Dry Van", "Flatbed", "Reefer")
REQUIRED = ("pickup", "delivery", "distance", "equipment", "weight", "date")


def load(path: Path | str) -> pd.DataFrame:
    """Read a loads file and fail loudly on anything the models cannot handle."""
    frame = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    if frame["date"].isna().any():
        raise ValueError(f"{path}: missing dates")
    if not (frame["distance"] > 0).all():
        raise ValueError(f"{path}: distance must be positive")
    unknown = set(frame["equipment"]) - set(EQUIPMENT)
    if unknown:
        raise ValueError(f"{path}: unknown equipment {sorted(unknown)}")
    return frame


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, taken from the supplied files.

    The supplied coordinates are shifted from real-world geography, so they are
    only ever compared with each other, never with an external gazetteer.
    """
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            if f"{side}_lat" in frame:
                part = frame[[side, f"{side}_lat", f"{side}_lon"]].drop_duplicates()
                parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    table = pd.concat(parts).drop_duplicates()
    if table["city"].duplicated().any():
        raise ValueError("a city has more than one coordinate pair")
    return table.set_index("city").sort_index()


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Median market index per calendar day (a covariate, so no label is used)."""
    parts = [f[["date", "market_index"]] for f in frames if "market_index" in f]
    return pd.concat(parts).groupby("date")["market_index"].median().sort_index()


def market_breaks(daily: pd.Series, threshold: float = 0.07) -> list[pd.Timestamp]:
    """Dates on which the market index steps to a new level.

    The index has a strong weekly cycle, so each day is compared with the same
    weekday one week earlier. A genuine step keeps that gap open for a full week;
    a break is the first day of such a run.
    """
    gap = (daily - daily.shift(7)).abs() > threshold
    breaks: list[pd.Timestamp] = []
    for date in daily.index[gap]:
        if not breaks or (date - breaks[-1]).days >= 14:
            breaks.append(date)
    return breaks


def clean(frame: pd.DataFrame, coords: pd.DataFrame, daily: pd.Series) -> pd.DataFrame:
    """Repair the known data-quality issues. Row count and order never change."""
    out = frame.copy()
    # Negative weights mirror the positive range exactly: a sign error.
    out["weight"] = out["weight"].abs()
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            if f"{side}_{axis}" not in out:
                out[f"{side}_{axis}"] = out[side].map(coords[axis])
    if out[["pickup_lat", "delivery_lat"]].isna().any().any():
        raise ValueError("a city has no known coordinates")
    # Missing market index (and the December file, which has none) -> that day's median.
    day_value = out["date"].map(daily)
    if "market_index" in out:
        out["market_index"] = out["market_index"].fillna(day_value)
    else:
        out["market_index"] = day_value
    if out["market_index"].isna().any():
        raise ValueError("no market index available for some dates")
    return out


def quarter_end_gap(date: pd.Series) -> pd.Series:
    """Days left until the last day of the calendar quarter (0 on that day)."""
    return (date.dt.to_period("Q").dt.end_time.dt.normalize() - date).dt.days
