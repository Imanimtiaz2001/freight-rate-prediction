"""Checks on cleaning, leakage, robustness and the submitted files.  Run: pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freight.data import clean, city_coordinates, load, quarter_end_gap  # noqa: E402
from freight.evaluate import HOLDOUT, SELECTION, split  # noqa: E402
from freight.pipeline import final_model, prepare  # noqa: E402


@pytest.fixture(scope="module")
def p():
    return prepare()


@pytest.fixture(scope="module")
def model(p):
    return final_model(p.breaks).fit(p.train)


# --- cleaning -------------------------------------------------------------
def test_cleaning_repairs_without_dropping_rows(p):
    assert (len(p.train), len(p.validation), len(p.december)) == (48_000, 12_000, 31)
    for frame in (p.train, p.validation, p.december):
        assert (frame["weight"].dropna() > 0).all()
        assert frame["market_index"].notna().all()
        assert frame[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].notna().all().all()


def test_quarter_end_gap():
    days = pd.Series(pd.to_datetime(["2025-03-31", "2025-04-01", "2025-12-01", "2025-12-31"]))
    assert quarter_end_gap(days).tolist() == [0, 90, 30, 0]


def test_market_breaks_come_from_the_index_and_none_fall_in_the_forecast(p):
    assert [str(b.date()) for b in p.breaks] == ["2025-04-16", "2025-07-25", "2025-10-03"]


def test_bad_input_is_rejected(tmp_path, p):
    raw = pd.read_csv(ROOT / "data/validation.csv").head(5)
    for column, value in (("equipment", "Tanker"), ("distance", 0.0), ("date", "not a date")):
        broken = raw.astype({column: object}).copy()
        broken.loc[0, column] = value
        broken.to_csv(tmp_path / "x.csv", index=False)
        with pytest.raises(ValueError):
            load(tmp_path / "x.csv")
    unknown = load(ROOT / "data/december_chart_inputs.csv").assign(pickup="Atlantis")
    with pytest.raises(ValueError):
        clean(unknown, city_coordinates(p.train), p.daily_index)


# --- leakage --------------------------------------------------------------
def test_folds_never_train_on_the_future(p):
    for start, end in {**SELECTION, **HOLDOUT}.values():
        past, future = split(p.train, start, end)
        assert past["date"].max() < pd.Timestamp(start) <= future["date"].min()


def test_quote_signal_cannot_change_a_prediction(p, model):
    noisy_train = p.train.assign(quote_signal=np.random.default_rng(0).normal(size=len(p.train)))
    noisy = p.validation.assign(quote_signal=99.0)
    refit = final_model(p.breaks).fit(noisy_train)
    np.testing.assert_array_equal(refit.predict(noisy), model.predict(p.validation))


# --- robustness -----------------------------------------------------------
def test_prediction_does_not_depend_on_row_order_or_batch(p, model):
    full = pd.Series(model.predict(p.validation), index=p.validation.index)
    part = p.validation.sample(500, random_state=1)
    np.testing.assert_allclose(model.predict(part), full[part.index], rtol=1e-10)


def test_extra_corrupt_labels_barely_move_predictions(p, model):
    dirty = p.train.copy()
    hit = dirty.sample(frac=0.03, random_state=2).index
    dirty.loc[hit, "posted_rate"] *= np.where(np.arange(len(hit)) % 2, 0.3, 4.0)
    shifted = final_model(p.breaks).fit(dirty).predict(p.validation)
    ratio = shifted / model.predict(p.validation) - 1
    assert abs(ratio.mean()) < 0.001                      # no overall shift
    assert np.quantile(np.abs(ratio), 0.99) < 0.015       # rare lanes lose a few loads, no more


def test_missing_weight_and_unseen_city_give_sane_prices(p, model):
    v = p.validation
    rpm = model.predict(v) / v["distance"]
    known = set(p.train["pickup"])
    unseen = ~v["pickup"].isin(known) | ~v["delivery"].isin(known)
    assert unseen.sum() == 1_447 and v["weight"].isna().sum() == 165
    for group in (unseen, v["weight"].isna()):
        assert abs(rpm[group].median() / rpm[~group].median() - 1) < 0.03
        assert rpm[group].between(1.5, 4.0).all()


def test_pricing_behaves_as_expected(p, model):
    row = p.december.iloc[[15]]
    price = lambda **change: float(model.predict(row.assign(**change))[0])  # noqa: E731
    assert price(distance=300.0) < price() < price(distance=450.0)
    assert price(weight=15_000.0) < price() < price(weight=45_000.0)
    assert price() < price(equipment="Flatbed") and price() < price(equipment="Reefer")
    assert price(market_index=0.8) < price(market_index=1.1)


def test_effects_agree_across_separate_periods(p):
    """Market, drift and quarter-end effects are re-estimated on two halves of the year."""
    t = p.train
    first = final_model([b for b in p.breaks if b < pd.Timestamp("2025-06-01")]).fit(t[t["date"] < "2025-06-01"])
    second = final_model([b for b in p.breaks if b >= pd.Timestamp("2025-06-01")]).fit(t[t["date"] >= "2025-06-01"])
    for term, tolerance in (("market", 0.01), ("drift_per_year", 0.02), ("ramp Dry Van", 0.006),
                            ("ramp Flatbed", 0.006), ("ramp Reefer", 0.006)):
        assert abs(first.effect(term) - second.effect(term)) < tolerance, term


def test_december_file_changes_only_the_prediction_column():
    chart = pd.read_csv(ROOT / "data/december_chart_inputs.csv", dtype=str)
    assert list(chart.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    fixed = chart.drop(columns=["date", "predicted_rate"]).drop_duplicates()
    assert fixed.values.tolist() == [["Lexington", "Fort Wayne", "360", "Dry Van", "32000"]]
    assert chart["date"].tolist() == [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-12-01", "2025-12-31")]


# --- deliverables ---------------------------------------------------------
def test_submitted_files_match_a_fresh_run_and_pass_the_scorer(tmp_path, p, model):
    submitted = pd.read_csv(ROOT / "validation_predictions.csv")
    assert list(submitted.columns) == ["load_id", "predicted_rate"]
    assert submitted["load_id"].tolist() == pd.read_csv(
        ROOT / "data/validation_predictions_template.csv")["load_id"].tolist()
    fresh = pd.Series(model.predict(p.validation), index=p.validation["load_id"])
    np.testing.assert_allclose(submitted["predicted_rate"], fresh[submitted["load_id"]], atol=0.011)
    chart = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    np.testing.assert_allclose(chart["predicted_rate"], model.predict(p.december), atol=0.011)
    done = subprocess.run([sys.executable, "score.py", "--predictions", "validation_predictions.csv",
                           "--december-predictions", "data/december_chart_inputs.csv",
                           "--output-dir", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "candidate_december.png").stat().st_size > 10_000
