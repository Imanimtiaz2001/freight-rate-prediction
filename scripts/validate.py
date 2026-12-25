"""Compare models on time-ordered folds, then score the chronological holdout.

    python scripts/validate.py        (about 2 minutes on 2 CPU cores)

Writes docs/validation_results.csv and docs/validation_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freight.baselines import Boosted, LaneMedian, StructuralPlusBoost, log_rpm  # noqa: E402
from freight.data import ROOT, daily_market_index, market_breaks  # noqa: E402
from freight.evaluate import HOLDOUT, SELECTION, corrupt_labels, metrics, split  # noqa: E402
from freight.pipeline import RAMP, final_model, prepare  # noqa: E402
from freight.structural import StructuralModel  # noqa: E402

p = prepare()
train, breaks = p.train, p.breaks
print("market regime breaks:", [str(b.date()) for b in breaks])


def reference_predictions(past, future):
    past_breaks = market_breaks(daily_market_index(past))
    return final_model(past_breaks).fit(past).predict(future), past_breaks


folds = {}
for fold in (*SELECTION.values(), *HOLDOUT.values()):
    past, future = split(train, *fold)
    reference, past_breaks = reference_predictions(past, future)
    keep = ~corrupt_labels(future, reference)
    folds[fold] = past, future, past_breaks, keep


def score(make_model, fold):
    past, future, past_breaks, ok = folds[fold]
    predicted = make_model(past_breaks).fit(past).predict(future)
    actual = future["posted_rate"].to_numpy(float)
    clean_m = metrics(actual[ok], predicted[ok])
    raw = metrics(actual, predicted)
    return {**clean_m, "MAPE_all": raw["MAPE"], "MAE_all": raw["MAE"],
            "RMSE_all": raw["RMSE"], "rows": len(future), "rows_filtered": int((~ok).sum())}


# 1. Ramp shape: selection folds only.
print("\nRamp shape, mean MAPE over the selection folds")
grid = {}
for days, power in [(25, 1), (30, 1), (33, 1.25), (38, 1.5), (45, 2), (55, 2.5), (70, 3.5), (90, 5)]:
    grid[f"{days}d^{power}"] = float(np.mean([
        score(lambda steps: StructuralModel(steps, ramp_days=days, ramp_power=power), f)["MAPE"]
        for f in SELECTION.values()]))
    print(f"  {days:>3} days, power {power:<5} {grid[f'{days}d^{power}']:.4f}")
# The optimum is flat, so take the shortest ramp within 0.01 points of the best score.
best = next(k for k in grid if grid[k] <= min(grid.values()) + 0.01)
assert best == f"{RAMP['ramp_days']:g}d^{RAMP['ramp_power']:g}", f"RAMP should be {best}"
print(f"  -> {best}")

# 2. Model comparison.
models = {
    "Lane median": lambda _: LaneMedian(),
    "LightGBM with quote_signal": lambda _: Boosted(signal=True),
    "LightGBM": lambda _: Boosted(),
    "LightGBM + quarter-end feature": lambda _: Boosted(calendar=True),
    "Structural, no regime breaks": lambda _: StructuralModel([], **RAMP),
    "Structural, no lane premium": lambda steps: StructuralModel(steps, lanes=False, **RAMP),
    "Structural + LightGBM residual": StructuralPlusBoost,
    "Structural (chosen)": final_model,
}
rows = []
for fold_name, fold in {**SELECTION, **HOLDOUT}.items():
    for name, make in models.items():
        rows.append({"fold": fold_name, "model": name, **score(make, fold)})
table = pd.DataFrame(rows)
table.to_csv(ROOT / "docs/validation_results.csv", index=False, float_format="%.4f")
for measure in ("MAPE", "MAE", "RMSE", "Bias"):
    print(f"\n{measure} (corrupt labels excluded)")
    print(table.pivot(index="model", columns="fold", values=measure).loc[list(models)].round(2).to_string())
print("\nMAPE / MAE / RMSE with all labels")
all_columns = ["fold", "MAPE_all", "MAE_all", "RMSE_all", "rows", "rows_filtered"]
print(table.loc[table.model.eq("Structural (chosen)"), all_columns].round(2).to_string(index=False))

# 3. Why a random split would mislead: same LightGBM, shuffled five-fold.
fold_id = np.random.default_rng(0).integers(0, 5, len(train))
random_cv = {}
random_keep = np.empty(len(train), dtype=bool)
for k in range(5):
    test = fold_id == k
    reference, _ = reference_predictions(train[~test], train[test])
    random_keep[test] = ~corrupt_labels(train[test], reference)
for name, signal in (("LightGBM with quote_signal", True), ("LightGBM", False)):
    out = np.zeros(len(train))
    for k in range(5):
        out[fold_id == k] = Boosted(signal=signal, calendar=False).fit(train[fold_id != k]).predict(train[fold_id == k])
    random_cv[name] = metrics(train["posted_rate"].to_numpy(float)[random_keep], out[random_keep])["MAPE"]
print("\nRandom five-fold MAPE:", {k: round(float(v), 2) for k, v in random_cv.items()})

# 4. Unseen cities: hide eight cities from training, score only loads that touch them.
cities = np.array(sorted(set(train["pickup"])))
rng = np.random.default_rng(0)
unseen = []
for _ in range(10):
    hidden = set(rng.choice(cities, 8, replace=False))
    past, future = split(train, *HOLDOUT["Holdout (Sep-Oct)"])
    touch = lambda d: d["pickup"].isin(hidden) | d["delivery"].isin(hidden)  # noqa: E731
    test = future[touch(future)]
    guess, _ = reference_predictions(past[~touch(past)], test)
    ok = ~corrupt_labels(test, guess)
    unseen.append(metrics(test["posted_rate"].to_numpy(float)[ok], guess[ok])["MAPE"])
print(f"Unseen-city MAPE on the holdout: mean {np.mean(unseen):.2f}, worst of 10 draws {max(unseen):.2f}")

# 5. The holdout spans a market step (3 Oct) that no model trained on August could know.
#    November-December has no new step, so the closer rehearsal is a forecast made once
#    the current regime has been seen: train to 10 October, score the rest of the month.
past, future = split(train, "2025-10-11", "2025-11-01")
reference, _ = reference_predictions(past, future)
ok = ~corrupt_labels(future, reference)
actual = future["posted_rate"].to_numpy(float)[ok]
rehearsal = metrics(actual, reference[ok])
within = 100 * np.abs(reference[ok] / actual - 1)
rehearsal["within_90pct"] = float(np.quantile(within, 0.9))
print("Current-regime rehearsal (11-31 Oct):", {k: round(float(v), 3) for k, v in rehearsal.items()})

# 6. How much do the November-December prices depend on the training window?
full = final_model(breaks).fit(train)
corrupt = corrupt_labels(train, full.predict(train))
print(f"Flagged development labels: {corrupt.sum()} of {len(train)} ({corrupt.mean():.2%})")
base = full.predict(p.validation)
window = {}
for start in ("2025-02-01", "2025-04-01", "2025-06-01", "2025-07-25"):
    recent = [b for b in breaks if b > pd.Timestamp(start)]
    other = final_model(recent).fit(train[train["date"] >= start]).predict(p.validation)
    window[start] = 100 * float(np.mean(other / base - 1))
print("Mean change in Nov-Dec prices by training start (%):", {k: round(v, 2) for k, v in window.items()})

# 7. Are the effects stable? Fit three non-overlapping market regimes separately.
edges = [pd.Timestamp("2025-01-01"), *breaks[:2], pd.Timestamp("2025-11-01")]
stability = {}
for label, lo, hi in zip(("1 Jan to 15 Apr", "16 Apr to 24 Jul", "25 Jul to 31 Oct"), edges[:-1], edges[1:]):
    inside = [b for b in breaks if lo < b < hi]
    part = final_model(inside).fit(train[(train["date"] >= lo) & (train["date"] < hi)])
    stability[label] = {k: round(part.effect(k), 4) for k in
                        ("market", "drift_per_year", "ramp Dry Van", "ramp Flatbed", "ramp Reefer")}
print("\nEffects fitted separately on three periods (log points)")
print(pd.DataFrame(stability).T.to_string())

# 8. Corroborating evidence for the flagged labels: where quote_signal tracks the price,
#    it stays with the model's price on those rows, not with the posted one.
tracking = train["date"].dt.month.isin([1, 2, 3, 6, 9]).to_numpy() & corrupt
model_rpm = (full.predict(train) / train["distance"]).to_numpy()
posted_rpm = (train["posted_rate"] / train["distance"]).to_numpy()
signal = train["quote_signal"].to_numpy()
evidence = {"rows": int(tracking.sum()),
            "median_gap_signal_vs_model": float(np.median(np.abs(signal - model_rpm)[tracking])),
            "median_gap_signal_vs_posted": float(np.median(np.abs(signal - posted_rpm)[tracking]))}
print("\nquote_signal on flagged rows (rate per mile):", {k: round(v, 3) for k, v in evidence.items()})

# 9. Does quote_signal carry anything in November-December? Compare with the model price.
future_rpm = base / p.validation["distance"].to_numpy(float)
centre = 2.075   # the point the signal mirrors around in its inverted months
future_signal = p.validation["quote_signal"].to_numpy(float)
nov_dec = {"corr": float(np.corrcoef(future_signal, future_rpm)[0, 1]),
           "corr_abs": float(np.corrcoef(np.abs(future_signal - centre), np.abs(future_rpm - centre))[0, 1])}
print("quote_signal vs model price in Nov-Dec:", {k: round(v, 3) for k, v in nov_dec.items()})

# 10. No market step falls inside the forecast window.
gap = (p.daily_index - p.daily_index.shift(7)).abs()
print(f"largest weekly index move in Nov-Dec: {gap['2025-11-01':].max():.3f} (a step is > 0.07)")
assert not [b for b in breaks if b >= pd.Timestamp("2025-11-01")]

summary = {"breaks": [str(b.date()) for b in breaks], "corrupt": int(corrupt.sum()),
           "ramp_grid_mape": grid, "random_cv_mape": random_cv,
           "unseen_city_mape": {"mean": float(np.mean(unseen)), "worst": float(max(unseen))},
           "effect_stability": stability, "corrupt_label_evidence": evidence,
           "quote_signal_nov_dec": nov_dec, "current_regime_rehearsal": rehearsal, "training_window_shift_pct": window,
           "noise_floor_log_sd": full.lane_noise_, "lane_sd": full.lane_sd_}
(ROOT / "docs/validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
