# Freight Rate Prediction

Prices 12,000 truckloads for November and December 2025 from ten months of labelled loads (January to October 2025).

Author: Iman Imtiaz

**Result.** September–October chronological holdout MAPE was **1.37%** after filtering 144 flagged labels and **3.90%** across all 9,523 rows. The best tree baseline scored 1.95% on the filtered rows. These figures are development results.

## Run it

Python 3.10 or newer. The prediction files reproduced exactly on tested dependency sets for Python 3.10, 3.12 and 3.13.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python scripts/predict.py       # trains, writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Optional:

```bash
python scripts/validate.py      # model comparison, about 1 minute
python scripts/figures.py       # report figures
python -m pytest -q             # 13 tests
```

The prediction step is deterministic: a fresh run reproduces the committed files.

## How it was checked

- **Forward validation.** Two selection folds and a chronological holdout, each a two-month forecast. Each fold builds its own earlier-data reference to flag anomalous labels for filtered scoring. September and October were included in initial exploration. Both filtered and all-row errors are in `docs/validation_results.csv`.
- **Current market level:** trained to 10 October and scored on 11-31 October, the error is 1.18%, and 90% of prices fall within 2.4% of the prediction.
- **Stable effects:** the market, trend and quarter-end effects were fitted separately on three periods of the year and agree closely.
- **Residual check.** Adding a residual tree produced very similar holdout error. The additive model underpredicted on average in October following the market step.
- **Unseen cities:** hiding eight random cities gives 1.56% error on the loads that touch them.
- **Tests:** 13 automated tests cover cleaning, leakage, robustness and the output files. They also run on every push (`.github/workflows/tests.yml`).

## What is where

| Path | Purpose |
|---|---|
| `freight/data.py` | Loading, schema checks, label-free cleaning, market regime detection |
| `freight/structural.py` | The chosen model |
| `freight/baselines.py` | Lane median and LightGBM models it is compared with |
| `freight/evaluate.py` | Time-ordered folds and metrics |
| `freight/pipeline.py` | Wires data and model together; holds the two chosen settings |
| `scripts/` | `predict.py`, `validate.py`, `figures.py` |
| `tests/` | Cleaning, leakage, robustness and output-file checks |
| `docs/` | Validation results and figures |
| `report/` | The written report (PDF) |
| `score.py` | Supplied scorer, unchanged |

## Approach in brief

1. **`quote_signal` is excluded.** It tracks the rate per mile almost perfectly in five training months, mirrors it in four, and shows little relationship to actual prices in August. In November and December its correlation with model estimates is close to zero. Actual prices for those two months are withheld. A random split rewards it (1.04% error). Forward validation gives 2.23% to 4.75% filtered MAPE.
2. **Validation runs forward in time.** Two selection folds (May-June, July-August), then one holdout (September-October). Each model trains only on earlier dates and forecasts two months ahead, as the real task requires.
3. **The model is additive on log rate per mile:** distance and weight curves, equipment, market index, steady drift, market regime steps, a quarter-end ramp by equipment, a location surface and a small premium per lane.
4. **Why not only trees?** Trees cannot extend a trend past the last training day. LightGBM fitted to this model's residuals added nothing measurable.
5. **Unseen cities** (8 cities, 1,447 loads) are priced from the location surface. Hiding eight random cities in the holdout gives 1.56% error on the loads that touch them.

## Data issues handled

| Issue | Rows (train / validation) | Treatment |
|---|---|---|
| Labels far from reference prices | 677 / unknown | Found by the model inside each training fold and ignored |
| Negative weight | 292 / 145 | Absolute value; the prices match those of positive weights |
| Missing weight | 300 / 165 | Training median |
| Missing market index | 374 / 249 | Median of the same day |
| December file has no market index or coordinates | 31 | Same-day median index from `validation.csv`; city coordinates from the load files |
| Coordinates shifted from real geography | all | Used only relative to each other, never mixed with outside maps |
