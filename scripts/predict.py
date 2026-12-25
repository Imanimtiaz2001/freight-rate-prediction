"""Train on all labelled data and write both prediction files.

    python scripts/predict.py         (a few seconds)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freight.data import DATA, ROOT  # noqa: E402
from freight.pipeline import final_model, prepare  # noqa: E402


def main(output: Path = ROOT / "validation_predictions.csv",
         december: Path = DATA / "december_chart_inputs.csv") -> None:
    p = prepare()
    model = final_model(p.breaks).fit(p.train)
    print(f"trained on {len(p.train):,} loads, {(~model.inlier_).sum()} corrupt labels ignored")

    # Fill the supplied template by load_id, so row order can never cause a mismatch.
    rates = pd.Series(model.predict(p.validation), index=p.validation["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")[["load_id"]]
    template["predicted_rate"] = template["load_id"].map(rates).round(2)
    assert template["predicted_rate"].notna().all() and (template["predicted_rate"] > 0).all()
    template.to_csv(output, index=False)

    # Re-read the original so that only the empty column changes.
    chart = pd.read_csv(DATA / "december_chart_inputs.csv")
    chart["predicted_rate"] = np.round(model.predict(p.december), 2)
    chart.to_csv(december, index=False)
    print(f"wrote {output.name} ({len(template):,} rows) and {december.name} ({len(chart)} rows)")


if __name__ == "__main__":
    main()
