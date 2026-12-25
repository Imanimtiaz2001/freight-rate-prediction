"""Figures for the report.   python scripts/figures.py"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freight.baselines import Boosted, log_rpm  # noqa: E402
from freight.data import EQUIPMENT, ROOT, daily_market_index, market_breaks, quarter_end_gap  # noqa: E402
from freight.evaluate import HOLDOUT, corrupt_labels, split  # noqa: E402
from freight.pipeline import final_model, prepare  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "axes.grid.axis": "y", "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "legend.frameon": False})
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

p = prepare()
model = final_model(p.breaks).fit(p.train)
good = p.train[model.inlier_]


def month_axis(axis):
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=200)
    plt.close(figure)


# 1. quote_signal: daily rank correlation with rate per mile.
def daily_corr(frame, rpm):
    g = pd.DataFrame({"date": frame["date"], "s": frame["quote_signal"], "r": rpm})
    return g.groupby("date")[["s", "r"]].apply(lambda x: x["s"].corr(x["r"], method="spearman"))


known = daily_corr(good, good["posted_rate"] / good["distance"])
future = daily_corr(p.validation, model.predict(p.validation) / p.validation["distance"])
fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.scatter(known.index, known, s=9, color=BLUE, label="Training: against actual rate per mile")
ax.scatter(future.index, future, s=9, color=ORANGE, label="Nov-Dec: against model rate per mile (no labels exist)")
ax.axhline(0, color="#999999", lw=0.8)
ax.set_ylim(-1.1, 1.1)
ax.set_ylabel("Daily rank correlation")
ax.set_title("quote_signal flips sign, then turns into noise")
month_axis(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, handletextpad=0.2)
save(fig, "quote_signal.png")

# 2. Quarter-end ramp: what is left after every other term, by days to quarter end.
def without_ramp(frame):
    effect = frame["equipment"].map({e: model.effect(f"ramp {e}") for e in EQUIPMENT}).to_numpy(float)
    return log_rpm(frame) - (model.predict_log(frame) - effect * model.ramp(frame["date"]))


left = pd.DataFrame({"premium": 100 * np.expm1(without_ramp(good)), "gap": quarter_end_gap(good["date"]),
                     "quarter": good["date"].dt.quarter, "equipment": good["equipment"]})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
near = left[(left["gap"] <= 60) & (left["quarter"] <= 3)]
near = near.assign(gap=near["gap"] // 3 * 3 + 1)
for (key, label, colour) in ((1, "Q1", BLUE), (2, "Q2", ORANGE), (3, "Q3", AQUA)):
    s = near[near["quarter"] == key].groupby("gap")["premium"].mean()
    axes[0].plot(-s.index, s, color=colour, lw=2, label=label)
axes[0].set_title("Same ramp in all three quarters")
for (key, colour) in (("Dry Van", BLUE), ("Flatbed", ORANGE), ("Reefer", AQUA)):
    s = near[near["equipment"] == key].groupby("gap")["premium"].mean()
    axes[1].plot(-s.index, s, color=colour, lw=2, label=key)
axes[1].set_title("Flatbed reacts most")
for a in axes:
    a.set_xticks([-60, -45, -30, -15, 0], ["60", "45", "30", "15", "0"])
    a.set_xlabel("Days to quarter end")
    a.legend(loc="upper left")
axes[0].set_ylabel("Price premium (%)")
save(fig, "quarter_end_ramp.png")

# 3. Holdout: average forecast error per day.
past, test = split(p.train, *HOLDOUT["Holdout (Sep-Oct)"])
past_breaks = market_breaks(daily_market_index(past))
reference = final_model(past_breaks).fit(past).predict(test)
keep = ~corrupt_labels(test, reference)
actual = test["posted_rate"].to_numpy(float)
fig, ax = plt.subplots(figsize=(7.2, 2.7))
for label, m, colour in (("Structural (chosen)", final_model(past_breaks), BLUE),
                         ("LightGBM + quarter-end feature", Boosted(calendar=True), ORANGE)):
    error = pd.Series(100 * (m.fit(past).predict(test) / actual - 1))[keep]
    s = error.groupby(test["date"].to_numpy()[keep]).mean()
    ax.plot(s.index, s, color=colour, lw=2, label=label)
ax.axhline(0, color="#999999", lw=0.8)
ax.axvline(pd.Timestamp("2025-10-03"), color="#999999", lw=0.8, ls=":")
ax.annotate("Market step on 3 Oct", (pd.Timestamp("2025-10-04"), ax.get_ylim()[1]), va="top", color=MUTED, fontsize=8)
ax.set_ylabel("Mean error per day (%)")
ax.set_title("Holdout: forecasts made on 31 August for the next two months")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
save(fig, "holdout_error.png")
print("figures written to", OUT.relative_to(ROOT))
