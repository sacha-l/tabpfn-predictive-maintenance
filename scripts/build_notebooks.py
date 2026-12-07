"""Generate the workshop notebook (with TODO exercises) and its solutions twin
from one source, so the two can never drift apart.

    python scripts/build_notebooks.py
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/sacha-l/tabpfn-predictive-maintenance"

# Each cell: ("md", text) | ("code", code) | ("todo", exercise_code, solution_code)
CELLS = [
("md", """# How long has this engine got? Predictive maintenance with TabPFN

**Goal (≈60 min):** predict the *remaining useful life* (RUL) of jet engines from their sensor readings,
compare TabPFN with a tuned XGBoost, and turn predictions into a maintenance decision.

**You'll learn:**
- why TabPFN needs no training (your data is its *context*)
- how to turn sensor sequences into a table, and why this is regression, not time-series forecasting
- the classic leakage mistake (and how to avoid it)
- predictive ranges, explanations and outlier detection with Prior Labs' tools

Cells marked **✏️ TODO** are for you: usually 1–5 lines. Stuck? `notebooks/01_workshop_solutions.ipynb`.

> **Before you start:** TabPFN's weights need a one-time licence acceptance. Run the TabPFN cell once and
> follow the login prompt, or set `TABPFN_TOKEN` (see the README). Runtime: a free Colab CPU is enough;
> a GPU makes it faster."""),

("code", f"""# Setup: works locally (run from the repo root or notebooks/) and in Google Colab
import os, sys, time
from pathlib import Path

if "google.colab" in sys.modules and not Path("tabpfn-predictive-maintenance").exists():
    !git clone -q {REPO_URL}
    !pip -q install tabpfn "tabpfn-extensions[interpretability,unsupervised]" xgboost
ROOT = next(p for p in [Path.cwd(), Path.cwd().parent, Path("tabpfn-predictive-maintenance")] if (p / "src").exists())
sys.path.insert(0, str(ROOT.resolve()))
os.chdir(ROOT)

!python scripts/download_data.py

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.features import (load_raw, build_training_table, build_test_table, split_engines,
                          subsample_context, rmse, nasa_score, interval_coverage)
pd.set_option("display.max_columns", 12)"""),

("md", """## 1 · The story

A fleet of turbofan engines. Each one runs normally, slowly degrades, and eventually fails. An unplanned failure is
expensive; servicing healthy engines on a fixed schedule wastes money. The maintenance team wants to know,
**every day, how much life each engine has left**, and how sure we are.

The data is NASA's C-MAPSS simulation (subset FD001): 100 engines run until they fail, 21 sensors, one row per
operating cycle. Let's look at one engine's last trip."""),

("code", """raw = load_raw("train")
engine = raw[raw.unit == 1]
fig, axes = plt.subplots(1, 3, figsize=(14, 3))
for ax, s, label in zip(axes, ["s4", "s11", "s12"], ["LPT outlet temperature", "HPC static pressure", "fuel flow ratio"]):
    ax.plot(engine.cycle, engine[s]); ax.set_title(f"{s}: {label}"); ax.set_xlabel("cycle")
plt.tight_layout(); plt.show()
print(f"Engine 1 failed after {engine.cycle.max()} cycles. Engines in the data: {raw.unit.nunique()}")"""),

("md", """## 2 · From sequences to a table

TabPFN works on **tables of independent examples**. So every (engine, cycle) becomes one *snapshot row*:

- current sensor values
- the rolling **mean** and **slope** (trend) over the last 10 cycles, so the row "remembers" the recent past
- the **target**: remaining useful life = cycles until this engine failed, capped at 125 (early on, the exact
  number is unknowable and doesn't matter)

> **Is this time series?** Not in the forecasting sense. We predict *how long is left* from a snapshot of the
> recent past: regression on a table. Forecasting the sensor curves themselves would be TabPFN-TS's job."""),

("code", """train, spec = build_training_table()
test = build_test_table(spec)          # official test set: one row per test engine, true RUL known
FEATURES = spec.feature_columns
print(f"{len(train):,} snapshot rows · {len(FEATURES)} features · constant sensors dropped automatically")
train[["unit", "cycle", "s4", "s4_mean10", "s4_slope10", "rul"]].tail()"""),

("md", """## 3 · Split by engine, not by row ⚠️

Consecutive rows of the same engine are near-duplicates. If you split rows at random, the model sees cycle 100
of engine 7 in training and is tested on cycle 101 of engine 7. It looks brilliant and has learned nothing
useful. **Always split by engine.**

✏️ **TODO:** use `split_engines(train.unit, holdout_fraction=0.2)` to get training and validation engine ids,
then build the two DataFrames."""),

("todo",
"""fit_units, val_units = ...   # TODO: split_engines(...)
fit_df = ...                 # TODO: rows of train whose unit is in fit_units
val_df = ...                 # TODO: rows of train whose unit is in val_units""",
"""fit_units, val_units = split_engines(train.unit, holdout_fraction=0.2, seed=0)
fit_df = train[train.unit.isin(fit_units)]
val_df = train[train.unit.isin(val_units)]"""),

("code", """# See the leak for yourself: same model, two ways of splitting
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

a, b = train_test_split(train, test_size=0.2, random_state=0)               # random rows ❌
leaky = rmse(b.rul, XGBRegressor(n_estimators=300, max_depth=6).fit(a[FEATURES], a.rul).predict(b[FEATURES]))
honest = rmse(val_df.rul, XGBRegressor(n_estimators=300, max_depth=6).fit(fit_df[FEATURES], fit_df.rul).predict(val_df[FEATURES]))
print(f"Random row split RMSE: {leaky:.1f} cycles   ← too good to be true")
print(f"Split by engine RMSE:  {honest:.1f} cycles   ← what you'd really get")"""),

("md", """## 4 · The traditional way: XGBoost

Gradient-boosted trees have been the default for tables for a decade. You train a model from scratch on *this*
dataset, then tune it. Let's time both steps. From here on we train on all 100 training engines and evaluate
on NASA's official test set."""),

("code", """from src.models import XGBoostQuantile
from benchmark.run_benchmark import tune_xgboost

X, y = train[FEATURES], train.rul
X_test, y_test = test[FEATURES], test.rul_true

xgb = XGBoostQuantile().fit(X, y)
xgb_pred = xgb.predict_quantiles(X_test)
print(f"XGBoost default: RMSE {rmse(y_test, xgb_pred.q50):.1f} · fit {xgb.last_fit_seconds:.1f}s")

best, tune_s = tune_xgboost(X, y, train.unit, n_iter=8)      # a small search; real projects run many more
xgb_t = XGBoostQuantile(params=best).fit(X, y)
xgb_t_pred = xgb_t.predict_quantiles(X_test)
print(f"XGBoost tuned:   RMSE {rmse(y_test, xgb_t_pred.q50):.1f} · tuning + fit {tune_s + xgb_t.last_fit_seconds:.0f}s")"""),

("md", """## 5 · TabPFN: no training, just context

`TabPFNRegressor` was pre-trained once, by Prior Labs, on millions of synthetic tables. `fit()` does **not**
change any weights: it stores our table as context (and with `fit_mode="fit_with_cache"`, pre-computes the
attention cache so later predictions are fast). `predict()` reads the context and the new rows in a single
forward pass.

On a laptop CPU, TabPFN accepts up to ~5,000 context rows, so we keep every k-th cycle of every engine.

✏️ **TODO:** create the regressor, fit it on the context, predict the test engines, and time it."""),

("todo",
"""from tabpfn import TabPFNRegressor

ctx = subsample_context(train, max_rows=5000)
t0 = time.perf_counter()
reg = ...          # TODO: TabPFNRegressor(n_estimators=4, fit_mode="fit_with_cache")
...                # TODO: reg.fit(...) on ctx[FEATURES], ctx.rul
tabpfn_median = ...  # TODO: reg.predict(X_test)
seconds = time.perf_counter() - t0
print(f"TabPFN: RMSE {rmse(y_test, tabpfn_median):.1f} · NASA score {nasa_score(y_test, tabpfn_median):.0f} · {seconds:.1f}s total, no tuning")""",
"""from tabpfn import TabPFNRegressor

ctx = subsample_context(train, max_rows=5000)
t0 = time.perf_counter()
reg = TabPFNRegressor(n_estimators=4, fit_mode="fit_with_cache")
reg.fit(ctx[FEATURES], ctx.rul)
tabpfn_median = reg.predict(X_test)
seconds = time.perf_counter() - t0
print(f"TabPFN: RMSE {rmse(y_test, tabpfn_median):.1f} · NASA score {nasa_score(y_test, tabpfn_median):.0f} · {seconds:.1f}s total, no tuning")"""),

("md", """Compare with XGBoost above. Be honest about what you see: on this dataset TabPFN may beat tuned XGBoost, or it
may only match it. Either way, it got there with **no tuning, in seconds**, and with fewer rows. Now for the
part trees don't give you for free."""),

("md", """## 6 · Ranges, not just numbers

TabPFN predicts a full **distribution** for every engine, not just one number. We'll ask for the 10th, 50th and
90th percentiles. If the ranges are honest, about 80% of true values should land inside the 10–90% band.

✏️ **TODO:** get the three quantiles with `output_type="quantiles"`."""),

("todo",
"""q10, q50, q90 = ...   # TODO: reg.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
print(f"Share of engines inside their 10–90% range: {interval_coverage(y_test, q10, q90):.0%} (target ≈ 80%)")""",
"""q10, q50, q90 = reg.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
print(f"Share of engines inside their 10–90% range: {interval_coverage(y_test, q10, q90):.0%} (target ≈ 80%)")"""),

("code", """idx = np.argsort(y_test.to_numpy())[::10][:10]       # 10 engines spread across the range
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.errorbar(range(10), np.asarray(q50)[idx], yerr=[np.asarray(q50)[idx] - np.asarray(q10)[idx],
            np.asarray(q90)[idx] - np.asarray(q50)[idx]], fmt="o", capsize=4, label="TabPFN 10–50–90%")
ax.scatter(range(10), y_test.to_numpy()[idx], marker="x", color="k", zorder=3, label="true RUL")
ax.set_xticks(range(10), [f"engine {u}" for u in test.unit.to_numpy()[idx]], rotation=45)
ax.set_ylabel("remaining cycles"); ax.legend(); plt.tight_layout(); plt.show()"""),

("md", """## 7 · The maintenance decision

Rank engines by the **pessimistic** end of the range (10th percentile), not the best guess: a late warning means
a breakdown. Here are the five engines to service first."""),

("code", """plan = pd.DataFrame({"engine": test.unit, "best_guess": np.round(q50), "pessimistic": np.round(q10),
                     "optimistic": np.round(q90), "true_rul": y_test}).sort_values("pessimistic")
plan.head(5)"""),

("md", """## 8 · Why did it flag this engine?

Engineers won't act on a black box. Prior Labs' `tabpfn-extensions` computes **Shapley values**: how much each
feature pushed the prediction up or down. The *imputation* explainer keeps the context fixed and reuses the KV
cache, which is why we fitted with `fit_mode="fit_with_cache"`.

✏️ **TODO:** build the explainer and explain the most urgent engine."""),

("todo",
"""from tabpfn_extensions.interpretability.shapiq import get_tabpfn_imputation_explainer

urgent = X_test.loc[[plan.index[0]]]
explainer = ...   # TODO: get_tabpfn_imputation_explainer(model=reg, data=ctx[FEATURES], index="SV", max_order=1)
values = ...      # TODO: explainer.explain(urgent.to_numpy(dtype=float), budget=256)
contrib = pd.Series(values.get_n_order_values(1), index=FEATURES).sort_values(key=abs, ascending=False)
contrib.head(8).plot.barh(title="Effect on predicted remaining life (cycles)"); plt.gca().invert_yaxis(); plt.show()""",
"""from tabpfn_extensions.interpretability.shapiq import get_tabpfn_imputation_explainer

urgent = X_test.loc[[plan.index[0]]]
explainer = get_tabpfn_imputation_explainer(model=reg, data=ctx[FEATURES], index="SV", max_order=1)
values = explainer.explain(urgent.to_numpy(dtype=float), budget=256)
contrib = pd.Series(values.get_n_order_values(1), index=FEATURES).sort_values(key=abs, ascending=False)
contrib.head(8).plot.barh(title="Effect on predicted remaining life (cycles)"); plt.gca().invert_yaxis(); plt.show()"""),

("md", """Does it match intuition? As the high-pressure compressor degrades, temperatures (s2, s3, s4) and pressures
(s7, s11) drift. If those dominate, the model is reasoning the way an engineer would."""),

("md", """## 9 · Is this sensor reading even trustworthy?

TabPFN can also run **unsupervised**: it estimates how plausible each row is under the data it has seen, with no
labels. A very low score flags an odd reading, for example a broken sensor, before it produces a bad prediction.
This is the slowest cell; we use a small sample and the raw sensor columns."""),

("code", """import torch
from tabpfn import TabPFNClassifier
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

cols = ["s2", "s3", "s4", "s7", "s11", "s12"]
background = ctx[cols].sample(300, random_state=0).to_numpy(dtype=np.float32)
unsup = TabPFNUnsupervisedModel(tabpfn_clf=TabPFNClassifier(n_estimators=1), tabpfn_reg=TabPFNRegressor(n_estimators=1))
unsup.fit(background)

latest = test[cols].to_numpy(dtype=np.float32).copy()
latest[0, 2] += 40      # simulate a faulty temperature sensor on the first test engine
scores = unsup.outliers(torch.tensor(latest), n_permutations=2)
scores = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
print("Least plausible readings (lower = more unusual). Engine", test.unit.iloc[0], "has the faked sensor fault:")
pd.Series(scores.ravel(), index=test.unit).sort_values().head(3)"""),

("md", """## 10 · Where to go next

- **Hosted API (no GPU):** `pip install tabpfn-client`, then `from tabpfn_client import TabPFNRegressor`. Same code.
  This is where the newest models live (TabPFN-4, released Dec 2026, API-only for now).
- **Thinking mode:** `TabPFNRegressor(thinking_mode=True, thinking_effort="mini")` spends more compute at fit
  time for better accuracy. Check `tabpfn_client.estimate_cost(...)` first.
- **The live demo:** `streamlit run app/app.py` replays the fleet cycle by cycle, raises work orders, and scores
  how many failures would have been caught.
- **Forecasting the sensor curves themselves:** TabPFN-TS.

### Three takeaways
1. TabPFN learns from your table *in context*: no training, no tuning, seconds.
2. You get ranges, not just numbers, and they drive better decisions.
3. The hard part of real projects is framing the table (and avoiding leakage), and that's still on you."""),

("code", """# Optional: the hosted API (uses API credits). Uncomment to try.
# from tabpfn_client import TabPFNRegressor as ApiRegressor
# api = ApiRegressor()                       # server default model, e.g. TabPFN-4
# api.fit(X, y)                              # the full 20k-row history, no subsampling needed
# print("API RMSE:", rmse(y_test, api.predict(X_test)))"""),
]


def build(solutions: bool) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}
    for cell in CELLS:
        kind = cell[0]
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(cell[1]))
        elif kind == "code":
            nb.cells.append(nbf.v4.new_code_cell(cell[1]))
        else:
            code = cell[2] if solutions else cell[1]
            nb.cells.append(nbf.v4.new_code_cell(("# ✅ Solution\n" if solutions else "# ✏️ TODO\n") + code))
    return nb


if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    nbf.write(build(False), out / "01_workshop.ipynb")
    nbf.write(build(True), out / "01_workshop_solutions.ipynb")
    print("Wrote notebooks/01_workshop.ipynb and notebooks/01_workshop_solutions.ipynb")
