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

**Goal (about 60 min):** predict the *remaining useful life* (RUL) of jet engines from their sensor readings,
compare TabPFN with XGBoost, and turn the predictions into a maintenance decision.

You'll learn why TabPFN needs no training, how to turn sensor sequences into a table, the classic leakage
mistake, and how to use TabPFN's predictive ranges, explanations and outlier detection.

Cells marked **✏️ TODO** are for you (1–5 lines each). Stuck? Open `notebooks/01_workshop_solutions.ipynb`.

**Before you start: TabPFN access (one time).** Sign in at [ux.priorlabs.ai](https://ux.priorlabs.ai), accept the
model licence on the *Licenses* tab, and copy your API key from your account page. Locally, run the TabPFN cell once
and follow the login, or put `TABPFN_TOKEN=<key>` in `.env`. In Colab, add a secret named `TABPFN_TOKEN` with
notebook access. A free Colab CPU is enough; a GPU is faster."""),

("code", f"""# Setup: works locally (from the repo root or notebooks/) and in Google Colab
import os, sys, time
from pathlib import Path
# TabPFN (PyTorch) and XGBoost each bring their own OpenMP library. On macOS, with both loaded, a TabPFN
# call after XGBoost can hang forever. One OpenMP thread avoids it, and costs little here.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")   # harmless, from the SHAP cell
warnings.filterwarnings("ignore", message="IProgress not found")                   # harmless progress-bar notice

if "google.colab" in sys.modules:
    if not Path("tabpfn-predictive-maintenance").exists():
        !git clone -q {REPO_URL}
        !pip -q install tabpfn "tabpfn-extensions[interpretability,unsupervised]" xgboost
    from google.colab import userdata
    try:
        os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
        os.environ["TABPFN_NO_BROWSER"] = "1"
    except Exception:
        print("No TABPFN_TOKEN secret found: TabPFN will ask you to log in.")

ROOT = next(p for p in [Path.cwd(), Path.cwd().parent, Path("tabpfn-predictive-maintenance")] if (p / "src").exists())
os.chdir(ROOT); sys.path.insert(0, str(ROOT.resolve()))
!{{sys.executable}} scripts/download_data.py

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.features import (load_raw, build_training_table, build_test_table, split_engines,
                          subsample_context, rmse, nasa_score, interval_coverage, cap_truth)
from src.models import load_dotenv, XGBoostQuantile, tune_xgboost
load_dotenv()   # reads TABPFN_TOKEN from .env when running locally"""),

("md", """## 1 · The story, and turning sequences into a table

A fleet of turbofan engines. Each one runs normally, slowly degrades, and eventually fails. An unplanned failure is
expensive; servicing healthy engines on a fixed schedule wastes money. The maintenance team wants to know, every
day, **how much life each engine has left**, and how sure we are.

The data is NASA's C-MAPSS simulation (subset FD001): 100 engines run until they fail, 21 sensors, one row per
operating cycle.

TabPFN works on **tables of independent examples**, so every (engine, cycle) becomes one *snapshot row*:
current sensor values, plus the rolling **mean** and **slope** over the last 30 cycles, so the row "remembers"
the recent past. The **target** is the cycles until that engine failed, capped at 125: early in life the exact
number is unknowable and doesn't matter.

> **Is this time series?** Not in the forecasting sense. We predict *how long is left* from a snapshot of the
> recent past: regression on a table. Forecasting the sensor curves themselves would be TabPFN-TS's job."""),

("code", """raw = load_raw("train")
engine = raw[raw.unit == 1]
fig, axes = plt.subplots(1, 3, figsize=(14, 3))
for ax, s, label in zip(axes, ["s4", "s11", "s12"],
                        ["LPT outlet temperature", "HPC outlet static pressure", "fuel flow / static pressure"]):
    ax.plot(engine.cycle, engine[s]); ax.set_title(f"{s}: {label}"); ax.set_xlabel("cycle")
plt.tight_layout(); plt.show()

train, spec = build_training_table()
test = build_test_table(spec)     # official test set: each engine's last snapshot, true RUL known
FEATURES = spec.feature_columns
print(f"Engine 1 failed after {engine.cycle.max()} cycles · {len(train):,} snapshot rows · {len(FEATURES)} features "
      f"(constant sensors and FD001's single operating condition dropped automatically)")
train[["unit", "cycle", "s4", "s4_mean30", "s4_slope30", "rul"]].tail(3)"""),

("md", """## 2 · Split by engine, not by row ⚠️

Consecutive rows of the same engine are near-duplicates. If you split rows at random, the model sees cycle 100 of
engine 7 in training and is tested on cycle 101 of engine 7: it looks brilliant and has learned nothing useful.
**Always split by engine.**

✏️ **TODO:** use `split_engines(train.unit, holdout_fraction=0.2)` to get training and validation engine ids, and
build the two DataFrames. The rest of the cell compares the two kinds of split."""),

("todo",
"""fit_units, val_units = ...   # TODO: split_engines(...)
fit_df = ...                 # TODO: rows of train whose unit is in fit_units
val_df = ...                 # TODO: rows of train whose unit is in val_units

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
a, b = train_test_split(train, test_size=0.2, random_state=0)            # random rows ❌
leaky = rmse(b.rul, XGBRegressor(n_estimators=300, max_depth=6).fit(a[FEATURES], a.rul).predict(b[FEATURES]))
honest = rmse(val_df.rul, XGBRegressor(n_estimators=300, max_depth=6).fit(fit_df[FEATURES], fit_df.rul).predict(val_df[FEATURES]))
print(f"Random row split RMSE: {leaky:.1f} cycles   ← too good to be true")
print(f"Split by engine RMSE:  {honest:.1f} cycles   ← what you'd really get")""",
"""fit_units, val_units = split_engines(train.unit, holdout_fraction=0.2, seed=0)
fit_df = train[train.unit.isin(fit_units)]
val_df = train[train.unit.isin(val_units)]

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
a, b = train_test_split(train, test_size=0.2, random_state=0)            # random rows ❌
leaky = rmse(b.rul, XGBRegressor(n_estimators=300, max_depth=6).fit(a[FEATURES], a.rul).predict(b[FEATURES]))
honest = rmse(val_df.rul, XGBRegressor(n_estimators=300, max_depth=6).fit(fit_df[FEATURES], fit_df.rul).predict(val_df[FEATURES]))
print(f"Random row split RMSE: {leaky:.1f} cycles   ← too good to be true")
print(f"Split by engine RMSE:  {honest:.1f} cycles   ← what you'd really get")"""),

("md", """## 3 · The traditional way vs TabPFN

**XGBoost** has been the default for tables for a decade: you train a model from scratch on *this* dataset, then
tune it. The baseline here is two XGBoost models, as usual in practice: one for the best guess (the mean) and one
with a quantile loss for the 10–90% range. From now on we use all 100 training engines and evaluate on NASA's
official test set.

**TabPFN** was pre-trained once, by Prior Labs, on synthetic tables only. `fit()` does **not** change any weights:
it stores our table as *context*, and with `fit_mode="fit_with_cache"` pre-computes the attention cache so later
predictions are fast. `predict()` reads the context and the new rows in a single forward pass.
`output_type="main"` returns the mean and the quantiles we ask for from that same pass.

Context size matters. On a laptop CPU, local TabPFN accepts up to about 5,000 rows, but more is not automatically
better: consecutive cycles of one engine are near-duplicates. We use 1,000 rows, every k-th cycle of every engine
(`benchmark/context_sweep.py` compares sizes on training engines only).

✏️ **TODO** (second cell): create the regressor, fit it on the context, and predict the test engines."""),

("code", """X, y = train[FEATURES], train.rul
X_test, y_test = test[FEATURES], test.rul_true

xgb = XGBoostQuantile().fit(X, y)
xgb_pred = xgb.predict_quantiles(X_test)
print(f"XGBoost, default: RMSE {rmse(y_test, xgb_pred['mean']):.1f} · fit {xgb.last_fit_seconds:.1f} s")

best, tune_s = tune_xgboost(X, y, train.unit, n_iter=5, n_splits=3)   # a tiny search (minutes); real projects run far more
xgb_t = XGBoostQuantile(params=best).fit(X, y)
xgb_t_pred = xgb_t.predict_quantiles(X_test)
print(f"XGBoost, tuned:   RMSE {rmse(y_test, xgb_t_pred['mean']):.1f} · tuning + fit {tune_s + xgb_t.last_fit_seconds:.0f} s")"""),

("todo",
"""from tabpfn import TabPFNRegressor

ctx = subsample_context(train, max_rows=1000)
t0 = time.perf_counter()
reg = ...   # TODO: TabPFNRegressor(n_estimators=4, fit_mode="fit_with_cache")
...         # TODO: reg.fit(...) on ctx[FEATURES], ctx.rul
out = ...   # TODO: reg.predict(X_test, output_type="main", quantiles=[0.1, 0.5, 0.9])
seconds = time.perf_counter() - t0

tabpfn_mean = out["mean"]
q10, q50, q90 = out["quantiles"]
print(f"TabPFN ({len(ctx):,} rows): RMSE {rmse(y_test, tabpfn_mean):.1f} · NASA score {nasa_score(y_test, tabpfn_mean):.0f} "
      f"· {seconds:.1f} s total, no tuning (the first run also downloads the weights)")""",
"""from tabpfn import TabPFNRegressor

ctx = subsample_context(train, max_rows=1000)
t0 = time.perf_counter()
reg = TabPFNRegressor(n_estimators=4, fit_mode="fit_with_cache")
reg.fit(ctx[FEATURES], ctx.rul)
out = reg.predict(X_test, output_type="main", quantiles=[0.1, 0.5, 0.9])
seconds = time.perf_counter() - t0

tabpfn_mean = out["mean"]
q10, q50, q90 = out["quantiles"]
print(f"TabPFN ({len(ctx):,} rows): RMSE {rmse(y_test, tabpfn_mean):.1f} · NASA score {nasa_score(y_test, tabpfn_mean):.0f} "
      f"· {seconds:.1f} s total, no tuning (the first run also downloads the weights)")"""),

("md", """Be honest about what you see: TabPFN may beat tuned XGBoost here, or only match it. Either way it needed **no
tuning**, used fewer rows, and gives you a full distribution for free.

## 4 · Ranges, and the maintenance decision

If the 10–90% ranges are honest, about 80% of true values land inside them. Our models were trained on RUL capped
at 125, so they can never predict more than that: we measure coverage against the **capped** truth (`cap_truth`).
Otherwise the 11 test engines with more than 125 cycles left would count as misses for any model.

Then we rank engines by the **pessimistic** end of the range (10th percentile), because a late warning means a
breakdown.

✏️ **TODO:** compute the coverage for TabPFN and for tuned XGBoost."""),

("todo",
"""tabpfn_cov = ...   # TODO: interval_coverage(cap_truth(y_test), q10, q90)
xgb_cov = ...      # TODO: the same with xgb_t_pred["q10"], xgb_t_pred["q90"]
print(f"Inside the 10–90% range: TabPFN {tabpfn_cov:.0%}, tuned XGBoost {xgb_cov:.0%} (target ≈ 80%)")

idx = np.argsort(y_test.to_numpy())[::10][:10]       # 10 engines spread across the range
mid, lo, hi = np.asarray(tabpfn_mean)[idx], np.asarray(q10)[idx], np.asarray(q90)[idx]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.errorbar(range(10), mid, yerr=[np.clip(mid - lo, 0, None), np.clip(hi - mid, 0, None)], fmt="o", capsize=4,
            label="TabPFN mean and 10–90% range")
ax.scatter(range(10), cap_truth(y_test)[idx], marker="x", color="k", zorder=3, label="true RUL (capped at 125)")
ax.set_xticks(range(10), [f"engine {u}" for u in test.unit.to_numpy()[idx]], rotation=45)
ax.set_ylabel("remaining cycles"); ax.legend(); plt.tight_layout(); plt.show()

plan = pd.DataFrame({"engine": test.unit, "best_guess": np.round(tabpfn_mean), "pessimistic": np.round(q10),
                     "optimistic": np.round(q90), "true_rul": y_test}).sort_values("pessimistic")
plan.head(5)   # the five engines to service first""",
"""tabpfn_cov = interval_coverage(cap_truth(y_test), q10, q90)
xgb_cov = interval_coverage(cap_truth(y_test), xgb_t_pred["q10"], xgb_t_pred["q90"])
print(f"Inside the 10–90% range: TabPFN {tabpfn_cov:.0%}, tuned XGBoost {xgb_cov:.0%} (target ≈ 80%)")

idx = np.argsort(y_test.to_numpy())[::10][:10]       # 10 engines spread across the range
mid, lo, hi = np.asarray(tabpfn_mean)[idx], np.asarray(q10)[idx], np.asarray(q90)[idx]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.errorbar(range(10), mid, yerr=[np.clip(mid - lo, 0, None), np.clip(hi - mid, 0, None)], fmt="o", capsize=4,
            label="TabPFN mean and 10–90% range")
ax.scatter(range(10), cap_truth(y_test)[idx], marker="x", color="k", zorder=3, label="true RUL (capped at 125)")
ax.set_xticks(range(10), [f"engine {u}" for u in test.unit.to_numpy()[idx]], rotation=45)
ax.set_ylabel("remaining cycles"); ax.legend(); plt.tight_layout(); plt.show()

plan = pd.DataFrame({"engine": test.unit, "best_guess": np.round(tabpfn_mean), "pessimistic": np.round(q10),
                     "optimistic": np.round(q90), "true_rul": y_test}).sort_values("pessimistic")
plan.head(5)   # the five engines to service first"""),

("md", """## 5 · Why did it flag this engine?

Engineers won't act on a black box. Prior Labs' `tabpfn-extensions` computes **Shapley values**: how much each
feature moved the prediction away from a typical engine in the context. The *imputation* explainer keeps the context
fixed and reuses the KV cache, which is why we fitted with `fit_mode="fit_with_cache"`. Prior Labs suggests a budget
of 512–2,048 model evaluations for 20+ features; we have 43, so we use 512.

✏️ **TODO:** build the explainer and explain the most urgent engine. Do the top drivers match what an engineer
would look for? As the high-pressure compressor degrades, temperatures (s2, s3, s4) and pressures (s7, s11) drift."""),

("todo",
"""from tabpfn_extensions.interpretability.shapiq import get_tabpfn_imputation_explainer

urgent = X_test.loc[[plan.index[0]]]
explainer = ...   # TODO: get_tabpfn_imputation_explainer(model=reg, data=ctx[FEATURES], index="SV", max_order=1)
values = ...      # TODO: explainer.explain(urgent.to_numpy(dtype=float), budget=512)
contrib = pd.Series(values.get_n_order_values(1), index=FEATURES).sort_values(key=abs, ascending=False)
contrib.head(8).plot.barh(title="Effect on predicted remaining life (cycles)"); plt.gca().invert_yaxis(); plt.show()""",
"""from tabpfn_extensions.interpretability.shapiq import get_tabpfn_imputation_explainer

urgent = X_test.loc[[plan.index[0]]]
explainer = get_tabpfn_imputation_explainer(model=reg, data=ctx[FEATURES], index="SV", max_order=1)
values = explainer.explain(urgent.to_numpy(dtype=float), budget=512)
contrib = pd.Series(values.get_n_order_values(1), index=FEATURES).sort_values(key=abs, ascending=False)
contrib.head(8).plot.barh(title="Effect on predicted remaining life (cycles)"); plt.gca().invert_yaxis(); plt.show()"""),

("md", """## 6 · Is this sensor reading even trustworthy?

TabPFN can also run **unsupervised**: it estimates how plausible each row is under the data it has seen, with no
labels. A very low score flags an odd reading, for example a broken sensor, before it produces a bad prediction.
We fit on 300 history rows and compare new rows with 300 *other* history rows: rows the model has already seen
always look more typical. This is the slowest cell.

Read the **score** (a log-density, lower = odder) as well as the percentile. Every reading below all 300 reference
rows gets percentile 0, so the percentile can't tell a broken sensor from a merely unusual engine; the score can.
Expect some real engines near the top too: an engine close to failure has readings the healthy history rarely shows."""),

("code", """import torch
from tabpfn import TabPFNClassifier
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

cols = ["s2", "s3", "s4", "s7", "s11", "s12"]
sample = ctx[cols].sample(600, random_state=0).to_numpy(dtype=np.float32)
fit_rows, reference = sample[:300], sample[300:]
unsup = TabPFNUnsupervisedModel(tabpfn_clf=TabPFNClassifier(n_estimators=1), tabpfn_reg=TabPFNRegressor(n_estimators=1))
unsup.fit(fit_rows)

latest = test[cols].to_numpy(dtype=np.float32).copy()
latest[0, 2] += 40      # simulate a faulty temperature sensor (s4) on the first test engine
scores = unsup.outliers(torch.tensor(np.vstack([reference, latest])), n_permutations=2)
scores = (scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)).ravel()
ref_scores, new_scores = scores[:len(reference)], scores[len(reference):]
percentile = (new_scores[:, None] > ref_scores[None, :]).mean(axis=1) * 100
result = pd.DataFrame({"score": new_scores.astype(float).round(1), "percentile": percentile.round(0),
                       "true_rul": y_test.to_numpy()}, index=test.unit)
print(f"Engine {test.unit.iloc[0]} has the faked fault. History rows score {ref_scores.min():.1f} to {ref_scores.max():.1f}.")
print("Least typical latest readings (lower score = odder):")
result.sort_values("score").head(5)"""),

("md", """## 7 · Where to go next

- **Hosted API (no GPU):** `pip install tabpfn-client`, then `from tabpfn_client import TabPFNRegressor`. Same code,
  the full 20k-row history, and the newest models (TabPFN-4, released Dec 2026, API-only for now).
- **Thinking mode:** `TabPFNRegressor(thinking_mode=True, thinking_effort="mini")` in the client spends more compute
  at fit time for better accuracy. Check `tabpfn_client.estimate_cost(...)` first.
- **Grouped rows:** every engine contributes many rows. TabPFN can be told which rows belong together with
  `group_col` (see Prior Labs' docs on grouped data), which is worth trying on this problem.
- **The live demo:** `streamlit run app/app.py` replays the fleet cycle by cycle, raises work orders, and scores how
  many failures would have been caught.

```python
from tabpfn_client import TabPFNRegressor as ApiRegressor   # uses API credits
api = ApiRegressor()                                         # server default model
api.fit(X, y)
print("API RMSE:", rmse(y_test, api.predict(X_test)))
```

### Three takeaways
1. TabPFN learns from your table *in context*: no training, no tuning, seconds.
2. You get ranges, not just numbers, and they drive better decisions.
3. Framing the table (window length, leakage, the target cap) matters as much as the model, and that's still on you."""),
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
