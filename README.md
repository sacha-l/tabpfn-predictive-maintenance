# How long has this engine got?
### Predictive maintenance in minutes with TabPFN, as a workshop and a live demo

A fleet of jet engines streams sensor data every cycle. A maintenance team wants a ranked list every day:
**which engine runs out of life first, how long it has left, and how sure we are.**

This repo answers that with [TabPFN](https://github.com/PriorLabs/TabPFN), Prior Labs' foundation model for
tabular data. The model is never trained on this data. It reads the fleet's history *as context* and predicts
the remaining useful life (RUL) of every live engine in a single forward pass, with a 10–90% range.

| What | Where |
|---|---|
| 🛠️ **Fleet Health**: a live maintenance console (Streamlit) | `app/app.py` |
| 🎓 **Workshop** notebook (exercises) + solutions | `notebooks/01_workshop.ipynb` · `notebooks/01_workshop_solutions.ipynb` |
| 📊 **Benchmark**: TabPFN vs default and tuned XGBoost | `benchmark/run_benchmark.py` |
| 🗒️ Workshop agenda · 5-minute demo script | `docs/` |

> **Demo, not a product.** The data is NASA's *simulated* C-MAPSS engines. The work-order export imitates a
> maintenance notification; it is not a real SAP integration.

---

## What the demo shows

Fleet Health replays 20 live engines cycle by cycle, re-scores them after every cycle, and raises a work order
when one is running out of life.

*The screenshots show local TabPFN on an Apple Silicon laptop with the default of 1,000 history rows as context
(see [how much context](#how-much-context)).*

### See which engine needs attention first

![Fleet tab: scoreboard above a table of engines ranked by risk](docs/images/fleet.png)

- **Ranked by risk:** each engine has a status, a best guess and a 10–90% range, sorted by the pessimistic end.
- **Advance time:** step +1 or +10 cycles, or run to the next event. The latest scoring time is always shown.
- **Scoreboard:** failures caught in time, failures missed, and the average warning lead. This is the "would it
  have saved money?" view.
- **Unusual readings:** scan the latest sensor snapshots for any that don't look like the fleet's history.

### Turn predictions into work orders

![Work orders tab: each order with its predicted range, top drivers and outcome](docs/images/work_orders.png)

- **Raised automatically** when the pessimistic estimate reaches a threshold you set (20 cycles by default).
- **Explained:** each order lists the features that moved the prediction most.
- **Followed up:** mark an engine as serviced, or let it run and see whether the warning came in time.
- **Exportable** as a CSV shaped like a maintenance notification (a mock, not a real SAP integration).

### Check a prediction before acting on it

![Engine detail tab: prediction band against true remaining life, sensor trends and feature drivers](docs/images/engine_detail.png)

- **Prediction against truth:** the shaded band is the 10–90% range and the dotted line is the true remaining life,
  known only because the data is simulated.
- **Sensor trends:** see the key sensors drift as the engine degrades.
- **Why this prediction?** shows how many cycles each feature added or removed, compared with a typical engine in
  the history.

Switch between local TabPFN, the TabPFN API (optionally with Thinking) and XGBoost in the sidebar, then press
**Start / reset simulation** to run the same scenario on another model.

## Why start with TabPFN

**For small and medium-sized tables, start with TabPFN and make every other model beat it.** Across public
benchmarks, its default settings outperform tree ensembles that were tuned for hours, and it returns a full predictive
distribution. It doesn't win on every dataset, so [measure it on yours](#benchmark), as we do here.

Results on the 13 regression datasets (222 tasks) of the TabArena benchmark:

| Model | Elo ↑ | Improvability ↓ | Training time per 1,000 rows |
|---|---|---|---|
| **TabPFN-3.5, default settings** | **2103** | **1.4%** | **1.55 s** |
| AutoGluon 1.6 extreme, 4 h budget | 2002 | 2.6% | 19.36 s |
| RealMLP, tuned + ensembled | 1636 | 6.1% | 3,995 s |
| CatBoost, tuned + ensembled | 1479 | 9.0% | 2,229 s |
| LightGBM, tuned + ensembled | 1472 | 9.4% | 700 s |
| XGBoost, tuned + ensembled | 1402 | 10.0% | 835 s |

<sub>Selected rows from Table 6 of the [TabPFN-3.5 technical report](https://arxiv.org/abs/2609.17895), run on 24 CPU
cores and an RTX Pro 6000 GPU. Improvability is the error gap to the best method on each dataset. Prior Labs, which
makes TabPFN, reported these results. The Elo intervals of TabPFN and AutoGluon overlap; those of TabPFN and the tuned
tree models do not.</sub>

### Why it works, and why it suits this problem

- **A learned prior replaces the hyperparameter search.** TabPFN is pre-trained on synthetic tables to approximate
  the Bayesian posterior predictive distribution, so inference on a new table is a forward pass
  ([Hollmann et al., Nature 2025](https://doi.org/10.1038/s41586-024-08328-6)).
- **It needs less data.** In the same paper, an earlier version of TabPFN given half the samples matched the next best
  method given all of them. Failures are scarce in maintenance: FD001 has 20,631 training rows but only 100 engines.
- **It predicts distributions, not just points.** TabPFN-3.5 ranks first on ScoringBench, which scores the full
  predictive distribution on 101 regression datasets
  ([report, appendix C.7](https://arxiv.org/abs/2609.17895)). Here, the 10th percentile triggers the work order.
- **Updating is cheap.** When an engine fails, its run joins the context. There is no retraining and no new tuning
  round, and the KV cache avoids reprocessing the history at every scoring step.

### How it compares for remaining-useful-life prediction

| Approach | Setup for a new dataset | Uncertainty | When new failures arrive | Choose it when |
|---|---|---|---|---|
| **TabPFN** | Build snapshot features | Full distribution built in | Add them to the context | You want a strong first model quickly |
| Tuned trees (XGBoost, LightGBM, CatBoost) | Features + hyperparameter search | Needs a quantile loss or conformal step | Retrain, perhaps re-tune | You need very fast CPU predictions |
| Sequence models (LSTM, CNN, transformer) | Windowing, architecture and training choices | Usually an added method | Retrain or fine-tune | You have many long runs and the signal is in the raw sequence |
| AutoML (AutoGluon) | Features + a time budget | Quantile mode | Refit the ensemble | You can spend compute on a large ensemble |

### When to choose something else

- **Large, grouped or temporal data.** On BeyondArena, tuned and ensembled MLPs still lead on these subsets. Below
  100,000 rows, TabPFN-3.5 matches the best baselines on grouped and temporal data
  ([report, section 2.2](https://arxiv.org/abs/2609.17895)); its grouped results there use the group ID as a feature,
  which the `group_col` option provides. Our data is grouped (many rows per engine) and we predict for unseen engines,
  so this caveat applies here.
- **Very low latency.** Tree models predict single rows far faster, especially on a CPU.
- **Commercial use of the open weights.** Their licence doesn't allow it. Use the API or an enterprise licence.

---

## Quickstart

```bash
git clone https://github.com/sacha-l/tabpfn-predictive-maintenance
cd tabpfn-predictive-maintenance
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python scripts/download_data.py                        # NASA C-MAPSS FD001, about 3 MB
streamlit run app/app.py
```

No TabPFN access yet? Pick **XGBoost (traditional baseline)** in the app's sidebar to explore right away.

### Setting up TabPFN access (one time)

The local weights are free for non-commercial use once you accept their licence. One Prior Labs API key covers both
the local package and the hosted API:

1. Sign in at https://ux.priorlabs.ai, accept the model licence on the **Licenses** tab, and copy your API key.
2. Copy `.env.example` to `.env` and set `TABPFN_TOKEN=<your key>`. (Alternatively, run any TabPFN code once in a
   terminal: it opens the login page and caches the key.) In Colab, store the key as a secret named `TABPFN_TOKEN`.
3. The first local run downloads the weights; after that the package works offline.

The **hosted API** (no GPU; the newest models such as TabPFN-4; Thinking mode) uses the same key and costs credits:
check `tabpfn_client.estimate_cost` before long runs.

On a laptop CPU, local TabPFN accepts up to about 5,000 context rows. The app and notebook use 1,000 by default
([why](#how-much-context)). On a GPU or through the API you can pass more.

---

## The idea in 60 seconds

1. **Sequences become a table.** Each (engine, cycle) is one snapshot row: current values of the 14 informative
   sensors, plus their 30-cycle rolling means and slopes, so the row "remembers" the recent past. The target is
   cycles until failure, capped at 125 (the usual piecewise-linear target for C-MAPSS).
2. **History is context, not training data.** 80 engines that already ran to failure form the context. TabPFN
   was pre-trained once, by Prior Labs, on synthetic tables only. `fit()` changes no weights.
3. **Ranges drive decisions.** TabPFN returns a predictive distribution: we show its mean as the best guess and the
   10th–90th percentiles as the range. Work orders trigger on the *pessimistic* end (10th percentile), because a late
   warning means a breakdown.
4. **The fleet keeps moving.** Each tick, new readings arrive and every engine is re-scored, cheaply, thanks to
   the KV cache. When an engine fails, its run joins the context. Still no training.

**Isn't this time series?** Not in the forecasting sense. We predict *how long is left* from a snapshot of the recent
past: regression on a table. Forecasting the sensor curves themselves would be a job for TabPFN-TS.

## Prior Labs features used

| Feature | Where |
|---|---|
| In-context learning: no training, no tuning | everywhere; compare the event log for TabPFN vs XGBoost |
| Predictive distributions (`output_type="main"`: mean + quantiles in one pass) | best guess, ranges, risk ranking, work-order trigger |
| KV cache (`fit_mode="fit_with_cache"`) | fast re-scoring each tick |
| Interpretability (`tabpfn-extensions` + shapiq) | "Why this prediction?", work-order drivers, notebook §8 |
| Unsupervised outlier detection (`TabPFNUnsupervisedModel`) | "Scan latest readings", notebook §9 |
| Hosted API (`tabpfn-client`), Thinking mode | backend switch, benchmark `--api --thinking` |

## Benchmark

Every number here is written by the scripts, not typed by hand:

```bash
python benchmark/run_benchmark.py --update-readme    # official test set: XGBoost (default, tuned) vs TabPFN
python benchmark/context_sweep.py --update-readme    # context size, chosen on training engines only
```

**How we score.** Models are trained on remaining life capped at 125 cycles. RMSE and the NASA score use the
official, uncapped truth. We also report RMSE against the capped truth, the convention in many C-MAPSS papers, so
the numbers compare with either kind of publication. Coverage of the 10–90% range is measured against the capped
truth: no model trained on a capped target can predict more than 125, so the 11 test engines with more life left
would otherwise count as misses for every model. The best guess is each model's predicted mean.

### Official FD001 test set

<!-- benchmark:start -->
Official FD001 test set (100 engines) · 2026-12-17 12:09 UTC · Apple Silicon (MPS), arm64

| Model | Context rows | RMSE ↓ | RMSE, capped truth ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) | Fit s | Predict s |
|---|---|---|---|---|---|---|---|
| XGBoost, default | 20,631 | 13.3 | 11.9 | 240 | 0.84 | 6.0 | 0.00 |
| XGBoost, tuned | 20,631 | 13.6 | 12.2 | 252 | 0.73 | 217.8 | 0.01 |
| TabPFN, API | 20,631 | 13.1 | 11.7 | 257 | 0.72 | 7.3 | 2.10 |

- Training targets are capped at 125 cycles. RMSE and NASA score use the official, uncapped truth; coverage uses the truth capped at 125, since no model trained this way can predict more.
- TabPFN's fit does not train weights: it loads the context and pre-computes the KV cache.
- Tuned XGBoost params: {'subsample': 0.8, 'n_estimators': 800, 'min_child_weight': 5, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 0.7}. Fit time includes 205 s of tuning.
<!-- benchmark:end -->

**What this shows.** On FD001, TabPFN with no tuning and a fit of a few seconds is level with XGBoost. Through the
API (the server's default model, TabPFN-4 at the time of this run, given the full history) it had the lowest RMSE by
a small margin, but default XGBoost had the better NASA score and the better-calibrated ranges. Tuning XGBoost made
it slightly worse: with 100 test engines, differences of a few tenths of a cycle are noise, not a ranking.

TabPFN's ranges were too narrow with the full history. A likely reason is that consecutive cycles of one engine are
near-duplicates, so a large context looks like more independent evidence than it is. In a single notebook run, local
TabPFN with a 1,000-row context did better than both models above on error and on calibration. The context sweep
below tests that properly, on training engines only.

### How much context?

Rows of one engine are near-duplicates, so a bigger context is not automatically better for TabPFN. We pick the
context size on the 100 training engines only (4 engine-grouped folds, 10 random cycles per held-out engine with at
most 145 cycles left, like the test set), never on the test set:

<!-- sweep:start -->
Training engines only: 4 engine-grouped folds, 10 random cycles (≤ 145 cycles left) per held-out engine · 2026-12-17 13:12 UTC · Apple Silicon (MPS), arm64

| Model | Context rows | RMSE ↓ | RMSE, capped truth ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) |
|---|---|---|---|---|---|
| XGBoost, default, all rows | 15,473 | 14.6 | 13.1 | 889 | 0.79 |
| XGBoost, default, context ≤ 500 rows | 498 | 16.4 | 15.1 | 1,364 | 0.57 |
| XGBoost, default, context ≤ 1,000 rows | 988 | 15.2 | 13.8 | 989 | 0.68 |
| XGBoost, default, context ≤ 2,500 rows | 2,231 | 15.0 | 13.5 | 971 | 0.74 |
| XGBoost, default, context ≤ 5,000 rows | 3,887 | 14.5 | 13.0 | 867 | 0.78 |
| TabPFN, local, context ≤ 500 rows | 498 | 13.8 | 12.3 | 809 | 0.82 |
| TabPFN, local, context ≤ 1,000 rows | 988 | 13.4 | 12.0 | 801 | 0.80 |
| TabPFN, local, context ≤ 2,500 rows | 2,231 | 14.8 | 13.3 | 1,069 | 0.73 |
| TabPFN, local, context ≤ 5,000 rows | 3,887 | 14.0 | 12.6 | 976 | 0.73 |

- Mean over the 4 folds; context rows are per fold. RMSE spread across folds (sd): XGBoost, default, all rows 0.6, XGBoost, default, context ≤ 500 rows 0.8, XGBoost, default, context ≤ 1,000 rows 0.6, XGBoost, default, context ≤ 2,500 rows 0.6, XGBoost, default, context ≤ 5,000 rows 0.6, TabPFN, local, context ≤ 500 rows 0.7, TabPFN, local, context ≤ 1,000 rows 0.8, TabPFN, local, context ≤ 2,500 rows 0.8, TabPFN, local, context ≤ 5,000 rows 1.3.
<!-- sweep:end -->

**What the sweep shows.** A 1,000-row context is TabPFN's best setting here, and it is why the app and notebook use
it. With it, TabPFN beat XGBoost trained on *all* rows on RMSE and NASA score, and its 10–90% ranges hit the 80%
target. Given the same 1,000 rows, XGBoost does clearly worse: TabPFN gets more out of little data. Larger contexts
made TabPFN's ranges too narrow, as on the test set above. The gap between context sizes is not smooth (2,500 rows
scored worse than 5,000), and the fold-to-fold spread is close to a cycle, so read this as "small contexts work
best on this data", not as an exact optimum.

**Reference points.** With the same 30-cycle features, a gradient-boosting project reports RMSE
[13.6 on FD001](https://github.com/arielmelong/turbofan-rul), and a recent study reports
[14.9 with an LSTM](https://arxiv.org/abs/2604.27234). Protocols differ, so compare with care.

## Limitations and lessons from building this

What we found while building and benchmarking this demo, good and bad. Each finding links to the measurement or the fix.

**Model behaviour on this data**

- **More context is not always better.** With the full engine history as context, TabPFN's 10–90% ranges were too
  narrow ([test set](#official-fd001-test-set), [sweep](#how-much-context)). Rows from one engine are near-duplicates,
  so a large context looks like more independent evidence than it is. A 1,000-row context hit the coverage target.
- **The best context size has to be measured.** Results did not change smoothly with context size, and the
  fold-to-fold spread is close to a cycle. Pick it on held-out groups (`benchmark/context_sweep.py`), never on the test set.
- **No outright win on the official test set.** TabPFN through the API had the lowest error by a small margin, but
  default XGBoost had the better NASA score and better-calibrated ranges. With 100 test engines, small gaps are noise.
- **"Unusual" is not "broken".** The unsupervised check flags worn engines close to failure as well as faulty
  sensors, so read its score next to the predicted remaining life.

**Developer experience**

| What happened | Fix in this repo | What would help newcomers |
|---|---|---|
| On macOS the first TabPFN call hung with no error once XGBoost was loaded: PyTorch and XGBoost each bring an OpenMP runtime. | `src/__init__.py` and the notebook set `OMP_NUM_THREADS=1` on macOS before either library loads. | A warning, or a troubleshooting entry for mixing TabPFN with XGBoost or LightGBM on macOS. |
| Started from Streamlit, TabPFN raised "No TabPFN access token found": there is no terminal for the interactive login. | The app explains the key setup; `.env` holds `TABPFN_TOKEN`. | Name the login page and the environment variable in the error message itself. |
| The API row didn't say which model ran. The server's default (TabPFN-4 at the time) appeared only in the cost estimate. | The benchmark labels the row with `TABPFN_API_MODEL`, or "server default model". | Return the model version with each fit or prediction. |
| On CPU, local TabPFN refuses tables above about 5,000 rows unless you override its guard. | Contexts are subsampled per engine; the API takes the full history. | Already documented; the context sweep shows a smaller context can also be more accurate. |
| Outlier percentiles all tied at 0 for anything below every reference row, so a worn engine looked like the faulty one. | Raw score and true remaining life are printed next to the percentile, with 300 held-out reference rows. | A worked example that shows how to read the scores. |
| Our own mistakes, kept here because they make good workshop material: coverage scored against uncapped truth, 10-cycle windows, and a weak XGBoost baseline. | Fixed. See [how we score](#benchmark). | Check the metric and the baseline before you trust any comparison. |

## Path to production (not built here)

In a real deployment, the scheduled scoring job reads sensor snapshots from the plant's data platform. It calls
TabPFN through the hosted API or a private-cloud deployment (for example AWS SageMaker or Azure AI Foundry, or from
Databricks). Then it writes notifications into the maintenance system. SAP customers can use TabPFN in
**SAP AI Core**. For very low latency, Prior Labs' distillation engine (part of the Commercial Enterprise License)
turns TabPFN into a compact, dataset-specific MLP or tree ensemble.

## What's next

- **TabPFN-4** (Dec 2026, API-only for now): up to 10M context rows, so the full history of a large fleet fits.
- **`group_col`** to tell TabPFN which rows belong to the same engine (see Prior Labs' docs on grouped data).
- **TabPFN-TS** to forecast the sensor curves themselves.
- Prior Labs' **MCP server** lets an AI assistant call TabPFN directly ("which engines need service this week?").
- Harder C-MAPSS subsets (FD002–FD004: six operating conditions, two fault modes).

## Licensing and data

- Code: MIT (this repo). TabPFN's code is Apache 2.0. TabPFN weights from v2.5 onwards are under
  **non-commercial** licences; commercial use goes through Prior Labs' API or enterprise licensing.
  This repo is for education and evaluation.
- Data: NASA Prognostics Center of Excellence, [CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
  A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure
  Simulation", PHM 2008.

## Development

```bash
pytest                                  # features, metrics, models, simulator and an app smoke test (baseline backend)
python scripts/build_notebooks.py       # regenerate both notebooks from one source
python benchmark/run_benchmark.py --skip-tabpfn   # XGBoost only, no TabPFN access needed
```
