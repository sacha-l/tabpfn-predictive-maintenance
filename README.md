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
| 🗒️ Workshop agenda · 5-minute demo script · build log | `docs/` |

> **Demo, not a product.** The data is NASA's *simulated* C-MAPSS engines. The work-order export imitates a
> maintenance notification; it is not a real SAP integration.

---

## What the demo shows

Fleet Health replays 20 live engines cycle by cycle, re-scores them after every cycle, and raises a work order
when one is running out of life.

*The screenshots show local TabPFN on an Apple Silicon laptop, with **History rows used as context** set to 1,000. The
app's default is 5,000, which was [less accurate in our benchmark](#what-we-measured-on-this-dataset).*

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
- **Why this prediction?** shows how many cycles each feature added or removed.

Switch between local TabPFN, the TabPFN API (optionally with Thinking) and XGBoost in the sidebar, then press
**Start / reset simulation** to run the same scenario on another model.

## Why TabPFN should be your first choice

**For small and medium-sized tables, start with TabPFN and make every other model beat it.** Across public
benchmarks, its default settings outperform tree ensembles that were tuned for hours, and it returns a full predictive
distribution. It doesn't win on every dataset: [on this one, it is roughly level with XGBoost](#what-we-measured-on-this-dataset).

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
  ([report, section 2.2](https://arxiv.org/abs/2609.17895)). That applies here, because we predict for unseen engines.
- **Very low latency.** Tree models predict single rows far faster, especially on a CPU.
- **Commercial use of the open weights.** Their licence doesn't allow it. Use the API or an enterprise licence.

### What we measured on this dataset

On the official FD001 test set, **TabPFN did not beat XGBoost on RMSE**, and the choice of context mattered a lot:

| Model | Rows used | RMSE ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) |
|---|---|---|---|---|
| XGBoost, default | 20,631 | 19.4 | 968 | 0.74 |
| XGBoost, tuned | 20,631 | **18.6** | 960 | 0.69 |
| TabPFN, 1,000-row context | 1,000 | 20.1 | **935** | 0.73 |
| TabPFN, 5,000-row limit (the default here) | 4,163 | 23.1 | 1,367 | 0.55 |

- **More context made TabPFN worse.** We saw the same pattern on held-out training engines (four splits): RMSE rose from
  19.1 to 20.9 and coverage fell from 0.80 to 0.60 between the 1,000-row and 5,000-row limits. A likely reason is that
  rows from one engine are near-duplicates, so extra rows add confidence without adding new engines.
- **TabPFN did more with little data.** On those same splits, with 1,000 rows each, it averaged RMSE 19.1 against 20.4
  for default XGBoost. The splits vary by several cycles, so treat this as a hint, not proof.
- **Better features probably matter more than the model here.** Other projects report
  [13.6 with gradient boosting on 30-cycle windows](https://github.com/arielmelong/turbofan-rul) and
  [14.9 with an LSTM](https://arxiv.org/abs/2604.27234). Their protocols differ from ours, but our 10-cycle features are
  the first thing to improve.

We ran the 5,000-row limit first, then chose 1,000 rows using the held-out engines. An early check had already shown us a
test score at 1,000 rows, so that choice was not fully blind.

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

The local model weights are free for non-commercial use but gated. You need to accept the licence once:

1. Open https://huggingface.co/Prior-Labs/tabpfn_3_5 and accept the terms.
2. Run `hf auth login`, or copy `.env.example` to `.env` and paste a Hugging Face read token as `HF_TOKEN`.
3. For the **hosted API** (no GPU; newest models such as TabPFN-4; Thinking mode), create a key at
   https://platform.priorlabs.ai/account/api-keys and set `TABPFN_TOKEN=<key>` in `.env` (then restart the app).
   Or log in once from a terminal, which caches the key:
   `python -c "import tabpfn_client; tabpfn_client.interactive_login()"`.
   API calls use credits; check `tabpfn_client.estimate_cost` before long runs.

On a laptop CPU, the local package accepts up to about 5,000 context rows. The app and notebook subsample the
history to stay under that. On a GPU or through the API, use the full history.

---

## The idea in 60 seconds

1. **Sequences become a table.** Each (engine, cycle) is one snapshot row: current sensor values, plus 10-cycle
   rolling means and slopes, so the row "remembers" the recent past. The target is cycles until failure (capped at 125).
2. **History is context, not training data.** 80 engines that already ran to failure form the context. TabPFN
   was pre-trained once, by Prior Labs, on millions of synthetic tables. `fit()` changes no weights.
3. **Ranges drive decisions.** TabPFN returns a predictive distribution. Work orders trigger on the *pessimistic*
   end (10th percentile), because a late warning means a breakdown.
4. **The fleet keeps moving.** Each tick, new readings arrive and every engine is re-scored, cheaply, thanks to
   the KV cache. When an engine fails, its run joins the context. Still no training.

**Isn't this time series?** Not in the forecasting sense. We predict *how long is left* from a snapshot of the recent
past: regression on a table. Forecasting the sensor curves themselves would be a job for TabPFN-TS.

## Prior Labs features used

| Feature | Where |
|---|---|
| In-context learning: no training, no tuning | everywhere; compare the event log for TabPFN vs XGBoost |
| Predictive distributions (`output_type="quantiles"`) | ranges, risk ranking, work-order trigger |
| KV cache (`fit_mode="fit_with_cache"`) | fast re-scoring each tick |
| Interpretability (`tabpfn-extensions` + shapiq) | "Why this prediction?", work-order drivers, notebook §8 |
| Unsupervised outlier detection (`TabPFNUnsupervisedModel`) | "Scan latest readings", notebook §9 |
| Hosted API (`tabpfn-client`), Thinking mode | backend switch, benchmark `--api --thinking` |

## Benchmark

`python benchmark/run_benchmark.py` writes `benchmark/results.md`. Every number in this section must come from that file.

**Measured** (official FD001 test set, 100 engines, Apple Silicon, 10 Dec 2026):

| Model | RMSE (cycles) ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) | Fit time |
|---|---|---|---|---|
| XGBoost, default settings | 19.4 | 968 | 0.74 | 3 s |
| XGBoost, tuned (20-candidate search × 4 folds) | 18.6 | 960 | 0.69 | 207 s (incl. tuning) |
| TabPFN, local, 5,000-row limit (default) | 23.1 | 1,367 | 0.55 | 153 s (incl. first model download) |
| TabPFN, local, `--max-rows 1000` | 20.1 | 935 | 0.73 | 9 s |

The last row comes from a second run, saved in `benchmark/results_context_1000.md`. See
[what we measured on this dataset](#what-we-measured-on-this-dataset) for what these numbers mean.

## Path to production (not built here)

In a real deployment, the scheduled scoring job reads sensor snapshots from the plant's data platform. It calls
TabPFN through the hosted API or a private-cloud deployment (AWS SageMaker, Azure AI Foundry, Google Vertex AI,
Databricks, Snowflake). Then it writes notifications into the maintenance system. SAP customers can use TabPFN
in **SAP AI Core**. For very low-latency needs, Prior Labs' enterprise *Fast Inference Mode* distils TabPFN
into a compact model.

## What's next

- **TabPFN-4** (Dec 2026, API-only for now): up to 10M context rows, so the full history of a large fleet fits.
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
pytest                                  # features, splits, simulator and an app smoke test (baseline backend)
python scripts/build_notebooks.py       # regenerate both notebooks from one source
```
