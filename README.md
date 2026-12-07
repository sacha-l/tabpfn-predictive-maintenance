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

## What the demo shows

- **Fleet table:** every engine's best guess, 10–90% range and status, ranked by risk.
- **Advance time:** +1 / +10 cycles, or run to the next event. The scoring latency is shown on every tick.
- **Work orders:** raised automatically with their top drivers, plus a CSV export shaped like a maintenance notification (mock).
- **Engine detail:** prediction band over time against the true remaining life (knowable only because the data is simulated), sensor trends, and "Why this prediction?".
- **Scoreboard:** failures caught in time vs missed, and the average warning lead. This is the "would it have saved money?" view.
- **Backend switch:** local TabPFN · TabPFN API (optionally with Thinking) · XGBoost baseline.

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

**Measured so far** (official FD001 test set, 100 engines, 2-core CPU, 7 Dec 2026):

| Model | RMSE (cycles) ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) | Fit time |
|---|---|---|---|---|
| XGBoost, default settings | 19.3 | 964 | 0.72 | 2 s |
| XGBoost, tuned (20-candidate search × 4 folds) | 18.9 | 1,052 | 0.71 | 143 s (incl. tuning) |
| TabPFN, local | *run the benchmark to fill this in* | | | |

The TabPFN row is deliberately empty: it couldn't be run in the build environment (see `docs/BUILD_LOG.md`).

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
