# Brief: "How long has this engine got?" A TabPFN predictive-maintenance workshop and live demo

**For:** a coding agent building this repo from scratch.
**Owner:** Sacha. He's preparing for a Developer Relations interview at Prior Labs, the company behind TabPFN.
**Written:** 7 December 2026.

---

## 1. Why this exists (read first)

Sacha is interviewing for a DevRel role at Prior Labs. The job is to create workshops, notebooks and demos that teach TabPFN to developers, data scientists and enterprise customers (SAP acquired Prior Labs in July 2026). This repo is his portfolio piece and his hands-on way to learn TabPFN. It has to be three things:

1. **A workshop.** A notebook he can teach from, where the learner writes the key TabPFN lines.
2. **A live demo.** A small web app that looks like the product an enterprise maintenance team would actually use.
3. **A showcase for Prior Labs' wider offering**, so he can talk credibly about more than `fit` and `predict`. Section 6 lists which features to show.

**About the owner:** Sacha is an experienced developer educator (Rust and TypeScript), but he is **new to Python ML**. He will read and run every file. So:
- Write clear, heavily commented, idiomatic Python. Prefer readable over clever.
- Explain the ML concepts in comments and markdown cells in plain English: what a regression target is, why the data is split by engine, what a quantile is.
- Don't hide the TabPFN calls behind abstractions in the notebook. They are the lesson.

---

## 2. The scenario

**The customer story.** A fleet operator runs a set of turbofan engines. An unexpected failure is expensive, and servicing healthy engines on a fixed schedule wastes money. The maintenance team wants a ranked list each day: which engines are running out of life, how much time each one has left, and how sure the model is.

**The ML framing (be precise about this, the owner asked about it specifically).** This is **regression on snapshot rows, not time-series forecasting.**
- Each row is one engine at one moment (one cycle).
- The columns summarise its recent history: current sensor values, plus rolling means and slopes over the last N cycles.
- The target is **Remaining Useful Life (RUL)**: the number of cycles until that engine fails.
- TabPFN predicts RUL with a **range**, for example "about 40 cycles, most likely between 28 and 61".
- Time-series forecasting (TabPFN-TS) would predict the future *sensor readings themselves*. That isn't what we're doing here. The README should explain this distinction in two sentences, because it's a common point of confusion.

**How it's used in production (what the demo simulates).** On a schedule, a job snapshots every engine, scores it against the fleet's history, and raises a work order when an engine's predicted life drops below a threshold. When an engine is serviced or fails, its full run gets added to the history. There's no model training at any point. The model's weights never change; only its context (the history table) grows.

---

## 3. Data

**Dataset:** NASA C-MAPSS turbofan engine degradation, subset **FD001**. It has 100 training engines run to failure and 100 test engines that stop before failure (with their true RUL given separately). There's one operating condition and one fault mode (HPC degradation). It's simulated US-government data and public.
- Official source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Convenience mirror, which is third-party (check it against the original before trusting it): https://huggingface.co/datasets/SoyVitou/NASA-C-MAPSS-Turbofan-Engine
- Cite Saxena, Goebel, Simon & Eklund (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation".
- Write a `make data` / `scripts/download_data.py` step. Don't commit the raw data if the licence or source makes that awkward; do document exactly where it came from.

**Feature engineering (`src/features.py`):**
- Columns: engine id, cycle, 3 operating settings, 21 sensors.
- Drop the near-constant columns. **Compute which ones they are, don't hard-code them.** In FD001 it's roughly 7 sensors plus one setting.
- For each sensor that's kept, add the rolling mean and the rolling slope over the last 10 cycles, plus the current cycle number.
- Target: `RUL = max_cycle_for_engine − current_cycle`. Cap it at 125 (the standard "piecewise-linear" cap used in the C-MAPSS literature: early in life, the exact RUL is unknowable and doesn't matter). Make the cap a config value and explain it in a comment.

**Splits. This is the most important correctness rule.**
- **Split by engine, never by row.** Rows from the same engine are highly correlated, so a random row split leaks the answer and inflates scores. Use `GroupKFold` / `GroupShuffleSplit` on engine id. Call this out as a teaching moment in the notebook: it's the classic mistake.
- For the **live demo**, hold out about 20 of the 100 training engines as the "live fleet". They run to failure, so the simulation can actually reach failure and we can score whether we caught it. The other ~80 engines are the history the model uses as context.
- Use the official test set + `RUL_FD001.txt` for the reported benchmark numbers.

**Context size.** FD001 training has about 20k rows.
- On CPU, the local `tabpfn` package caps at about 5,000 training rows for TabPFN-3 and later unless you override it.
- So the demo, on CPU, subsamples the history. Take every k-th cycle per engine, which keeps every engine represented. Make the subsample size configurable.
- On a GPU, or through the API, use all of it.

---

## 4. Deliverables (repo layout)

```
tabpfn-predictive-maintenance/
├── README.md                  # story, quickstart, results table, honest limitations
├── llms.txt                   # (see §6): machine-readable guide to this repo for AI assistants
├── pyproject.toml / requirements.txt
├── .env.example               # TABPFN_TOKEN=, BACKEND=local|api|baseline
├── scripts/download_data.py
├── src/
│   ├── features.py            # loading, cleaning, rolling features, RUL target, engine-level splits
│   ├── models.py              # backend wrapper: local tabpfn / tabpfn-client API / XGBoost baseline
│   ├── fleet.py               # fleet simulator: advances live engines cycle by cycle, raises work orders
│   └── explain.py             # SHAP drivers + outlier scores
├── notebooks/
│   ├── 01_workshop.ipynb      # exercises: TODO cells the learner fills in
│   └── 01_workshop_solutions.ipynb
├── benchmark/run_benchmark.py # TabPFN vs XGBoost (default + tuned): accuracy, interval quality, wall time
├── app/app.py                 # Streamlit "Fleet Health" demo
├── docs/
│   ├── workshop_agenda.md     # 60-min agenda + facilitator notes
│   └── talk_track.md          # 5-minute demo script for an interview / meetup
└── tests/                     # small tests: no leakage across splits, RUL computed correctly, simulator ticks
```

### 4a. Workshop notebook (`01_workshop.ipynb`): about 60 minutes

Each section has a short markdown explanation, then a cell. The cells marked **[TODO]** are the ones the learner writes, about 1–5 lines each. The solutions notebook is identical with the TODOs filled in.

1. **The story.** The cost of surprise breakdowns, and what RUL means. Show one engine's sensors drifting towards failure (one chart).
2. **From sequences to snapshot rows.** Build the features, and explain *why* (this answers "isn't this time series?").
3. **Split by engine.** **[TODO]** Use `GroupShuffleSplit`. Show what happens with a random split (inflated score), as a "gotcha" box.
4. **Baseline: XGBoost.** Train it with default settings, then a small randomized tuning search. **Time both.**
5. **TabPFN.** **[TODO]** `TabPFNRegressor().fit(...)`, then `.predict(...)`. Time it. Compare RMSE and the NASA asymmetric score on the same test engines.
6. **Ranges, not just numbers.** **[TODO]** Call `predict(X, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])`. Check the coverage: what fraction of true RULs land inside the 10–90% band (ideally about 80%)? Plot five engines with their bands.
7. **The maintenance decision.** Turn predictions into a ranked "service these first" list using the *lower* bound, not the median. Explain why that's the cautious choice.
8. **Why did it flag this engine?** SHAP drivers for one flagged engine (see §6). Compare them with intuition: temperatures and pressures trend as the compressor degrades.
9. **Odd readings.** Run outlier detection on the latest snapshots (see §6).
10. **Wrap-up.** Three takeaways, and where to go next: the API, Thinking mode, TabPFN-4, TabPFN-TS.

**It must run on a free Colab CPU runtime in under about 10 minutes total**, using the subsampling and small `n_estimators` where needed. Note where a GPU or the API helps.

### 4b. Live demo (`app/app.py`, Streamlit): "Fleet Health"

It should look and feel like an internal enterprise tool: clean, calm, data-dense. No marketing gloss. Label it clearly as a demo on simulated data.

- **Fleet table (home).** One row per live engine: predicted RUL (median), a 10–90% range, a status pill (Healthy / Watch / Service now), and the cycles since the last service. Sorted by the lower bound, ascending.
- **"Advance time" control.** Buttons for +1 cycle and +10 cycles, plus an auto-play toggle. Each tick reveals the next cycle of sensor data for every live engine and **re-scores without refitting**: the model is fitted once on the history with `fit_mode="fit_with_cache"`, and predictions reuse it. Show the prediction latency per tick, so the "no retraining" point is visible.
- **Work orders.** When an engine's lower bound crosses below a threshold (configurable, default 20 cycles), create a work order: id, engine, created at cycle, predicted window, top 3 drivers. Show them in a panel with an "Export work orders (CSV)" button. Lay the export out *like* a maintenance-system notification (asset id, priority, description, due by), and label it **"mock SAP Plant Maintenance export"**. Don't claim a real SAP integration.
- **Engine detail.** Click an engine to see its sensor trends, the RUL prediction over time with the shaded band, and a SHAP bar chart for the latest snapshot.
- **Scoreboard.** Because the live engines run to failure, we know the truth. Show: failures caught in time (a work order was raised at least X cycles before failure), failures missed, and early or unnecessary work orders. This is the "would it have saved money?" view, and it's the strongest moment in the demo.
- **History grows.** When a live engine fails or is serviced, append its run to the history and **refit** (a few seconds). In the UI, explain that this is updating context, not training: the weights don't change. Note that the KV cache is tied to the training data, so a context change means a refit.
- **Backend switch** in the sidebar: `Local TabPFN` / `TabPFN API` / `XGBoost baseline`. Show the active model version.
- **Anomaly flag** (optional but nice): a small icon on engines whose latest snapshot has an unusually low outlier score ("sensor reading looks unusual, check the sensor before trusting the prediction").

Run it with `streamlit run app/app.py`. The README should include a screenshot or GIF.

### 4c. Benchmark (`benchmark/run_benchmark.py`)

On the official FD001 test set, report for each model: RMSE, the NASA scoring function, 10–90% interval coverage (TabPFN only; also try XGBoost quantile regression for a fair comparison), and wall time for fit, tuning and prediction. Run it on the hardware available, state that hardware in the results, and **write the README results table from the actual output**.

---

## 5. TabPFN technical notes (check them against the docs, APIs move fast)

- **Install:** `pip install tabpfn` (Python ≥ 3.10). Extras: `pip install "tabpfn-extensions[interpretability,unsupervised]"`. API: `pip install tabpfn-client`.
- **Licence and auth.** On first local use, TabPFN opens a browser to log in and accept the model licence. On headless machines you set `TABPFN_TOKEN` instead. **The agent must not accept the licence or create accounts for Sacha: stop and ask him to do it.** Read tokens from env or `.env` and never commit them.
- **Model versions (as of 7 Dec 2026):**
  - **TabPFN-4** was released 2 Dec 2026. It's **API only**, with open weights planned for 2027. Its context is up to 10M rows, and its architecture is sub-quadratic.
  - **TabPFN-3.5** (Sep 2026) is the newest model with downloadable weights. Its weights are non-commercial.
  - **TabPFN-3** (May 2026) introduced Thinking mode and up to 1M rows.
  - Weights from 2.5 onwards are non-commercial; the code is Apache 2.0 since package v9.0.0. The README needs a "Licensing" line saying the demo is for education and evaluation.
- **Quantiles:** `reg.predict(X, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])` returns one array per quantile. `output_type="full"` returns a dict (`mean`, `median`, `mode`, `quantiles`, `criterion`, `logits`). The local and client versions differ slightly.
- **KV cache:** `TabPFNRegressor(fit_mode="fit_with_cache")`. Fitting is slower and uses more memory; repeated predictions are faster. A cache is valid only for the training data and config that created it, so refit when the history changes. In the managed API, **KV caching doesn't work together with Thinking mode**.
- **SHAP:**
  - Locally, use `tabpfn_extensions.interpretability.shapiq.get_tabpfn_imputation_explainer(model=..., data=X_train)` with a cached fit, and `.explain(x, budget=...)`. Docs guidance: a budget of about 128–512 for 10–20 features, 512–2048 for 20+.
  - Avoid `get_tabpfn_explainer` (it refits for every coalition, which is slow).
  - With the API, use `tabpfn_client.explain.permutation_shap`, and check the cost with `estimate_cost` first.
  - Explain only the engine the user clicked on, and cache the result.
- **Outliers:** `tabpfn_extensions.unsupervised.TabPFNUnsupervisedModel(tabpfn_clf=..., tabpfn_reg=...)`, then `.fit(X)` and `.outliers(torch.tensor(X), n_permutations=...)`. A lower score means more anomalous. It's slow, so run it on the latest snapshots only, with few permutations, in a background step.
- **API extras worth one cell each in the notebook (optional, and they cost API credits):**
  - **Thinking mode:** `TabPFNRegressor(thinking_mode=True, thinking_effort="mini")` via `tabpfn-client` (≥ 0.7.1 for the November 2026 features). This spends more compute at fit time for better accuracy.
  - Pointing the same code at TabPFN-4.
  - `save_model()` / `load_model()` to reuse a fit across sessions.
  - **Always** estimate the cost before a long run.
- **Practitioner tips from the docs:** don't scale or one-hot encode, pass a raw DataFrame, let TabPFN handle the missing values, and predict big test sets in chunks.
- **Doc pages to check against** (Prior Labs publishes an `llms.txt` at https://docs.priorlabs.ai/llms.txt, so use it):
  - Predictive distribution: https://docs.priorlabs.ai/capabilities/predictive-distribution.md
  - KV cache: https://docs.priorlabs.ai/capabilities/kv-cache.md
  - Interpretability: https://docs.priorlabs.ai/capabilities/interpretability.md
  - Anomaly detection: https://docs.priorlabs.ai/capabilities/anomaly-detection.md
  - Thinking mode: https://docs.priorlabs.ai/capabilities/thinking-mode.md
  - Forecasting (TabPFN-TS, for the README's "what's next"): https://docs.priorlabs.ai/capabilities/forecasting.md
  - MCP server: https://docs.priorlabs.ai/agentic/mcp.md
  - Weights and auth: https://docs.priorlabs.ai/models/accessing-model-weights.md

---

## 6. Prior Labs offering to showcase (map each to the repo)

| Feature | Where it shows up | What Sacha can say about it |
|---|---|---|
| In-context learning, no training | Notebook §5; app "Advance time" | "One pretrained model; the fleet's history is the context. New data means new context, not a retraining project." |
| Predictive distributions (quantiles) | Notebook §6; app ranges and the lower-bound ranking | "Maintenance teams need *how sure*, not just a number. The range drives the decision." |
| KV cache (`fit_with_cache`) | App re-scoring each tick, with latency shown | "Fit once, score the fleet every hour cheaply. That's the production pattern." |
| Interpretability (SHAP via extensions) | Notebook §8; app engine detail; top drivers in work orders | "Engineers won't act on a black box. Each alert says why." |
| Unsupervised outlier detection | Notebook §9; app anomaly flag | "Same model family, no labels: catches broken sensors before they cause bad predictions." |
| Hosted API (`tabpfn-client`), Thinking mode, TabPFN-4 | Backend switch; optional notebook cells | "Start locally, scale through the API, and turn on Thinking when accuracy matters more than latency." |
| Enterprise path (SAP AI Core, AWS/SageMaker, Foundry; distillation "Fast Inference Mode") | README "Path to production" section, **text only** | "The demo's export mimics a maintenance work order. In a real SAP shop, this is where TabPFN in SAP AI Core plugs in." |
| TabPFN-TS | README "What's next" | "If you need to forecast the sensor curves themselves, that's the time-series model. Different question." |
| MCP server / agent tooling | README "What's next" (one line) | "Prior Labs ships an MCP server, so an AI assistant can call TabPFN directly." |
| `llms.txt` | Repo root | Prior Labs publishes one; the repo does too. This ties to Sacha's own work on llms.txt-based onboarding. |

---

## 7. Honesty rules (non-negotiable: this goes in front of a research company)

- Report the results that were actually measured, on the stated hardware. Never write numbers from memory or from marketing.
- If TabPFN only matches tuned XGBoost on accuracy, **say so**. The story is then speed, no tuning, and calibrated ranges. Prior Labs respects honest baselines more than hype.
- C-MAPSS is **simulated**. The demo UI is a **mock**. The SAP export is a **mock**. Label all three.
- Benchmark claims about TabPFN-4 or the leaderboards are Prior Labs' own figures. If they're mentioned at all, attribute them to Prior Labs.

---

## 8. Milestones (build in this order, and demo each one before moving on)

1. **Data and features**, with tests: engine-level split, RUL correctness, no leakage.
2. **Baseline + TabPFN in a script:** RMSE and timing on the FD001 test set.
3. **Workshop notebook**, exercises and solutions. Must pass on CPU in Colab.
4. **Streamlit app:** fleet table, then time advance with cached re-scoring, then work orders, then the scoreboard.
5. **Explanations and outliers** in the app.
6. **Backend switch with API support** (needs Sacha's token, so ask him).
7. **README** (with real results and a screenshot), `llms.txt`, workshop agenda, 5-minute talk track.

**Definition of done:**
- A fresh clone, `pip install`, the data download step and `streamlit run` give a working demo on a laptop CPU in under 5 minutes of setup.
- The notebook runs top to bottom in Colab.
- Every number in the README comes from `run_benchmark.py` output.
- Sacha can explain every TabPFN call in it.

## 9. Out of scope

- Real SAP integration.
- User accounts.
- Deployment to the cloud. A local or Streamlit Community Cloud deploy is fine later, if Sacha asks.
- FD002–FD004 (a stretch goal for a second workshop).
- Fine-tuning.
- Time-series forecasting.
