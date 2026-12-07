# Build log

A running record of the issues hit while building this repo, the "aha" moments worth teaching, and the
steps Sacha needs to take himself. Newest entries at the bottom of each section.

## ⚠️ Steps you need to take

1. **Accept the TabPFN licence (one time).** The local weights are gated on Hugging Face. Open
   https://huggingface.co/Prior-Labs/tabpfn_3_5, accept the terms, then either run `hf auth login` or
   put a read token in `.env` as `HF_TOKEN=…`. Alternatively, run any TabPFN cell once and follow the
   browser login, or set `TABPFN_TOKEN` (see the README). Nobody can do this for you; it's your
   acceptance of Prior Labs' terms.
2. **Run the benchmark yourself and paste the real numbers into the README:**
   `python benchmark/run_benchmark.py`. The TabPFN rows could not be produced in the build environment
   (see Issue 1), so the README has no TabPFN numbers yet, on purpose.
3. **Run the workshop notebook top to bottom once**, ideally in Colab, before showing it to anyone.
   The TabPFN cells (sections 5, 6, 8 and 9) have not been run against the real model yet.
4. **Record a 2-minute screen capture of the Streamlit app**, using the TabPFN backend, for the README
   and the interview.

## 🐞 Issues hit during the build

| # | Issue | What was done |
|---|---|---|
| 1 | The build environment can't reach Hugging Face, and the weights are gated anyway, so **real TabPFN never ran during the build**. | All TabPFN code follows the current Prior Labs docs and the installed `tabpfn` 10.3.0 / `tabpfn-client` 0.11.4 signatures. The plumbing was exercised with a stand-in model (XGBoost behind the same interface). The baseline paths and tests ran for real. **Verify on your machine (Step 2–3).** |
| 2 | NASA's download page isn't reachable from scripts. | `scripts/download_data.py` pulls the identical FD001 text files from a public GitHub mirror and checks that there are 100 engines. The README links the official NASA page. |
| 3 | The first rule for dropping "constant" sensors (relative standard deviation) also dropped two useful sensors, s8 and s13, because their values are large and their variation small. | Switched to "fewer than 3 distinct values". This now keeps the 14 sensors the C-MAPSS literature uses, plus 2 operating settings. |
| 4 | The fleet log said "no training" for the XGBoost baseline too, which is wrong. | It now says "trained from scratch" for XGBoost and "context loaded, no training" for TabPFN. That's actually a nice contrast in the demo. |
| 5 | GitHub: the build environment's token was invalid, and a new repo can't be created from here. | Sacha creates an empty `sacha-l/tabpfn-predictive-maintenance`, then the code is pushed into it. |
| 6 | The outlier-detection notebook cell (section 9) could not be checked at all without real weights. Its result handling (turning the scores into a list) is the most likely place for a small fix. | Flagged to check first when you run the notebook. |
| 7 | Push to the new GitHub repo was refused (HTTP 403): the Claude GitHub App only has access to selected repositories, and new repos aren't added automatically. | Give the app access to this repo (GitHub → Settings → Applications → Claude → Configure → add the repo), then push again. |

## 💡 Aha moments (great workshop material)

- **The leakage trap is real and big.** The same XGBoost model scored **RMSE 11.2 cycles** with a random row split
  and **16.8 cycles** when split by engine. The random split looks 33% better and is a lie. It's the best "gotcha"
  slide in the workshop.
- **Tuning bought nothing here.** On the official test set, default XGBoost scored RMSE 19.3. A 20-candidate tuned
  search scored 18.9 after **138 s** of tuning, and an 8-candidate search scored 19.4. This is exactly the
  "hours of tuning" cost TabPFN removes. (All measured on a 2-core CPU.)
- **XGBoost's ranges are over-confident.** Its 10–90% band covered only **72%** of the true values (it should be
  about 80%). Calibration is where TabPFN should shine, so check this number first when you run it.
- **The scoreboard makes the business case.** In the simulation with the baseline model, all 20 live engines
  got a work order before failing, about **32 cycles ahead** on average. It's the "would it have saved money?"
  moment.
- **"Fit" means different things.** For XGBoost, `fit()` trains a model. For TabPFN, `fit()` just loads the
  context (and builds the KV cache). Same method name, completely different meaning. Say this out loud in
  the workshop.
- **The "when" question.** Predictive maintenance needs *when*, but it isn't time-series forecasting. The
  history gets squeezed into each row (rolling means and slopes), and the target is "cycles left".
