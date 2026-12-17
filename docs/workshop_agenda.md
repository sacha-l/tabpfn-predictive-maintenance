# Workshop: "How long has this engine got?" (60 minutes)

**Audience:** developers and analysts, no ML background needed. Bring a laptop; Colab is enough.
**Outcome:** everyone gets a ranked maintenance list, with confidence ranges, from raw sensor data, and
knows why TabPFN needed no training to produce it.

| Time | Block | Notebook | Facilitator notes |
|---|---|---|---|
| 0–10 | The story, sequences → table | §1 | Unplanned downtime vs servicing healthy machines. The "isn't this time series?" question always comes up: we predict *cycles left* from a snapshot of the last 30 cycles, not future sensor values. |
| 10–18 | ✏️ Split by engine | §2 | The leakage reveal: a random row split shows about half the error of a split by engine (≈ 6 vs ≈ 13 cycles RMSE). Let people guess first. |
| 18–32 | ✏️ XGBoost vs TabPFN | §3 | Start the tuning cell, then talk while it runs: the wait *is* the point. Say it twice: TabPFN's `fit()` changes no weights; your table is the prompt. |
| 32–40 | ✏️ Ranges and the decision | §4 | About 80% coverage means honest ranges. Why the capped truth: no model trained on a capped target can predict past 125. Rank by the pessimistic end. |
| 40–48 | ✏️ Why? | §5 | Do the top drivers match engineering intuition (temperatures, pressures)? |
| 48–53 | Odd readings | §6 | A faked sensor fault gets flagged with no labels at all. |
| 53–60 | Live demo + next steps | app, §7 | Run "Fleet Health" for two minutes and show the scoreboard. Point to the API, Thinking mode, `group_col` and TabPFN-4. |

**Before the session:**
- Accept the TabPFN licence on the facilitator machine and pre-download the weights.
- Run the solutions notebook end to end.
- Have the baseline backend ready as a fallback if the Wi-Fi or the licence flow fails.

**Common snags:**
- The login prompt blocks a cell: set `TABPFN_TOKEN` (and `TABPFN_NO_BROWSER=1`) before running it.
- A slow CPU: lower `max_rows` to 500.
- Corporate proxies blocking the data download: hand out the three FD001 text files on a USB stick.
