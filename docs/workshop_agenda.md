# Workshop: "How long has this engine got?" (60 minutes)

**Audience:** developers and analysts, no ML background needed. Bring a laptop; Colab is enough.
**Outcome:** everyone gets a ranked maintenance list, with confidence ranges, from raw sensor data, and
knows why TabPFN needed no training to produce it.

| Time | Block | Notebook | Facilitator notes |
|---|---|---|---|
| 0–5 | The story | §1 | Unplanned downtime vs servicing healthy machines. Ask the room: "How would you decide which engine to service first?" |
| 5–12 | Sequences → table | §2 | The "isn't this time series?" question always comes up. Answer: we predict *cycles left* from a snapshot, not future sensor values. |
| 12–20 | ✏️ Split by engine | §3 | The leakage reveal: random split ≈ 11 vs by-engine ≈ 17 cycles RMSE. Let people guess first. |
| 20–27 | The traditional way | §4 | Start the tuning cell, then talk while it runs. The wait *is* the point. |
| 27–35 | ✏️ TabPFN | §5 | Say it twice: `fit()` changes no weights; your table is the prompt. Compare times out loud. |
| 35–42 | ✏️ Ranges | §6–7 | Coverage is roughly 80% if the ranges are honest. Rank by the pessimistic end, and explain why. |
| 42–50 | ✏️ Why? | §8 | Do the top drivers match engineering intuition (temperatures, pressures)? |
| 50–55 | Odd readings | §9 | A faked sensor fault gets flagged with no labels at all. |
| 55–60 | Live demo + next steps | app | Run "Fleet Health" for two minutes, show the scoreboard. Point to the API, Thinking mode and TabPFN-4. |

**Before the session:**
- Accept the TabPFN licence on the facilitator machine and pre-download the weights.
- Run the solutions notebook end to end.
- Have the baseline backend ready as a fallback if the Wi-Fi or the licence flow fails.

**Common snags:**
- The licence prompt blocks a cell: use the `TABPFN_TOKEN` / `HF_TOKEN` route.
- A slow CPU: lower `max_rows` to 2,500.
- Corporate proxies blocking the data download: hand out the three FD001 text files on a USB stick.
