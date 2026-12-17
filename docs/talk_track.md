# Five-minute demo script: Fleet Health

**0:00 Problem.** "Twenty jet engines are in service. An unplanned failure costs a fortune; servicing healthy
engines wastes money. The maintenance lead wants one thing each morning: which engine first, how long it has,
and how sure we are."

**0:40 Start (TabPFN backend).** Point at the event log: *"context loaded, no training."* "TabPFN read the
history of 80 engines that already failed, as context. Prior Labs pre-trained it once, on synthetic
tables. It never trained on this data."

**1:20 Fleet table.** "Every engine gets a best guess and a 10–90% range. We sort by the pessimistic end,
because a late warning means a breakdown."

**1:50 Advance time.** Press "Run to next event" a few times. "New sensor readings arrive and every engine is
re-scored in well under a second; that's the KV cache. A work order appears with its top drivers."

**2:40 Engine detail.** Open the flagged engine. "The band narrows as it approaches failure, and the true value,
which we only know because this is simulated, stays inside it. Why this prediction? Temperatures and pressures
drifting: what an engineer would look for."

**3:30 Scoreboard.** Run on to the end. "N of 20 failures caught in time, warned about X cycles ahead on average."

**4:00 Contrast.** Switch the backend to XGBoost and restart. The log now says *"trained from scratch"*. "Same
data, the traditional way: train, tune, retrain whenever the history changes. TabPFN skips all of that."

**4:30 Close.** "Running it at scale goes through the API, with no GPU and the newest models like TabPFN-4, or
through SAP AI Core for SAP customers. And it's all in a notebook you can run in ten minutes."

*Honesty line, if asked:* quote the README's benchmark table as it stands. If TabPFN only matches tuned XGBoost
on accuracy, say so, then point to what it adds: no tuning, a full predictive distribution, and updates without
retraining.
