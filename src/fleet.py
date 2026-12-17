"""A small simulation of how predictive maintenance runs in production.

* History  – engines that already ran to failure. This table is TabPFN's
             *context*: the examples it learns from, in a single forward pass.
* Live fleet – engines currently in service. We replay their sensor logs one
             cycle at a time, as if the data were streaming in.

Every tick:
  1. each running engine produces a new snapshot row,
  2. the model scores all of them (remaining life as a 10–90% range),
  3. if an engine's *pessimistic* estimate (10th percentile) drops below the
     threshold, a work order is raised,
  4. if an engine actually fails, we check whether we warned in time, and its
     complete run is added to the history.

No step trains a model. When the history grows we call fit() again, which for
TabPFN just swaps in the bigger context (and rebuilds the KV cache). Because
the engines are simulated, we know the true remaining life, so we can score
the system honestly: how many failures would it have caught?
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .features import FeatureSpec, split_engines, subsample_context
from .models import RULModel, XGBoostQuantile


@dataclass
class WorkOrder:
    id: str
    unit: int
    raised_at_tick: int
    engine_cycle: int
    q10: float
    best_guess: float
    q90: float
    drivers: str = ""
    status: str = "open"           # open → caught | late | serviced
    true_rul_when_raised: int = 0  # ground truth, only known because this is a simulation
    note: str = ""


@dataclass
class FleetSimulator:
    model_factory: Callable[[], RULModel]
    table: pd.DataFrame            # full training table with features + rul + rul_true
    spec: FeatureSpec
    live_fraction: float = 0.2
    max_context_rows: int | None = 1000
    threshold: float = 20.0        # raise a work order when q10 ≤ threshold (cycles)
    lead_cycles: int = 10          # a warning counts as "in time" if raised ≥ this many cycles before failure
    seed: int = 0
    explain_fn: Callable | None = None   # optional: (model, background, row) -> (Series, method)

    # runtime state
    tick_count: int = field(default=0, init=False)
    events: list[str] = field(default_factory=list, init=False)
    work_orders: list[WorkOrder] = field(default_factory=list, init=False)
    predictions: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        units = self.table["unit"].unique()
        hist_units, live_units = split_engines(units, self.live_fraction, self.seed)
        self.history = self.table[self.table["unit"].isin(hist_units)].copy()
        self.live = self.table[self.table["unit"].isin(live_units)].copy()
        rng = np.random.default_rng(self.seed)
        life = self.live.groupby("unit")["cycle"].max()
        # Start each live engine part-way through its life (30–180 cycles before
        # failure) so failures arrive at different times during the demo.
        start = {u: int(max(10, life[u] - rng.integers(30, 180))) for u in life.index}
        self.cycle = dict(start)
        self.last_cycle = life.to_dict()
        self.status = {u: "running" for u in life.index}
        self.model: RULModel | None = None
        self.fit()
        self.score()

    # ------------------------------------------------------------------ model
    @property
    def feature_columns(self) -> list[str]:
        return self.spec.feature_columns

    def fit(self) -> None:
        ctx = subsample_context(self.history, self.max_context_rows, seed=self.seed)
        self.context = ctx
        self.model = self.model_factory()
        self.model.fit(ctx[self.feature_columns], ctx["rul"])
        how = ("trained from scratch" if isinstance(self.model, XGBoostQuantile)
               else "context loaded, no training")
        self.log(f"Model ready: {self.model.describe()} · {len(ctx):,} history rows from "
                 f"{self.history['unit'].nunique()} engines · {self.model.last_fit_seconds:.1f}s ({how})")

    # --------------------------------------------------------------- snapshots
    def running_units(self) -> list[int]:
        return [u for u, s in self.status.items() if s == "running"]

    def snapshot(self, units=None) -> pd.DataFrame:
        units = self.running_units() if units is None else units
        rows = [self.live[(self.live["unit"] == u) & (self.live["cycle"] == self.cycle[u])] for u in units]
        return pd.concat(rows) if rows else self.live.iloc[0:0]

    def score(self) -> pd.DataFrame:
        snap = self.snapshot()
        if snap.empty:
            return snap
        pred = self.model.predict_quantiles(snap[self.feature_columns])
        snap = snap.assign(**{c: pred[c].to_numpy() for c in pred.columns})
        for _, r in snap.iterrows():
            self.predictions.append(dict(tick=self.tick_count, unit=int(r.unit), cycle=int(r.cycle),
                                         mean=r["mean"], q10=r.q10, q50=r.q50, q90=r.q90,
                                         rul_true=int(r.rul_true)))
        self._raise_work_orders(snap)
        return snap

    # -------------------------------------------------------------------- time
    def tick(self, n: int = 1) -> None:
        """Advance the whole fleet by n cycles, scoring after every cycle."""
        for _ in range(n):
            if not self.running_units():
                break
            self.tick_count += 1
            failed = []
            for u in self.running_units():
                self.cycle[u] += 1
                if self.cycle[u] >= self.last_cycle[u]:
                    failed.append(u)
            for u in failed:
                self._handle_failure(u)
            if failed:
                self.fit()   # the history grew → refresh the context (still no training)
            self.score()

    def service(self, unit: int) -> None:
        """The maintenance team acts on a work order: engine is taken out of
        service before it fails."""
        if self.status.get(unit) != "running":
            return
        self.status[unit] = "serviced"
        true_left = int(self.last_cycle[unit] - self.cycle[unit])
        wo = self._open_order(unit)
        if wo:
            wo.status, wo.note = "serviced", f"serviced with {true_left} cycles of true life left"
        self.log(f"Engine {unit} serviced at cycle {self.cycle[unit]} ({true_left} cycles before it would have failed)")

    # ----------------------------------------------------------------- helpers
    def _open_order(self, unit: int) -> WorkOrder | None:
        return next((w for w in self.work_orders if w.unit == unit and w.status == "open"), None)

    def _raise_work_orders(self, scored: pd.DataFrame) -> None:
        for _, r in scored.iterrows():
            u = int(r.unit)
            if r.q10 <= self.threshold and self._open_order(u) is None:
                drivers = ""
                if self.explain_fn is not None:
                    try:
                        contrib, _ = self.explain_fn(self.model, self.context[self.feature_columns],
                                                     scored.loc[[r.name], self.feature_columns])
                        drivers = ", ".join(f"{k} ({v:+.0f})" for k, v in contrib.head(3).items())
                    except Exception as exc:  # explanations are a bonus, never block an alert
                        drivers = f"(explanation unavailable: {type(exc).__name__})"
                wo = WorkOrder(id=f"WO-{len(self.work_orders) + 1:04d}", unit=u, raised_at_tick=self.tick_count,
                               engine_cycle=int(r.cycle), q10=round(r.q10, 1), best_guess=round(r["mean"], 1),
                               q90=round(r.q90, 1), drivers=drivers, true_rul_when_raised=int(r.rul_true))
                self.work_orders.append(wo)
                self.log(f"{wo.id} raised for engine {u}:  ~{r["mean"]:.0f} cycles left "
                         f"(likely {r.q10:.0f}–{r.q90:.0f})")

    def _handle_failure(self, unit: int) -> None:
        self.status[unit] = "failed"
        wo = self._open_order(unit)
        if wo and wo.true_rul_when_raised >= self.lead_cycles:
            wo.status, wo.note = "caught", f"warning came {wo.true_rul_when_raised} cycles before failure"
            outcome = f"caught ✓ (warned {wo.true_rul_when_raised} cycles ahead)"
        elif wo:
            wo.status, wo.note = "late", f"warning came only {wo.true_rul_when_raised} cycles before failure"
            outcome = "warning too late ✗"
        else:
            outcome = "missed ✗ (no work order)"
        self.log(f"Engine {unit} failed at cycle {self.cycle[unit]}: {outcome}. Its full run joins the history.")
        run = self.live[self.live["unit"] == unit]
        self.history = pd.concat([self.history, run])

    def log(self, msg: str) -> None:
        self.events.append(f"[t={self.tick_count}] {msg}")

    # ----------------------------------------------------------------- reports
    def fleet_table(self) -> pd.DataFrame:
        """Latest prediction per engine, sorted by the pessimistic estimate."""
        if not self.predictions:
            return pd.DataFrame()
        p = pd.DataFrame(self.predictions)
        latest = p.sort_values("tick").groupby("unit").tail(1).set_index("unit")
        latest["status"] = [self.status[u] for u in latest.index]
        latest["work_order"] = [(self._open_order(u).id if self._open_order(u) else "") for u in latest.index]
        # Running engines first, most at-risk (lowest pessimistic estimate) on top.
        latest["_not_running"] = latest["status"] != "running"
        return latest.sort_values(["_not_running", "q10"]).drop(columns="_not_running")

    def prediction_history(self, unit: int) -> pd.DataFrame:
        p = pd.DataFrame(self.predictions)
        return p[p["unit"] == unit].sort_values("tick") if not p.empty else p

    def scoreboard(self) -> dict:
        failed = [u for u, s in self.status.items() if s == "failed"]
        caught = [w for w in self.work_orders if w.status == "caught"]
        late = [w for w in self.work_orders if w.status == "late"]
        serviced = [w for w in self.work_orders if w.status == "serviced"]
        missed = len(failed) - len(caught) - len(late)
        return {
            "running": len(self.running_units()),
            "open_work_orders": sum(w.status == "open" for w in self.work_orders),
            "failures": len(failed),
            "caught_in_time": len(caught),
            "warned_too_late": len(late),
            "missed": missed,
            "serviced": len(serviced),
            "avg_warning_lead": round(float(np.mean([w.true_rul_when_raised for w in caught])), 1) if caught else None,
        }

    def work_orders_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(w) for w in self.work_orders])
