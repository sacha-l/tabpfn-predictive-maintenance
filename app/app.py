"""Fleet Health: a predictive-maintenance console powered by TabPFN.

Run:  streamlit run app/app.py

A demo on simulated NASA C-MAPSS engine data. The work-order export only
imitates a maintenance-system notification; it is not a real SAP integration.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.explain import explain_row, outlier_scores  # noqa: E402
from src.features import DEFAULT_RUL_CAP, build_training_table  # noqa: E402
from src.fleet import FleetSimulator  # noqa: E402
from src.models import load_dotenv, make_model  # noqa: E402

load_dotenv()
st.set_page_config(page_title="Fleet Health · TabPFN", page_icon="🛠️", layout="wide")

BACKEND_LABELS = {
    "local": "TabPFN (local)",
    "api": "TabPFN (Prior Labs API)",
    "baseline": "XGBoost (traditional baseline)",
}


@st.cache_data(show_spinner="Loading engine data…")
def load_table():
    return build_training_table()


def status_label(q10: float, status: str, threshold: float) -> str:
    if status == "failed":
        return "⛔ Failed"
    if status == "serviced":
        return "🔧 Serviced"
    if q10 <= threshold:
        return "🔴 Service now"
    if q10 <= threshold * 2.5:
        return "🟠 Watch"
    return "🟢 Healthy"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    default_backend = os.getenv("BACKEND", "local")
    backend = st.radio("Model", list(BACKEND_LABELS), format_func=BACKEND_LABELS.get,
                       index=list(BACKEND_LABELS).index(default_backend) if default_backend in BACKEND_LABELS else 0)
    thinking = False
    if backend == "api":
        thinking = st.checkbox("Thinking mode (more compute at fit time, costs more credits)", value=False)
    if backend == "local":
        n_estimators = st.slider("Ensemble size (n_estimators)", 1, 8, 4,
                                 help="More forward passes = slightly better, slower.")
    threshold = st.slider("Raise a work order when the pessimistic estimate is below (cycles)", 5, 60, 20)
    lead = st.slider("A warning counts as 'in time' if it comes at least (cycles) before failure", 1, 40, 10)
    ctx_rows = st.select_slider("History rows used as context", options=[500, 1000, 2500, 5000, "all"], value=1000,
                                help="Rows of the 80 history engines given to the model. On a laptop CPU, local TabPFN "
                                     "accepts up to 5,000. More rows is not automatically better: see the README.")
    explain_orders = st.checkbox("Explain each work order (top drivers)", value=True)
    seed = st.number_input("Scenario seed", 0, 999, 0, help="Which engines are 'live' and where they start.")
    start = st.button("▶ Start / reset simulation", type="primary", use_container_width=True)
    st.divider()
    st.caption("Demo on **simulated** NASA C-MAPSS turbofan data. The export imitates a maintenance "
               "notification; it is **not** a real SAP integration.")


def model_factory():
    if backend == "local":
        return make_model("local", n_estimators=n_estimators)
    if backend == "api":
        return make_model("api", thinking=thinking)
    return make_model("baseline")


if start:
    table, spec = load_table()
    try:
        with st.spinner(f"Loading {BACKEND_LABELS[backend]} with the fleet's history…"):
            st.session_state.sim = FleetSimulator(
                model_factory=model_factory, table=table, spec=spec, threshold=threshold, lead_cycles=lead,
                max_context_rows=None if ctx_rows == "all" else int(ctx_rows), seed=int(seed),
                explain_fn=explain_row if explain_orders else None,
            )
            st.session_state.pop("outliers", None)
            st.session_state.pop("explanation", None)
    except Exception as exc:
        st.session_state.pop("sim", None)
        st.error(f"Could not start {BACKEND_LABELS[backend]}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
        if backend == "api":
            st.info("The API needs a Prior Labs token. Create one at "
                    "https://platform.priorlabs.ai/account/api-keys, put `TABPFN_TOKEN=<your key>` in a `.env` "
                    "file in the repo root, and restart the app. Or log in once in a terminal with "
                    "`python -c \"import tabpfn_client; tabpfn_client.interactive_login()\"` (the key is cached).")
        else:
            st.info("Local TabPFN needs a one-time licence acceptance on your Prior Labs account, then a "
                    "`TABPFN_TOKEN` in `.env`. See **README → Setting up TabPFN access**. "
                    "You can explore the demo right away with the XGBoost baseline.")

st.title("🛠️ Fleet Health")
st.caption("Which engine needs attention next, and how long has each one got?")

sim: FleetSimulator | None = st.session_state.get("sim")
if sim is None:
    st.markdown(
        """
**What you're looking at:** a maintenance console for a fleet of 20 turbofan engines. Sensor
readings arrive every operating cycle. A model estimates each engine's **remaining useful life**
as a range, and raises a **work order** when an engine is running out of life.

**What makes it TabPFN:** the model is never trained on this data. It reads the history of 80
engines that already ran to failure *as context*, and predicts for the live engines in a single
forward pass. When an engine fails, its run is simply added to the context.

Pick a model in the sidebar and press **Start**.
"""
    )
    st.stop()

# ---------------------------------------------------------------- controls
c1, c2, c3, c4 = st.columns([1, 1, 1.4, 3])
step = None
if c1.button("+1 cycle", use_container_width=True):
    step = 1
if c2.button("+10 cycles", use_container_width=True):
    step = 10
if c3.button("⏩ Run to next event", use_container_width=True,
             help="Advance until a work order is raised or an engine fails (max 150 cycles)."):
    step = "event"
if step is not None:
    with st.spinner("Streaming new sensor readings and re-scoring the fleet…"):
        if step == "event":
            n_events = len(sim.events)
            for _ in range(150):
                sim.tick(1)
                if len(sim.events) > n_events or not sim.running_units():
                    break
        else:
            sim.tick(step)
    st.session_state.pop("outliers", None)

model = sim.model
c4.markdown(f"**Model:** {model.describe()}  \n"
            f"**Context:** {len(sim.context):,} history rows · **last scoring:** "
            f"{model.last_predict_seconds * 1000:.0f} ms for {max(len(sim.running_units()), 1)} engines · "
            f"**tick:** {sim.tick_count}")

sb = sim.scoreboard()
m = st.columns(6)
m[0].metric("Engines running", sb["running"])
m[1].metric("Open work orders", sb["open_work_orders"])
m[2].metric("Failures caught in time", f"{sb['caught_in_time']} / {sb['failures']}" if sb["failures"] else "—")
m[3].metric("Missed or late", sb["missed"] + sb["warned_too_late"])
m[4].metric("Avg warning lead", f"{sb['avg_warning_lead']} cycles" if sb["avg_warning_lead"] else "—")
m[5].metric("Serviced early", sb["serviced"])

tab_fleet, tab_orders, tab_engine, tab_log, tab_how = st.tabs(
    ["Fleet", "Work orders", "Engine detail", "Event log", "How it works"])

# ---------------------------------------------------------------- fleet
with tab_fleet:
    ft = sim.fleet_table()
    view = pd.DataFrame({
        "Engine": ft.index,
        "Status": [status_label(r.q10, r.status, sim.threshold) for r in ft.itertuples()],
        "Cycles left (best guess)": ft["mean"].round(0).to_numpy(),
        "Likely range (10–90%)": [f"{r.q10:.0f} – {r.q90:.0f}" for r in ft.itertuples()],
        "Engine cycle": ft["cycle"].to_numpy(),
        "Work order": ft["work_order"].to_numpy(),
    })
    if "outliers" in st.session_state:
        o = st.session_state.outliers
        view["Reading looks"] = ["⚠️ unusual" if o.get(u, 100) < 5 else "normal" for u in view["Engine"]]
    st.dataframe(
        view, hide_index=True, use_container_width=True,
        column_config={"Cycles left (best guess)": st.column_config.ProgressColumn(
            min_value=0, max_value=DEFAULT_RUL_CAP, format="%d")},
    )
    st.caption(f"Sorted by the pessimistic (10th percentile) estimate. 🔴 below {sim.threshold:.0f} cycles, "
               f"🟠 below {sim.threshold * 2.5:.0f}. Remaining life is capped at {DEFAULT_RUL_CAP} for healthy engines.")
    if st.button("🔎 Scan latest readings for anything unusual",
                 help="Unsupervised outlier detection: flags sensor snapshots that don't look like the fleet's history."):
        with st.spinner("Scoring how typical each engine's latest reading is…"):
            snap = sim.snapshot()
            if not snap.empty:
                scores, method = outlier_scores(sim.context[sim.feature_columns], snap[sim.feature_columns],
                                                use_tabpfn=backend == "local")
                st.session_state.outliers = dict(zip(snap["unit"].astype(int), scores.to_numpy(), strict=True))
                st.session_state.outlier_method = method
                st.rerun()
    if "outlier_method" in st.session_state and "outliers" in st.session_state:
        st.caption(f"Outlier method: {st.session_state.outlier_method}. Flagged if less typical than 95% of history.")

# ---------------------------------------------------------------- work orders
with tab_orders:
    wo = sim.work_orders_frame()
    if wo.empty:
        st.info("No work orders yet. Advance time until an engine runs low on remaining life.")
    else:
        st.dataframe(wo[["id", "unit", "status", "engine_cycle", "q10", "best_guess", "q90", "drivers", "note"]].rename(columns={
            "id": "Work order", "unit": "Engine", "status": "Status", "engine_cycle": "Raised at engine cycle",
            "q10": "Pessimistic (10%)", "best_guess": "Best guess", "q90": "Optimistic (90%)", "drivers": "Top drivers", "note": "Outcome"}),
            hide_index=True, use_container_width=True)
        open_units = [int(u) for u in wo.loc[wo["status"] == "open", "unit"]]
        if open_units:
            col_a, col_b = st.columns([2, 1])
            pick = col_a.selectbox("Engine to service", open_units)
            if col_b.button("🔧 Mark as serviced", use_container_width=True):
                sim.service(pick)
                st.rerun()
        # Mock export shaped like a maintenance notification
        export = pd.DataFrame({
            "Notification": wo["id"],
            "Notification type": "Malfunction report (mock)",
            "Equipment": "ENGINE-" + wo["unit"].astype(str).str.zfill(3),
            "Priority": ["1 - Very high" if q <= sim.threshold / 2 else "2 - High" for q in wo["q10"]],
            "Description": [f"Predicted remaining life {r.best_guess:.0f} cycles (likely {r.q10:.0f}-{r.q90:.0f}). "
                            f"Drivers: {r.drivers}" for r in wo.itertuples()],
            "Due within (cycles)": wo["q10"].round(0).astype(int),
            "Status": wo["status"],
            "Source": "TabPFN predictive maintenance demo",
        })
        st.download_button("⬇ Export work orders (mock SAP Plant Maintenance format, CSV)",
                           export.to_csv(index=False), "work_orders_mock_sap_pm.csv", "text/csv")

# ---------------------------------------------------------------- engine detail
with tab_engine:
    units = sorted(sim.status)
    default = int(sim.fleet_table().index[0]) if not sim.fleet_table().empty else units[0]
    unit = st.selectbox("Engine", units, index=units.index(default))
    hist = sim.prediction_history(unit)
    show_truth = st.toggle("Show true remaining life (only possible because the data is simulated)", value=True)
    if not hist.empty:
        base = alt.Chart(hist).encode(x=alt.X("cycle:Q", title="Engine cycle"))
        band = base.mark_area(opacity=0.25).encode(y=alt.Y("q10:Q", title="Remaining life (cycles)"), y2="q90:Q")
        line = base.mark_line().encode(y="mean:Q")
        layers = [band, line, alt.Chart(pd.DataFrame({"y": [sim.threshold]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")]
        if show_truth:
            layers.append(base.mark_line(strokeDash=[2, 2], color="gray").encode(
                y=alt.Y("truth:Q")).transform_calculate(truth=f"min(datum.rul_true, {DEFAULT_RUL_CAP})"))
        st.altair_chart(alt.layer(*layers).properties(height=280), use_container_width=True)
        st.caption("Shaded: 10–90% range. Line: best guess. Dashed line: work-order threshold. "
                   "Grey dotted: true remaining life (capped at 125, like the training target).")

    live = sim.live[(sim.live["unit"] == unit) & (sim.live["cycle"] <= sim.cycle[unit])]
    sensors = [c for c in ["s4", "s11", "s12", "s7"] if c in live.columns]
    if not live.empty:
        norm = live[["cycle", *sensors]].melt("cycle", var_name="sensor", value_name="value")
        norm["value"] = norm.groupby("sensor")["value"].transform(lambda v: (v - v.mean()) / (v.std() or 1))
        st.altair_chart(alt.Chart(norm).mark_line().encode(
            x=alt.X("cycle:Q", title="Engine cycle"), y=alt.Y("value:Q", title="Sensor (standardised)"), color="sensor:N").properties(height=220),
            use_container_width=True)
        st.caption("Key sensors so far: temperatures (s4) and pressures/ratios (s7, s11, s12) drift as the compressor degrades.")

    if sim.status[unit] == "running" and st.button("Why this prediction?"):
        snap = sim.snapshot([unit])
        with st.spinner("Computing feature contributions…"):
            contrib, method = explain_row(sim.model, sim.context[sim.feature_columns], snap[sim.feature_columns])
        st.session_state.explanation = (unit, contrib, method)
    if st.session_state.get("explanation") and st.session_state.explanation[0] == unit:
        _, contrib, method = st.session_state.explanation
        df = contrib.rename("contribution").reset_index().rename(columns={"index": "feature"})
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("contribution:Q", title="Effect on predicted remaining life (cycles)"),
            y=alt.Y("feature:N", sort="-x"),
            color=alt.condition("datum.contribution < 0", alt.value("#c2410c"), alt.value("#2563eb"))
        ).properties(height=260), use_container_width=True)
        st.caption(f"{method}, relative to a typical engine in the history. "
                   "Negative (orange) = pulls the estimate toward failure.")

# ---------------------------------------------------------------- log
with tab_log:
    st.code("\n".join(reversed(sim.events[-200:])) or "(empty)", language=None)

# ---------------------------------------------------------------- explainer
with tab_how:
    st.markdown(
        f"""
**1 · History is context, not training data.** {len(sim.history['unit'].unique())} engines that already ran to
failure form a table of snapshots: sensor values, 30-cycle rolling means and trends, and the remaining life
that followed. TabPFN was pre-trained once, by Prior Labs, on *synthetic* tables only. It reads our table
as context and predicts in one forward pass. `fit()` doesn't change any weights.

**2 · Every tick, the fleet is re-scored.** With `fit_mode="fit_with_cache"`, the history's attention
cache is computed once, so scoring the live engines is cheap. That's the production pattern: fit once, score often.

**3 · Ranges, not single numbers.** TabPFN returns a full predictive distribution; we show its mean as the best
guess and the 10th–90th percentiles as the range. Work orders trigger on the *pessimistic* end (10th percentile),
because a late warning means a breakdown.

**4 · When an engine fails, the history grows.** Its full run joins the context and TabPFN is re-fitted, which
only rebuilds the context and its cache. The XGBoost baseline is trained from scratch each time.

**5 · Why not time-series forecasting?** We predict *how long is left* from a snapshot of the recent past
(regression on a table). Forecasting the sensor curves themselves would be a job for TabPFN-TS.

**Where this goes next:** the hosted API (no GPU, newest models such as TabPFN-4, Thinking mode), and
enterprise deployment, e.g. TabPFN in SAP AI Core feeding real maintenance notifications.
"""
    )
