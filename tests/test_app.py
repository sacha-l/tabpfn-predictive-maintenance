"""Smoke-test the Streamlit app headlessly with the XGBoost baseline
(no TabPFN licence needed), using Streamlit's built-in AppTest."""

from pathlib import Path

import pytest

from src.features import DATA_DIR

pytestmark = pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(), reason="data not downloaded")
APP = str(Path(__file__).resolve().parent.parent / "app" / "app.py")


def test_app_runs_with_baseline():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("baseline")
    at.sidebar.button[0].click()            # Start
    at.run()
    assert not at.exception, at.exception
    assert "sim" in at.session_state
    # advance time with "+10 cycles"
    next(b for b in at.button if b.label == "+10 cycles").click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state.sim.tick_count == 10


def test_simulator_catches_failures_with_baseline():
    from src.features import build_training_table
    from src.fleet import FleetSimulator
    from src.models import make_model

    table, spec = build_training_table()
    sim = FleetSimulator(lambda: make_model("baseline"), table, spec, max_context_rows=3000)
    sim.tick(400)
    board = sim.scoreboard()
    assert board["running"] == 0 and board["failures"] == 20
    assert board["caught_in_time"] + board["warned_too_late"] + board["missed"] == 20
