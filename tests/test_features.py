import numpy as np
import pandas as pd
import pytest

from src.features import (
    add_rolling_features, add_rul, build_test_table, build_training_table, cap_truth,
    interval_coverage, nasa_score, rmse, split_engines, subsample_context, DATA_DIR, SETTINGS,
)

HAS_DATA = (DATA_DIR / "train_FD001.txt").exists()


def _toy():
    # Two engines, lengths 5 and 3, sensor rising linearly by 2 per cycle.
    return pd.DataFrame({
        "unit": [1] * 5 + [2] * 3,
        "cycle": [1, 2, 3, 4, 5, 1, 2, 3],
        "s": [10, 12, 14, 16, 18, 0, 2, 4],
    })


def test_rul_counts_down_to_zero_and_caps():
    out = add_rul(_toy(), cap=3)
    assert out.loc[out.unit == 1, "rul_true"].tolist() == [4, 3, 2, 1, 0]
    assert out.loc[out.unit == 1, "rul"].tolist() == [3, 3, 2, 1, 0]
    assert out.groupby("unit")["rul_true"].min().eq(0).all()


def test_rolling_slope_recovers_linear_trend_and_never_crosses_engines():
    out = add_rolling_features(_toy(), ["s"], window=3)
    # From the 2nd cycle on, the slope of a +2/cycle line is exactly 2.
    assert np.allclose(out.loc[out.cycle > 1, "s_slope3"], 2.0)
    # First cycle of engine 2 must not borrow engine 1's history.
    first_e2 = out[(out.unit == 2) & (out.cycle == 1)].iloc[0]
    assert first_e2["s_mean3"] == 0 and first_e2["s_slope3"] == 0


def test_split_is_by_engine_with_no_overlap():
    units = np.repeat(np.arange(1, 101), 7)
    a, b = split_engines(units, holdout_fraction=0.2, seed=1)
    assert len(b) == 20 and len(a) == 80
    assert set(a).isdisjoint(b)


def test_subsample_keeps_every_engine():
    df = pd.DataFrame({"unit": np.repeat(np.arange(1, 11), 300), "cycle": np.tile(np.arange(1, 301), 10)})
    small = subsample_context(df, max_rows=500)
    assert len(small) <= 500
    assert small["unit"].nunique() == 10


def test_metrics():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    # Late predictions (too optimistic) cost more than early ones of the same size.
    assert nasa_score([50], [60]) > nasa_score([50], [40])
    assert interval_coverage([1, 5, 9], [0, 0, 0], [6, 6, 6]) == pytest.approx(2 / 3)
    # Coverage is measured on the capped scale the model was trained on.
    assert cap_truth([100, 140], cap=125).tolist() == [100, 125]
    assert interval_coverage(cap_truth([140]), [110], [125]) == 1.0


@pytest.mark.skipif(not HAS_DATA, reason="run scripts/download_data.py first")
def test_real_data_shapes():
    table, spec = build_training_table()
    assert table["unit"].nunique() == 100
    assert "rul" in table and table["rul"].max() == 125
    assert "s1" not in spec.base_columns          # constant sensor dropped
    assert not set(SETTINGS) & set(spec.base_columns)   # single operating condition: settings are noise
    assert len(spec.base_columns) == 14            # the 14 informative sensors used in the C-MAPSS literature
    test = build_test_table(spec)
    assert len(test) == 100 and test["rul_true"].notna().all()
