import numpy as np
import pandas as pd

from src.models import XGBoostQuantile


def test_baseline_returns_mean_and_ordered_quantiles():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = pd.Series(50 + 10 * X["a"] + rng.normal(scale=2, size=300))
    pred = XGBoostQuantile(params={"n_estimators": 50}).fit(X, y).predict_quantiles(X)
    assert list(pred.columns) == ["mean", "q10", "q50", "q90"]
    assert (pred["q10"] <= pred["q50"]).all() and (pred["q50"] <= pred["q90"]).all()
    assert (pred >= 0).all().all()
