"""Three interchangeable "backends" that all answer the same question:

    for each snapshot row → remaining useful life as a range (10th, 50th, 90th percentile)

* ``local``    – TabPFN running on your machine (``pip install tabpfn``)
* ``api``      – TabPFN through Prior Labs' hosted API (``pip install tabpfn-client``);
                 this is where the newest models (TabPFN-4) and Thinking mode live
* ``baseline`` – XGBoost quantile regression, the traditional approach, for comparison

The point of the common interface is the demo's backend switch: same data,
same app, different model.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)
Q_COLS = ["q10", "q50", "q90"]


def load_dotenv(path: Path = Path(__file__).resolve().parent.parent / ".env") -> None:
    """Tiny .env reader (KEY=value lines) so we don't need an extra dependency."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _as_frame(qs, index) -> pd.DataFrame:
    """Stack quantile predictions into q10/q50/q90 columns, sorted per row
    (quantile models can occasionally 'cross'; sorting fixes that)."""
    arr = np.sort(np.column_stack([np.asarray(q, float) for q in qs]), axis=1)
    arr = np.clip(arr, 0, None)  # remaining life can't be negative
    return pd.DataFrame(arr, columns=Q_COLS, index=index)


@dataclass
class RULModel:
    """Base class: subclasses implement _fit and _predict."""
    name: str = "model"
    last_fit_seconds: float = field(default=0.0, init=False)
    last_predict_seconds: float = field(default=0.0, init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RULModel":
        t0 = time.perf_counter()
        self._fit(X, y)
        self.last_fit_seconds = time.perf_counter() - t0
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> pd.DataFrame:
        t0 = time.perf_counter()
        out = self._predict(X)
        self.last_predict_seconds = time.perf_counter() - t0
        return out

    def describe(self) -> str:
        return self.name

    # Subclasses override these
    def _fit(self, X, y): raise NotImplementedError
    def _predict(self, X) -> pd.DataFrame: raise NotImplementedError


# ---------------------------------------------------------------------------
# TabPFN, local
# ---------------------------------------------------------------------------

@dataclass
class LocalTabPFN(RULModel):
    """TabPFN on your own CPU/GPU.

    `fit()` here does NOT train anything. The weights were trained once by
    Prior Labs on millions of synthetic datasets. `fit()` stores and
    preprocesses our table; with ``fit_mode="fit_with_cache"`` it also
    pre-computes the attention "KV cache" for the training rows, so every
    later `predict()` only has to process the new rows. That's what makes
    re-scoring the whole fleet every tick cheap.
    """
    name: str = "TabPFN (local)"
    n_estimators: int = 4
    use_cache: bool = True
    random_state: int = 0
    model_version: str | None = None  # e.g. "v3.5"; None = package default

    def _make(self):
        from tabpfn import TabPFNRegressor
        kwargs = dict(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            # Leave TabPFN's safety guard on: on CPU it refuses very large
            # tables (≈5k rows) because they'd be slow. We keep the context
            # under that limit ourselves with subsample_context().
            ignore_pretraining_limits=False,
        )
        if self.use_cache:
            kwargs["fit_mode"] = "fit_with_cache"
        if self.model_version:
            from tabpfn.constants import ModelVersion
            return TabPFNRegressor.create_default_for_version(ModelVersion(self.model_version), **kwargs)
        return TabPFNRegressor(**kwargs)

    def _fit(self, X, y):
        load_dotenv()  # picks up TABPFN_TOKEN for headless machines
        self.model = self._make()
        self.model.fit(X, y)

    def _predict(self, X):
        qs = self.model.predict(X, output_type="quantiles", quantiles=list(QUANTILES))
        return _as_frame(qs, X.index)

    def describe(self) -> str:
        try:
            import tabpfn
            version = getattr(tabpfn, "__version__", "")
        except ImportError:
            version = "not installed"
        return f"TabPFN local (package {version}, n_estimators={self.n_estimators})"


# ---------------------------------------------------------------------------
# TabPFN, hosted API
# ---------------------------------------------------------------------------

@dataclass
class ApiTabPFN(RULModel):
    """TabPFN through Prior Labs' API. No GPU needed.

    * ``model_path=None`` lets the server pick its latest default model.
      Set TABPFN_API_MODEL (e.g. "v3.5_default") to pin a version.
    * ``thinking=True`` turns on Thinking mode: more compute at fit time for
      better accuracy. In the API, Thinking and the KV cache can't be combined,
      so the cache is only used when Thinking is off.
    * API calls cost credits. Use ``tabpfn_client.estimate_cost`` before long runs.
    """
    name: str = "TabPFN (API)"
    thinking: bool = False
    thinking_effort: str = "mini"

    def _fit(self, X, y):
        load_dotenv()
        import tabpfn_client
        token = os.getenv("TABPFN_TOKEN")
        if token:
            tabpfn_client.set_access_token(token)
        kwargs = dict(model_path=os.getenv("TABPFN_API_MODEL") or None)
        if self.thinking:
            kwargs.update(thinking_mode=True, thinking_effort=self.thinking_effort)
        else:
            kwargs.update(fit_mode="fit_with_cache")
        self.model = tabpfn_client.TabPFNRegressor(**kwargs)
        self.model.fit(X, y)

    def _predict(self, X):
        qs = self.model.predict(X, output_type="quantiles", quantiles=list(QUANTILES))
        return _as_frame(qs, X.index)

    def describe(self) -> str:
        model = os.getenv("TABPFN_API_MODEL") or "server default"
        return f"TabPFN API ({model}{', Thinking ' + self.thinking_effort if self.thinking else ''})"


# ---------------------------------------------------------------------------
# Baseline: XGBoost quantile regression
# ---------------------------------------------------------------------------

@dataclass
class XGBoostQuantile(RULModel):
    """The traditional approach: gradient-boosted trees, trained from scratch
    on this dataset. Uses XGBoost's built-in quantile loss so it also returns
    a 10–90% range, which keeps the comparison with TabPFN fair."""
    name: str = "XGBoost (baseline)"
    params: dict = field(default_factory=dict)
    random_state: int = 0

    def _fit(self, X, y):
        from xgboost import XGBRegressor
        defaults = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist")
        defaults.update(self.params)
        self.model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                                  random_state=self.random_state, **defaults)
        self.model.fit(X, y)

    def _predict(self, X):
        pred = self.model.predict(X)  # shape (n_rows, 3)
        return _as_frame([pred[:, i] for i in range(len(QUANTILES))], X.index)

    def describe(self) -> str:
        return "XGBoost quantile regression" + (" (tuned)" if self.params else " (default settings)")


BACKENDS = {"local": LocalTabPFN, "api": ApiTabPFN, "baseline": XGBoostQuantile}


def make_model(backend: str, **kwargs) -> RULModel:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {list(BACKENDS)}")
    return BACKENDS[backend](**kwargs)
