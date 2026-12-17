"""Three interchangeable "backends" that all answer the same question:

    for each snapshot row → remaining useful life: a best guess (the mean)
    plus a 10–90% range (10th and 90th percentiles)

* ``local``    – TabPFN running on your machine (``pip install tabpfn``)
* ``api``      – TabPFN through Prior Labs' hosted API (``pip install tabpfn-client``);
                 this is where the newest models (TabPFN-4) and Thinking mode live
* ``baseline`` – XGBoost, the traditional approach, for comparison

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


ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_dotenv(path: Path = ENV_FILE) -> None:
    """Tiny .env reader (KEY=value lines) so we don't need an extra dependency.
    Variables already set in the environment win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _as_frame(mean, quantiles, index) -> pd.DataFrame:
    """Combine a mean and the 10/50/90% quantiles into one DataFrame.

    Quantiles are sorted per row (separately fitted quantile models can
    occasionally 'cross') and clipped at 0, since remaining life can't be
    negative.
    """
    q = np.sort(np.column_stack([np.asarray(v, float) for v in quantiles]), axis=1)
    q = np.clip(q, 0, None)
    mean = np.clip(np.asarray(mean, float), 0, None)
    return pd.DataFrame({"mean": mean, "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2]}, index=index)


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
        """Columns: mean (best guess), q10, q50, q90."""
        t0 = time.perf_counter()
        out = self._predict(X)
        self.last_predict_seconds = time.perf_counter() - t0
        return out

    def describe(self) -> str:
        return self.name

    # Subclasses override these
    def _fit(self, X, y): raise NotImplementedError
    def _predict(self, X) -> pd.DataFrame: raise NotImplementedError


def _tabpfn_main_to_frame(out: dict, index) -> pd.DataFrame:
    """`predict(output_type="main", quantiles=[...])` returns the mean and the
    requested quantiles from ONE forward pass."""
    return _as_frame(out["mean"], out["quantiles"], index)


# ---------------------------------------------------------------------------
# TabPFN, local
# ---------------------------------------------------------------------------

@dataclass
class LocalTabPFN(RULModel):
    """TabPFN on your own CPU/GPU.

    `fit()` here does NOT train anything. The weights were trained once by
    Prior Labs on synthetic datasets. `fit()` stores and preprocesses our
    table; with ``fit_mode="fit_with_cache"`` it also pre-computes the
    attention "KV cache" for the training rows, so every later `predict()`
    only has to process the new rows. That's what makes re-scoring the whole
    fleet every tick cheap.

    ``n_estimators`` is the size of TabPFN's internal ensemble (forward passes
    over slightly different views of the data). The package default is
    "auto"; we use 4 so the demo stays responsive on a laptop CPU.
    """
    name: str = "TabPFN (local)"
    n_estimators: int | str = 4
    use_cache: bool = True
    random_state: int = 0
    model_version: str | None = None  # e.g. "v3.5"; None = package default

    def _make(self):
        from tabpfn import TabPFNRegressor
        kwargs = dict(n_estimators=self.n_estimators, random_state=self.random_state)
        # TabPFN's guard against very large tables on CPU (≈5k rows) stays on;
        # we keep the context under it with subsample_context().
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
        out = self.model.predict(X, output_type="main", quantiles=list(QUANTILES))
        return _tabpfn_main_to_frame(out, X.index)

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

    * ``model_path=None`` lets the server pick its default model.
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
        out = self.model.predict(X, output_type="main", quantiles=list(QUANTILES))
        return _tabpfn_main_to_frame(out, X.index)

    def describe(self) -> str:
        model = os.getenv("TABPFN_API_MODEL") or "server default"
        return f"TabPFN API ({model}{', Thinking ' + self.thinking_effort if self.thinking else ''})"


# ---------------------------------------------------------------------------
# Baseline: XGBoost
# ---------------------------------------------------------------------------

XGB_DEFAULTS = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                    colsample_bytree=0.8, tree_method="hist")


@dataclass
class XGBoostQuantile(RULModel):
    """The traditional approach: gradient-boosted trees, trained from scratch
    on this dataset.

    Two models, as is usual in practice:
    * a squared-error model for the best guess (the conditional mean), and
    * a quantile-loss model for the 10th, 50th and 90th percentiles.
    Using the quantile model's median as the best guess would handicap the
    baseline: on FD001 it is clearly less accurate than the squared-error model.
    """
    name: str = "XGBoost (baseline)"
    params: dict = field(default_factory=dict)
    random_state: int = 0

    def _fit(self, X, y):
        from xgboost import XGBRegressor
        p = {**XGB_DEFAULTS, **self.params}
        self.point = XGBRegressor(random_state=self.random_state, **p).fit(X, y)
        self.bounds = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                                   random_state=self.random_state, **p).fit(X, y)

    def _predict(self, X):
        q = self.bounds.predict(X)  # shape (n_rows, 3)
        return _as_frame(self.point.predict(X), [q[:, i] for i in range(len(QUANTILES))], X.index)

    def describe(self) -> str:
        return "XGBoost, mean + quantile models" + (" (tuned)" if self.params else " (default settings)")


def tune_xgboost(X, y, groups, n_iter: int = 20, n_splits: int = 4, seed: int = 0) -> tuple[dict, float]:
    """A small random search, the way a data scientist would tune XGBoost.

    Folds are split by engine (GroupKFold) to avoid leakage. The search
    optimises RMSE of the squared-error model; the quantile model reuses the
    same hyperparameters. Returns (best params, seconds spent).
    """
    from sklearn.model_selection import GroupKFold, RandomizedSearchCV
    from xgboost import XGBRegressor

    space = {
        "n_estimators": [200, 400, 800],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [3, 4, 5, 6, 8],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 0.9],
        "min_child_weight": [1, 5, 10],
    }
    t0 = time.perf_counter()
    search = RandomizedSearchCV(XGBRegressor(tree_method="hist", random_state=seed), space, n_iter=n_iter,
                                cv=GroupKFold(n_splits=n_splits), scoring="neg_root_mean_squared_error",
                                random_state=seed, n_jobs=1)
    search.fit(X, y, groups=groups)
    return search.best_params_, time.perf_counter() - t0


BACKENDS = {"local": LocalTabPFN, "api": ApiTabPFN, "baseline": XGBoostQuantile}


def make_model(backend: str, **kwargs) -> RULModel:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {list(BACKENDS)}")
    return BACKENDS[backend](**kwargs)
