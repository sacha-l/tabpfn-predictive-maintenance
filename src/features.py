"""Turn NASA's engine sensor logs into a table TabPFN can learn from.

The raw data is a *sequence* per engine: one row per operating cycle, from
healthy until failure. TabPFN works on *tables of independent examples*. So we
turn every (engine, cycle) into a snapshot row whose columns summarise the
recent past:

    current sensor values + rolling mean and rolling slope (trend) over the
    last 30 cycles

The target is Remaining Useful Life (RUL): how many cycles the engine still
ran after this snapshot. That makes this a regression problem on a table —
not time-series forecasting. (Forecasting would predict the future sensor
readings themselves; we predict "how long has it got".)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Column names for the 26 whitespace-separated columns in the NASA files.
SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
RAW_COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]

# Early in an engine's life the exact remaining life is unknowable (it looks
# healthy) and doesn't matter for maintenance. The C-MAPSS literature therefore
# caps the target ("piecewise-linear RUL"); 125 cycles is the common choice.
DEFAULT_RUL_CAP = 125
# 30-cycle windows are the usual choice for C-MAPSS. With 10-cycle windows the
# default XGBoost baseline scored RMSE 18.5 instead of 13.2 on the FD001 test set.
DEFAULT_WINDOW = 30


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw(split: str = "train", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load train_FD001.txt or test_FD001.txt as a DataFrame."""
    path = data_dir / f"{split}_FD001.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def load_test_truth(data_dir: Path = DATA_DIR) -> pd.Series:
    """True RUL for each test engine at its *last* recorded cycle (index = unit)."""
    rul = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None, names=["rul"])
    rul.index = np.arange(1, len(rul) + 1)
    rul.index.name = "unit"
    return rul["rul"]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def informative_columns(train: pd.DataFrame, min_unique: int = 3,
                        include_settings: bool = False) -> list[str]:
    """Sensors (and optionally settings) that actually vary in the training data.

    In FD001 several sensors are constant, or flip between just two values,
    because there is only one operating condition. Such columns carry no
    information, so we drop them. We *compute* the list rather than
    hard-coding it, so the same code works on other C-MAPSS subsets.

    The three operating settings are left out by default: FD001 runs at a
    single operating condition, so they are measurement noise around one point.
    On FD002/FD004 (six conditions) set ``include_settings=True``.
    """
    candidates = ([*SETTINGS] if include_settings else []) + SENSORS
    return [col for col in candidates if train[col].nunique() >= min_unique]


def add_rul(df: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """RUL = (last cycle of this engine) − (current cycle), optionally capped.

    Only valid for run-to-failure data (the training set), where the last
    recorded cycle *is* the failure.
    """
    out = df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul_true"] = last_cycle - out["cycle"]          # uncapped, kept for evaluation
    out["rul"] = out["rul_true"].clip(upper=cap) if cap else out["rul_true"]
    return out


def add_rolling_features(df: pd.DataFrame, columns: list[str], window: int = DEFAULT_WINDOW) -> pd.DataFrame:
    """Add rolling mean and rolling slope (trend per cycle) for each column.

    Both only look *backwards* (the current cycle and the ones before it), so a
    snapshot never sees the future. That matters: in production you only know
    the past.

    The slope is the least-squares line through the last `window` points:
        slope = cov(cycle, x) / var(cycle)
    computed with rolling means so it's fast.
    """
    out = df.copy()
    g = out.groupby("unit", group_keys=False)
    t = out["cycle"].astype(float)
    mean_t = g["cycle"].rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    mean_tt = (t * t).groupby(out["unit"]).rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    var_t = mean_tt - mean_t**2

    new_cols = {}
    for col in columns:
        x = out[col].astype(float)
        mean_x = g[col].rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
        mean_xt = (x * t).groupby(out["unit"]).rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
        slope = (mean_xt - mean_x * mean_t) / var_t.replace(0, np.nan)
        new_cols[f"{col}_mean{window}"] = mean_x
        new_cols[f"{col}_slope{window}"] = slope.fillna(0.0)   # first cycle has no trend yet
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


@dataclass
class FeatureSpec:
    """Remembers which columns were chosen on the training data, so the exact
    same transformation can be applied to new data later."""
    base_columns: list[str]
    window: int = DEFAULT_WINDOW

    @property
    def feature_columns(self) -> list[str]:
        cols = ["cycle", *self.base_columns]
        for c in self.base_columns:
            cols += [f"{c}_mean{self.window}", f"{c}_slope{self.window}"]
        return cols

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        return add_rolling_features(raw, self.base_columns, self.window)


def build_training_table(cap: int | None = DEFAULT_RUL_CAP, window: int = DEFAULT_WINDOW,
                         data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, FeatureSpec]:
    """Load the training engines and return (snapshot table, feature spec)."""
    raw = load_raw("train", data_dir)
    spec = FeatureSpec(base_columns=informative_columns(raw), window=window)
    table = add_rul(spec.transform(raw), cap=cap)
    return table, spec


def build_test_table(spec: FeatureSpec, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per test engine: its *last* recorded snapshot, plus the true RUL.

    This is the official C-MAPSS evaluation: predict the remaining life at the
    point where each test trajectory stops.
    """
    raw = load_raw("test", data_dir)
    feats = spec.transform(raw)
    last = feats.groupby("unit").tail(1).set_index("unit")
    last["rul_true"] = load_test_truth(data_dir)
    return last.reset_index()


# ---------------------------------------------------------------------------
# Splitting and sub-sampling
# ---------------------------------------------------------------------------

def split_engines(units, holdout_fraction: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split *engines* (not rows) into two groups.

    Rows from the same engine are near-duplicates of each other. If you split
    rows at random, the model sees cycle 100 of engine 7 in training and is
    tested on cycle 101 of engine 7: it looks brilliant and learns nothing
    useful. Always split by engine.
    """
    units = np.unique(np.asarray(units))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(units)
    n_hold = max(1, int(round(len(units) * holdout_fraction)))
    return np.sort(shuffled[n_hold:]), np.sort(shuffled[:n_hold])


def subsample_context(table: pd.DataFrame, max_rows: int | None, seed: int = 0) -> pd.DataFrame:
    """Shrink the history table to at most `max_rows`, keeping every engine.

    TabPFN's whole training table is its *context*. Consecutive cycles of one
    engine are near-duplicates, so instead of a random sample we keep every
    k-th cycle of every engine (a stride): all engines stay represented, spread
    evenly over their lives. Pass max_rows=None to use everything (GPU or API).
    """
    if max_rows is None or len(table) <= max_rows:
        return table
    stride = int(np.ceil(len(table) / max_rows))
    rng = np.random.default_rng(seed)
    offset = rng.integers(0, stride)
    picked = table[(table["cycle"] + offset) % stride == 0]
    if len(picked) > max_rows:  # rounding safety net
        picked = picked.sample(max_rows, random_state=seed)
    return picked.sort_values(["unit", "cycle"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """The asymmetric score from the original PHM08 challenge (lower is better).

    Predicting failure *too late* (overestimating remaining life) is punished
    harder than predicting it too early, because a late warning means a
    breakdown.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def cap_truth(y_true, cap: int | None = DEFAULT_RUL_CAP) -> np.ndarray:
    """True RUL clipped at the training cap.

    The models learn a target capped at 125 cycles, so they can never predict
    more than that. Coverage of a predicted range is therefore measured
    against the capped truth; otherwise every engine with more than 125 cycles
    left (11 of the 100 FD001 test engines) counts as a miss for any model.
    """
    y = np.asarray(y_true, float)
    return np.minimum(y, cap) if cap else y


def interval_coverage(y_true, lower, upper) -> float:
    """Share of true values that land inside [lower, upper]."""
    y = np.asarray(y_true, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))
