"""How much history should TabPFN get? Chosen on training engines only.

The official test set must not be used to pick settings. So this script splits
the 100 *training* engines into 4 engine-grouped folds. For each fold it gives
TabPFN contexts of different sizes from the other engines, and scores
predictions on the held-out engines at 10 random cycles each, drawn from the
cycles with at most 145 cycles left (the range of the official test set, where
trajectories stop at a random point late enough to matter). XGBoost on the full fold and
on the same subsample is run for reference.

Usage:
    python benchmark/context_sweep.py --update-readme
    python benchmark/context_sweep.py --sizes 500 1000 2500 5000 --skip-tabpfn
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from benchmark.common import fmt_table, hardware, replace_readme_block, score  # noqa: E402
from src.features import build_training_table, subsample_context  # noqa: E402
from src.models import LocalTabPFN, XGBoostQuantile  # noqa: E402


MAX_TRUE_RUL = 145   # largest true RUL in the official FD001 test set


def held_out_rows(df: pd.DataFrame, per_engine: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df[df["rul_true"] <= MAX_TRUE_RUL]
    picks = [g.iloc[np.sort(rng.choice(len(g), size=min(per_engine, len(g)), replace=False))]
             for _, g in df.groupby("unit")]
    return pd.concat(picks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2500, 5000])
    ap.add_argument("--n-estimators", default="4")
    ap.add_argument("--skip-tabpfn", action="store_true")
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()
    n_est = args.n_estimators if args.n_estimators == "auto" else int(args.n_estimators)

    train, spec = build_training_table()
    cols = spec.feature_columns
    folds = list(GroupKFold(n_splits=4).split(train, groups=train["unit"]))
    configs = [("XGBoost, default, all rows", "xgb", None)]
    configs += [(f"XGBoost, default, context ≤ {n:,} rows", "xgb", n) for n in args.sizes]
    if not args.skip_tabpfn:
        configs += [(f"TabPFN, local, context ≤ {n:,} rows", "tabpfn", n) for n in args.sizes]

    rows = []
    for label, kind, size in configs:
        per_fold = []
        for k, (tr_idx, te_idx) in enumerate(folds):
            fit_df = subsample_context(train.iloc[tr_idx], size, seed=k)
            eval_df = held_out_rows(train.iloc[te_idx], per_engine=10, seed=k)
            model = XGBoostQuantile() if kind == "xgb" else LocalTabPFN(n_estimators=n_est)
            try:
                model.fit(fit_df[cols], fit_df["rul"])
            except Exception as exc:
                print(f"{label}: skipped ({type(exc).__name__}: {str(exc).splitlines()[0]})")
                per_fold = []
                break
            per_fold.append({**score(eval_df["rul_true"], model.predict_quantiles(eval_df[cols])),
                             "rows": len(fit_df)})
        if not per_fold:
            continue
        mean = {key: float(np.mean([f[key] for f in per_fold])) for key in per_fold[0]}
        spread = float(np.std([f["rmse"] for f in per_fold]))
        rows.append({"model": label, "context_rows": int(round(mean["rows"])),
                     **{k: round(v, 2) for k, v in mean.items() if k != "rows"}, "rmse_fold_sd": round(spread, 1)})
        print(f"{label}: RMSE {mean['rmse']:.1f} (fold sd {spread:.1f}), coverage {mean['coverage_10_90']:.2f}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body = "\n".join([
        f"Training engines only: 4 engine-grouped folds, 10 random cycles (≤ {MAX_TRUE_RUL} cycles left) per held-out "
        f"engine · {stamp} · {hardware()}",
        "",
        fmt_table(rows, with_timing=False),
        "",
        "- Mean over the 4 folds; context rows are per fold. RMSE spread across folds (sd): "
        + ", ".join(f"{r['model']} {r['rmse_fold_sd']}" for r in rows) + ".",
    ])
    (ROOT / "benchmark" / "context_sweep.md").write_text("# Context-size sweep\n\n" + body + "\n")
    print("\n" + body)
    if args.update_readme:
        replace_readme_block("sweep", body)
        print("\nREADME.md updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
