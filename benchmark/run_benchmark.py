"""TabPFN vs XGBoost on the official C-MAPSS FD001 test set.

For each model we report:
  * RMSE (cycles)              – typical size of the error, lower is better
  * NASA score                 – asymmetric: late warnings cost more, lower is better
  * 10–90% coverage            – share of engines whose true RUL is inside the predicted
                                 range; a well-calibrated 10–90% range covers ~80%
  * wall time                  – fit (+ tuning) and prediction, on THIS machine

Results are written to benchmark/results.md and benchmark/results.json. The
README results table must be copied from that file, never typed by hand.

Usage:
    python benchmark/run_benchmark.py                    # baseline + local TabPFN
    python benchmark/run_benchmark.py --api              # also the hosted API (costs credits)
    python benchmark/run_benchmark.py --skip-tabpfn      # XGBoost only (no TabPFN licence needed)
    python benchmark/run_benchmark.py --max-rows none    # full 20k-row context (GPU/API)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold, RandomizedSearchCV  # noqa: E402

from src.features import (build_test_table, build_training_table, interval_coverage,  # noqa: E402
                          nasa_score, rmse, subsample_context)
from src.models import ApiTabPFN, LocalTabPFN, XGBoostQuantile  # noqa: E402


def hardware() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)}"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return f"Apple Silicon (MPS), {platform.machine()}"
    except ImportError:
        pass
    return f"CPU only: {platform.processor() or platform.machine()}, {os.cpu_count()} cores"


def tune_xgboost(X, y, groups, n_iter: int, seed: int = 0) -> tuple[dict, float]:
    """A small random search, the way a data scientist would tune XGBoost.
    Folds are split by engine (GroupKFold) to avoid leakage."""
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
                                cv=GroupKFold(n_splits=4), scoring="neg_root_mean_squared_error",
                                random_state=seed, n_jobs=1)
    search.fit(X, y, groups=groups)
    return search.best_params_, time.perf_counter() - t0


def evaluate(name, model, X_ctx, y_ctx, X_test, y_test, extra_seconds=0.0) -> dict:
    model.fit(X_ctx, y_ctx)
    pred = model.predict_quantiles(X_test)
    return {
        "model": name,
        "description": model.describe(),
        "context_rows": int(len(X_ctx)),
        "rmse": round(rmse(y_test, pred["q50"]), 2),
        "nasa_score": round(nasa_score(y_test, pred["q50"]), 1),
        "coverage_10_90": round(interval_coverage(y_test, pred["q10"], pred["q90"]), 3),
        "fit_seconds": round(model.last_fit_seconds + extra_seconds, 2),
        "predict_seconds": round(model.last_predict_seconds, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", default="5000", help="TabPFN context size; 'none' for all rows")
    ap.add_argument("--tune-iter", type=int, default=20)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--api", action="store_true", help="also run the hosted TabPFN API (costs credits)")
    ap.add_argument("--thinking", action="store_true", help="API with Thinking mode (effort=mini)")
    ap.add_argument("--skip-tabpfn", action="store_true")
    args = ap.parse_args()
    max_rows = None if args.max_rows.lower() == "none" else int(args.max_rows)

    train, spec = build_training_table()
    test = build_test_table(spec)
    cols = spec.feature_columns
    X_all, y_all = train[cols], train["rul"]
    ctx = subsample_context(train, max_rows)
    X_ctx, y_ctx = ctx[cols], ctx["rul"]
    X_test, y_test = test[cols], test["rul_true"]

    results, notes = [], []
    print(f"Hardware: {hardware()}")
    print(f"Train rows: {len(train)}  |  TabPFN context rows: {len(ctx)}  |  Test engines: {len(test)}")

    print("→ XGBoost, default settings")
    results.append(evaluate("XGBoost (default)", XGBoostQuantile(), X_all, y_all, X_test, y_test))

    print(f"→ XGBoost, tuned ({args.tune_iter}-candidate random search × 4 folds)")
    best, tune_s = tune_xgboost(X_all, y_all, train["unit"], args.tune_iter)
    results.append(evaluate("XGBoost (tuned)", XGBoostQuantile(params=best), X_all, y_all, X_test, y_test,
                            extra_seconds=tune_s))
    notes.append(f"Tuned XGBoost params: {best}. Fit time includes {tune_s:.1f}s of tuning.")

    if not args.skip_tabpfn:
        print("→ TabPFN, local")
        try:
            results.append(evaluate("TabPFN (local)", LocalTabPFN(n_estimators=args.n_estimators),
                                    X_ctx, y_ctx, X_test, y_test))
        except Exception as exc:  # licence not accepted, weights not downloadable, …
            notes.append(f"Local TabPFN did not run: {type(exc).__name__}: {str(exc).splitlines()[0]}")
            print(f"   skipped: {type(exc).__name__}")
    if args.api:
        print("→ TabPFN, API" + (" + Thinking" if args.thinking else ""))
        try:
            results.append(evaluate("TabPFN (API" + (", Thinking" if args.thinking else "") + ")",
                                    ApiTabPFN(thinking=args.thinking), X_all, y_all, X_test, y_test))
        except Exception as exc:
            notes.append(f"API TabPFN did not run: {type(exc).__name__}: {str(exc).splitlines()[0]}")
            print(f"   skipped: {type(exc).__name__}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Benchmark results (C-MAPSS FD001 official test set, 100 engines)",
        "",
        f"Run: {stamp} · Hardware: {hardware()}",
        "",
        "| Model | Context rows | RMSE ↓ | NASA score ↓ | 10–90% coverage (target ≈0.80) | Fit s | Predict s |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['model']} | {r['context_rows']} | {r['rmse']} | {r['nasa_score']} | "
                     f"{r['coverage_10_90']} | {r['fit_seconds']} | {r['predict_seconds']} |")
    lines += ["", "Notes:", "- Targets are capped at 125 cycles for training; errors are measured against the true, uncapped RUL.",
              "- TabPFN 'fit' does not train weights; it stores the context (and pre-computes the KV cache)."]
    lines += [f"- {n}" for n in notes]
    out_dir = ROOT / "benchmark"
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    (out_dir / "results.json").write_text(json.dumps({"run": stamp, "hardware": hardware(),
                                                      "results": results, "notes": notes}, indent=2))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
