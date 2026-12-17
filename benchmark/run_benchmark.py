"""TabPFN vs XGBoost on the official C-MAPSS FD001 test set.

For each model we report:
  * RMSE (cycles)            – against the official, uncapped true RUL
  * RMSE, capped truth       – against the true RUL clipped at 125, the convention
                               many C-MAPSS papers use; reported so numbers can be
                               compared with either kind of publication
  * NASA score               – asymmetric: late warnings cost more (official truth)
  * 10–90% coverage          – share of engines whose true RUL, capped at 125 like
                               the training target, lies inside the predicted range;
                               a well-calibrated 10–90% range covers about 0.80
  * wall time                – fit (+ tuning) and prediction, on THIS machine

The "best guess" is each model's predicted mean.

Results go to benchmark/results.md and benchmark/results.json. With
--update-readme the results table in README.md is replaced too, so the README
never holds hand-typed numbers.

Usage:
    python benchmark/run_benchmark.py --update-readme       # XGBoost + local TabPFN
    python benchmark/run_benchmark.py --api                 # also the hosted API (costs credits)
    python benchmark/run_benchmark.py --skip-tabpfn         # XGBoost only (no TabPFN access needed)
    python benchmark/run_benchmark.py --max-rows 5000       # another TabPFN context size
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.common import fmt_table, hardware, replace_readme_block, score  # noqa: E402
from src.features import build_test_table, build_training_table, subsample_context  # noqa: E402
from src.models import ApiTabPFN, LocalTabPFN, XGBoostQuantile, load_dotenv, tune_xgboost  # noqa: E402


def evaluate(name, model, X_ctx, y_ctx, X_test, y_test, extra_seconds=0.0) -> dict:
    model.fit(X_ctx, y_ctx)
    pred = model.predict_quantiles(X_test)
    return {
        "model": name,
        "description": model.describe(),
        "context_rows": int(len(X_ctx)),
        **score(y_test, pred),
        "fit_seconds": round(model.last_fit_seconds + extra_seconds, 2),
        "predict_seconds": round(model.last_predict_seconds, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", default="1000", help="TabPFN context size; 'none' for all rows")
    ap.add_argument("--tune-iter", type=int, default=20)
    ap.add_argument("--n-estimators", default="4", help="TabPFN ensemble size, or 'auto' (package default)")
    ap.add_argument("--api", action="store_true", help="also run the hosted TabPFN API (costs credits)")
    ap.add_argument("--thinking", action="store_true", help="API with Thinking mode (effort=mini)")
    ap.add_argument("--skip-tabpfn", action="store_true")
    ap.add_argument("--update-readme", action="store_true", help="write the results table into README.md")
    args = ap.parse_args()
    load_dotenv()
    max_rows = None if args.max_rows.lower() == "none" else int(args.max_rows)
    n_est = args.n_estimators if args.n_estimators == "auto" else int(args.n_estimators)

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
    results.append(evaluate("XGBoost, default", XGBoostQuantile(), X_all, y_all, X_test, y_test))

    print(f"→ XGBoost, tuned ({args.tune_iter}-candidate random search × 4 engine-grouped folds)")
    best, tune_s = tune_xgboost(X_all, y_all, train["unit"], args.tune_iter)
    results.append(evaluate("XGBoost, tuned", XGBoostQuantile(params=best), X_all, y_all, X_test, y_test,
                            extra_seconds=tune_s))
    notes.append(f"Tuned XGBoost params: {best}. Fit time includes {tune_s:.0f} s of tuning.")

    if not args.skip_tabpfn:
        print("→ TabPFN, local")
        try:
            results.append(evaluate(f"TabPFN, local, {len(ctx):,}-row context", LocalTabPFN(n_estimators=n_est),
                                    X_ctx, y_ctx, X_test, y_test))
            notes.append("If this was the first local TabPFN run, its fit time includes downloading the weights. "
                         "Run again for a clean timing.")
        except Exception as exc:  # licence not accepted, no token, …
            notes.append(f"Local TabPFN did not run: {type(exc).__name__}: {str(exc).splitlines()[0]}")
            print(f"   skipped: {type(exc).__name__}")
    if args.api:
        label = f"TabPFN, API ({os.getenv('TABPFN_API_MODEL') or 'server default model'})" + (
            ", Thinking" if args.thinking else "")
        print(f"→ {label}")
        try:
            results.append(evaluate(label, ApiTabPFN(thinking=args.thinking), X_all, y_all, X_test, y_test))
        except Exception as exc:
            notes.append(f"API TabPFN did not run: {type(exc).__name__}: {str(exc).splitlines()[0]}")
            print(f"   skipped: {type(exc).__name__}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    table = fmt_table(results, with_timing=True)
    header = f"Official FD001 test set (100 engines) · {stamp} · {hardware()}"
    footer = [
        "- Training targets are capped at 125 cycles. RMSE and NASA score use the official, uncapped truth; "
        "coverage uses the truth capped at 125, since no model trained this way can predict more.",
        "- TabPFN's fit does not train weights: it loads the context and pre-computes the KV cache.",
        *[f"- {n}" for n in notes],
    ]
    body = "\n".join([header, "", table, "", *footer])
    (ROOT / "benchmark" / "results.md").write_text("# Benchmark results\n\n" + body + "\n")
    (ROOT / "benchmark" / "results.json").write_text(json.dumps(
        {"run": stamp, "hardware": hardware(), "results": results, "notes": notes}, indent=2))
    print("\n" + body)
    if args.update_readme:
        replace_readme_block("benchmark", body)
        print("\nREADME.md updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
