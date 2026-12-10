# Benchmark results (C-MAPSS FD001 official test set, 100 engines)

Run: 2026-12-10 18:03 UTC · Hardware: Apple Silicon (MPS), arm64

| Model | Context rows | RMSE ↓ | NASA score ↓ | 10–90% coverage (target ≈0.80) | Fit s | Predict s |
|---|---|---|---|---|---|---|
| XGBoost (default) | 20631 | 19.41 | 968.3 | 0.74 | 2.81 | 0.002 |
| XGBoost (tuned) | 20631 | 18.63 | 960.4 | 0.69 | 206.67 | 0.004 |
| TabPFN (local) | 4163 | 23.07 | 1367.1 | 0.55 | 152.89 | 1.474 |

Notes:
- Targets are capped at 125 cycles for training; errors are measured against the true, uncapped RUL.
- TabPFN 'fit' does not train weights; it stores the context (and pre-computes the KV cache).
- Tuned XGBoost params: {'subsample': 0.8, 'n_estimators': 400, 'min_child_weight': 5, 'max_depth': 6, 'learning_rate': 0.03, 'colsample_bytree': 0.5}. Fit time includes 200.7s of tuning.
