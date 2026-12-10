# Benchmark results (C-MAPSS FD001 official test set, 100 engines)

Run: 2026-12-10 18:11 UTC · Hardware: Apple Silicon (MPS), arm64

| Model | Context rows | RMSE ↓ | NASA score ↓ | 10–90% coverage (target ≈0.80) | Fit s | Predict s |
|---|---|---|---|---|---|---|
| XGBoost (default) | 20631 | 19.41 | 968.3 | 0.74 | 2.96 | 0.003 |
| XGBoost (tuned) | 20631 | 18.63 | 960.4 | 0.69 | 205.81 | 0.003 |
| TabPFN (local) | 1000 | 20.14 | 934.9 | 0.73 | 8.55 | 0.541 |

Notes:
- Targets are capped at 125 cycles for training; errors are measured against the true, uncapped RUL.
- TabPFN 'fit' does not train weights; it stores the context (and pre-computes the KV cache).
- Tuned XGBoost params: {'subsample': 0.8, 'n_estimators': 400, 'min_child_weight': 5, 'max_depth': 6, 'learning_rate': 0.03, 'colsample_bytree': 0.5}. Fit time includes 200.1s of tuning.
