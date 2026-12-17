# Benchmark results

Official FD001 test set (100 engines) · 2026-12-17 12:09 UTC · Apple Silicon (MPS), arm64

| Model | Context rows | RMSE ↓ | RMSE, capped truth ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) | Fit s | Predict s |
|---|---|---|---|---|---|---|---|
| XGBoost, default | 20,631 | 13.3 | 11.9 | 240 | 0.84 | 6.0 | 0.00 |
| XGBoost, tuned | 20,631 | 13.6 | 12.2 | 252 | 0.73 | 217.8 | 0.01 |
| TabPFN, API | 20,631 | 13.1 | 11.7 | 257 | 0.72 | 7.3 | 2.10 |

- Training targets are capped at 125 cycles. RMSE and NASA score use the official, uncapped truth; coverage uses the truth capped at 125, since no model trained this way can predict more.
- TabPFN's fit does not train weights: it loads the context and pre-computes the KV cache.
- Tuned XGBoost params: {'subsample': 0.8, 'n_estimators': 800, 'min_child_weight': 5, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 0.7}. Fit time includes 205 s of tuning.
