# Context-size sweep

Training engines only: 4 engine-grouped folds, 10 random cycles (≤ 145 cycles left) per held-out engine · 2026-12-17 13:12 UTC · Apple Silicon (MPS), arm64

| Model | Context rows | RMSE ↓ | RMSE, capped truth ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) |
|---|---|---|---|---|---|
| XGBoost, default, all rows | 15,473 | 14.6 | 13.1 | 889 | 0.79 |
| XGBoost, default, context ≤ 500 rows | 498 | 16.4 | 15.1 | 1,364 | 0.57 |
| XGBoost, default, context ≤ 1,000 rows | 988 | 15.2 | 13.8 | 989 | 0.68 |
| XGBoost, default, context ≤ 2,500 rows | 2,231 | 15.0 | 13.5 | 971 | 0.74 |
| XGBoost, default, context ≤ 5,000 rows | 3,887 | 14.5 | 13.0 | 867 | 0.78 |
| TabPFN, local, context ≤ 500 rows | 498 | 13.8 | 12.3 | 809 | 0.82 |
| TabPFN, local, context ≤ 1,000 rows | 988 | 13.4 | 12.0 | 801 | 0.80 |
| TabPFN, local, context ≤ 2,500 rows | 2,231 | 14.8 | 13.3 | 1,069 | 0.73 |
| TabPFN, local, context ≤ 5,000 rows | 3,887 | 14.0 | 12.6 | 976 | 0.73 |

- Mean over the 4 folds; context rows are per fold. RMSE spread across folds (sd): XGBoost, default, all rows 0.6, XGBoost, default, context ≤ 500 rows 0.8, XGBoost, default, context ≤ 1,000 rows 0.6, XGBoost, default, context ≤ 2,500 rows 0.6, XGBoost, default, context ≤ 5,000 rows 0.6, TabPFN, local, context ≤ 500 rows 0.7, TabPFN, local, context ≤ 1,000 rows 0.8, TabPFN, local, context ≤ 2,500 rows 0.8, TabPFN, local, context ≤ 5,000 rows 1.3.
