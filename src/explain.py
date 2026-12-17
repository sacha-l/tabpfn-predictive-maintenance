"""Why was this engine flagged? And is this sensor reading even trustworthy?

Two tools from Prior Labs' `tabpfn-extensions` package, each with a cheap
model-agnostic fallback so the demo still works with the XGBoost baseline or
without the extensions installed.

* explain_row()   – Shapley values (SHAP) for one snapshot: how much each
                    feature pushed the predicted remaining life up or down.
* outlier_scores() – TabPFN used *unsupervised*: how plausible each row is
                    under the fleet's data. Low = unusual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import LocalTabPFN, RULModel


def explain_row(model: RULModel, background: pd.DataFrame, row: pd.DataFrame,
                budget: int = 512, top_k: int = 8) -> tuple[pd.Series, str]:
    """Return (contributions sorted by size, method name) for a single row.

    Contributions are relative to a typical engine in the history: positive =
    this feature makes the model think the engine has MORE life left than
    that baseline, negative = less (closer to failure).

    `budget` is the number of model evaluations shapiq may spend. Prior Labs'
    docs suggest 512–2,048 for 20+ features; we have 43, so 512 is the low end,
    chosen to keep the demo responsive.
    """
    if isinstance(model, LocalTabPFN):
        try:
            return _shapiq_tabpfn(model, background, row, budget).head(top_k), "Shapley values (tabpfn-extensions + shapiq)"
        except ImportError:
            pass  # extensions not installed → fall back
    return _occlusion(model, background, row).head(top_k), "Occlusion drivers (quick approximation of SHAP)"


def _shapiq_tabpfn(model: LocalTabPFN, background: pd.DataFrame, row: pd.DataFrame, budget: int) -> pd.Series:
    """Official route from the Prior Labs docs.

    The imputation explainer keeps the training context fixed and swaps
    feature values for baseline values, so it can reuse the KV cache (fit
    with fit_mode="fit_with_cache"). It's much faster than the explainer
    that refits TabPFN for every feature subset.
    """
    from tabpfn_extensions.interpretability.shapiq import get_tabpfn_imputation_explainer

    explainer = get_tabpfn_imputation_explainer(
        model=model.model, data=background, index="SV", max_order=1, random_state=0,
    )
    values = explainer.explain(row.to_numpy(dtype=float), budget=budget)
    contrib = pd.Series(values.get_n_order_values(1), index=row.columns)
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index)


def _occlusion(model: RULModel, background: pd.DataFrame, row: pd.DataFrame) -> pd.Series:
    """Model-agnostic approximation: replace one feature at a time with the
    fleet's typical (median) value and see how the predicted RUL (mean) moves.
    One batched prediction call for all features, so it's fast with any backend.
    """
    baseline = background.median(numeric_only=True)
    variants = [row.iloc[0].copy()]
    for col in row.columns:
        v = row.iloc[0].copy()
        v[col] = baseline[col]
        variants.append(v)
    batch = pd.DataFrame(variants).reset_index(drop=True)
    preds = model.predict_quantiles(batch)["mean"].to_numpy()
    contrib = pd.Series(preds[0] - preds[1:], index=row.columns)
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index)


def outlier_scores(background: pd.DataFrame, rows: pd.DataFrame, n_permutations: int = 2,
                   use_tabpfn: bool = True) -> tuple[pd.Series, str]:
    """A 0–100 'normality' percentile per row: how typical its sensor readings
    are compared with held-out rows from the history. Low = unusual.

    TabPFN route: TabPFNUnsupervisedModel estimates how likely each row is under
    the data it was fitted on (a joint log-likelihood across features). This
    needs no labels at all. It's the slowest feature in the demo, so we use the
    raw sensor readings only (not the rolling features) and few permutations.

    The reference rows are NOT the rows the model was fitted on: rows a model
    has seen score as more typical than new rows, which would make every live
    engine look unusual. Low means unusual, not broken: an engine close to
    failure has genuinely unusual readings too.
    """
    sensor_cols = [c for c in rows.columns if c.startswith("s") and c[1:].isdigit()]
    sample = background[sensor_cols].sample(min(len(background), 600), random_state=0)
    fit_part, reference = sample.iloc[:300], sample.iloc[300:]
    if use_tabpfn:
        try:
            import torch
            from tabpfn import TabPFNClassifier, TabPFNRegressor
            from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

            model = TabPFNUnsupervisedModel(tabpfn_clf=TabPFNClassifier(n_estimators=1),
                                            tabpfn_reg=TabPFNRegressor(n_estimators=1))
            model.fit(fit_part.to_numpy(dtype=np.float32))
            both = pd.concat([reference, rows[sensor_cols]])
            scores = model.outliers(torch.tensor(both.to_numpy(dtype=np.float32)), n_permutations=n_permutations)
            scores = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores, float)
            scores = np.asarray(scores, float).ravel()
            return (_to_percentile(scores[: len(reference)], scores[len(reference):], rows.index),
                    "TabPFN unsupervised (tabpfn-extensions)")
        except ImportError:
            pass
    from sklearn.ensemble import IsolationForest
    forest = IsolationForest(random_state=0).fit(fit_part)
    return (_to_percentile(forest.score_samples(reference), forest.score_samples(rows[sensor_cols]), rows.index),
            "Isolation Forest (fallback)")


def _to_percentile(bg_scores, row_scores, index) -> pd.Series:
    bg_sorted = np.sort(np.asarray(bg_scores, float))
    pct = np.searchsorted(bg_sorted, np.asarray(row_scores, float)) / max(len(bg_sorted), 1) * 100
    return pd.Series(pct, index=index, name="normality_pct")
