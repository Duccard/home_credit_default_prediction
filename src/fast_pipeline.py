import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score


# -------- 1) Column subset: keep only APP_ + engineered features patterns --------
class FastPipelineCleaner(BaseEstimator, TransformerMixin):
    """
    Keep columns that are cheap to compute:
      - APP_*
      - engineered ratios: ['credit_to_income','annuity_to_income','annuity_to_credit',
                            'goods_to_credit','income_per_person'] (+ *_isna)
      - EXT sources: APP_EXT_SOURCE_[1-3] + *_q + *_isna
      - demographics/stability: ['age_group','emp_tenure_group','family_size_group',
                                 'is_young','is_senior','is_short_emp','is_mid_emp',
                                 'is_long_emp','is_large_family','is_single',
                                 'APP_FLAG_OWN_CAR','APP_FLAG_OWN_REALTY']
    """

    def __init__(self):
        self.keep_cols_ = None

    def fit(self, X, y=None):
        cols = list(X.columns)
        keep = [c for c in cols if c.startswith("APP_")]

        # engineered ratios
        ratio_bases = [
            "credit_to_income",
            "annuity_to_income",
            "annuity_to_credit",
            "goods_to_credit",
            "income_per_person",
        ]
        for b in ratio_bases:
            if b in cols:
                keep.append(b)
            f = f"{b}_isna"
            if f in cols:
                keep.append(f)

        # EXT raw + bins + flags
        for c in ("APP_EXT_SOURCE_1", "APP_EXT_SOURCE_2", "APP_EXT_SOURCE_3"):
            if c in cols:
                keep.append(c)
            q = f"{c}_q"
            f = f"{c}_isna"
            if q in cols:
                keep.append(q)
            if f in cols:
                keep.append(f)

        # demographics / stability
        demo_list = [
            "age_group",
            "emp_tenure_group",
            "family_size_group",
            "is_young",
            "is_senior",
            "is_short_emp",
            "is_mid_emp",
            "is_long_emp",
            "is_large_family",
            "is_single",
            "APP_FLAG_OWN_CAR",
            "APP_FLAG_OWN_REALTY",
        ]
        for d in demo_list:
            if d in cols:
                keep.append(d)

        # de-dup while preserving order
        self.keep_cols_ = list(dict.fromkeys(keep))
        return self

    def transform(self, X):
        # add missing kept columns as NaN if needed
        X = X.copy()
        for c in self.keep_cols_:
            if c not in X.columns:
                X[c] = np.nan
        return X[self.keep_cols_]


# -------- 2) Compact encoder: version-safe OHE with category cap --------
def make_compact_encoder(max_categories=30, min_frequency=None, scale=True):
    # Version-safe OHE args
    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            max_categories=max_categories if max_categories else None,
            min_frequency=min_frequency,
        )
    except TypeError:
        # Older sklearn fallback (no max_categories / min_frequency)
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    steps_num = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps_num.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps_num), num_sel),
            ("cat", ohe, cat_sel),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# -------- 3) Build fast pipeline: your cleaner → lite subset → compact encoder → model --------
def fast_pipeline(model, cleaner):
    return Pipeline(
        [
            ("clean", cleaner),  # your existing Full/Safe cleaner
            ("lite", FastPipelineCleaner()),  # reduce feature space
            (
                "enc",
                make_compact_encoder(
                    max_categories=30,  # cap OHE width
                    min_frequency=0.01,  # merge very rare levels
                    scale=True,
                ),
            ),
            ("model", model),
        ]
    )


# -------- 4) Optional: quick sampling helper --------
def quick_sample(X, y, frac=0.3, random_state=42):
    """Stratified row sampling for faster iterations."""
    n = int(len(X) * frac)
    # stratified indices
    y_series = pd.Series(y).reset_index(drop=True)
    idx_pos = y_series[y_series == 1].sample(frac=frac, random_state=random_state).index
    idx_neg = y_series[y_series == 0].sample(frac=frac, random_state=random_state).index
    idx = sorted(idx_pos.tolist() + idx_neg.tolist())
    return X.iloc[idx], y.iloc[idx] if isinstance(y, pd.Series) else y[idx]


# -------- 5) Example run (fast) --------
# from your code:
# cleaner = FullPipelineHomeCredit(...)  # or SafeHomeCreditCleaner() if you prefer
# model = LogisticRegression(max_iter=1000, solver="liblinear", class_weight="balanced")

# pipe = build_fast_pipeline(model, cleaner)
# X_small, y_small = quick_sample(X_train, y_train, frac=0.25)  # try 25% for speed
# cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
# scores = cross_val_score(pipe, X_small, y_small, cv=cv, scoring="roc_auc", n_jobs=-1)
# print("Fast CV AUC:", scores.mean(), "±", scores.std())
