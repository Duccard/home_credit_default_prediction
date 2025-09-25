# =============================
# Ultra-Simple POC Pipeline + Subsampled CV + Plot  (LGBM + viridis)
# =============================
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


# 1) Minimal cleaner: just DAYS->YEARS and APP_TARGET rename
class PocCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, drop_days_raw=True):
        self.drop_days_raw = drop_days_raw
        self._fitted_day_cols_ = []

    def fit(self, X, y=None):
        df = X
        self._fitted_day_cols_ = [
            c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")
        ]
        return self

    def transform(self, X):
        df = X.copy()
        if "APP_TARGET" in df.columns and "TARGET" not in df.columns:
            df = df.rename(columns={"APP_TARGET": "TARGET"})
        day_cols = [c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")]
        if day_cols:
            df[day_cols] = df[day_cols].replace(365243, np.nan)
            years = (-(df[day_cols] / 365)).round(1).add_suffix("_YEARS")
            df = pd.concat([df, years], axis=1)
            if self.drop_days_raw:
                df.drop(columns=day_cols, inplace=True, errors="ignore")
        return df


# 2) Version-safe OHE + simple preprocessor
def _make_ohe():
    try:
        return OneHotEncoder(
            handle_unknown="ignore", sparse_output=True
        )  # sklearn >=1.2
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def make_preprocessor(scale_numeric=True) -> ColumnTransformer:
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_sel),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("ohe", _make_ohe()),
                    ]
                ),
                cat_sel,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# 3) Full POC pipeline (Cleaner -> Preproc -> Model)
def poc_pipeline(model, *, scale_numeric=True) -> Pipeline:
    return Pipeline(
        [
            ("clean", PocCleaner(drop_days_raw=True)),
            ("pre", make_preprocessor(scale_numeric=scale_numeric)),
            ("clf", model),
        ]
    )


# 4) Fast stratified subsample
def stratified_subsample_poc(X, y, *, frac=0.20, random_state=42):
    y_ser = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    vc = y_ser.value_counts()
    take = (vc * float(frac)).round().astype(int).clip(lower=1)

    rng = np.random.default_rng(random_state)
    idx = []
    for cls, k in take.items():
        pool = y_ser[y_ser == cls].index.to_numpy()
        rng.shuffle(pool)
        idx.append(pool[: min(k, len(pool))])
    idx = np.sort(np.concatenate(idx))
    return X.iloc[idx].copy(), y_ser.iloc[idx].copy()


# 5) Evaluate (train AUC + CV AUC) on the subsample only
def evaluate_with_cv(name, model, X, y, *, frac=0.20, cv_splits=3, scale_numeric=True):
    X_small, y_small = stratified_subsample_poc(X, y, frac=frac, random_state=42)
    pipe = poc_pipeline(model, scale_numeric=scale_numeric)

    # Train AUC (on subsample)
    pipe.fit(X_small, y_small)
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        p_train = pipe.predict_proba(X_small)[:, 1]
    else:
        scores = pipe.decision_function(X_small)
        p_train = (pd.Series(scores).rank(pct=True)).values
    train_auc = roc_auc_score(y_small, p_train)

    # CV AUC (on subsample)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipe, X_small, y_small, cv=cv, scoring="roc_auc", n_jobs=-1
    )

    return {
        "model": name,
        "n_samples": int(len(y_small)),
        "train_auc": float(train_auc),
        "cv_auc_mean": float(cv_scores.mean()),
        "cv_auc_std": float(cv_scores.std()),
    }


# 6) Plot (viridis blue-green range + bold title)
import matplotlib.pyplot as plt


def plot_poc_auc_results(df_results, title="Model comparison (AUC)", annotate=True):
    df = df_results.sort_values("cv_auc_mean", ascending=False)
    x = np.arange(len(df))

    # Use only blue–green segment of viridis
    cmap = plt.cm.get_cmap("viridis")
    colors = cmap(np.linspace(0.2, 0.6, len(df)))  # 0.2–0.6 ~ blue/green range

    plt.figure(figsize=(8, 4.5))
    plt.bar(x, df["cv_auc_mean"], yerr=df["cv_auc_std"], capsize=4, color=colors)
    plt.xticks(x, df["model"], rotation=0)
    plt.ylabel("CV ROC-AUC")
    plt.title(title, fontweight="bold")

    if annotate:
        for i, (m, s) in enumerate(zip(df["cv_auc_mean"], df["cv_auc_std"])):
            plt.text(
                i, m + 0.002, f"{m:.3f}±{s:.3f}", ha="center", va="bottom", fontsize=9
            )
    plt.tight_layout()
    plt.show()
