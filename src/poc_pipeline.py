from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from typing import List, Tuple, Dict, Any, Union, Callable
import matplotlib.pyplot as plt


class PocCleaner(BaseEstimator, TransformerMixin):
    """
    Minimal preprocessing: renames APP_TARGET to TARGET and converts DAYS_* to *_YEARS.
    """

    def __init__(self, drop_days_raw: bool = True):
        self.drop_days_raw = drop_days_raw
        self._fitted_day_cols_: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        df = X
        self._fitted_day_cols_ = [
            c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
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


def _make_ohe() -> OneHotEncoder:
    """Returns a version-safe OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """
    Creates a ColumnTransformer for imputation, scaling, and OHE.
    """
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    num_steps: List[Tuple[str, BaseEstimator]] = [
        ("impute", SimpleImputer(strategy="median"))
    ]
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


def poc_pipeline(model: BaseEstimator, *, scale_numeric: bool = True) -> Pipeline:
    """
    Constructs the full Proof-of-Concept pipeline: Cleaner -> Preprocessor -> Model.
    """
    return Pipeline(
        [
            ("clean", PocCleaner(drop_days_raw=True)),
            ("pre", make_preprocessor(scale_numeric=scale_numeric)),
            ("clf", model),
        ]
    )


def stratified_subsample_poc(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    *,
    frac: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Performs stratified random subsampling on the dataset.
    """
    y_ser = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    vc = y_ser.value_counts()
    take = (vc * float(frac)).round().astype(int).clip(lower=1)

    rng = np.random.default_rng(random_state)
    idx: List[np.ndarray] = []
    for cls, k in take.items():
        pool = y_ser[y_ser == cls].index.to_numpy()
        rng.shuffle(pool)
        idx.append(pool[: min(k, len(pool))])
    idx_arr = np.sort(np.concatenate(idx))
    return X.iloc[idx_arr].copy(), y_ser.iloc[idx_arr].copy()


def evaluate_with_cv(
    name: str,
    model: BaseEstimator,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    *,
    frac: float = 0.20,
    cv_splits: int = 3,
    scale_numeric: bool = True,
) -> Dict[str, Union[str, int, float]]:
    """
    Evaluates a model using cross-validation ROC-AUC on a stratified subsample.
    """
    X_small, y_small = stratified_subsample_poc(X, y, frac=frac, random_state=42)
    pipe = poc_pipeline(model, scale_numeric=scale_numeric)

    pipe.fit(X_small, y_small)
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        p_train = pipe.predict_proba(X_small)[:, 1]
    else:
        scores = pipe.decision_function(X_small)
        p_train = (pd.Series(scores).rank(pct=True)).values
    train_auc = roc_auc_score(y_small, p_train)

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


def plot_poc_auc_results(
    df_results: pd.DataFrame,
    title: str = "Model comparison (AUC)",
    annotate: bool = True,
):
    """
    Plots CV ROC-AUC results with standard deviation error bars and Viridis blue/green colors.
    """
    df = df_results.sort_values("cv_auc_mean", ascending=False)
    x = np.arange(len(df))

    cmap = plt.cm.get_cmap("viridis")
    colors = cmap(np.linspace(0.2, 0.6, len(df)))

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
