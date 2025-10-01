from __future__ import annotations
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.base import BaseEstimator
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any, Union, Callable


def cv_permutation_importance(
    pipe: BaseEstimator,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    n_splits: int = 5,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Fits a pipeline on each cross-validation fold's training set, computes
    permutation importance on the corresponding validation set, and then
    averages the importances across all folds.

    Parameters
    ----------
    pipe : BaseEstimator
        The scikit-learn pipeline or model with `fit` and `predict` methods.
    X : pd.DataFrame
        The feature matrix.
    y : Union[pd.Series, np.ndarray]
        The target vector.
    n_splits : int, optional
        The number of stratified cross-validation folds. Defaults to 5.
    n_repeats : int, optional
        The number of times to permute a feature. Defaults to 5.
    random_state : int, optional
        The random seed for StratifiedKFold and for the base permutation
        (will be augmented by fold number). Defaults to 42.

    Returns
    -------
    pd.DataFrame
        A DataFrame with the mean and standard deviation of the importance (AUC drop)
        across folds for each feature, sorted by mean drop descending.
        Columns: ['feature', 'mean_drop', 'std_drop'].

    Notes
    -----
    This function expects the pipeline to have an encoder named 'enc' if feature
    names are transformed and needed for proper reporting.
    """
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: List[pd.DataFrame] = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        pipe.fit(X_tr, y_tr)

        try:
            enc = pipe.named_steps["enc"]
            feat_names = enc.get_feature_names_out()
        except (KeyError, AttributeError):
            feat_names = X_va.columns.to_numpy()

        r = permutation_importance(
            estimator=pipe,
            X=X_va,
            y=y_va,
            n_repeats=n_repeats,
            random_state=random_state + fold,
            scoring="roc_auc",
        )
        fold_df = pd.DataFrame(
            {
                "feature": feat_names,
                "fold": fold,
                "import_mean": r.importances_mean,
                "import_std": r.importances_std,
            }
        )
        rows.append(fold_df)

    imp = pd.concat(rows, ignore_index=True)
    agg = (
        imp.groupby("feature", as_index=False)
        .agg(mean_drop=("import_mean", "mean"), std_drop=("import_mean", "std"))
        .sort_values("mean_drop", ascending=False)
        .reset_index(drop=True)
    )
    return agg


def fast_cv_permutation_importance(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    cv: int = 5,
    scoring: Union[str, Callable] = "roc_auc",
    n_repeats: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Computes permutation importances across cross-validation folds efficiently.
    The estimator is fitted once per fold, and permutation importance is
    computed on the validation set, then averaged across folds.

    Parameters
    ----------
    estimator : BaseEstimator
        Model with fit/predict methods (pipeline or model).
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector.
    cv : int, default=5
        Number of stratified folds.
    scoring : str or callable, default="roc_auc"
        Metric for evaluating importance.
    n_repeats : int, default=5
        Number of shuffles per feature.
    random_state : int, default=42
        Random seed for reproducibility.
    n_jobs : int, default=-1
        Parallel jobs for `permutation_importance`.

    Returns
    -------
    pd.DataFrame
        DataFrame with mean importance and std across folds, sorted descending.
        Columns: ['feature', 'mean', 'std'].
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    all_importances: List[pd.DataFrame] = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        estimator.fit(X_train, y_train)
        r = permutation_importance(
            estimator,
            X_test,
            y_test,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        df_fold = pd.DataFrame(
            {
                "feature": X_test.columns.to_numpy(),
                "importance": r.importances_mean,
                "fold": fold,
            }
        )
        all_importances.append(df_fold)

    imp = pd.concat(all_importances, ignore_index=True)
    summary = (
        imp.groupby("feature")["importance"]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=False)
        .reset_index()
    )
    return summary


def plot_cv_permutation_importance(
    df_imp: pd.DataFrame, top_n: int = 25, title: str | None = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plots the mean permutation importance scores (e.g., mean AUC drop) for the top N features.

    Parameters
    ----------
    df_imp : pd.DataFrame
        DataFrame containing feature importances, typically the output of
        `cv_permutation_importance` or `fast_cv_permutation_importance`.
    top_n : int, optional
        The number of top features to display. Defaults to 25.
    title : str | None, optional
        The title of the plot. Defaults to an auto-generated title.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects of the plot.

    Raises
    ------
    KeyError
        If the required columns ('feature' and an 'importance' column) are not found.
    """
    df = df_imp.copy()

    colmap: Dict[str, str] = {}
    if "importance" not in df.columns and "mean" in df.columns:
        colmap["mean"] = "importance"
    if "importances_mean" in df.columns:
        colmap["importances_mean"] = "importance"
    if "features" in df.columns and "feature" not in df.columns:
        colmap["features"] = "feature"

    if "feature" not in df.columns and df.index.dtype == "O":
        df = df.reset_index().rename(columns={df.index.name or "index": "feature"})
    df = df.rename(columns=colmap)

    if "feature" not in df.columns or "importance" not in df.columns:
        raise KeyError(
            "Input must have columns ['feature', 'importance'] "
            "(or provide 'mean'/'importances_mean' to be auto-mapped). "
            f"Available columns: {list(df_imp.columns)}"
        )

    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    top = df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 1))
    cmap = plt.cm.get_cmap("viridis_r", len(top))
    ax.barh(top["feature"], top["importance"], color=cmap(range(len(top))))

    for i, imp in enumerate(top["importance"]):
        ax.text(imp + 1e-6, i, f"{imp:.3f}", va="center", fontsize=8)

    ax.set_xlabel("Permutation importance (Δ AUC)")
    ax.set_ylabel("Feature")
    ax.set_title(
        title or f"Permutation importance (CV mean, top {len(top)})", weight="bold"
    )
    ax.grid(axis="x", alpha=0.2)

    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    return fig, ax


def get_topk_features(
    df_imp: pd.DataFrame,
    k: int = 70,
    use_abs: bool = False,
    feature_col_candidates: Tuple[str, ...] = ("feature", "features"),
    importance_col_candidates: Tuple[str, ...] = (
        "importance",
        "importances_mean",
        "mean",
        "weight",
        "value",
        "mean_drop",
    ),
) -> Tuple[Tuple[str, ...], pd.DataFrame]:
    """
    Returns the Top-K feature names as a tuple, robust to different column names
    in the input importance DataFrame.

    Parameters
    ----------
    df_imp : pd.DataFrame
        DataFrame with at least a feature column and an importance-like column.
    k : int, optional
        The number of top features to return (clipped to available rows). Defaults to 70.
    use_abs : bool, optional
        If True, ranks features by the absolute value of importance. Defaults to False.
    feature_col_candidates : Tuple[str, ...], optional
        Ordered candidates for the feature column name.
    importance_col_candidates : Tuple[str, ...], optional
        Ordered candidates for the importance column name.

    Returns
    -------
    Tuple[Tuple[str, ...], pd.DataFrame]
        A tuple containing:
        1. TOPK: A tuple of the top K feature names.
        2. dfi: The normalized DataFrame with columns ['feature', 'importance', ...].

    Raises
    ------
    KeyError
        If neither a feature nor an importance column can be located.
    """
    dfi = df_imp.copy()

    feat_col = next((c for c in feature_col_candidates if c in dfi.columns), None)
    if feat_col is None:
        if dfi.index.name is None:
            dfi = dfi.reset_index().rename(columns={"index": "feature"})
        else:
            dfi = dfi.reset_index().rename(columns={dfi.index.name: "feature"})
        feat_col = "feature"

    imp_col_src = next((c for c in importance_col_candidates if c in dfi.columns), None)
    if imp_col_src is None:
        raise KeyError(
            f"No importance-like column found. Tried {importance_col_candidates}. "
            f"Available: {list(dfi.columns)}"
        )

    dfi = dfi.rename(columns={feat_col: "feature", imp_col_src: "importance"})
    keep = ["feature", "importance"] + [
        c for c in ("std", "std_drop") if c in dfi.columns
    ]
    dfi = dfi[[c for c in keep if c in dfi.columns]]

    dfi = dfi.replace([np.inf, -np.inf], np.nan).dropna(subset=["importance"])
    if use_abs:
        dfi["abs_importance"] = dfi["importance"].abs()
        rank_col = "abs_importance"
    else:
        rank_col = "importance"

    dfi = dfi.sort_values(rank_col, ascending=False).drop_duplicates(
        "feature", keep="first"
    )

    k = min(k, len(dfi))
    topk = dfi.head(k)["feature"].tolist()
    return tuple(topk), dfi
