from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
import numpy as np
import pandas as pd


def cv_permutation_importance(pipe, X, y, n_splits=5, n_repeats=5, random_state=42):
    """
    Fit pipeline on each fold, compute permutation importance on that fold's
    validation split, then average importances across folds.
    Returns a DataFrame with mean and std drop in AUC per feature.
    """
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        # fit on train fold
        pipe.fit(X_tr, y_tr)

        # get final feature names after encoder
        enc = pipe.named_steps["enc"]
        feat_names = enc.get_feature_names_out()

        # permutation importance on validation fold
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
                "import_mean": r.importances_mean,  # mean AUC drop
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


import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold


def fast_cv_permutation_importance(
    estimator,
    X,
    y,
    cv=5,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1,
) -> pd.DataFrame:
    """
    Compute permutation importances across cross-validation folds efficiently.
    The estimator is fitted once per fold, and permutation importance is averaged.

    Parameters
    ----------
    estimator : sklearn estimator (pipeline or model)
        Model with fit/predict methods.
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
        Parallel jobs for permutation_importance.

    Returns
    -------
    pd.DataFrame
        DataFrame with mean importance and std across folds, sorted descending.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    all_importances = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # fit once per fold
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
                "feature": X.columns,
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


import matplotlib.pyplot as plt


def plot_cv_permutation_importance(df_imp, top_n=25):
    top = df_imp.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    cmap = plt.cm.get_cmap("viridis_r", top_n)

    bars = ax.barh(
        top["feature"], top["importance"], xerr=top["std"], color=cmap(range(top_n))
    )

    # annotate each bar with mean ± std
    for i, (imp, std) in enumerate(zip(top["importance"], top["std"])):
        ax.text(
            imp + std + 0.001,  # place text a bit to the right of error bar
            i,
            f"{imp:.3f} ± {std:.3f}",
            va="center",
            fontsize=8,
        )

    ax.set_xlabel("Permutation importance (Δ AUC)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Permutation importance (CV mean, top {top_n})", weight="bold")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    return fig, ax
