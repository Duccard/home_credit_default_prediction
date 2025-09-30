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


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_cv_permutation_importance(df_imp, top_n=25, title=None):
    df = df_imp.copy()

    # --- Normalize column names ---
    colmap = {}
    if "importance" not in df.columns and "mean" in df.columns:
        colmap["mean"] = "importance"
    if "importances_mean" in df.columns:
        colmap["importances_mean"] = "importance"
    if "features" in df.columns and "feature" not in df.columns:
        colmap["features"] = "feature"

    # If feature is index, move it to a column
    if "feature" not in df.columns and df.index.dtype == "O":
        df = df.reset_index().rename(columns={df.columns[0]: "feature"})
    df = df.rename(columns=colmap)

    # Safety: required cols
    if "feature" not in df.columns or "importance" not in df.columns:
        raise KeyError(
            "Input must have columns ['feature', 'importance'] "
            "(or provide 'mean'/'importances_mean' to be auto-mapped)."
        )

    # Sort, trim, reverse for top-at-top plotting
    top = df.sort_values("importance", ascending=False).head(top_n).iloc[::-1]

    # Plot
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 1))
    cmap = plt.cm.get_cmap("viridis_r", len(top))
    ax.barh(top["feature"], top["importance"], color=cmap(range(len(top))))

    # Annotate bars with mean values
    for i, imp in enumerate(top["importance"]):
        ax.text(imp + 1e-6, i, f"{imp:.3f}", va="center", fontsize=8)

    ax.set_xlabel("Permutation importance (Δ AUC)")
    ax.set_ylabel("Feature")
    ax.set_title(
        title or f"Permutation importance (CV mean, top {len(top)})", weight="bold"
    )
    ax.grid(axis="x", alpha=0.2)

    # Remove top/right spines
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    return fig, ax


import numpy as np
import pandas as pd


def get_topk_features(
    df_imp: pd.DataFrame,
    k: int = 70,
    use_abs: bool = False,
    feature_col_candidates=("feature", "features"),
    importance_col_candidates=(
        "importance",
        "importances_mean",
        "mean",
        "weight",
        "value",
    ),
) -> tuple:
    """
    Return Top-K feature names as a tuple, robust to different column names.

    Parameters
    ----------
    df_imp : DataFrame with at least a feature column and an importance-like column.
    k : how many to return (clips to available rows).
    use_abs : rank by absolute importance if True.
    feature_col_candidates : ordered candidates for the feature column.
    importance_col_candidates : ordered candidates for the importance column.

    Returns
    -------
    TOPK : tuple[str] of feature names (sklearn clone-safe)
    dfi  : normalized DataFrame with columns ['feature','importance',('abs_importance' if use_abs)]
    """
    dfi = df_imp.copy()

    # ---- locate columns ----
    feat_col = next((c for c in feature_col_candidates if c in dfi.columns), None)
    if feat_col is None:
        # if features were the index, rescue them
        dfi = dfi.reset_index().rename(columns={"index": "feature"})
        feat_col = "feature"

    imp_col_src = next((c for c in importance_col_candidates if c in dfi.columns), None)
    if imp_col_src is None:
        raise KeyError(
            f"No importance-like column found. Tried {importance_col_candidates}. "
            f"Available: {list(dfi.columns)}"
        )

    # ---- normalize columns ----
    dfi = dfi.rename(columns={feat_col: "feature", imp_col_src: "importance"})
    # keep only relevant cols if present
    keep = ["feature", "importance"] + [c for c in ("std",) if c in dfi.columns]
    dfi = dfi[keep]

    # ---- clean & rank ----
    dfi = dfi.replace([np.inf, -np.inf], np.nan).dropna(subset=["importance"])
    if use_abs:
        dfi["abs_importance"] = dfi["importance"].abs()
        rank_col = "abs_importance"
    else:
        rank_col = "importance"

    # in case of duplicate feature rows, keep the best-ranked
    dfi = dfi.sort_values(rank_col, ascending=False).drop_duplicates(
        "feature", keep="first"
    )

    # ---- extract Top-K ----
    k = min(k, len(dfi))
    topk = dfi.head(k)["feature"].tolist()
    return tuple(topk), dfi
