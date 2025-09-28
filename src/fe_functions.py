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
