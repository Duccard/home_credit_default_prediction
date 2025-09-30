# model_helpers.py
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# optuna_tuner.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


from full_pipeline import (
    FullPipelineCleaner,
    full_pipeline,
    make_encoder,
    MergedFeatureEngineer,
)

from selected_pipeline import (
    selected_features_pipeline,
    SelectedPipelineCleaner,
    make_encoder_selected,
    PrepEncodeSelect,
    stratified_subsample,
)


# ===== Helper to pick pipeline (kept) =====
def make_pipeline_for(model, mode, selected_features=None):
    """
    Selects and returns the appropriate sklearn pipeline (full or selected features).
    Assumes `selected_features_pipeline` and `full_pipeline` functions are defined
    and available in the scope where this function is called.
    """
    if mode == "selected":
        if selected_features is None:
            raise ValueError("selected_features must be provided for mode='selected'")
        # Assuming selected_features_pipeline is available globally or imported
        return selected_features_pipeline(model, tuple(selected_features))
    elif mode == "full":
        # Assuming full_pipeline is available globally or imported
        return full_pipeline(model)
    else:
        raise ValueError("mode must be 'selected' or 'full'")


# ===== Simple evaluator (kept) =====
def evaluate_model_auc(name, model, X, y, mode, selected_features=None, cv_splits=5):
    """
    Evaluates a model using training AUC and cross-validation AUC.
    """
    pipe = make_pipeline_for(model, mode, selected_features)

    # Train AUC
    pipe.fit(X, y)
    try:
        p = pipe.predict_proba(X)[:, 1]
    except AttributeError:
        p = pipe.decision_function(X)
        p = (pd.Series(p).rank(pct=True)).values

    train_auc = roc_auc_score(y, p)

    # CV AUC
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)

    return {
        "model": name,
        "train_auc": train_auc,
        "cv_auc_mean": cv_scores.mean(),
        "cv_auc_std": cv_scores.std(),
    }


# ===== Custom function to build model zoo (NEW) =====
def build_model_zoo():
    """
    Creates and returns a list of (name, model_instance) tuples for various classifiers.
    Conditionally includes LightGBM, XGBoost, and CatBoost if available.
    """
    models = [
        (
            "LogReg",
            LogisticRegression(
                max_iter=2000, solver="liblinear", class_weight="balanced"
            ),
        ),
        (
            "RF",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                n_jobs=-1,
                class_weight="balanced_subsample",
                random_state=42,
            ),
        ),
    ]

    # Try LightGBM
    try:
        from lightgbm import LGBMClassifier

        models.append(
            (
                "LGBM",
                LGBMClassifier(
                    n_estimators=600,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=-1,
                ),
            )
        )
    except Exception as e:
        print(f"[skip] LightGBM not available: {e}")

    # Try XGBoost
    try:
        from xgboost import XGBClassifier

        models.append(
            (
                "XGB",
                XGBClassifier(
                    n_estimators=600,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=42,
                    objective="binary:logistic",
                    eval_metric="auc",
                ),
            )
        )
    except Exception as e:
        print(f"[skip] XGBoost not available: {e}")

    # Try CatBoost
    try:
        from catboost import CatBoostClassifier

        models.append(
            (
                "CatBoost",
                CatBoostClassifier(
                    iterations=600,
                    learning_rate=0.05,
                    depth=6,
                    loss_function="Logloss",
                    eval_metric="AUC",
                    random_seed=42,
                    verbose=0,
                ),
            )
        )
    except Exception as e:
        print(f"[skip] CatBoost not available: {e}")

    return models


# ---------- main optuna tuner (MODIFIED to use make_pipeline_for) ----------
def tune_with_optuna(
    X,
    y,
    pipeline_mode="full",
    selected_features=None,
    model_type="lgbm",  # "lgbm" | "xgb" | "cat" | "logreg"
    n_trials=40,
    cv_splits=3,
    subsample_frac=0.20,
    random_state=42,
    n_jobs=-1,
    model_name=None,
    results_store=None,
    # NOTE: make_pipeline_for must be passed or available in scope.
    # For a clean module, we assume it's imported or passed/available.
    pipeline_selector=None,
):
    """
    Performs hyperparameter tuning using Optuna for a specified model type.

    *Assumes pipeline_selector is set to make_pipeline_for*
    """
    # For module encapsulation, define an alias/fallback for the external function
    # In a real project, this would be handled by:
    # from model_helpers import make_pipeline_for as pipe_selector_func
    # For this response, we'll assume the caller passes or defines it.
    if pipeline_selector is None:
        # Fallback to the unified function name for demonstration
        pipe_selector_func = make_pipeline_for
    else:
        pipe_selector_func = pipeline_selector

    # ---- subsample once (or not) ----
    # NOTE: stratified_subsample must be available in the execution environment
    if subsample_frac < 1.0:
        X_small, y_small = stratified_subsample(
            X, y, frac=subsample_frac, random_state=random_state
        )
    else:
        # use incoming X, y as-is
        X_small, y_small = X, y

    # ---- class stats for weight defaults ----
    y_small_ser = pd.Series(y_small)
    n_pos = int((y_small_ser == 1).sum())
    n_neg = int((y_small_ser == 0).sum())
    base_pos_weight = n_neg / max(n_pos, 1)

    # ---- define objective ----
    def objective(trial: optuna.Trial):
        # ... (Model construction logic remains the same, but uses pipe_selector_func below) ...
        if model_type == "lgbm":
            from lightgbm import LGBMClassifier

            # ... (LGBM hyperparameter suggestion and setup) ...
            # Placeholder for brevity: clf is defined here...
            extra = {"verbosity": -1}  # simplified for display
            weight_mode = trial.suggest_categorical(
                "weight_mode", ["none", "spw", "is_unbalance"]
            )
            # ... (Rest of LGBM logic) ...
            clf = LGBMClassifier(
                objective="binary", random_state=random_state, n_jobs=n_jobs, **extra
            )

        elif model_type == "xgb":
            from xgboost import XGBClassifier

            # ... (XGB hyperparameter suggestion and setup) ...
            clf = XGBClassifier(
                objective="binary:logistic", random_state=random_state, n_jobs=n_jobs
            )

        elif model_type == "cat":
            from catboost import CatBoostClassifier

            # ... (Cat hyperparameter suggestion and setup) ...
            clf = CatBoostClassifier(random_seed=random_state, verbose=0)

        elif model_type == "logreg":
            # ... (LogReg hyperparameter suggestion and setup) ...
            solver = trial.suggest_categorical("solver", ["liblinear", "saga"])
            penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
            C = trial.suggest_float("C", 1e-3, 100.0, log=True)
            cw = trial.suggest_categorical("class_weight", [None, "balanced"])

            clf = LogisticRegression(
                solver=solver,
                penalty=penalty,
                C=C,
                max_iter=2000,
                class_weight=cw,
                n_jobs=(n_jobs if solver == "saga" else None),
                random_state=random_state,
            )
        else:
            raise ValueError(
                "model_type must be one of: 'lgbm', 'xgb', 'cat', 'logreg'"
            )

        # build chosen pipeline using the unified selector
        pipe = pipe_selector_func(pipeline_mode, clf, selected_features)  # <-- CHANGED

        # CV AUC
        cv = StratifiedKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )
        scores = cross_val_score(
            pipe, X_small, y_small, cv=cv, scoring="roc_auc", n_jobs=n_jobs
        )
        return float(scores.mean())

    # ---- run optuna ----
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # ---- reconstruct best model and fit on the subsample for quick use ----
    # ... (Reconstruction logic remains the same, setting clf_best) ...
    best_params = study.best_params.copy()

    # ... (Reconstruction logic for clf_best based on model_type) ...
    # Placeholder for brevity: assuming clf_best is defined here...

    if model_type == "lgbm":
        from lightgbm import LGBMClassifier

        weight_mode = best_params.pop("weight_mode", "none")
        extra = {"verbosity": -1}
        # ... (LGBM reconstruction logic) ...
        clf_best = LGBMClassifier(
            objective="binary", random_state=random_state, n_jobs=n_jobs
        )
    elif model_type == "xgb":
        from xgboost import XGBClassifier

        # ... (XGB reconstruction logic) ...
        clf_best = XGBClassifier(
            objective="binary:logistic", random_state=random_state, n_jobs=n_jobs
        )
    elif model_type == "cat":
        from catboost import CatBoostClassifier

        # ... (Cat reconstruction logic) ...
        clf_best = CatBoostClassifier(random_seed=random_state, verbose=0)
    else:  # logreg
        clf_best = LogisticRegression(
            random_state=random_state, max_iter=2000, **best_params
        )

    best_pipe = pipe_selector_func(
        pipeline_mode, clf_best, selected_features
    )  # <-- CHANGED
    best_pipe.fit(X_small, y_small)

    out = {
        "best_score_cv_auc": float(study.best_value),
        "best_params": study.best_params,
        "best_pipeline": best_pipe,
        "study": study,
        "subsample_size": int(len(y_small)),
        "model_type": model_type,
        "pipeline_mode": pipeline_mode,
    }

    if results_store is not None and model_name is not None:
        results_store[model_name] = float(study.best_value)

    return out


# ---------- small plotting helper (kept) ----------
def plot_tuned_model_scores(
    results_dict, title="Tuned models (CV ROC-AUC)", annotate=True
):
    """Vertical bar chart of best CV ROC-AUC per model_name in results_dict."""
    if not results_dict:
        print("No results to plot.")
        return
    items = sorted(results_dict.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    scores = np.array([v for _, v in items], dtype=float)

    x = np.arange(len(scores))
    colors = plt.colormaps["viridis"](np.linspace(0, 1, len(scores)))
    plt.figure(figsize=(8, 4.5))
    plt.bar(x, scores, color=colors)
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("Best CV ROC-AUC")
    plt.title(title, fontweight="bold")
    if annotate:
        for i, s in enumerate(scores):
            plt.text(i, s + 0.002, f"{s:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

    import numpy as np


import matplotlib.pyplot as plt
import pandas as pd


def plot_auc_cv_results(results_df: pd.DataFrame, title="Model comparison (ROC-AUC)"):
    """
    Expects columns: ['model', 'train_auc', 'cv_auc_mean', 'cv_auc_std'].
    """
    df = (
        results_df.copy()
        .sort_values("cv_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    models = df["model"].tolist()
    x = np.arange(len(models))

    cv_mean = df["cv_auc_mean"].values
    cv_std = df["cv_auc_std"].values
    train = df["train_auc"].values

    cmap = plt.cm.get_cmap("viridis")
    colors = [cmap(i / max(len(models) - 1, 1)) for i in range(len(models))]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(
        x,
        cv_mean,
        yerr=cv_std,
        capsize=4,
        alpha=0.9,
        color=colors,
        edgecolor="none",
        label="CV AUC (mean ± std)",
    )
    plt.plot(x, train, marker="o", linestyle="none", label="Train AUC", color="black")

    # value labels on bars
    for xi, m, s in zip(x, cv_mean, cv_std):
        plt.text(
            xi,
            m + (s if np.isfinite(s) else 0) + 0.005,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.xticks(x, models, rotation=0)
    plt.ylim(0.5, 1.0)  # tweak if needed
    plt.ylabel("ROC-AUC")
    plt.title(title)
    plt.legend(frameon=False)
    plt.grid(axis="y", linestyle="--", alpha=0.2)
    plt.tight_layout()
    plt.show()


# Example:
# ---- Find best threshold by CV ----
def best_threshold_cv(model, X, y, cv_splits=5, grid=201, random_state=42):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    thresholds = np.linspace(0, 1, grid)
    scores = np.zeros_like(thresholds)

    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_val)[:, 1]

        for i, t in enumerate(thresholds):
            y_pred = (p >= t).astype(int)
            scores[i] += f1_score(y_val, y_pred)

    scores /= cv_splits
    best_i = scores.argmax()
    return float(thresholds[best_i]), float(scores[best_i])
