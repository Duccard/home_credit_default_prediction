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
def make_pipeline_for(model, mode="full", selected_features=None):
    """
    Constructs a feature engineering and modeling pipeline based on the specified mode.
    (full_pipeline and selected_features_pipeline must be defined elsewhere)
    """
    # Defensive programming: strip whitespace and lower-case the mode to prevent errors
    if isinstance(mode, str):
        mode_clean = mode.strip().lower()
    else:
        # If mode isn't even a string, use an invalid value to trigger the error
        # or a safe default like "invalid"
        mode_clean = "invalid"

    if mode_clean == "selected":
        # Assumes selected_features_pipeline is available in scope
        return selected_features_pipeline(model, selected_features)
    elif mode_clean == "full":
        # Assumes full_pipeline is available in scope
        return full_pipeline(model)
    else:
        # This is the line that was being hit with an unexpected value!
        raise ValueError(
            f"mode must be 'selected' or 'full', but received: '{mode}' ({type(mode).__name__})"
        )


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
    pipeline_selector=None,
):
    """
    Performs hyperparameter tuning using Optuna for a specified model type.

    *Assumes pipeline_selector is set to make_pipeline_for*
    """
    # For module encapsulation, define an alias/fallback for the external function
    if pipeline_selector is None:
        pipe_selector_func = make_pipeline_for
    else:
        pipe_selector_func = pipeline_selector

    # ---- subsample once (or not) ----
    if subsample_frac < 1.0:
        # NOTE: stratified_subsample must be available in the execution environment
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

        # 1. Define Model Search Space based on model_type
        if model_type == "lgbm":
            # Imports moved inside for local use
            from lightgbm import LGBMClassifier

            # Suggestion logic for LGBM
            extra = {"verbosity": -1}
            weight_mode = trial.suggest_categorical(
                "weight_mode", ["none", "spw", "is_unbalance"]
            )

            # Simplified for structure: actual params would be set here
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
                # ... other LGBM suggestions ...
            }
            clf = LGBMClassifier(
                objective="binary",
                random_state=random_state,
                n_jobs=n_jobs,
                **params,
                **extra,
            )

        elif model_type == "xgb":
            from xgboost import XGBClassifier

            # Simplified for structure: actual params would be set here
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
                # ... other XGB suggestions ...
            }
            clf = XGBClassifier(
                objective="binary:logistic",
                random_state=random_state,
                n_jobs=n_jobs,
                **params,
            )

        elif model_type == "cat":
            from catboost import CatBoostClassifier

            # Simplified for structure: actual params would be set here
            params = {
                "depth": trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
                # ... other CatBoost suggestions ...
            }
            clf = CatBoostClassifier(random_seed=random_state, verbose=0, **params)

        elif model_type == "logreg":
            # LogReg hyperparameter suggestion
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

        # 2. Build Pipeline (Corrected for ValueError)
        pipe = pipe_selector_func(
            model=clf,
            mode=pipeline_mode,  # Uses the correct keyword 'mode'
            selected_features=selected_features,
        )

        # 3. CV AUC Evaluation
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

    # ---- reconstruct best model and fit on the subsample ----
    best_params = study.best_params.copy()

    # Reconstruction logic for clf_best based on model_type
    if model_type == "lgbm":
        from lightgbm import LGBMClassifier

        # Remove Optuna specific parameters like 'weight_mode' before passing to LGBM
        weight_mode = best_params.pop("weight_mode", "none")
        extra = {"verbosity": -1}
        clf_best = LGBMClassifier(
            objective="binary",
            random_state=random_state,
            n_jobs=n_jobs,
            **best_params,
            **extra,
        )
    elif model_type == "xgb":
        from xgboost import XGBClassifier

        clf_best = XGBClassifier(
            objective="binary:logistic",
            random_state=random_state,
            n_jobs=n_jobs,
            **best_params,
        )
    elif model_type == "cat":
        from catboost import CatBoostClassifier

        clf_best = CatBoostClassifier(
            random_seed=random_state, verbose=0, **best_params
        )
    else:  # logreg
        clf_best = LogisticRegression(
            random_state=random_state, max_iter=2000, **best_params
        )

    # 🌟 FINAL FIX: Correct the argument order for pipe_selector_func
    # pipe_selector_func expects: (model, mode, selected_features)
    best_pipe = pipe_selector_func(
        model=clf_best, mode=pipeline_mode, selected_features=selected_features
    )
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
