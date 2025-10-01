import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import optuna
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from typing import Optional, List, Dict, Any, Tuple, Callable, Union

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


def make_pipeline_for(
    model: BaseEstimator,
    mode: str = "full",
    selected_features: Optional[List[str]] = None,
) -> Pipeline:
    """
    Constructs a feature engineering and modeling pipeline based on the specified mode.

    Parameters
    ----------
    model : BaseEstimator
        The final estimator (e.g., LogisticRegression, LGBMClassifier) to be placed
        at the end of the pipeline.
    mode : str, optional
        The type of feature engineering pipeline to use. Must be 'full' or 'selected'.
        Default is 'full'.
    selected_features : Optional[List[str]], optional
        Required only if ``mode='selected'``. A list of feature names to be used
        by the selected features pipeline. Default is None.

    Returns
    -------
    Pipeline
        A scikit-learn compatible pipeline object.

    Raises
    ------
    ValueError
        If ``mode`` is not 'selected' or 'full'.
    """
    if isinstance(mode, str):
        mode_clean = mode.strip().lower()
    else:
        mode_clean = "invalid"

    if mode_clean == "selected":
        return selected_features_pipeline(model, selected_features)
    elif mode_clean == "full":
        return full_pipeline(model)
    else:
        raise ValueError(
            f"mode must be 'selected' or 'full', but received: '{mode}' ({type(mode).__name__})"
        )


def evaluate_model_auc(
    name: str,
    model: BaseEstimator,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    mode: str,
    selected_features: Optional[List[str]] = None,
    cv_splits: int = 5,
) -> Dict[str, Union[str, float]]:
    """
    Evaluates a model using training ROC-AUC and cross-validation ROC-AUC.

    Parameters
    ----------
    name : str
        The name of the model for identification.
    model : BaseEstimator
        The base estimator instance (e.g., LogisticRegression).
    X : pd.DataFrame
        The feature matrix.
    y : Union[pd.Series, np.ndarray]
        The target vector.
    mode : str
        The pipeline mode ('full' or 'selected').
    selected_features : Optional[List[str]], optional
        Features for the 'selected' pipeline mode. Default is None.
    cv_splits : int, optional
        The number of splits for Stratified K-Fold cross-validation. Default is 5.

    Returns
    -------
    Dict[str, Union[str, float]]
        A dictionary containing the model name, training AUC, mean CV AUC,
        and standard deviation of CV AUC scores.
    """
    pipe = make_pipeline_for(model, mode, selected_features)

    pipe.fit(X, y)
    try:
        p: np.ndarray = pipe.predict_proba(X)[:, 1]
    except AttributeError:
        p = pipe.decision_function(X)
        p = (pd.Series(p).rank(pct=True)).values

    train_auc: float = roc_auc_score(y, p)

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_scores: np.ndarray = cross_val_score(
        pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1
    )

    return {
        "model": name,
        "train_auc": train_auc,
        "cv_auc_mean": cv_scores.mean(),
        "cv_auc_std": cv_scores.std(),
    }


def build_model_zoo() -> List[Tuple[str, BaseEstimator]]:
    """
    Creates and returns a list of (name, model_instance) tuples for various classifiers.

    Includes Logistic Regression and RandomForest, and conditionally includes
    LightGBM, XGBoost, and CatBoost if their respective libraries are installed.

    Returns
    -------
    List[Tuple[str, BaseEstimator]]
        A list of tuples where each tuple is (model_name, model_instance).
    """
    models: List[Tuple[str, BaseEstimator]] = [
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

    try:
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

    try:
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

    try:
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


def tune_with_optuna(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    pipeline_mode: str = "full",
    selected_features: Optional[List[str]] = None,
    model_type: str = "lgbm",
    n_trials: int = 40,
    cv_splits: int = 3,
    subsample_frac: float = 0.20,
    random_state: int = 42,
    n_jobs: int = -1,
    model_name: Optional[str] = None,
    results_store: Optional[Dict[str, float]] = None,
    pipeline_selector: Optional[Callable[..., Pipeline]] = None,
) -> Dict[str, Any]:
    """
    Performs hyperparameter tuning using Optuna for a specified model type,
    evaluating performance using cross-validated ROC-AUC on a subsampled dataset.

    Parameters
    ----------
    X : pd.DataFrame
        The full feature matrix.
    y : Union[pd.Series, np.ndarray]
        The full target vector.
    pipeline_mode : str, optional
        The feature engineering pipeline mode ('full' or 'selected'). Default is 'full'.
    selected_features : Optional[List[str]], optional
        Features for the 'selected' pipeline mode. Default is None.
    model_type : str, optional
        The type of model to tune ('lgbm', 'xgb', 'cat', 'logreg'). Default is 'lgbm'.
    n_trials : int, optional
        The number of Optuna optimization trials. Default is 40.
    cv_splits : int, optional
        The number of cross-validation splits for evaluation within Optuna. Default is 3.
    subsample_frac : float, optional
        The fraction of data to use for tuning. If 1.0, uses all data. Default is 0.20.
    random_state : int, optional
        The random seed for reproducibility. Default is 42.
    n_jobs : int, optional
        Number of parallel jobs for cross-validation. Default is -1 (all available cores).
    model_name : Optional[str], optional
        A name to store the result in the ``results_store``. Default is None.
    results_store : Optional[Dict[str, float]], optional
        A dictionary to store the best score under ``model_name``. Default is None.
    pipeline_selector : Optional[Callable[..., Pipeline]], optional
        A function to build the pipeline, overriding ``make_pipeline_for``. Default is None.

    Returns
    -------
    Dict[str, Any]
        A dictionary containing the best CV score, best parameters, the fitted
        best pipeline, the Optuna study object, and configuration details.

    Raises
    ------
    ValueError
        If ``model_type`` is not one of the allowed values.
    """
    if pipeline_selector is None:
        pipe_selector_func = make_pipeline_for
    else:
        pipe_selector_func = pipeline_selector

    if subsample_frac < 1.0:
        X_small, y_small = stratified_subsample(
            X, y, frac=subsample_frac, random_state=random_state
        )
    else:
        X_small, y_small = X, y

    y_small_ser = pd.Series(y_small)
    n_pos = int((y_small_ser == 1).sum())
    n_neg = int((y_small_ser == 0).sum())
    base_pos_weight = n_neg / max(n_pos, 1)

    def objective(trial: optuna.Trial) -> float:
        clf: BaseEstimator

        if model_type == "lgbm":
            extra = {"verbosity": -1}
            weight_mode = trial.suggest_categorical(
                "weight_mode", ["none", "spw", "is_unbalance"]
            )

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
            }
            clf = LGBMClassifier(
                objective="binary",
                random_state=random_state,
                n_jobs=n_jobs,
                **params,
                **extra,
            )

        elif model_type == "xgb":
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
            }
            clf = XGBClassifier(
                objective="binary:logistic",
                random_state=random_state,
                n_jobs=n_jobs,
                **params,
            )

        elif model_type == "cat":
            params = {
                "depth": trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
            }
            clf = CatBoostClassifier(random_seed=random_state, verbose=0, **params)

        elif model_type == "logreg":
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

        pipe: Pipeline = pipe_selector_func(
            model=clf,
            mode=pipeline_mode,
            selected_features=selected_features,
        )

        cv = StratifiedKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )
        scores: np.ndarray = cross_val_score(
            pipe, X_small, y_small, cv=cv, scoring="roc_auc", n_jobs=n_jobs
        )
        return float(scores.mean())

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params: Dict[str, Any] = study.best_params.copy()
    clf_best: BaseEstimator

    if model_type == "lgbm":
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
        clf_best = XGBClassifier(
            objective="binary:logistic",
            random_state=random_state,
            n_jobs=n_jobs,
            **best_params,
        )
    elif model_type == "cat":
        clf_best = CatBoostClassifier(
            random_seed=random_state, verbose=0, **best_params
        )
    else:
        clf_best = LogisticRegression(
            random_state=random_state, max_iter=2000, **best_params
        )

    best_pipe: Pipeline = pipe_selector_func(
        model=clf_best, mode=pipeline_mode, selected_features=selected_features
    )
    best_pipe.fit(X_small, y_small)

    out: Dict[str, Any] = {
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


def plot_tuned_model_scores(
    results_dict: Dict[str, float],
    title: str = "Tuned models (CV ROC-AUC)",
    annotate: bool = True,
) -> None:
    """
    Generates a vertical bar chart of the best CV ROC-AUC scores from tuning results.

    Parameters
    ----------
    results_dict : Dict[str, float]
        A dictionary where keys are model names and values are their best
        cross-validation ROC-AUC scores.
    title : str, optional
        The title of the plot. Default is "Tuned models (CV ROC-AUC)".
    annotate : bool, optional
        If True, annotates the bars with their scores. Default is True.
    """
    if not results_dict:
        print("No results to plot.")
        return

    items = sorted(results_dict.items(), key=lambda kv: kv[1], reverse=True)
    labels: List[str] = [k for k, _ in items]
    scores: np.ndarray = np.array([v for _, v in items], dtype=float)

    x: np.ndarray = np.arange(len(scores))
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


def plot_auc_cv_results(
    results_df: pd.DataFrame, title: str = "Model comparison (ROC-AUC)"
) -> None:
    """
    Plots a comparison of models showing Training AUC, Mean CV AUC, and CV AUC Standard Deviation.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame containing model evaluation results. Must have columns:
        ['model', 'train_auc', 'cv_auc_mean', 'cv_auc_std'].
    title : str, optional
        The title of the plot. Default is "Model comparison (ROC-AUC)".
    """
    df = (
        results_df.copy()
        .sort_values("cv_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    models: List[str] = df["model"].tolist()
    x: np.ndarray = np.arange(len(models))

    cv_mean: np.ndarray = df["cv_auc_mean"].values
    cv_std: np.ndarray = df["cv_auc_std"].values
    train: np.ndarray = df["train_auc"].values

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
    plt.ylim(0.5, 1.0)
    plt.ylabel("ROC-AUC")
    plt.title(title)
    plt.legend(frameon=False)
    plt.grid(axis="y", linestyle="--", alpha=0.2)
    plt.tight_layout()
    plt.show()


def best_threshold_cv(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    cv_splits: int = 5,
    grid: int = 201,
    random_state: int = 42,
) -> Tuple[float, float]:
    """
    Finds the optimal classification probability threshold that maximizes the F1 score
    using Stratified K-Fold cross-validation.

    Parameters
    ----------
    model : BaseEstimator
        A fitted model/pipeline that has a ``predict_proba`` method.
    X : pd.DataFrame
        The feature matrix.
    y : Union[pd.Series, np.ndarray]
        The target vector.
    cv_splits : int, optional
        The number of cross-validation splits. Default is 5.
    grid : int, optional
        The number of threshold values (0 to 1) to check. Default is 201.
    random_state : int, optional
        The random seed for the cross-validation splitter. Default is 42.

    Returns
    -------
    Tuple[float, float]
        The optimal threshold and the corresponding cross-validated F1 score.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    thresholds: np.ndarray = np.linspace(0, 1, grid)
    scores: np.ndarray = np.zeros_like(thresholds, dtype=float)

    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_tr, y_tr)
        p: np.ndarray = model.predict_proba(X_val)[:, 1]

        for i, t in enumerate(thresholds):
            y_pred: np.ndarray = (p >= t).astype(int)
            scores[i] += f1_score(y_val, y_pred)

    scores /= cv_splits
    best_i: int = scores.argmax()
    return float(thresholds[best_i]), float(scores[best_i])
