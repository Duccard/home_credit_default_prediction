from __future__ import annotations
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.base import BaseEstimator
from typing import List, Tuple, Dict, Any, Union, Iterable, Callable
import joblib, json


def _normalize_weights(w: Union[Tuple[float, ...], np.ndarray]) -> np.ndarray:
    """
    Normalizes a tuple or array of weights so they sum to 1.0.
    If the sum is non-positive, returns equal weights.

    Parameters
    ----------
    w : Union[Tuple[float, ...], np.ndarray]
        The input weights.

    Returns
    -------
    np.ndarray
        Normalized weights (sum to 1.0).
    """
    w = np.asarray(w, dtype=float)
    s = w.sum()
    if s <= 0:
        return np.ones_like(w) / len(w)
    return w / s


def eval_voter_cv(
    estimators: List[Tuple[str, BaseEstimator]],
    weights: Union[Tuple[float, ...], np.ndarray],
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    *,
    cv_splits: int = 5,
    n_jobs: int = -1,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> Tuple[float, float]:
    """
    Evaluates a soft VotingClassifier using Stratified K-Fold cross-validation.

    Parameters
    ----------
    estimators : List[Tuple[str, BaseEstimator]]
        List of (name, estimator) tuples for the base models.
    weights : Union[Tuple[float, ...], np.ndarray]
        The weights assigned to each estimator. Will be normalized.
    X : pd.DataFrame
        The feature matrix.
    y : Union[pd.Series, np.ndarray]
        The target vector.
    cv_splits : int, optional
        The number of splits for Stratified K-Fold cross-validation. Default is 5.
    n_jobs : int, optional
        The number of jobs to run in parallel for cross_val_score. Default is -1.
    scoring : str, optional
        The scoring metric to use. Default is "roc_auc".
    random_state : int, optional
        The random seed for StratifiedKFold. Default is 42.

    Returns
    -------
    Tuple[float, float]
        The mean and standard deviation of the cross-validation scores.
    """
    voter = VotingClassifier(
        estimators=estimators, voting="soft", weights=_normalize_weights(weights)
    )
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scores: np.ndarray = cross_val_score(
        voter, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs
    )
    return float(scores.mean()), float(scores.std())


def search_voting_weights(
    estimators: List[Tuple[str, BaseEstimator]],
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    *,
    weight_grid: Iterable[Tuple[float, ...]],
    cv_splits: int = 5,
    n_jobs: int = -1,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Searches a grid of weight combinations to find the optimal weights for a
    soft VotingClassifier based on cross-validation performance.

    Parameters
    ----------
    estimators : List[Tuple[str, BaseEstimator]]
        List of (name, estimator) tuples for the base models.
    X : pd.DataFrame
        The feature matrix.
    y : Union[pd.Series, np.ndarray]
        The target vector.
    weight_grid : Iterable[Tuple[float, ...]]
        Iterable of weight tuples to test, e.g., [(0.6,0.2,0.2), (0.5,0.3,0.2), ...].
    cv_splits : int, optional
        The number of splits for Stratified K-Fold cross-validation. Default is 5.
    n_jobs : int, optional
        The number of jobs to run in parallel for cross_val_score. Default is -1.
    scoring : str, optional
        The scoring metric to use. Default is "roc_auc".
    random_state : int, optional
        The random seed for StratifiedKFold. Default is 42.

    Returns
    -------
    Dict[str, Any]
        A dictionary containing the best normalized weights, mean CV score,
        std CV score, and the fitted VotingClassifier model.
    """
    best: Dict[str, Any] = {"weights": None, "cv_mean": -np.inf, "cv_std": None}
    for w in weight_grid:
        cv_mean, cv_std = eval_voter_cv(
            estimators,
            w,
            X,
            y,
            cv_splits=cv_splits,
            n_jobs=n_jobs,
            scoring=scoring,
            random_state=random_state,
        )
        if cv_mean > best["cv_mean"]:
            best.update(
                {"weights": _normalize_weights(w), "cv_mean": cv_mean, "cv_std": cv_std}
            )

    voter = VotingClassifier(
        estimators=estimators, voting="soft", weights=best["weights"]
    )
    voter.fit(X, y)
    best["model"] = voter
    return best


def save_ensemble(
    ensemble: VotingClassifier,
    meta: Dict[str, Any],
    save_dir: str = "../models",
    filename_prefix: str = "ensemble_softvote",
) -> None:
    """
    Saves a fitted VotingClassifier and its metadata to disk using joblib and json.

    Parameters
    ----------
    ensemble : VotingClassifier
        The fitted VotingClassifier model to save.
    meta : Dict[str, Any]
        Metadata dictionary to save alongside the model (e.g., best weights, scores).
    save_dir : str, optional
        The directory path where the files will be saved. Default is "../models".
    filename_prefix : str, optional
        The prefix for the saved files. Default is "ensemble_softvote".
    """
    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)

    model_path = save_dir_path / f"{filename_prefix}.pkl"
    joblib.dump(ensemble, model_path)

    meta_path = save_dir_path / f"{filename_prefix}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved to {save_dir_path.resolve()}")
