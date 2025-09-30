# =========================
# Soft-vote weight search + save
# =========================
from __future__ import annotations
from pathlib import Path
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import joblib, json


def _normalize_weights(w: tuple[float, ...]) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    s = w.sum()
    if s <= 0:
        # fallback: uniform
        return np.ones_like(w) / len(w)
    return w / s


def eval_voter_cv(
    estimators,
    weights,
    X,
    y,
    *,
    cv_splits=5,
    n_jobs=-1,
    scoring="roc_auc",
    random_state=42,
):
    voter = VotingClassifier(
        estimators=estimators, voting="soft", weights=_normalize_weights(weights)
    )
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(voter, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
    return float(scores.mean()), float(scores.std())


def search_voting_weights(
    estimators,
    X,
    y,
    *,
    weight_grid,
    cv_splits=5,
    n_jobs=-1,
    scoring="roc_auc",
    random_state=42,
):
    """
    weight_grid: iterable of tuples, e.g. [(0.6,0.2,0.2), (0.5,0.3,0.2), ...]
    Returns dict with best weights, cv score, and a fitted VotingClassifier.
    """
    best = {"weights": None, "cv_mean": -np.inf, "cv_std": None}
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

    # fit final model on all provided data
    voter = VotingClassifier(
        estimators=estimators, voting="soft", weights=best["weights"]
    )
    voter.fit(X, y)
    best["model"] = voter
    return best


def save_ensemble(
    ensemble, meta: dict, save_dir="../models", filename_prefix="ensemble_softvote"
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble, save_dir / f"{filename_prefix}.pkl")
    with open(save_dir / f"{filename_prefix}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved to {save_dir.resolve()}")
