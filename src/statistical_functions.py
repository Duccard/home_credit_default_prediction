from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import warnings
from typing import Union, Tuple, Dict, Any
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve

import matplotlib.pyplot as plt
from matplotlib import colormaps as mcm


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def load_ensemble(model_path: Union[str, Path]) -> BaseEstimator:
    """
    Loads a model/ensemble object saved with joblib.

    Parameters
    ----------
    model_path : Union[str, Path]
        The file path to the saved model (e.g., a .pkl file).

    Returns
    -------
    BaseEstimator
        The loaded model or ensemble object.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.
    """
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model not found: {p.resolve()}")
    return joblib.load(p)


def _get_proba(estimator: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """
    Retrieves prediction probabilities (P(y=1)) from an estimator.

    Handles estimators with `predict_proba` and `decision_function`,
    and provides a fallback to raw `predict` scaled to float.

    Parameters
    ----------
    estimator : BaseEstimator
        The trained estimator.
    X : pd.DataFrame
        The feature data.

    Returns
    -------
    np.ndarray
        A 1D array of predicted probabilities (or probability-like scores).
    """
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        s = estimator.decision_function(X)
        return pd.Series(s).rank(pct=True).values
    return estimator.predict(X).astype(float)


def evaluate_on_validation(
    model: BaseEstimator,
    X_val: pd.DataFrame,
    y_val: Union[pd.Series, np.ndarray],
    threshold: float = 0.5,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Evaluates a model's performance on a validation set using a FIXED threshold.

    Parameters
    ----------
    model : BaseEstimator
        The trained model or pipeline.
    X_val : pd.DataFrame
        Validation feature matrix.
    y_val : Union[pd.Series, np.ndarray]
        Validation target vector.
    threshold : float, optional
        The fixed classification threshold to convert probabilities to predictions.
        Default is 0.5.

    Returns
    -------
    Tuple[Dict[str, Any], np.ndarray, np.ndarray]
        A tuple containing:
        1. Metrics dictionary (roc_auc, pr_auc, brier, threshold, report).
        2. Confusion matrix (np.ndarray).
        3. Predicted probabilities (np.ndarray).
    """
    p: np.ndarray = _get_proba(model, X_val)

    y_pred: np.ndarray = (p >= float(threshold)).astype(int)
    cm: np.ndarray = confusion_matrix(y_val, y_pred, labels=[0, 1])

    metrics: Dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_val, p)),
        "pr_auc": float(average_precision_score(y_val, p)),
        "brier": float(brier_score_loss(y_val, p)),
        "threshold": float(threshold),
        "report": classification_report(
            y_val, y_pred, target_names=["Neg", "Pos"], zero_division=0
        ),
    }
    return metrics, cm, p


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Tuple[str, str] = ("Neg", "Pos"),
    title: str = "Confusion Matrix",
    annotate: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plots the confusion matrix.

    Parameters
    ----------
    cm : np.ndarray
        The confusion matrix (2x2).
    labels : Tuple[str, str], optional
        Labels for the classes. Default is ("Neg", "Pos").
    title : str, optional
        The title of the plot. Default is "Confusion Matrix".
    annotate : bool, optional
        If True, displays counts on the matrix cells. Default is True.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects of the plot.
    """
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    cmap = mcm.get_cmap("viridis_r")
    im = ax.imshow(cm, cmap=cmap)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=90, labelpad=10)
    if annotate:
        vmax = cm.max()
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > vmax * 0.5 else "black",
                    fontsize=11,
                )
    plt.tight_layout()
    return fig, ax


def plot_roc_pr_curves(
    y_true: Union[pd.Series, np.ndarray], p_hat: np.ndarray
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """
    Plots the Receiver Operating Characteristic (ROC) curve and the
    Precision-Recall (PR) curve.

    Parameters
    ----------
    y_true : Union[pd.Series, np.ndarray]
        True binary labels.
    p_hat : np.ndarray
        Target scores/probabilities.

    Returns
    -------
    Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]
        The figure object and a tuple of (ROC axes, PR axes).
    """
    fpr, tpr, _ = roc_curve(y_true, p_hat)
    prec, rec, _ = precision_recall_curve(y_true, p_hat)
    roc_auc = roc_auc_score(y_true, p_hat)
    pr_auc = average_precision_score(y_true, p_hat)

    fig = plt.figure(figsize=(10, 4))
    cmap = mcm.get_cmap("viridis")
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", color=cmap(0.75))
    ax1.plot([0, 1], [0, 1], "--", color=cmap(0.2))
    ax1.set_title("ROC Curve", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.2)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(rec, prec, label=f"AP = {pr_auc:.3f}", color=cmap(0.5))
    ax2.set_title("Precision–Recall Curve", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.2)
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_calibration(
    y_true: Union[pd.Series, np.ndarray], p_hat: np.ndarray, n_bins: int = 10
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plots the calibration curve (reliability diagram).

    Parameters
    ----------
    y_true : Union[pd.Series, np.ndarray]
        True binary labels.
    p_hat : np.ndarray
        Target scores/probabilities.
    n_bins : int, optional
        Number of bins (quantiles) to use for grouping predicted probabilities.
        Default is 10.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects of the plot.
    """
    frac_pos, mean_pred = calibration_curve(
        y_true, p_hat, n_bins=n_bins, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    cmap = mcm.get_cmap("viridis")
    ax.plot([0, 1], [0, 1], "--", color=cmap(0.2), label="Perfect")
    ax.plot(mean_pred, frac_pos, "o-", color=cmap(0.8), label="Estimated")
    ax.set_title("Calibration Curve", fontweight="bold")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()
    return fig, ax


def evaluate_and_plot_softvote(
    model_path: Union[str, Path],
    X_val: pd.DataFrame,
    y_val: Union[pd.Series, np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Loads a soft-vote ensemble, evaluates its performance on validation data
    at a fixed threshold, and generates key performance plots.

    Parameters
    ----------
    model_path : Union[str, Path]
        The file path to the saved model (e.g., a .pkl file).
    X_val : pd.DataFrame
        Validation feature matrix.
    y_val : Union[pd.Series, np.ndarray]
        Validation target vector.
    threshold : float, optional
        The fixed classification threshold to use for classification metrics
        (F1, precision, recall, confusion matrix). Default is 0.5.

    Returns
    -------
    Dict[str, Any]
        The dictionary containing the calculated metrics.
    """
    model = load_ensemble(model_path)
    metrics, cm, p = evaluate_on_validation(model, X_val, y_val, threshold)

    print(f"ROC AUC:  {metrics['roc_auc']:.4f}")
    print(f"PR  AUC:  {metrics['pr_auc']:.4f}")
    print(f"Brier:    {metrics['brier']:.4f}")
    print(f"Threshold used: {metrics['threshold']:.2f}\n")

    print("=== Classification report @ fixed threshold ===")
    print(metrics["report"])

    plot_confusion_matrix(
        cm, title=f"Confusion Matrix @ threshold {metrics['threshold']:.2f}"
    )
    plot_roc_pr_curves(y_val, p)
    plot_calibration(y_val, p)

    return metrics
