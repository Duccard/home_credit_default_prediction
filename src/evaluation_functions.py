# =========================
# Soft-vote Ensemble Evaluation Toolkit (no threshold tuning)
# =========================
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import warnings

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
from matplotlib import colormaps as mcm  # modern, avoids deprecation

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")


# ---------- I/O ----------
def load_ensemble(model_path: str | Path):
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model not found: {p.resolve()}")
    return joblib.load(p)


# ---------- helpers ----------
def _get_proba(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        s = estimator.decision_function(X)
        return pd.Series(s).rank(pct=True).values
    return estimator.predict(X).astype(float)


# ---------- core evaluation (threshold fixed at 0.5) ----------
def evaluate_on_validation(model, X_val, y_val, threshold=0.5):
    """
    Returns (metrics dict, confusion_matrix) using a FIXED threshold.
    No tuning on the evaluation set to avoid leakage.
    """
    p = _get_proba(model, X_val)

    y_pred = (p >= float(threshold)).astype(int)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])

    metrics = {
        "roc_auc": float(roc_auc_score(y_val, p)),
        "pr_auc": float(average_precision_score(y_val, p)),
        "brier": float(brier_score_loss(y_val, p)),
        "threshold": float(threshold),
        "report": classification_report(
            y_val, y_pred, target_names=["Neg", "Pos"], zero_division=0
        ),
    }
    return metrics, cm, p


# ---------- plotting ----------
def plot_confusion_matrix(
    cm, labels=("Neg", "Pos"), title="Confusion Matrix", annotate=True
):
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


def plot_roc_pr_curves(y_true, p_hat):
    fpr, tpr, _ = roc_curve(y_true, p_hat)
    prec, rec, _ = precision_recall_curve(y_true, p_hat)
    roc_auc = roc_auc_score(y_true, p_hat)
    pr_auc = average_precision_score(y_true, p_hat)

    fig = plt.figure(figsize=(10, 4))
    cmap = mcm.get_cmap("viridis")
    # ROC
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", color=cmap(0.75))
    ax1.plot([0, 1], [0, 1], "--", color=cmap(0.2))
    ax1.set_title("ROC Curve", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.2)
    # PR
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(rec, prec, label=f"AP = {pr_auc:.3f}", color=cmap(0.5))
    ax2.set_title("Precision–Recall Curve", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.2)
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_calibration(y_true, p_hat, n_bins=10):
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


# ---------- one-call convenience (fixed threshold) ----------
def evaluate_and_plot_softvote(model_path, X_val, y_val, threshold=0.5):
    """
    Loads soft-vote ensemble and evaluates at a FIXED threshold (default 0.5).
    No threshold tuning on the validation set.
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
