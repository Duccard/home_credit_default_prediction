import os
import joblib
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Union
from fastapi import FastAPI
from pydantic import BaseModel

# -------- Config (env-overridable) --------
MODEL_PATH = os.getenv("MODEL_PATH", "models/final_ensemble_softvote_pipeline")
THRESHOLD = float(os.getenv("THRESHOLD", "0.15"))
POS_LABEL_ENV = os.getenv("POS_LABEL", None)  # e.g., "1" or "bad"

# -------- Load model once --------
model = joblib.load(MODEL_PATH)


# -------- Helper functions --------
def _feature_order(m) -> Optional[List[str]]:
    """
    Try to recover the original training feature order to align incoming rows.
    Works for sklearn estimators/pipelines that store feature_names_in_.
    """
    if hasattr(m, "feature_names_in_"):
        return list(m.feature_names_in_)
    if hasattr(m, "named_steps"):  # sklearn Pipeline
        last = list(m.named_steps.values())[-1]
        if hasattr(last, "feature_names_in_"):
            return list(last.feature_names_in_)
    return None


FEAT_ORDER = _feature_order(model)


def _ensure_df(records: Union[Dict[str, Any], List[Dict[str, Any]]]) -> pd.DataFrame:
    """
    Accept a dict (single row) or list of dicts (batch) and return a DataFrame.
    Reindex to the training feature order if known (adds missing as NaN, drops extras).
    """
    df = pd.DataFrame([records]) if isinstance(records, dict) else pd.DataFrame(records)
    if FEAT_ORDER is not None:
        df = df.reindex(columns=FEAT_ORDER, fill_value=np.nan)
    return df


def _positive_proba(m, X: pd.DataFrame) -> np.ndarray:
    """
    Return probability of the positive class P(y==positive).
    Positive class is chosen by (in order):
      1) POS_LABEL env (exact or string match to classes_)
      2) class '1' if present
      3) last column of predict_proba
    """
    proba = m.predict_proba(X)

    # Find classes_ on model or final pipeline step
    classes = getattr(m, "classes_", None)
    if classes is None and hasattr(m, "named_steps"):
        last = list(m.named_steps.values())[-1]
        classes = getattr(last, "classes_", None)

    if classes is None:
        return proba[:, -1]

    if POS_LABEL_ENV is not None:
        # exact match first, then string match
        try:
            idx = int(np.where(classes == POS_LABEL_ENV)[0][0])
        except Exception:
            idx = int(np.where(classes.astype(str) == str(POS_LABEL_ENV))[0][0])
        return proba[:, idx]

    # default heuristic: prefer class "1" if present
    try:
        idx = int(np.where(classes.astype(str) == "1")[0][0])
        return proba[:, idx]
    except Exception:
        return proba[:, -1]


def _decide(p: np.ndarray, thr: float) -> np.ndarray:
    """Convert probabilities to hard decisions using the threshold."""
    return (p >= thr).astype(int)


# -------- API Schemas --------
class PredictRequest(BaseModel):
    records: Union[Dict[str, Any], List[Dict[str, Any]]]
    threshold: Optional[float] = None  # per-request override (optional)


class PredictResponse(BaseModel):
    threshold: float
    n: int
    predictions: List[Dict[str, Any]]  # each: {"proba": float, "decision": int}


# -------- FastAPI App & Endpoints --------
app = FastAPI(title="Model API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    model_name = type(model).__name__
    return {
        "model_path": MODEL_PATH,
        "model_type": model_name,
        "default_threshold": THRESHOLD,
        "has_feature_order": FEAT_ORDER is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    thr = float(req.threshold) if req.threshold is not None else THRESHOLD
    X = _ensure_df(req.records)
    p = _positive_proba(model, X)
    y = _decide(p, thr)
    out = [{"proba": float(pi), "decision": int(yi)} for pi, yi in zip(p, y)]
    return PredictResponse(threshold=thr, n=len(out), predictions=out)
