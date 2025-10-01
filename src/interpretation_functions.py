from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import shap
import xgboost as xgb
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder
from matplotlib import cm, colors
from typing import List, Tuple, Dict, Any, Union, Callable
from sklearn.base import BaseEstimator


def _names_from_cols(
    cols: Union[
        slice, List[Union[str, int]], Tuple[Union[str, int], ...], np.ndarray, int, str
    ],
    input_features: np.ndarray,
) -> List[str]:
    if isinstance(cols, slice):
        return list(input_features[cols])
    if isinstance(cols, (list, tuple, np.ndarray)):
        return [input_features[c] if isinstance(c, int) else str(c) for c in cols]
    return [input_features[cols] if isinstance(cols, int) else str(cols)]


def _get_names_from_final_step(
    est: BaseEstimator, cols: Union[List[str], Tuple[str, ...], None]
) -> List[str]:
    try:
        return list(est.get_feature_names_out(cols if cols is not None else None))
    except Exception:
        pass
    if isinstance(est, OneHotEncoder) and hasattr(est, "categories_"):
        base = cols if isinstance(cols, (list, tuple, np.ndarray)) else [cols]
        base = [str(b) for b in base]
        out: List[str] = []
        for b, cats in zip(base, est.categories_):
            out.extend([f"{b}={c}" for c in cats])
        return out
    return [
        str(c)
        for c in (cols if isinstance(cols, (list, tuple, np.ndarray)) else [cols])
    ]


def _flatten_ct_names(ct: ColumnTransformer, input_features: np.ndarray) -> List[str]:
    names: List[str] = []
    for name, trans, cols in ct.transformers_:
        if trans == "drop":
            continue
        if trans == "passthrough":
            names.extend(_names_from_cols(cols, input_features))
            continue
        last = trans.steps[-1][1] if isinstance(trans, Pipeline) else trans
        trans_names = _get_names_from_final_step(
            last, _names_from_cols(cols, input_features)
        )
        names.extend([f"{name}__{n}" for n in trans_names])
    for name, trans, cols in ct.transformers_:
        if name == "remainder" and trans == "passthrough":
            names.extend(_names_from_cols(cols, input_features))
    return names


def _extract_feature_names(
    preproc: Union[Pipeline, ColumnTransformer, None], X: pd.DataFrame
) -> List[str]:
    if preproc is None:
        return [str(c) for c in X.columns]
    try:
        return list(preproc.get_feature_names_out(X.columns))
    except Exception:
        pass
    if isinstance(preproc, ColumnTransformer):
        return _flatten_ct_names(preproc, np.array(X.columns, dtype=object))
    if isinstance(preproc, Pipeline) and len(preproc.steps) > 0:
        last = preproc.steps[-1][1]
        try:
            return list(last.get_feature_names_out(X.columns))
        except Exception:
            if isinstance(last, ColumnTransformer):
                return _flatten_ct_names(last, np.array(X.columns, dtype=object))
    return [str(c) for c in X.columns]


def _sanitize_names(names: List[Any]) -> List[str]:
    cleaned: List[str] = []
    seen: Dict[str, int] = {}
    for n in names:
        s = (
            str(n)
            .replace("[", "(")
            .replace("]", ")")
            .replace("<", "LT_")
            .replace(">", "GT_")
            .replace("\n", " ")
            .replace("\t", " ")
        )
        s = s.replace("  ", " ").strip()
        if s in seen:
            seen[s] += 1
            s = f"{s}__{seen[s]}"
        else:
            seen[s] = 1
        cleaned.append(s)
    return cleaned


def _transform_with_names(
    preproc: Union[Pipeline, ColumnTransformer], X: pd.DataFrame
) -> pd.DataFrame:
    if preproc is None:
        X_out = X.copy()
        X_out.columns = _sanitize_names(X_out.columns)
        return X_out
    X_enc = preproc.transform(X)
    feat_names = _sanitize_names(_extract_feature_names(preproc, X))
    if not isinstance(X_enc, pd.DataFrame):
        X_enc = pd.DataFrame(X_enc, columns=feat_names, index=X.index)
    else:
        X_enc.columns = feat_names
    return X_enc


def _unwrap_pipeline(
    model: Union[Pipeline, BaseEstimator],
) -> Tuple[Union[Pipeline, None], BaseEstimator]:
    if isinstance(model, Pipeline):
        return (model[:-1] if len(model) > 1 else None), model[-1]
    return None, model


def _build_explainer(
    model_or_booster: BaseEstimator, X_bg: pd.DataFrame
) -> Union[shap.Explainer, shap.TreeExplainer]:
    if isinstance(
        model_or_booster, xgb.Booster
    ) or model_or_booster.__class__.__name__.startswith("XGB"):
        return shap.TreeExplainer(model_or_booster)
    return shap.Explainer(model_or_booster, X_bg)


def _compute_shap(
    explainer: Union[shap.Explainer, shap.TreeExplainer], X_df: pd.DataFrame
) -> shap.Explanation:
    try:
        exp = explainer(X_df)
        if exp.feature_names is None:
            exp.feature_names = list(X_df.columns)
        return exp
    except TypeError:
        sv = explainer.shap_values(X_df)
        base = getattr(explainer, "expected_value", None)
        if isinstance(sv, list):
            sv, base = sv[-1], (
                base[-1] if isinstance(base, (list, np.ndarray)) else base
            )
        return shap.Explanation(
            values=sv,
            base_values=base,
            data=X_df.values,
            feature_names=list(X_df.columns),
        )


def _resolve_cmap(name: str) -> str:
    if not name:
        return "viridis"
    key = name.lower().strip()
    if key in {"viridian", "verdian", "virid", "viridian-green"}:
        return "viridis"
    try:
        cm.get_cmap(key)
        return key
    except Exception:
        return "viridis"


def plot_shap(
    model_path: str,
    X: pd.DataFrame,
    instance_idx: int = 0,
    preferred_cmap: str = "viridis",
    bar_top_n: int = 25,
    bee_top_n: int = 30,
    n_background: int = 300,
    n_bee_max: int = 5000,
):
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas DataFrame with original column names.")

    ext = str(model_path).split(".")[-1].lower()
    if ext in {"pkl", "joblib"}:
        model = joblib.load(model_path)
    elif ext in {"json", "ubj"}:
        booster = xgb.Booster()
        booster.load_model(model_path)
        model = booster
    else:
        raise ValueError(f"Unsupported model file: {model_path}")

    preproc, final_est = _unwrap_pipeline(model)

    if isinstance(final_est, xgb.Booster):
        X_use = X.copy()
        X_use.columns = _sanitize_names(X_use.columns)
    elif final_est.__class__.__name__.startswith("XGB"):
        X_use = _transform_with_names(preproc, X) if preproc is not None else X.copy()
    else:
        X_use = _transform_with_names(preproc, X) if preproc is not None else X.copy()

    X_bg = X_use.sample(min(n_background, len(X_use)), random_state=42)
    with np.errstate(under="ignore", divide="ignore", invalid="ignore", over="ignore"):
        explainer = _build_explainer(final_est, X_bg)
        exp = _compute_shap(explainer, X_use)

    exp_bee = exp
    if len(X_use) > n_bee_max:
        idxs = np.random.RandomState(42).choice(
            len(X_use), size=n_bee_max, replace=False
        )
        exp_bee = exp[idxs]

    abs_mean = np.abs(exp.values).mean(axis=0)
    order = np.argsort(-abs_mean)[:bar_top_n]
    names = np.array(exp.feature_names)[order]
    vals = abs_mean[order]

    cmap_r = cm.get_cmap("viridis_r")
    norm = colors.Normalize(vmin=vals.min(), vmax=vals.max())
    bar_colors = cmap_r(norm(vals))

    h = max(6, bar_top_n * 0.35)
    plt.figure(figsize=(9, h))
    y = np.arange(len(names))
    bars = plt.barh(y, vals, color=bar_colors)
    plt.gca().invert_yaxis()
    plt.yticks(y, names)
    xmax = float(vals.max()) if len(vals) else 1.0
    plt.xlim(0, xmax * 1.12)

    for i, v in enumerate(vals):
        plt.text(
            v + xmax * 0.01,
            i,
            f"{v:.5f}",
            va="center",
            ha="left",
            fontsize=9,
            color="black",
        )
    plt.xlabel("Mean(|SHAP value|)")
    plt.title(f"Top {bar_top_n} Features by Mean(|SHAP|) - Colored by Magnitude")
    plt.tight_layout()
    plt.show()

    plt.figure()
    try:
        shap.summary_plot(
            exp_bee,
            plot_type="dot",
            max_display=bee_top_n,
            cmap=_resolve_cmap(preferred_cmap),
            show=False,
        )
    except Exception:
        shap.plots.beeswarm(exp_bee, max_display=bee_top_n, show=False)
    plt.title(f"Beeswarm (Top {bee_top_n})")
    plt.tight_layout()
    plt.show()
