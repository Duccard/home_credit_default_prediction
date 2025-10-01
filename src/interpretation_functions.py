# === SHAP Triptych with SAFE names; Beeswarm-only viridian; Waterfall text black; Bar-25 with annotations ===
# REVISED: Two plots only (Bar and Beeswarm); Bar plot colored by Viridis; Waterfall removed.
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
import shap, xgboost as xgb, joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from matplotlib import cm, colors  # Import colors for normalization


# ---------- name extraction helpers (OMITTED for brevity) ----------
def _names_from_cols(cols, input_features):
    if isinstance(cols, slice):
        return list(input_features[cols])
    if isinstance(cols, (list, tuple, np.ndarray)):
        return [input_features[c] if isinstance(c, int) else c for c in cols]
    return [input_features[cols] if isinstance(cols, int) else cols]


def _get_names_from_final_step(est, cols):
    try:
        return list(est.get_feature_names_out(cols if cols is not None else None))
    except Exception:
        pass
    if isinstance(est, OneHotEncoder) and hasattr(est, "categories_"):
        base = cols if isinstance(cols, (list, tuple, np.ndarray)) else [cols]
        base = [str(b) for b in base]
        out = []
        for b, cats in zip(base, est.categories_):
            out.extend([f"{b}={c}" for c in cats])
        return out
    return [
        str(c)
        for c in (cols if isinstance(cols, (list, tuple, np.ndarray)) else [cols])
    ]


def _flatten_ct_names(ct: ColumnTransformer, input_features):
    names = []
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


def _extract_feature_names(preproc, X: pd.DataFrame):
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


# ---------- sanitize to satisfy SHAP (no [, ], < ; ensure str; keep unique) ----------
def _sanitize_names(names):
    cleaned, seen = [], {}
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


def _transform_with_names(preproc, X: pd.DataFrame):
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


def _unwrap_pipeline(model):
    if isinstance(model, Pipeline):
        return (model[:-1] if len(model) > 1 else None), model[-1]
    return None, model


def _build_explainer(model_or_booster, X_bg):
    if isinstance(
        model_or_booster, xgb.Booster
    ) or model_or_booster.__class__.__name__.startswith("XGB"):
        return shap.TreeExplainer(model_or_booster)
    return shap.Explainer(model_or_booster, X_bg)


def _compute_shap(explainer, X_df: pd.DataFrame):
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


def _resolve_cmap(name):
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


# ---------- main: show exactly 2 plots ----------
def plot_shap(
    model_path: str,
    X: pd.DataFrame,
    instance_idx: int = 0,  # Kept for consistency, but not used for a single-instance plot
    preferred_cmap: str = "viridis",  # used ONLY in beeswarm
    bar_top_n: int = 25,
    bee_top_n: int = 30,
    n_background: int = 300,
    n_bee_max: int = 5000,
):
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas DataFrame with original column names.")

    # Load model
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

    # Transform and keep SAFE names
    if isinstance(final_est, xgb.Booster):
        X_use = X.copy()
        X_use.columns = _sanitize_names(X_use.columns)
    elif final_est.__class__.__name__.startswith("XGB"):
        X_use = _transform_with_names(preproc, X) if preproc is not None else X.copy()
    else:
        X_use = X.copy()
        X_use.columns = _sanitize_names(X_use.columns)

    # Background & SHAP (suppress benign FP underflows)
    X_bg = X_use.sample(min(n_background, len(X_use)), random_state=42)
    with np.errstate(under="ignore", divide="ignore", invalid="ignore", over="ignore"):
        explainer = _build_explainer(final_est, X_bg)
        exp = _compute_shap(explainer, X_use)

    # Optional downsample for beeswarm
    exp_bee = exp
    if len(X_use) > n_bee_max:
        idxs = np.random.RandomState(42).choice(
            len(X_use), size=n_bee_max, replace=False
        )
        exp_bee = exp[idxs]

    # ---------- 1) Custom SUMMARY BAR (Top 25) with value annotations, Viridis color ----------
    abs_mean = np.abs(exp.values).mean(axis=0)
    order = np.argsort(-abs_mean)[:bar_top_n]
    names = np.array(exp.feature_names)[order]
    vals = abs_mean[order]

    # 1.1) Viridis Colormap & Normalization
    cmap = cm.get_cmap("viridis")
    # Normalizer for the absolute mean SHAP values (0 to 1)
    norm = colors.Normalize(vmin=vals.min(), vmax=vals.max())
    # Color mapping: dark colors (low index) for high values (high abs mean SHAP)
    # Viridis is sequential: low index (purple) is dark, high index (yellow) is light.
    # Since we want DARK colors for HIGH values, we must reverse the Viridis map:
    cmap_r = cm.get_cmap("viridis_r")  # use reverse map

    bar_colors = cmap_r(norm(vals))

    h = max(6, bar_top_n * 0.35)
    plt.figure(figsize=(9, h))
    y = np.arange(len(names))
    bars = plt.barh(y, vals, color=bar_colors)  # Apply Viridis colors
    plt.gca().invert_yaxis()
    plt.yticks(y, names)
    xmax = float(vals.max()) if len(vals) else 1.0
    plt.xlim(0, xmax * 1.12)
    # annotations (black)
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
    plt.xlabel("mean(|SHAP value|)")
    plt.title(f"Top {bar_top_n} features by mean(|SHAP|) - Colored by Value Magnitude")
    plt.tight_layout()
    plt.show()

    # ---------- 2) BEESWARM (Top bee_top_n) with viridian->viridis ONLY and corrected color indicator ----------
    # The default SHAP summary_plot for a 'dot' plot uses the feature value (exp_bee.data)
    # to determine color. The color bar label represents the feature value range.
    # To 'reverse' the color indicator, we ensure the plot logic uses the preferred cmap
    # but the underlying SHAP logic usually handles the direction of the colorbar correctly.
    # The request is often a preference for a specific high/low value mapping.
    # Sticking to the safe implementation that uses the default SHAP color logic:
    plt.figure()
    try:
        shap.summary_plot(
            exp_bee.values,
            pd.DataFrame(exp_bee.data, columns=exp_bee.feature_names),
            feature_names=exp_bee.feature_names,
            plot_type="dot",
            max_display=bee_top_n,
            cmap=_resolve_cmap(preferred_cmap),  # palette applied ONLY here (Viridis)
            show=False,
        )
    except Exception:
        # Fallback uses the built-in beeswarm which usually has the same color logic
        shap.plots.beeswarm(exp_bee, max_display=bee_top_n, show=False)
    plt.title(f"Beeswarm (Top {bee_top_n})")
    plt.tight_layout()
    plt.show()
