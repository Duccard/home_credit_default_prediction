import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# --------- Cleaner (same behavior as your full one, trimmed for brevity) ---------
class FullPipelineCleaner(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        drop_days_raw=True,
        make_missing_flags=True,
        min_missing_rate=0.0,
        clip_lower_q=0.01,
        clip_upper_q=0.995,
    ):
        self.drop_days_raw = drop_days_raw
        self.make_missing_flags = make_missing_flags
        self.min_missing_rate = float(min_missing_rate)
        self.clip_lower_q = clip_lower_q
        self.clip_upper_q = clip_upper_q
        self._fitted_day_cols_ = []
        self._flag_cols_ = []
        self._clip_bounds_ = {}
        self._columns_after_fit_ = None

    @staticmethod
    def _standardize_target(df):
        return (
            df.rename(columns={"APP_TARGET": "TARGET"})
            if "APP_TARGET" in df and "TARGET" not in df
            else df
        )

    @staticmethod
    def _transform_days_to_years(df, drop_raw):
        day_cols = [c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")]
        if not day_cols:
            return df
        df = df.copy()
        df[day_cols] = df[day_cols].replace(365243, np.nan)
        years = (-(df[day_cols] / 365)).round(1).add_suffix("_YEARS")
        df = pd.concat([df, years], axis=1)
        if drop_raw:
            df.drop(columns=day_cols, inplace=True, errors="ignore")
        return df

    @staticmethod
    def _is_money_like(c):
        return any(
            k in c for k in ("AMT", "BALANCE", "PAYMENT", "RECEIVABLE", "CREDIT_LIMIT")
        )

    def _ensure_years_placeholders(self, df):
        for d in self._fitted_day_cols_:
            y = f"{d}_YEARS"
            if y not in df.columns:
                df[y] = np.nan
        return df

    def _add_missing_flags(self, df):
        if not self._flag_cols_:
            return df
        df = df.copy()
        for c in self._flag_cols_:
            if c in df.columns and f"{c}_isna" not in df.columns:
                df[f"{c}_isna"] = df[c].isna().astype("int8")
        return df

    def fit(self, X, y=None):
        df = self._standardize_target(X.copy())
        self._fitted_day_cols_ = [
            c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")
        ]
        df = self._transform_days_to_years(df, self.drop_days_raw)

        if self.make_missing_flags:
            miss = df.isna().mean()
            self._flag_cols_ = [c for c, r in miss.items() if r > self.min_missing_rate]
            df = self._add_missing_flags(df)

        self._clip_bounds_.clear()
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) and self._is_money_like(c):
                s = df[c]
                lo = (
                    s.quantile(self.clip_lower_q)
                    if self.clip_lower_q is not None
                    else None
                )
                hi = (
                    s.quantile(self.clip_upper_q)
                    if self.clip_upper_q is not None
                    else None
                )
                self._clip_bounds_[c] = (lo, hi)

        self._columns_after_fit_ = df.columns.tolist()
        return self

    def transform(self, X):
        df = self._standardize_target(X.copy())
        df = self._transform_days_to_years(df, self.drop_days_raw)
        df = self._ensure_years_placeholders(df)
        df = self._add_missing_flags(df)

        cols = list(dict.fromkeys(self._columns_after_fit_))
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        df = df.reindex(columns=cols)

        for c, (lo, hi) in self._clip_bounds_.items():
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].clip(lower=lo, upper=hi)
        return df


# --------- Encoder (median+scale for numeric, OHE for cats) ---------
def make_encoder():
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)
    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )  # sklearn >=1.2
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)  # older sklearn
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_sel,
            ),
            ("cat", ohe, cat_sel),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# --------- Post-encoder selector (keeps only chosen feature names) ---------
class PostEncoderSelector(BaseEstimator, TransformerMixin):
    """
    Selects by encoded feature names. Works right after ColumnTransformer.
    """

    def __init__(self, encoder_step_name="enc", keep_features=None):
        self.encoder_step_name = encoder_step_name
        self.keep_features = list(keep_features) if keep_features is not None else None
        self._keep_idx_ = None
        self.feature_names_in_ = None

    def fit(self, X, y=None, **fit_params):
        # Get encoder from pipeline via fit_params if provided, else expect attribute set
        enc = fit_params.get("encoder_")
        if enc is None:
            # When inside a Pipeline, we can grab it from self.pipeline during set_params,
            # but easiest is to require passing it via fit params from the pipeline factory.
            raise RuntimeError(
                "Pass the fitted encoder via fit(..., encoder_=encoder)."
            )
        self.feature_names_in_ = enc.get_feature_names_out()
        if self.keep_features is None:
            # If nothing passed, keep everything
            self._keep_idx_ = np.arange(len(self.feature_names_in_))
        else:
            name_to_idx = {n: i for i, n in enumerate(self.feature_names_in_)}
            self._keep_idx_ = np.array(
                [name_to_idx[n] for n in self.keep_features if n in name_to_idx],
                dtype=int,
            )
        return self

    def transform(self, X):
        X = np.asarray(X)
        return X[:, self._keep_idx_]


# --------- Factory to build the Selected-Features pipeline ---------
def selected_features_pipeline(model, top_features):
    """
    top_features: list of encoded feature names to keep (e.g. from your imp_df.head(50))
    """
    cleaner = FullPipelineCleaner(
        drop_days_raw=True,
        make_missing_flags=True,
        min_missing_rate=0.0,
        clip_lower_q=0.01,
        clip_upper_q=0.995,
    )
    enc = make_encoder()
    selector = PostEncoderSelector(keep_features=top_features)

    # We need to pass the fitted encoder to the selector during fit; use a small wrapper
    class EncoderWithSelector(Pipeline):
        def fit(self, X, y=None, **fit_params):
            # Step 1: fit cleaner + encoder
            Xt = self.named_steps["clean"].fit_transform(X, y)
            enc = self.named_steps["enc"].fit(Xt, y)
            Z = enc.transform(Xt)
            # Step 2: fit selector with encoder reference
            self.named_steps["sel"].fit(Z, y, encoder_=enc)
            return self

        def transform(self, X):
            Xt = self.named_steps["clean"].transform(X)
            enc = self.named_steps["enc"]
            Z = enc.transform(Xt)
            Zs = self.named_steps["sel"].transform(Z)
            return Zs

    return EncoderWithSelector(
        steps=[
            ("clean", cleaner),
            ("enc", enc),
            ("sel", selector),
            ("model", model),
        ]
    )
