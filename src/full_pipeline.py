# =========================
# FULL, RUNNABLE PIPELINE
# =========================
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -------- Minimal, clone-safe cleaner (no constructor param mutation) --------
class FullPipelineCleaner(BaseEstimator, TransformerMixin):
    """
    Lightweight, clone-safe preprocessing to avoid leakage & schema drift:
      - Standardize target name if present (APP_TARGET -> TARGET)
      - DAYS_* -> *_YEARS (365243 -> NaN), optionally drop raw DAYS_*
      - Optional missing-value flags (for cols that have NaNs in train)
      - Clip "money-like" extremes by train quantiles
      - Freeze column order to keep train/val in sync
    """

    def __init__(
        self,
        drop_days_raw: bool = True,
        make_missing_flags: bool = True,
        min_missing_rate: float = 0.0,
        clip_lower_q: float | None = 0.01,
        clip_upper_q: float | None = 0.995,
    ):
        self.drop_days_raw = drop_days_raw
        self.make_missing_flags = make_missing_flags
        self.min_missing_rate = float(min_missing_rate)
        self.clip_lower_q = clip_lower_q
        self.clip_upper_q = clip_upper_q

        # learned state
        self._fitted_day_cols_ = []
        self._flag_cols_ = []
        self._clip_bounds_ = {}
        self._columns_after_fit_ = None

    # ---- helpers ----
    @staticmethod
    def _standardize_target(df: pd.DataFrame) -> pd.DataFrame:
        if "APP_TARGET" in df.columns and "TARGET" not in df.columns:
            df = df.rename(columns={"APP_TARGET": "TARGET"})
        return df

    @staticmethod
    def _transform_days_to_years(df: pd.DataFrame, drop_raw: bool) -> pd.DataFrame:
        day_cols = [c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")]
        if not day_cols:
            return df
        df = df.copy()
        df[day_cols] = df[day_cols].replace(365243, np.nan)
        years = (-(df[day_cols] / 365)).round(1).add_suffix("_YEARS")
        df = pd.concat([df, years], axis=1)
        if drop_raw:
            df = df.drop(columns=day_cols, errors="ignore")
        return df

    @staticmethod
    def _is_money_like(colname: str) -> bool:
        return any(
            k in colname
            for k in ("AMT", "BALANCE", "PAYMENT", "RECEIVABLE", "CREDIT_LIMIT")
        )

    def _ensure_years_placeholders(self, df: pd.DataFrame) -> pd.DataFrame:
        for dcol in self._fitted_day_cols_:
            ycol = f"{dcol}_YEARS"
            if ycol not in df.columns:
                df[ycol] = np.nan
        return df

    def _add_missing_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._flag_cols_:
            return df
        df = df.copy()
        new_cols = {}
        for c in self._flag_cols_:
            if c in df.columns and (c + "_isna") not in df.columns:
                new_cols[c + "_isna"] = df[c].isna().astype("int8")
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df

    # ---- fit / transform ----
    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        df = self._standardize_target(df)

        # remember raw DAYS_* seen at fit
        self._fitted_day_cols_ = [
            c for c in df.columns if ("DAYS" in c and not c.endswith("_YEARS"))
        ]

        # deterministic transforms to define schema
        df = self._transform_days_to_years(df, drop_raw=self.drop_days_raw)

        # decide which columns get missing flags
        if self.make_missing_flags:
            miss_rate = df.isna().mean()
            self._flag_cols_ = [
                c for c, r in miss_rate.items() if r > self.min_missing_rate
            ]
            df = self._add_missing_flags(df)

        # learn clipping bounds on money-like numeric columns
        self._clip_bounds_.clear()
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) and self._is_money_like(c):
                s = df[c]
                lower = (
                    s.quantile(self.clip_lower_q)
                    if self.clip_lower_q is not None
                    else None
                )
                upper = (
                    s.quantile(self.clip_upper_q)
                    if self.clip_upper_q is not None
                    else None
                )
                self._clip_bounds_[c] = (lower, upper)

        # freeze schema
        self._columns_after_fit_ = df.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = self._standardize_target(df)
        df = self._transform_days_to_years(df, drop_raw=self.drop_days_raw)
        df = self._ensure_years_placeholders(df)

        # add same missing flags as train
        df = self._add_missing_flags(df)

        # align columns (add missing, drop extras, keep order)
        cols = list(dict.fromkeys(self._columns_after_fit_))
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        df = df.reindex(columns=cols)

        # apply clipping
        for c, (lo, hi) in self._clip_bounds_.items():
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].clip(lower=lo, upper=hi)
        return df


# -------- encoder (num median+scale; cat one-hot) --------
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import numpy as np
import sklearn


def make_encoder():
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    # Version-safe OHE
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)  # >=1.2
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)  # <1.2

    return ColumnTransformer(
        transformers=[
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


print("scikit-learn version:", sklearn.__version__)


# -------- factory to assemble everything with any sklearn model --------
def full_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "clean",
                FullPipelineCleaner(
                    drop_days_raw=True,
                    make_missing_flags=True,
                    min_missing_rate=0.0,
                    clip_lower_q=0.01,
                    clip_upper_q=0.995,
                ),
            ),
            ("enc", make_encoder()),
            ("model", model),
        ]
    )
