# =========================
# FULL PIPELINE with Feature Engineering (fragmentation-safe)
# =========================
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -------- Minimal, clone-safe cleaner --------
class FullPipelineCleaner(BaseEstimator, TransformerMixin):
    """
    Clone-safe preprocessing to avoid leakage & schema drift:
      - Standardize target name if present (APP_TARGET -> TARGET)
      - DAYS_* -> *_YEARS (365243 -> NaN), optionally drop raw DAYS_*
      - Optional missing-value flags (for cols that have NaNs in train)
      - Clip 'money-like' extremes by train quantiles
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
        # batch-add flags to avoid fragmentation
        new_cols = {
            f"{c}_isna": df[c].isna().astype("int8")
            for c in self._flag_cols_
            if c in df.columns and f"{c}_isna" not in df.columns
        }
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df

    # ---- fit / transform ----
    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        df = self._standardize_target(df)

        self._fitted_day_cols_ = [
            c for c in df.columns if ("DAYS" in c and not c.endswith("_YEARS"))
        ]
        df = self._transform_days_to_years(df, drop_raw=self.drop_days_raw)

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

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = self._standardize_target(df)
        df = self._transform_days_to_years(df, drop_raw=self.drop_days_raw)
        df = self._ensure_years_placeholders(df)
        df = self._add_missing_flags(df)

        # align schema
        cols = list(dict.fromkeys(self._columns_after_fit_))
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        df = df.reindex(columns=cols)

        # clip per learned bounds
        for c, (lo, hi) in self._clip_bounds_.items():
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].clip(lower=lo, upper=hi)
        return df


# -------- Feature engineering (merged table) --------
class MergedFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add ratios, EXT_SOURCE deciles, simple bins, and selected aggregates from a merged table."""

    def __init__(self, ext_bins: int = 10):
        self.ext_bins = int(ext_bins)
        self.ext_edges_ = {}

    @staticmethod
    def _safe_div(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        out = np.full_like(a, np.nan, dtype=float)
        mask = (~np.isnan(a)) & (~np.isnan(b)) & (b != 0)
        out[mask] = a[mask] / b[mask]
        return out

    def fit(self, X, y=None):
        # learn quantile edges for EXT_SOURCE deciles (if columns exist)
        for col in ["APP_EXT_SOURCE_1", "APP_EXT_SOURCE_2", "APP_EXT_SOURCE_3"]:
            if col in X.columns:
                qs = np.linspace(0, 1, self.ext_bins + 1)
                edges = np.nanquantile(X[col].values, qs)
                self.ext_edges_[col] = np.unique(edges)
        return self

    def transform(self, X):
        df = X.copy()
        new_cols = {}
        have = set(df.columns)

        # ---- Ratios (affordability) ----
        if {"APP_AMT_CREDIT", "APP_AMT_INCOME_TOTAL"}.issubset(have):
            new_cols["credit_to_income"] = self._safe_div(
                df["APP_AMT_CREDIT"], df["APP_AMT_INCOME_TOTAL"]
            )
        if {"APP_AMT_ANNUITY", "APP_AMT_INCOME_TOTAL"}.issubset(have):
            new_cols["annuity_to_income"] = self._safe_div(
                df["APP_AMT_ANNUITY"], df["APP_AMT_INCOME_TOTAL"]
            )
        if {"APP_AMT_ANNUITY", "APP_AMT_CREDIT"}.issubset(have):
            new_cols["annuity_to_credit"] = self._safe_div(
                df["APP_AMT_ANNUITY"], df["APP_AMT_CREDIT"]
            )
        if {"APP_AMT_GOODS_PRICE", "APP_AMT_CREDIT"}.issubset(have):
            new_cols["goods_to_credit"] = self._safe_div(
                df["APP_AMT_GOODS_PRICE"], df["APP_AMT_CREDIT"]
            )
        if {"APP_AMT_INCOME_TOTAL", "APP_CNT_FAM_MEMBERS"}.issubset(have):
            new_cols["income_per_person"] = self._safe_div(
                df["APP_AMT_INCOME_TOTAL"], df["APP_CNT_FAM_MEMBERS"]
            )

        # ---- EXT_SOURCE equal-frequency bins ----
        for col, edges in self.ext_edges_.items():
            if (col in have) and (edges.size >= 2):
                new_cols[f"{col}_q"] = np.digitize(
                    df[col].values, edges[1:-1], right=True
                ).astype("int16")

        # ---- Age / Employment / Family bins ----
        if "APP_DAYS_BIRTH_YEARS" in have:
            new_cols["age_group"] = pd.cut(
                df["APP_DAYS_BIRTH_YEARS"],
                bins=[-np.inf, 25, 40, 60, np.inf],
                labels=["<25", "25-40", "40-60", "60+"],
                right=False,
            )
        if "APP_DAYS_EMPLOYED_YEARS" in have:
            new_cols["emp_tenure_group"] = pd.cut(
                df["APP_DAYS_EMPLOYED_YEARS"],
                bins=[-np.inf, 1, 5, 15, np.inf],
                labels=["<1y", "1-5y", "5-15y", "15y+"],
                right=False,
            )
        if "APP_CNT_FAM_MEMBERS" in have:
            new_cols["family_size_group"] = pd.cut(
                df["APP_CNT_FAM_MEMBERS"],
                bins=[-np.inf, 1, 3, np.inf],
                labels=["1", "2-3", "4+"],
                right=False,
            )

        # ---- Domain ratios / shares (if inputs exist) ----
        if {"BUREAU_AMT_DEBT_SUM_TOTAL", "BUREAU_AMT_CREDIT_SUM_SUM"}.issubset(have):
            new_cols["BUREAU_DEBT_TO_CREDIT_SUM"] = self._safe_div(
                df["BUREAU_AMT_DEBT_SUM_TOTAL"], df["BUREAU_AMT_CREDIT_SUM_SUM"]
            )
        if {"BUREAU_CREDIT_ACTIVE_Active_COUNT", "BUREAU_RECORDS_COUNT"}.issubset(have):
            new_cols["BUREAU_ACTIVE_SHARE"] = self._safe_div(
                df["BUREAU_CREDIT_ACTIVE_Active_COUNT"], df["BUREAU_RECORDS_COUNT"]
            )
        if {"CCB_AMT_BALANCE_MEAN", "CCB_AMT_CREDIT_LIMIT_ACTUAL_MEAN"}.issubset(have):
            new_cols["CCB_UTIL_MEAN"] = self._safe_div(
                df["CCB_AMT_BALANCE_MEAN"], df["CCB_AMT_CREDIT_LIMIT_ACTUAL_MEAN"]
            )
        if {
            "CCB_AMT_PAYMENT_TOTAL_CURRENT_SUM",
            "CCB_AMT_INST_MIN_REGULARITY_SUM",
        }.issubset(have):
            new_cols["CCB_PAYMENTS_TO_MINPAY"] = self._safe_div(
                df["CCB_AMT_PAYMENT_TOTAL_CURRENT_SUM"],
                df["CCB_AMT_INST_MIN_REGULARITY_SUM"],
            )
        if {"INS_AMT_PAYMENT_SUM", "INS_AMT_INSTALMENT_SUM"}.issubset(have):
            new_cols["INS_PAYMENT_RATIO"] = self._safe_div(
                df["INS_AMT_PAYMENT_SUM"], df["INS_AMT_INSTALMENT_SUM"]
            )

        # batch add engineered features (prevents fragmentation)
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        return df


# -------- Encoder --------
def make_encoder(scale_numeric: bool = True) -> ColumnTransformer:
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )  # sklearn >= 1.2
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)  # sklearn < 1.2

    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_sel),
            (
                "cat",
                Pipeline(
                    [("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)]
                ),
                cat_sel,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# -------- Factory --------
def full_pipeline(
    model, *, add_features: bool = True, scale_numeric: bool = True
) -> Pipeline:
    steps: list[tuple[str, object]] = [("clean", FullPipelineCleaner())]
    if add_features:
        steps.append(("fe", MergedFeatureEngineer(ext_bins=10)))
    steps.append(("enc", make_encoder(scale_numeric=scale_numeric)))
    steps.append(("model", model))
    return Pipeline(steps)
