from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from typing import List, Tuple, Dict, Any, Union, Callable


class FullPipelineCleaner(BaseEstimator, TransformerMixin):
    """
    A clone-safe preprocessing step to prevent data leakage and schema drift.

    Steps include:
      - Standardizing target column name (if present).
      - Converting `DAYS_*` columns to `*_YEARS` (treating 365243 as NaN).
      - Creating missing-value flags for columns with NaNs in training data.
      - Clipping 'money-like' numeric extremes based on train quantiles.
      - Enforcing column order alignment after transformation.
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

        self._fitted_day_cols_: List[str] = []
        self._flag_cols_: List[str] = []
        self._clip_bounds_: Dict[str, Tuple[float | None, float | None]] = {}
        self._columns_after_fit_: Union[List[str], None] = None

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
        new_cols = {
            f"{c}_isna": df[c].isna().astype("int8")
            for c in self._flag_cols_
            if c in df.columns and f"{c}_isna" not in df.columns
        }
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df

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


class MergedFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds domain-specific feature engineering to a merged table, including:
      - Ratios related to affordability (credit/income, annuity/credit).
      - Equal-frequency bins (deciles) for `EXT_SOURCE` features.
      - Group bins for Age, Employment Tenure, and Family Size.
      - Domain-specific ratios from merged tables (BUREAU, CCB, INS).
    """

    def __init__(self, ext_bins: int = 10):
        self.ext_bins = int(ext_bins)
        self.ext_edges_: Dict[str, np.ndarray] = {}

    @staticmethod
    def _safe_div(a: Union[np.ndarray, pd.Series], b: Union[np.ndarray, pd.Series]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        out = np.full_like(a, np.nan, dtype=float)
        mask = (~np.isnan(a)) & (~np.isnan(b)) & (b != 0)
        out[mask] = a[mask] / b[mask]
        return out

    def fit(self, X, y=None):
        for col in ["APP_EXT_SOURCE_1", "APP_EXT_SOURCE_2", "APP_EXT_SOURCE_3"]:
            if col in X.columns:
                qs = np.linspace(0, 1, self.ext_bins + 1)
                edges = np.nanquantile(X[col].values, qs)
                self.ext_edges_[col] = np.unique(edges)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        new_cols: Dict[str, Union[np.ndarray, pd.Series]] = {}
        have = set(df.columns)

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

        for col, edges in self.ext_edges_.items():
            if (col in have) and (edges.size >= 2):
                new_cols[f"{col}_q"] = np.digitize(
                    df[col].values, edges[1:-1], right=True
                ).astype("int16")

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

        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        return df


def make_encoder(scale_numeric: bool = True) -> ColumnTransformer:
    """
    Creates a `ColumnTransformer` for feature encoding and scaling.

    It applies:
      - SimpleImputer (median) to numeric features, followed by StandardScaler (optional).
      - SimpleImputer (most_frequent) to categorical/object features, followed by OneHotEncoder.
    """
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    num_steps: List[Tuple[str, BaseEstimator]] = [
        ("imp", SimpleImputer(strategy="median"))
    ]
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


def full_pipeline(
    model: BaseEstimator, *, add_features: bool = True, scale_numeric: bool = True
) -> Pipeline:
    """
    Factory function to construct the complete preprocessing and modeling pipeline.

    Parameters
    ----------
    model : BaseEstimator
        The final estimator (e.g., LogisticRegression, RandomForestClassifier).
    add_features : bool, optional
        If True, includes the `MergedFeatureEngineer` step. Defaults to True.
    scale_numeric : bool, optional
        If True, includes `StandardScaler` in the numeric preprocessing chain.
        Defaults to True.

    Returns
    -------
    Pipeline
        The scikit-learn pipeline object ready for `fit` and `predict`.
    """
    steps: List[Tuple[str, BaseEstimator]] = [("clean", FullPipelineCleaner())]
    if add_features:
        steps.append(("fe", MergedFeatureEngineer(ext_bins=10)))
    steps.append(("enc", make_encoder(scale_numeric=scale_numeric)))
    steps.append(("model", model))
    return Pipeline(steps)
