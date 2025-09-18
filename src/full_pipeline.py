import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer


class FullPipelineHomeCredit(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        rare_threshold: float = 0.01,
        cols_to_collapse: list | None = None,
        drop_days_raw: bool = True,
        clip_lower_q: float | None = 0.01,
        clip_upper_q: float | None = 0.995,
        app_prefix: str = "APP_",
        block_prefixes: tuple = ("PREV_", "BUREAU_", "POS_", "CCB_", "INS_", "BB_"),
        zero_suffixes: tuple = ("_SUM", "_COUNT", "_SIZE", "_NUNIQUE"),
        zero_prefixes: tuple = ("CNT_", "NFLAG_", "FLAG_"),
        make_missing_flags: bool = True,
        min_missing_rate: float = 0.0,
    ):
        self.rare_threshold = rare_threshold
        self.cols_to_collapse = cols_to_collapse or [
            "APP_ORGANIZATION_TYPE",
            "APP_OCCUPATION_TYPE",
            "APP_NAME_INCOME_TYPE",
            "APP_NAME_HOUSING_TYPE",
            "APP_NAME_FAMILY_STATUS",
        ]
        self.drop_days_raw = drop_days_raw
        self.clip_lower_q = clip_lower_q
        self.clip_upper_q = clip_upper_q
        self.app_prefix = app_prefix
        self.block_prefixes = block_prefixes
        self.zero_suffixes = tuple(s.upper() for s in zero_suffixes)
        self.zero_prefixes = tuple(p.upper() for p in zero_prefixes)

        # Missing flags config/state
        self.make_missing_flags = make_missing_flags
        self.min_missing_rate = float(min_missing_rate)
        self._flag_cols_ = []  # columns that will get _isna flags

        # Learned state
        self._kept_categories = {}  # col -> set(kept values)
        self._fitted_day_cols_ = []  # raw DAYS_* seen at fit
        self._app_num_cols_ = []
        self._app_cat_cols_ = []
        self._block_zero_cols_ = []
        self._block_median_cols_ = []
        self._clip_cols_ = []
        self._clip_bounds_ = {}  # col -> (lower, upper)
        self._columns_after_fit_ = None

        # Imputers
        self.imp_app_num_ = None
        self.imp_app_cat_ = None
        self.imp_zero_ = None
        self.imp_median_ = None

    # ----------------------- helpers -----------------------

    @staticmethod
    def _standardize_target(df: pd.DataFrame) -> pd.DataFrame:
        if "APP_TARGET" in df.columns and "TARGET" not in df.columns:
            df = df.rename(columns={"APP_TARGET": "TARGET"})
        return df

    @staticmethod
    def _transform_days_columns(df: pd.DataFrame, drop_raw: bool) -> pd.DataFrame:
        day_cols = [c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")]
        if not day_cols:
            return df
        df = df.copy()
        df[day_cols] = df[day_cols].replace(365243, np.nan)
        years_df = (-(df[day_cols] / 365)).round(1).add_suffix("_YEARS")
        df = pd.concat([df, years_df], axis=1)
        if drop_raw:
            df = df.drop(columns=day_cols, errors="ignore")
        return df

    @staticmethod
    def _money_like(colname: str) -> bool:
        key_parts = ("AMT", "BALANCE", "PAYMENT", "RECEIVABLE", "CREDIT_LIMIT")
        return any(k in colname for k in key_parts)

    def _split_block_columns(self, df: pd.DataFrame):
        block_cols = [c for c in df.columns if c.startswith(self.block_prefixes)]
        num_cols = [c for c in block_cols if pd.api.types.is_numeric_dtype(df[c])]
        zero_cols, median_cols = [], []
        for c in num_cols:
            name = c.upper()
            if name.startswith(self.zero_prefixes) or name.endswith(self.zero_suffixes):
                zero_cols.append(c)
            else:
                median_cols.append(c)
        return zero_cols, median_cols

    def _find_app_cols(self, df: pd.DataFrame):
        app_cols = [
            c
            for c in df.columns
            if c.startswith(self.app_prefix) and "TARGET" not in c.upper()
        ]
        app_num = [c for c in app_cols if pd.api.types.is_numeric_dtype(df[c])]
        app_cat = [c for c in app_cols if not pd.api.types.is_numeric_dtype(df[c])]
        return app_num, app_cat

    def _choose_clip_cols(self, df: pd.DataFrame):
        cols = []
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                continue
            if c.startswith(
                (self.app_prefix, *self.block_prefixes)
            ) and self._money_like(c):
                if not c.startswith("APP_AMT_REQ_CREDIT_BUREAU"):
                    cols.append(c)
        return cols

    def _apply_categorical_collapse(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, keep in self._kept_categories.items():
            if col in df.columns:
                df[col] = df[col].where(df[col].isin(keep), "Other")
        return df

    def _add_missing_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._flag_cols_:
            return df
        df = df.copy()
        for c in self._flag_cols_:
            if c in df.columns and (c + "_isna") not in df.columns:
                df[c + "_isna"] = df[c].isna().astype("int8")
        return df

    def _apply_imputations(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # APP block
        if self._app_num_cols_:
            df.loc[:, self._app_num_cols_] = self.imp_app_num_.transform(
                df[self._app_num_cols_]
            )
        if self._app_cat_cols_:
            df.loc[:, self._app_cat_cols_] = self.imp_app_cat_.transform(
                df[self._app_cat_cols_]
            )
        # Other blocks
        if self._block_zero_cols_:
            df.loc[:, self._block_zero_cols_] = self.imp_zero_.transform(
                df[self._block_zero_cols_]
            )
        if self._block_median_cols_:
            df.loc[:, self._block_median_cols_] = self.imp_median_.transform(
                df[self._block_median_cols_]
            )
        # Specific safeguards if still missing
        for col in ["APP_DAYS_EMPLOYED_YEARS", "APP_DAYS_LAST_PHONE_CHANGE_YEARS"]:
            if col in df.columns and df[col].isna().any():
                df[col] = df[col].fillna(np.nanmedian(df[col].values))
        return df

    def _apply_clipping(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c, (lower, upper) in self._clip_bounds_.items():
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].clip(lower=lower, upper=upper)
        return df

    def _align_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._columns_after_fit_
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df.reindex(columns=cols)

    def _ensure_years_placeholders(self, df: pd.DataFrame) -> pd.DataFrame:
        for dcol in self._fitted_day_cols_:
            ycol = f"{dcol}_YEARS"
            if ycol not in df.columns:
                df[ycol] = np.nan
        return df

    # ----------------------- fit / transform -----------------------

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        df = self._standardize_target(df)

        # Remember which raw DAYS_* existed on TRAIN
        self._fitted_day_cols_ = [
            c for c in df.columns if ("DAYS" in c and not c.endswith("_YEARS"))
        ]

        # 1) Learn rare-category keeps on TRAIN
        self._kept_categories = {}
        for col in self.cols_to_collapse:
            if col in df.columns:
                vc = df[col].value_counts(normalize=True, dropna=False)
                keep = set(vc[vc >= self.rare_threshold].index)
                self._kept_categories[col] = keep

        # 2) Deterministic transforms (define schema)
        df = self._apply_categorical_collapse(df)
        df = self._transform_days_columns(df, drop_raw=self.drop_days_raw)

        # 2.1) Decide which columns get flags (based on TRAIN missingness), then add them
        if self.make_missing_flags:
            miss_rate = df.isna().mean()
            self._flag_cols_ = [
                c for c, r in miss_rate.items() if r > self.min_missing_rate
            ]
            df = self._add_missing_flags(df)

        # 3) Discover columns AFTER transforms (+ flags)
        self._app_num_cols_, self._app_cat_cols_ = self._find_app_cols(df)
        self._block_zero_cols_, self._block_median_cols_ = self._split_block_columns(df)

        # 4) Fit imputers on transformed TRAIN
        if self._app_num_cols_:
            self.imp_app_num_ = SimpleImputer(strategy="median").fit(
                df[self._app_num_cols_]
            )
        if self._app_cat_cols_:
            self.imp_app_cat_ = SimpleImputer(strategy="most_frequent").fit(
                df[self._app_cat_cols_]
            )
        if self._block_zero_cols_:
            self.imp_zero_ = SimpleImputer(strategy="constant", fill_value=0).fit(
                df[self._block_zero_cols_]
            )
        if self._block_median_cols_:
            self.imp_median_ = SimpleImputer(strategy="median").fit(
                df[self._block_median_cols_]
            )

        # 5) Learn clipping bounds on transformed TRAIN
        self._clip_cols_ = self._choose_clip_cols(df)
        self._clip_bounds_ = {}
        for c in self._clip_cols_:
            s = df[c]
            if pd.api.types.is_numeric_dtype(s):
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

        # 6) Freeze schema (includes flags)
        self._columns_after_fit_ = df.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = self._standardize_target(df)
        df = self._apply_categorical_collapse(df)
        df = self._transform_days_columns(df, drop_raw=self.drop_days_raw)
        df = self._ensure_years_placeholders(
            df
        )  # ensure *_YEARS even if raw DAYS_* missing

        # Add the same missing-value flags as decided on TRAIN
        df = self._add_missing_flags(df)

        # Align, impute, clip
        df = self._align_columns(df)  # align BEFORE imputations
        df = self._apply_imputations(df)
        df = self._apply_clipping(df)
        return df

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
