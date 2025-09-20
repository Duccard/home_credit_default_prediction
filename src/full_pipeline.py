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
        # Demographics & stability config
        age_bins: tuple = (0, 25, 40, 60, 120),
        emp_bins: tuple = (0, 1, 3, 10, 60),
        fam_bins: tuple = (0, 1, 3, 10),
        # EXT binning config
        ext_cols: tuple = ("APP_EXT_SOURCE_1", "APP_EXT_SOURCE_2", "APP_EXT_SOURCE_3"),
        ext_q: int = 10,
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

        # EXT binning
        self.ext_cols = list(ext_cols)
        self.ext_q = int(ext_q)
        self._ext_bins_ = {}  # col -> quantile edges

        # Learned state
        self._kept_categories = {}
        self._fitted_day_cols_ = []
        self._app_num_cols_ = []
        self._app_cat_cols_ = []
        self._block_zero_cols_ = []
        self._block_median_cols_ = []
        self._clip_cols_ = []
        self._clip_bounds_ = {}
        self._columns_after_fit_ = None

        # Imputers
        self.imp_app_num_ = None
        self.imp_app_cat_ = None
        self.imp_zero_ = None
        self.imp_median_ = None

        # Demo/stability bins
        self.age_bins = tuple(age_bins)
        self.emp_bins = tuple(emp_bins)
        self.fam_bins = tuple(fam_bins)

    # ----------------- Core ratios -----------------
    def _add_core_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        safe_div = lambda a, b: np.where((b != 0) & (~pd.isna(b)), a / b, np.nan)

        if {"APP_AMT_CREDIT", "APP_AMT_INCOME_TOTAL"}.issubset(df.columns):
            df["credit_to_income"] = safe_div(
                df["APP_AMT_CREDIT"], df["APP_AMT_INCOME_TOTAL"]
            )
        if {"APP_AMT_ANNUITY", "APP_AMT_INCOME_TOTAL"}.issubset(df.columns):
            df["annuity_to_income"] = safe_div(
                df["APP_AMT_ANNUITY"], df["APP_AMT_INCOME_TOTAL"]
            )
        if {"APP_AMT_ANNUITY", "APP_AMT_CREDIT"}.issubset(df.columns):
            df["annuity_to_credit"] = safe_div(
                df["APP_AMT_ANNUITY"], df["APP_AMT_CREDIT"]
            )
        if {"APP_AMT_GOODS_PRICE", "APP_AMT_CREDIT"}.issubset(df.columns):
            df["goods_to_credit"] = safe_div(
                df["APP_AMT_GOODS_PRICE"], df["APP_AMT_CREDIT"]
            )
        if {"APP_AMT_INCOME_TOTAL", "APP_CNT_FAM_MEMBERS"}.issubset(df.columns):
            df["income_per_person"] = safe_div(
                df["APP_AMT_INCOME_TOTAL"], df["APP_CNT_FAM_MEMBERS"]
            )

        for col in [
            "credit_to_income",
            "annuity_to_income",
            "annuity_to_credit",
            "goods_to_credit",
            "income_per_person",
        ]:
            df[col + "_isna"] = df[col].isna().astype("int8")
        return df

    # ----------------- EXT binning helpers -----------------
    def _fit_ext_bins(self, df: pd.DataFrame):
        self._ext_bins_.clear()
        qs = np.linspace(0.0, 1.0, self.ext_q + 1)
        for c in self.ext_cols:
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                edges = df[c].quantile(qs).to_numpy()
                edges = np.unique(edges)
                if edges.size >= 3:
                    self._ext_bins_[c] = edges

    def _apply_ext_bins(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._ext_bins_:
            return df
        df = df.copy()
        for c, edges in self._ext_bins_.items():
            if c in df.columns:
                qcol = f"{c}_q"
                cats = pd.cut(df[c], bins=edges, include_lowest=True, duplicates="drop")
                df[qcol] = cats.cat.codes.replace(-1, np.nan).astype("float32")
        return df

    # ----------------- Demographics & stability -----------------
    def _add_demo_stability(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create age/employment/family size groups + simple stability flags
        using *_YEARS columns (after DAYS->YEARS + imputation).
        """
        df = df.copy()

        # Age groups
        if "APP_DAYS_BIRTH_YEARS" in df.columns:
            age = df["APP_DAYS_BIRTH_YEARS"].clip(lower=0)
            df["age_group"] = (
                pd.cut(age, bins=self.age_bins, right=False, include_lowest=True)
                .astype("category")
                .cat.codes.replace(-1, np.nan)
                .astype("float32")
            )
            df["is_young"] = (age < 25).astype("int8")
            df["is_senior"] = (age >= 60).astype("int8")

        # Employment length groups
        if "APP_DAYS_EMPLOYED_YEARS" in df.columns:
            emp = df["APP_DAYS_EMPLOYED_YEARS"].clip(lower=0)
            df["emp_tenure_group"] = (
                pd.cut(emp, bins=self.emp_bins, right=False, include_lowest=True)
                .astype("category")
                .cat.codes.replace(-1, np.nan)
                .astype("float32")
            )
            df["is_short_emp"] = (emp < 1).astype("int8")
            df["is_mid_emp"] = ((emp >= 1) & (emp < 3)).astype("int8")
            df["is_long_emp"] = (emp >= 10).astype("int8")

        # Family size groups
        if "APP_CNT_FAM_MEMBERS" in df.columns:
            fam = df["APP_CNT_FAM_MEMBERS"].clip(lower=0)
            df["family_size_group"] = (
                pd.cut(fam, bins=self.fam_bins, right=False, include_lowest=True)
                .astype("category")
                .cat.codes.replace(-1, np.nan)
                .astype("float32")
            )
            df["is_large_family"] = (fam >= 4).astype("int8")
            df["is_single"] = (fam <= 1).astype("int8")

        # Asset ownership to int
        for c in ["APP_FLAG_OWN_CAR", "APP_FLAG_OWN_REALTY"]:
            if c in df.columns:
                df[c] = df[c].astype("int8") if df[c].dtype != "int8" else df[c]

        return df

    # ----------------- generic helpers -----------------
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
        if self._app_num_cols_:
            df.loc[:, self._app_num_cols_] = self.imp_app_num_.transform(
                df[self._app_num_cols_]
            )
        if self._app_cat_cols_:
            df.loc[:, self._app_cat_cols_] = self.imp_app_cat_.transform(
                df[self._app_cat_cols_]
            )
        if self._block_zero_cols_:
            df.loc[:, self._block_zero_cols_] = self.imp_zero_.transform(
                df[self._block_zero_cols_]
            )
        if self._block_median_cols_:
            df.loc[:, self._block_median_cols_] = self.imp_median_.transform(
                df[self._block_median_cols_]
            )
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

    # ----------------- fit / transform -----------------
    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        df = self._standardize_target(df)

        # remember raw DAYS_* seen at fit
        self._fitted_day_cols_ = [
            c for c in df.columns if ("DAYS" in c and not c.endswith("_YEARS"))
        ]

        # rare categories
        self._kept_categories = {}
        for col in self.cols_to_collapse:
            if col in df.columns:
                vc = df[col].value_counts(normalize=True, dropna=False)
                keep = set(vc[vc >= self.rare_threshold].index)
                self._kept_categories[col] = keep

        # deterministic transforms
        df = self._apply_categorical_collapse(df)
        df = self._transform_days_columns(df, drop_raw=self.drop_days_raw)

        # missing flags
        if self.make_missing_flags:
            miss_rate = df.isna().mean()
            self._flag_cols_ = [
                c for c, r in miss_rate.items() if r > self.min_missing_rate
            ]
            df = self._add_missing_flags(df)

        # discover cols
        self._app_num_cols_, self._app_cat_cols_ = self._find_app_cols(df)
        self._block_zero_cols_, self._block_median_cols_ = self._split_block_columns(df)

        # fit imputers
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

        # clipping bounds from TRAIN (based on pre-imputation money-like cols)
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

        # build schema after imputations + ratios + EXT bins + demo/stability
        df_tmp = df.copy()
        df_tmp = self._apply_imputations(df_tmp)
        df_tmp = self._add_core_ratios(df_tmp)
        self._fit_ext_bins(df_tmp)
        df_tmp = self._apply_ext_bins(df_tmp)
        df_tmp = self._add_demo_stability(df_tmp)

        self._columns_after_fit_ = df_tmp.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = self._standardize_target(df)
        df = self._apply_categorical_collapse(df)
        df = self._transform_days_columns(df, drop_raw=self.drop_days_raw)
        df = self._ensure_years_placeholders(df)

        # missing flags
        df = self._add_missing_flags(df)

        # align to pre-imputation schema
        df = self._align_columns(df)

        # impute
        df = self._apply_imputations(df)

        # ratios + EXT bins + demo/stability
        df = self._add_core_ratios(df)
        df = self._apply_ext_bins(df)
        df = self._add_demo_stability(df)

        # realign + clip
        df = self._align_columns(df)
        df = self._apply_clipping(df)
        return df

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
