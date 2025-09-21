import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

# ------------------------------------------------------------------
# YOUR EXISTING PIPELINE + FEATURE BUILDERS (as provided)
# ------------------------------------------------------------------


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
        self._flag_cols_ = []

        # EXT binning
        self.ext_cols = list(ext_cols)
        self.ext_q = int(ext_q)
        self._ext_bins_ = {}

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

    def _add_demo_stability(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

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

        for c in ["APP_FLAG_OWN_CAR", "APP_FLAG_OWN_REALTY"]:
            if c in df.columns:
                df[c] = df[c].astype("int8") if df[c].dtype != "int8" else df[c]

        return df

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
                mask_keep = df[col].isin(keep)
                df.loc[~mask_keep & df[col].notna(), col] = "Other"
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

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        df = self._standardize_target(df)

        self._fitted_day_cols_ = [
            c for c in df.columns if ("DAYS" in c and not c.endswith("_YEARS"))
        ]

        self._kept_categories = {}
        for col in self.cols_to_collapse:
            if col in df.columns:
                vc = df[col].value_counts(normalize=True, dropna=False)
                keep = set(vc[vc >= self.rare_threshold].index)
                self._kept_categories[col] = keep

        df = self._apply_categorical_collapse(df)
        df = self._transform_days_columns(df, drop_raw=self.drop_days_raw)

        if self.make_missing_flags:
            miss_rate = df.isna().mean()
            self._flag_cols_ = [
                c for c, r in miss_rate.items() if r > self.min_missing_rate
            ]
            df = self._add_missing_flags(df)

        self._app_num_cols_, self._app_cat_cols_ = self._find_app_cols(df)
        self._block_zero_cols_, self._block_median_cols_ = self._split_block_columns(df)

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

        df = self._add_missing_flags(df)
        df = self._align_columns(df)
        df = self._apply_imputations(df)

        df = self._add_core_ratios(df)
        df = self._apply_ext_bins(df)
        df = self._add_demo_stability(df)

        df = self._align_columns(df)
        df = self._apply_clipping(df)
        return df

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)


def make_prev_features(prev: pd.DataFrame) -> pd.DataFrame:
    df = prev.copy()
    if "DAYS_DECISION" in df.columns:
        df = df[df["DAYS_DECISION"] <= 0]

    agg = df.groupby("SK_ID_CURR").agg(
        PREV_RECORDS_COUNT=("SK_ID_PREV", "count"),
        PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PREV_AMT_CREDIT_MAX=("AMT_CREDIT", "max"),
    )

    status_counts = (
        df.groupby(["SK_ID_CURR", "NAME_CONTRACT_STATUS"]).size().unstack(fill_value=0)
    )
    status_frac = status_counts.div(status_counts.sum(axis=1), axis=0)

    for status in ["Approved", "Refused"]:
        agg[f"PREV_STATUS_{status}"] = (
            status_frac[status] if status in status_frac.columns else 0.0
        )

    return agg.reset_index()


def make_bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    df = bureau.copy()
    for c in ["DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "DAYS_CREDIT"]:
        if c in df.columns:
            df[c] = df[c].replace(365243, np.nan)

    if "CREDIT_ACTIVE" not in df.columns:
        df["CREDIT_ACTIVE"] = ""
    if "AMT_CREDIT_SUM" not in df.columns:
        df["AMT_CREDIT_SUM"] = np.nan
    if "AMT_CREDIT_SUM_DEBT" not in df.columns:
        df["AMT_CREDIT_SUM_DEBT"] = np.nan
    if "CREDIT_DAY_OVERDUE" not in df.columns:
        df["CREDIT_DAY_OVERDUE"] = np.nan
    if "CNT_CREDIT_PROLONG" not in df.columns:
        df["CNT_CREDIT_PROLONG"] = np.nan
    if "DAYS_CREDIT" not in df.columns:
        df["DAYS_CREDIT"] = np.nan

    df["IS_ACTIVE"] = (df["CREDIT_ACTIVE"] == "Active").astype("int8")

    g = df.groupby("SK_ID_CURR", sort=False)
    out = pd.DataFrame(
        {
            "BUREAU_RECORDS_COUNT": g.size(),
            "BUREAU_CREDIT_SUM_SUM": g["AMT_CREDIT_SUM"].sum(min_count=1),
            "BUREAU_DEBT_SUM_TOTAL": g["AMT_CREDIT_SUM_DEBT"].sum(min_count=1),
            "BUREAU_DPD_MAX": g["CREDIT_DAY_OVERDUE"].max(min_count=1),
            "BUREAU_PROLONG_SUM": g["CNT_CREDIT_PROLONG"].sum(min_count=1),
            "BUREAU_DAYS_CREDIT_MAX": g["DAYS_CREDIT"].max(min_count=1),
            "BUREAU_ACTIVE_COUNT": g["IS_ACTIVE"].sum(min_count=1),
        }
    )

    out["BUREAU_ACTIVE_SHARE"] = (
        out["BUREAU_ACTIVE_COUNT"] / out["BUREAU_RECORDS_COUNT"]
    ).replace([np.inf, np.nan], 0.0)
    out["BUREAU_DEBT_TO_CREDIT_SUM"] = (
        out["BUREAU_DEBT_SUM_TOTAL"] / out["BUREAU_CREDIT_SUM_SUM"]
    ).replace([np.inf, np.nan], 0.0)

    out[["BUREAU_DPD_MAX", "BUREAU_PROLONG_SUM"]] = out[
        ["BUREAU_DPD_MAX", "BUREAU_PROLONG_SUM"]
    ].fillna(0)
    out = out.drop(columns=["BUREAU_ACTIVE_COUNT"]).reset_index()
    return out


# ------------------------------------------------------------------
# MERGE STEP FOR BUREAU (sklearn transformer)
# ------------------------------------------------------------------


class AddBureauFeatures(BaseEstimator, TransformerMixin):
    """
    Builds minimal BUREAU_* features once, then merges them by SK_ID_CURR.
    Place BEFORE FullPipelineHomeCredit.
    """

    def __init__(self, bureau_df: pd.DataFrame, key: str = "SK_ID_CURR"):
        self.bureau_df = bureau_df
        self.key = key
        self._feats = None

    def fit(self, X: pd.DataFrame, y=None):
        feats = make_bureau_features(self.bureau_df)
        self._feats = feats.drop_duplicates(self.key)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        dup = [c for c in self._feats.columns if c != self.key and c in X.columns]
        if dup:
            X = X.drop(columns=dup)
        return X.merge(self._feats, on=self.key, how="left", validate="m:1")


# ------------------------------------------------------------------
# UNIVERSAL ENCODER (OHE + OOF Smoothed Target Encoding + optional scaling)
# ------------------------------------------------------------------


class UniversalEncoder(BaseEstimator, TransformerMixin):
    """
    - One-hot encode low-card categoricals (<= low_card_max).
    - OOF target-encode medium/high-card categoricals (smoothed).
    - Pass numerics through.
    - Optional StandardScaler across the final dense matrix.
    """

    def __init__(
        self, low_card_max=10, smoothing=20.0, n_splits=5, random_state=42, scale=True
    ):
        self.low_card_max = int(low_card_max)
        self.smoothing = float(smoothing)
        self.n_splits = int(n_splits)
        self.random_state = int(random_state)
        self.scale = bool(scale)

        self.low_ = []
        self.high_ = []
        self.ohe_ = None
        self.te_maps_ = {}  # col -> (dict_map, global_mean)
        self.scaler_ = None
        self.feature_names_ = None
        self.num_cols_ = None

    def _prep(self, X: pd.DataFrame):
        X = X.copy()
        if "TARGET" in X.columns:
            X = X.drop(columns=["TARGET"])
        cats = [c for c in X.columns if X[c].dtype == "object"]
        nums = [c for c in X.columns if c not in cats]
        self.num_cols_ = nums
        self.low_ = [c for c in cats if X[c].nunique(dropna=True) <= self.low_card_max]
        self.high_ = [c for c in cats if c not in self.low_]
        return X

    def _fit_te_map(self, s: pd.Series, y: pd.Series):
        s = s.fillna("__NA__")
        g = float(y.mean())
        stats = y.groupby(s).agg(["mean", "count"])
        enc = (stats["count"] * stats["mean"] + self.smoothing * g) / (
            stats["count"] + self.smoothing
        )
        return enc.to_dict(), g

    def _apply_te(self, s: pd.Series, te_map: dict, g: float):
        return s.fillna("__NA__").map(te_map).fillna(g).astype("float32")

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise ValueError("UniversalEncoder.fit requires y for target encoding.")
        X = self._prep(X)

        # Fit OHE for low-card
        if self.low_:
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse=False)
            self.ohe_.fit(X[self.low_])

        # TE maps for inference (full-train)
        self.te_maps_.clear()
        for c in self.high_:
            self.te_maps_[c] = self._fit_te_map(X[c], y)

        # Feature names (order)
        ohe_names = (
            self.ohe_.get_feature_names_out(self.low_).tolist() if self.ohe_ else []
        )
        te_names = [f"{c}__te" for c in self.high_]
        self.feature_names_ = self.num_cols_ + ohe_names + te_names

        # Fit scaler on OOF-transformed training matrix (leakage-safe)
        if self.scale:
            Z = self._transform_oof_train(X, y)
            self.scaler_ = StandardScaler()
            self.scaler_.fit(Z.values)

        return self

    def _transform_oof_train(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        # Numerics
        num_df = (
            X[self.num_cols_].astype("float32")
            if self.num_cols_
            else pd.DataFrame(index=X.index)
        )

        # OHE
        ohe_df = pd.DataFrame(index=X.index)
        if self.ohe_:
            ohe_vals = self.ohe_.transform(X[self.low_])
            ohe_df = pd.DataFrame(
                ohe_vals,
                index=X.index,
                columns=self.ohe_.get_feature_names_out(self.low_),
            )

        # OOF Target Encoding
        te_df = pd.DataFrame(index=X.index)
        if self.high_:
            kf = StratifiedKFold(
                n_splits=self.n_splits, shuffle=True, random_state=self.random_state
            )
            fold_cols = {
                c: pd.Series(index=X.index, dtype="float32") for c in self.high_
            }
            for tr, va in kf.split(X, y):
                Xtr, ytr = X.iloc[tr], y.iloc[tr]
                Xva = X.iloc[va]
                for c in self.high_:
                    m, g = self._fit_te_map(Xtr[c], ytr)
                    fold_cols[c].iloc[va] = self._apply_te(Xva[c], m, g).values
            for c in self.high_:
                te_df[f"{c}__te"] = fold_cols[c]

        Z = pd.concat([num_df, ohe_df, te_df], axis=1)
        Z = Z[self.feature_names_] if self.feature_names_ else Z
        return Z

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        if y is None:
            raise ValueError("UniversalEncoder.fit_transform requires y.")
        X = self._prep(X)
        Z = self._transform_oof_train(X, y)
        if self.scale:
            if self.scaler_ is None:
                self.scaler_ = StandardScaler()
                self.scaler_.fit(Z.values)
            Z[:] = self.scaler_.transform(Z.values)
        return Z

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if "TARGET" in X.columns:
            X = X.drop(columns=["TARGET"])
        # Numerics
        num_df = (
            X[self.num_cols_].astype("float32")
            if self.num_cols_
            else pd.DataFrame(index=X.index)
        )

        # OHE
        ohe_df = pd.DataFrame(index=X.index)
        if self.ohe_:
            ohe_vals = self.ohe_.transform(X[self.low_])
            ohe_df = pd.DataFrame(
                ohe_vals,
                index=X.index,
                columns=self.ohe_.get_feature_names_out(self.low_),
            )

        # TE with full-train maps (inference)
        te_df = pd.DataFrame(index=X.index)
        for c in self.high_:
            m, g = self.te_maps_[c]
            te_df[f"{c}__te"] = self._apply_te(X[c], m, g)

        Z = pd.concat([num_df, ohe_df, te_df], axis=1)
        Z = Z.reindex(columns=self.feature_names_, fill_value=0.0)
        if self.scale and self.scaler_ is not None:
            Z[:] = self.scaler_.transform(Z.values)
        return Z


# ------------------------------------------------------------------
# PIPELINE FACTORY (toggle scaling ON/OFF here)
# ------------------------------------------------------------------


def full_pipeline(
    model,
    bureau_df: pd.DataFrame | None = None,
    scale: bool = True,
    low_card_max: int = 10,
    smoothing: float = 20.0,
    n_splits: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """
    Create one pipeline for ANY model with a single scaling switch.

    Args:
        model: Your estimator (e.g., LogisticRegression(), LGBMClassifier(), XGBClassifier(), CatBoostClassifier(), etc.).
        bureau_df: Raw bureau table to build & merge minimal BUREAU_* features. If None, skip.
        scale: If True, apply StandardScaler after encoding (good for linear/SVM; harmless for trees).
        low_card_max: Threshold for one-hot vs target-encoding split.
        smoothing: Target-encoding smoothing strength.
        n_splits: Folds for OOF target encoding.
        random_state: CV split seed.

    Returns:
        sklearn.Pipeline ready to fit/predict.
    """
    steps = []
    if bureau_df is not None:
        steps.append(("add_bureau", AddBureauFeatures(bureau_df=bureau_df)))
    steps.append(("full", FullPipelineHomeCredit()))
    steps.append(
        (
            "enc",
            UniversalEncoder(
                low_card_max=low_card_max,
                smoothing=smoothing,
                n_splits=n_splits,
                random_state=random_state,
                scale=scale,
            ),
        )
    )
    steps.append(("model", model))
    return Pipeline(steps=steps)
