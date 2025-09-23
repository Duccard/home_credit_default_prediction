# =============================
# Selected-Features Pipeline + Fast Subsample
# =============================
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

# ---- 0) (Optional) pick features from df_imp instead of manual ----
# K = 70
# TOPK = tuple(df_imp.sort_values("importance", ascending=False).head(K)["feature"])

# ---- 1) Manual Top-70 encoded feature names ----
MANUAL_TOP = (
    "CCB_AMT_BALANCE_MAX",
    "APP_AMT_GOODS_PRICE",
    "CCB_AMT_RECEIVABLE_PRINCIPAL_MAX",
    "APP_AMT_CREDIT",
    "APP_EXT_SOURCE_3",
    "APP_EXT_SOURCE_2",
    "PREV_RECORDS_COUNT",
    "PREV_AMT_GOODS_PRICE_MAX",
    "PREV_AMT_APPLICATION_MAX",
    "INS_PAYMENT_RATIO_MEAN_isna",
    "CCB_AMT_TOTAL_RECEIVABLE_MAX",
    "INS_DAYS_ENTRY_PAYMENT_MEAN_YEARS",
    "PREV_NAME_CONTRACT_TYPE_Cash loans",
    "INS_DAYS_INSTALMENT_MAX_YEARS",
    "BUREAU_RECORDS_COUNT",
    "INS_DAYS_INSTALMENT_MEAN_YEARS",
    "CCB_AMT_BALANCE_MEAN",
    "BUREAU_CREDIT_ACTIVE_Closed",
    "BUREAU_AMT_CREDIT_SUM_MEAN_isna",
    "BUREAU_AMT_CREDIT_SUM_MAX_isna",
    "APP_AMT_ANNUITY",
    "POS_CNT_INSTALMENT_MAX",
    "PREV_NAME_CONTRACT_TYPE_Consumer loans",
    "APP_EXT_SOURCE_1",
    "PREV_AMT_ANNUITY_MEAN",
    "INS_AMT_PAYMENT_MEAN",
    "INS_NUM_INSTALMENT_VERSION_NUNIQUE_isna",
    "INS_NUM_INSTALMENT_NUMBER_MAX_isna",
    "INS_AMT_INSTALMENT_MEAN_isna",
    "INS_DAYS_INSTALMENT_MAX_YEARS_isna",
    "INS_DAYS_INSTALMENT_MEAN_YEARS_isna",
    "PREV_AMT_CREDIT_MEAN",
    "PREV_AMT_APPLICATION_MEAN",
    "CCB_AMT_INST_MIN_REGULARITY_MEAN",
    "INS_AMT_INSTALMENT_MEAN",
    "PREV_DAYS_LAST_DUE_MAX_YEARS",
    "PREV_DAYS_FIRST_DRAWING_MEAN_YEARS_isna",
    "PREV_NAME_CONTRACT_STATUS_Refused",
    "PREV_DAYS_LAST_DUE_1ST_VERSION_MEAN_YEARS_isna",
    "APP_DAYS_EMPLOYED_YEARS",
    "CCB_AMT_PAYMENT_TOTAL_CURRENT_MEAN",
    "PREV_DAYS_FIRST_DUE_MAX_YEARS",
    "APP_NAME_INCOME_TYPE_Working",
    "POS_RECORDS_COUNT",
    "INS_DAYS_ENTRY_PAYMENT_MAX_YEARS",
    "CCB_AMT_DRAWINGS_CURRENT_MEAN",
    "APP_FLAG_OWN_CAR_Y",
    "PREV_NAME_CONTRACT_TYPE_Revolving loans",
    "APP_EXT_SOURCE_1_isna",
    "INS_NUM_INSTALMENT_NUMBER_MAX",
    "PREV_DAYS_FIRST_DUE_MAX_YEARS_isna",
    "CCB_AMT_CREDIT_LIMIT_ACTUAL_MEAN",
    "BB_L6M_STATUS_C",
    "BB_L12M_STATUS_X",
    "BB_L6M_STATUS_X",
    "PREV_DAYS_LAST_DUE_1ST_VERSION_MAX_YEARS",
    "APP_NAME_FAMILY_STATUS_Married",
    "APP_CODE_GENDER_F",
    "BUREAU_AMT_CREDIT_SUM_MEAN",
    "BUREAU_DAYS_CREDIT_MEAN_YEARS",
    "PREV_DAYS_LAST_DUE_1ST_VERSION_MEAN_YEARS",
    "PREV_DAYS_LAST_DUE_1ST_VERSION_MAX_YEARS_isna",
    "PREV_DAYS_FIRST_DRAWING_MAX_YEARS_isna",
    "PREV_AMT_GOODS_PRICE_MEAN",
    "BB_L12M_STATUS_C",
    "APP_REGION_RATING_CLIENT",
    "APP_CODE_GENDER_M",
    "BB_L12M_STATUS_0",
    "PREV_DAYS_LAST_DUE_MEAN_YEARS_isna",
    "PREV_AMT_CREDIT_MAX",
)


# ---- 2) Minimal, clone-safe cleaner ----
class SelectedPipelineCleaner(BaseEstimator, TransformerMixin):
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
            if ("APP_TARGET" in df and "TARGET" not in df)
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
        flags = {
            f"{c}_isna": df[c].isna().astype("int8")
            for c in self._flag_cols_
            if c in df.columns and f"{c}_isna" not in df.columns
        }
        if flags:
            df = pd.concat([df, pd.DataFrame(flags, index=df.index)], axis=1)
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
        # learn clip bounds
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
        # align schema
        cols = list(dict.fromkeys(self._columns_after_fit_))
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        df = df.reindex(columns=cols)
        # clip
        for c, (lo, hi) in self._clip_bounds_.items():
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].clip(lower=lo, upper=hi)
        return df.copy()


# ---- 3) Encoder (num median+scale; cat OHE; version-safe) ----
def make_encoder_selected():
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)
    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )  # sklearn >=1.2
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)  # older sklearn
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


# ---- 4) Prep → Encode → Select (by encoded names) ----
class PrepEncodeSelect(BaseEstimator, TransformerMixin):
    def __init__(self, keep_names: tuple, cleaner=None, encoder=None):
        self.keep_names = tuple(keep_names)
        self.cleaner = cleaner
        self.encoder = encoder
        self._cleaner_ = None
        self._encoder_ = None
        self._sel_idx_ = None
        self.feature_names_ = None

    def _get_cleaner(self):
        return self.cleaner if self.cleaner is not None else SelectedPipelineCleaner()

    def _get_encoder(self):
        return self.encoder if self.encoder is not None else make_encoder_selected()

    def fit(self, X, y=None):
        self._cleaner_ = clone(self._get_cleaner()).fit(X, y)
        Xc = self._cleaner_.transform(X)
        self._encoder_ = clone(self._get_encoder()).fit(Xc, y)
        Ze = self._encoder_.transform(Xc)
        try:
            names = self._encoder_.get_feature_names_out()
        except Exception:
            names = np.array([f"f{i}" for i in range(Ze.shape[1])], dtype=object)
        self.feature_names_ = np.asarray(names, dtype=object)
        name_to_idx = {n: i for i, n in enumerate(self.feature_names_)}
        self._sel_idx_ = np.array(
            [name_to_idx[n] for n in self.keep_names if n in name_to_idx], dtype=int
        )
        return self

    def transform(self, X):
        Xc = self._cleaner_.transform(X)
        Ze = self._encoder_.transform(Xc)
        return Ze[:, self._sel_idx_] if self._sel_idx_.size else Ze


# ---- 5) Factory ----
def selected_features_pipeline(model, feature_names_tuple):
    return Pipeline(
        [
            ("prep", PrepEncodeSelect(keep_names=feature_names_tuple)),
            ("model", model),
        ]
    )


# ---- 6) FAST: stratified subsample helper ----
def stratified_subsample(X, y, *, frac=None, n=None, random_state=42):
    if (frac is None) == (n is None):
        raise ValueError("Pass exactly one of: frac OR n")
    y_ser = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    vc = y_ser.value_counts()
    if frac is not None:
        take = (vc * float(frac)).round().astype(int).clip(lower=1)
    else:
        props = vc / len(y_ser)
        take = (props * int(n)).round().astype(int).clip(lower=1)
        # balance rounding to match total ~ n
        diff = int(n) - int(take.sum())
        if diff != 0:
            order = (
                props.sort_values(ascending=False).index
                if diff > 0
                else props.sort_values().index
            )
            for cls in order:
                if diff == 0:
                    break
                take[cls] += 1 if diff > 0 else -1
                diff += -1 if diff > 0 else 1
    rng = np.random.default_rng(random_state)
    idx = []
    for cls, k in take.items():
        pool = y_ser[y_ser == cls].index.to_numpy()
        rng.shuffle(pool)
        idx.append(pool[: min(k, len(pool))])
    idx = np.sort(np.concatenate(idx))
    return X.iloc[idx].copy(), y_ser.iloc[idx].copy()
