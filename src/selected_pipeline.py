from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from typing import List, Tuple, Dict, Any, Union, Callable


class SelectedPipelineCleaner(BaseEstimator, TransformerMixin):
    """
    Minimal, clone-safe cleaner that handles target renaming, DAYS to YEARS conversion,
    optional missingness flags, and clipping of 'money-like' numeric features.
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
        return (
            df.rename(columns={"APP_TARGET": "TARGET"})
            if ("APP_TARGET" in df and "TARGET" not in df)
            else df
        )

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
            df.drop(columns=day_cols, inplace=True, errors="ignore")
        return df

    @staticmethod
    def _is_money_like(c: str) -> bool:
        return any(
            k in c for k in ("AMT", "BALANCE", "PAYMENT", "RECEIVABLE", "CREDIT_LIMIT")
        )

    def _ensure_years_placeholders(self, df: pd.DataFrame) -> pd.DataFrame:
        for d in self._fitted_day_cols_:
            y = f"{d}_YEARS"
            if y not in df.columns:
                df[y] = np.nan
        return df

    def _add_missing_flags(self, df: pd.DataFrame) -> pd.DataFrame:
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

    def fit(self, X: pd.DataFrame, y=None):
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

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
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
        return df.copy()


def make_encoder_selected() -> ColumnTransformer:
    """
    Creates a ColumnTransformer for imputation, scaling (numeric), and OHE (categorical).
    """
    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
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


class PrepEncodeSelect(BaseEstimator, TransformerMixin):
    """
    Chains Cleaner -> Encoder -> Feature Selection based on a pre-defined tuple of final feature names.
    """

    def __init__(
        self,
        keep_names: tuple,
        cleaner: BaseEstimator | None = None,
        encoder: ColumnTransformer | None = None,
    ):
        self.keep_names = tuple(keep_names)
        self.cleaner = cleaner
        self.encoder = encoder
        self._cleaner_: SelectedPipelineCleaner | None = None
        self._encoder_: ColumnTransformer | None = None
        self._sel_idx_: np.ndarray | None = None
        self.feature_names_: np.ndarray | None = None

    def _get_cleaner(self) -> SelectedPipelineCleaner:
        return self.cleaner if self.cleaner is not None else SelectedPipelineCleaner()

    def _get_encoder(self) -> ColumnTransformer:
        return self.encoder if self.encoder is not None else make_encoder_selected()

    def fit(self, X: pd.DataFrame, y=None):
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

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xc = self._cleaner_.transform(X)
        Ze = self._encoder_.transform(Xc)
        return Ze[:, self._sel_idx_] if self._sel_idx_.size else Ze


def selected_features_pipeline(
    model: BaseEstimator, feature_names_tuple: Tuple[str, ...]
) -> Pipeline:
    """
    Factory function to create the full pipeline with feature selection based on a tuple of names.
    """
    return Pipeline(
        [
            ("prep", PrepEncodeSelect(keep_names=feature_names_tuple)),
            ("model", model),
        ]
    )


def stratified_subsample(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    *,
    frac: float | None = None,
    n: int | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Performs stratified subsampling by fraction (frac) or total count (n).

    Raises
    ------
    ValueError
        If neither or both `frac` and `n` are provided.
    """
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
        # Re-balance rounding to match total count 'n'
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
    idx: List[np.ndarray] = []
    for cls, k in take.items():
        pool = y_ser[y_ser == cls].index.to_numpy()
        rng.shuffle(pool)
        idx.append(pool[: min(k, len(pool))])
    idx_arr = np.sort(np.concatenate(idx))
    return X.iloc[idx_arr].copy(), y_ser.iloc[idx_arr].copy()
