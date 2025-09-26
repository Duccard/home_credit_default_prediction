import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.impute import SimpleImputer  # Import SimpleImputer

try:
    from IPython.display import display
except ImportError:

    def display(df):
        print(df.to_string())


BLOCK_PREFIXES = ("PREV_", "BUREAU_", "POS_", "CCB_", "INS_", "BB_")

ZERO_SUFFIXES = ("_SUM", "_COUNT", "_SIZE", "_NUNIQUE")
ZERO_PREFIXES = ("CNT_", "NFLAG_", "FLAG_")


def transform_days_columns(df: pd.DataFrame, drop_raw: bool = False) -> pd.DataFrame:
    """
    Fix all DAYS_* features:
      - Replace 365243 with NaN (placeholder for missing)
      - Create positive *_YEARS versions = -(DAYS / 365), rounded to 1 decimal
      - Optionally drop the original DAYS_* columns

    Vectorized to avoid pandas fragmentation.
    """
    day_cols = [c for c in df.columns if "DAYS" in c and not c.endswith("_YEARS")]
    if not day_cols:
        return df

    df.loc[:, day_cols] = df.loc[:, day_cols].replace(365243, np.nan)

    years_df = (-(df[day_cols] / 365)).round(1).add_suffix("_YEARS")
    df = pd.concat([df, years_df], axis=1)

    if drop_raw:
        df = df.drop(columns=day_cols, errors="ignore")

    return df


def split_block_columns(df):
    """Split columns into (zero_impute, median_impute) for the target blocks."""
    block_cols = [
        c for c in df.columns if c.startswith(BLOCK_PREFIXES) and c.upper() != "TARGET"
    ]

    num_cols = [c for c in block_cols if pd.api.types.is_numeric_dtype(df[c])]

    zero_cols, median_cols = [], []
    for c in num_cols:
        name = c.upper()
        if name.startswith(ZERO_PREFIXES) or name.endswith(ZERO_SUFFIXES):
            zero_cols.append(c)
        else:
            median_cols.append(c)
    return zero_cols, median_cols


def impute_blocks(train_df):
    """Impute PREV_/BUREAU_/POS_/CCB_/INS_/BB_ blocks in-place and report."""

    def miss(df):
        cols = [c for c in df.columns if c.startswith(BLOCK_PREFIXES)]
        return int(df[cols].isna().sum().sum())

    zero_cols, median_cols = split_block_columns(train_df)

    imp_zero = SimpleImputer(strategy="constant", fill_value=0)
    imp_median = SimpleImputer(strategy="median")

    initial_missing = miss(train_df)

    if zero_cols:
        train_df.loc[:, zero_cols] = imp_zero.fit_transform(train_df[zero_cols])

    if median_cols:
        train_df.loc[:, median_cols] = imp_median.fit_transform(train_df[median_cols])

    final_missing = miss(train_df)

    print(f"Imputed blocks: zero→{len(zero_cols)} cols, median→{len(median_cols)} cols")
    print(
        f"Missing values in blocks reduced from {initial_missing:,} to {final_missing:,}"
    )

    return train_df


def inspect_outliers(
    df: pd.DataFrame,
    name: str = "df",
    k_iqr: float = 1.5,
    z_thresh: float = 3.0,
    top: int = 20,
    exclude: tuple = ("TARGET",),
):
    """
    Report outliers for all numeric columns using IQR and Z-score methods.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    name : str
        Label for printing.
    k_iqr : float
        IQR multiplier; 1.5 is standard, 3.0 is very conservative.
    z_thresh : float
        Absolute z-score threshold (e.g., 3.0).
    top : int
        Show top-N columns with most outliers (by IQR).
    exclude : tuple
        Columns to exclude from analysis (e.g., 'TARGET').

    Returns
    -------
    pd.DataFrame
        Table with counts/percentages per column for IQR and Z-score.
    """
    num_cols = [
        c
        for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not num_cols:
        print("No numeric columns to analyze.")
        return pd.DataFrame()

    n = len(df)
    zscores = df[num_cols].apply(zscore, nan_policy="omit")

    rows = []
    for col in num_cols:
        s = df[col]
        if s.notna().sum() < 2:
            continue

        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - k_iqr * iqr
        upper = q3 + k_iqr * iqr
        iqr_mask = (s < lower) | (s > upper)
        iqr_cnt = int(iqr_mask.sum())

        z_abs = zscores[col].abs()
        z_mask = z_abs > z_thresh
        z_cnt = int(z_mask.sum())

        rows.append(
            {
                "column": col,
                "non_null": int(s.notna().sum()),
                "iqr_lower": lower,
                "iqr_upper": upper,
                "iqr_outliers": iqr_cnt,
                "iqr_outliers_%": (iqr_cnt / n) * 100.0,
                "z_thresh": z_thresh,
                "z_outliers": z_cnt,
                "z_outliers_%": (z_cnt / n) * 100.0,
                "mean": float(s.mean()),
                "std": float(s.std(ddof=0)),
            }
        )

    report = (
        pd.DataFrame(rows)
        .sort_values(["iqr_outliers", "z_outliers"], ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n===== OUTLIER REPORT — {name} =====")
    print(f"Rows: {n:,} | Numeric cols: {len(num_cols)} | k_iqr={k_iqr} | z={z_thresh}")
    print("\nTop columns by IQR outliers:")

    display(
        report.loc[
            : top - 1,
            ["column", "iqr_outliers", "iqr_outliers_%", "z_outliers", "z_outliers_%"],
        ]
    )

    return report


def clip_outliers(
    train_df: pd.DataFrame, cols: list, lower_q: float = None, upper_q: float = 0.99
) -> pd.DataFrame:
    """
    Clip extreme values in numeric columns at chosen quantiles.

    Parameters
    ----------
    train_df : pd.DataFrame
        Dataset to process.
    cols : list
        Columns to clip.
    lower_q : float, optional
        Lower quantile (e.g., 0.01). If None, no lower clipping.
    upper_q : float, optional
        Upper quantile (default = 0.99).

    Returns
    -------
    pd.DataFrame
        Dataset with clipped values.
    """
    for c in cols:
        if c not in train_df.columns or not np.issubdtype(train_df[c].dtype, np.number):
            continue

        # Skip if there are too few non-null values
        if train_df[c].notna().sum() < 2:
            print(f"{c}: skipped clipping (not enough non-null values)")
            continue

        lower = train_df[c].quantile(lower_q) if lower_q is not None else None
        upper = train_df[c].quantile(upper_q) if upper_q is not None else None

        before = train_df[c].copy()

        # Use .loc for safe assignment
        train_df.loc[:, c] = train_df[c].clip(lower=lower, upper=upper)
        n_changed = (before != train_df[c]).sum()

        print(f"{c}: clipped {n_changed} values (lower={lower}, upper={upper})")

    return train_df
