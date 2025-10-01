from __future__ import annotations
import pandas as pd
import unicodedata
from difflib import get_close_matches
import numpy as np
import re
from typing import List, Tuple, Dict, Any, Union


def _normalize_col(name: Union[str, Any]) -> str:
    """
    Normalizes a column name by removing special characters, normalizing Unicode,
    replacing spaces with underscores, and converting to uppercase.

    Parameters
    ----------
    name : Union[str, Any]
        The column name to normalize.

    Returns
    -------
    str
        The normalized column name.
    """
    if not isinstance(name, str):
        name = str(name)
    name = name.replace("\ufeff", "")
    name = unicodedata.normalize("NFKC", name)
    name = "_".join(name.strip().split())
    return name.upper()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies column normalization to a DataFrame's columns.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.

    Returns
    -------
    pd.DataFrame
        A copy of the DataFrame with normalized column names.
    """
    df = df.copy()
    df.columns = [_normalize_col(c) for c in df.columns]
    return df


def _detect_id_column(df: pd.DataFrame, preferred: str | None = None) -> str:
    """
    Detects the main ID column (e.g., SK_ID_CURR) in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame with normalized columns.
    preferred : str | None, optional
        A preferred column name (already normalized). Defaults to None.

    Returns
    -------
    str
        The name of the detected ID column.

    Raises
    ------
    KeyError
        If no suitable ID column is found.
    """
    cols = list(df.columns)
    if preferred:
        cand = _normalize_col(preferred)
        if cand in df.columns:
            return cand
    candidates = [
        "SK_ID_CURR",
        "SK_ID_CLIENT",
        "SK_ID_PREV",
        "SK_ID_BUREAU",
        "CLIENT_ID",
        "CUSTOMER_ID",
        "ID",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    close = get_close_matches("SK_ID_CURR", cols, n=3, cutoff=0.6)
    hint = f" Did you mean one of: {close}?" if close else ""
    raise KeyError(
        f"No suitable ID column found. Looked for {candidates}.{hint}\nColumns present: {cols}"
    )


def aggregate_bureau(
    df: pd.DataFrame,
    id_col: str | None = "SK_ID_CURR",
    prefix: str = "BUREAU",
    numeric_stats: List[str] = ["mean", "sum", "min", "max"],
) -> pd.DataFrame:
    """
    Robust aggregation for bureau-like tables (e.g., bureau.csv) to a single row
    per primary customer ID.

    Features generated:
      - Row count per ID.
      - Numeric columns: mean, sum, min, max (configurable).
      - Categorical columns: one-hot counts (sum of dummies).

    Parameters
    ----------
    df : pd.DataFrame
        The bureau-like data to aggregate.
    id_col : str | None, optional
        The name of the primary ID column (will be normalized/detected). Defaults to "SK_ID_CURR".
    prefix : str, optional
        Prefix for the newly generated features. Defaults to "BUREAU".
    numeric_stats : List[str], optional
        List of aggregation functions for numeric columns. Defaults to ["mean", "sum", "min", "max"].

    Returns
    -------
    pd.DataFrame
        Aggregated features with one row per detected primary ID.
    """
    df = _normalize_columns(df)

    id_col_norm = _normalize_col(id_col) if id_col else None
    id_col_final = _detect_id_column(df, preferred=id_col_norm)

    df = df[~df[id_col_final].isna()].copy()

    def is_identifier(col: str) -> bool:
        c = col.upper()
        return c == id_col_final or c.startswith("SK_ID") or c.endswith("_ID")

    all_numeric = list(df.select_dtypes(include=["number", "bool"]).columns)
    num_cols = [c for c in all_numeric if not is_identifier(c)]

    cat_cols = [c for c in df.select_dtypes(include=["object", "category"]).columns]

    if num_cols:
        num_aggs = {col: numeric_stats for col in num_cols}
        num_agg = df.groupby(id_col_final).agg(num_aggs).reset_index()
        num_agg.columns = [
            id_col_final,
        ] + [f"{prefix}_{c0}_{c1}".upper() for c0, c1 in num_agg.columns[1:]]
    else:
        num_agg = df[[id_col_final]].drop_duplicates().copy()

    size_df = (
        df.groupby(id_col_final).size().rename(f"{prefix}_RECORDS_COUNT").reset_index()
    )

    if cat_cols:
        dummies = pd.get_dummies(
            df[cat_cols], prefix=[f"{prefix}_{c}" for c in cat_cols], dtype="uint16"
        )
        dummies[id_col_final] = df[id_col_final].values
        cat_agg = dummies.groupby(id_col_final, as_index=False).sum()
    else:
        cat_agg = df[[id_col_final]].drop_duplicates().copy()

    out = size_df.merge(num_agg, on=id_col_final, how="left").merge(
        cat_agg, on=id_col_final, how="left"
    )

    out = out.rename(
        columns={
            id_col_final: "SK_ID_CURR" if "SK_ID_CURR" in df.columns else id_col_final
        }
    )

    return out


def aggregate_bureau_balance(
    bb_df: pd.DataFrame,
    prefix: str = "BB",
    add_recent_windows: bool = True,
    windows: Tuple[int, ...] = (6, 12),
) -> pd.DataFrame:
    """
    Collapses bureau_balance.csv (BB) to 1 row per SK_ID_BUREAU.

    Features generated:
      - Row count, MONTHS_BALANCE stats (min, max, mean).
      - Full-history one-hot counts of STATUS (0..5, 'C', 'X').
      - Optional: Recent window (e.g., L6M, L12M) one-hot counts by STATUS.

    Parameters
    ----------
    bb_df : pd.DataFrame
        The bureau_balance data.
    prefix : str, optional
        Prefix for the newly generated features. Defaults to "BB".
    add_recent_windows : bool, optional
        Whether to calculate features for recent time windows. Defaults to True.
    windows : Tuple[int, ...], optional
        List of window sizes (in months) if `add_recent_windows` is True. Defaults to (6, 12).

    Returns
    -------
    pd.DataFrame
        Aggregated features with one row per SK_ID_BUREAU.
    """
    bb = _normalize_columns(bb_df)
    required = {"SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"}
    missing = required - set(bb.columns)
    if missing:
        raise KeyError(
            f"bureau_balance missing required columns: {missing}. Have: {bb.columns.tolist()}"
        )

    base = (
        bb.groupby("SK_ID_BUREAU")
        .agg(
            **{
                f"{prefix}_ROWS_COUNT": ("MONTHS_BALANCE", "size"),
                f"{prefix}_MONTHS_BALANCE_MIN": ("MONTHS_BALANCE", "min"),
                f"{prefix}_MONTHS_BALANCE_MAX": ("MONTHS_BALANCE", "max"),
                f"{prefix}_MONTHS_BALANCE_MEAN": ("MONTHS_BALANCE", "mean"),
            }
        )
        .reset_index()
    )

    status_dum = pd.get_dummies(bb["STATUS"], prefix=f"{prefix}_STATUS", dtype="uint16")
    status_dum["SK_ID_BUREAU"] = bb["SK_ID_BUREAU"].values
    status_full = status_dum.groupby("SK_ID_BUREAU", as_index=False).sum()

    out = base.merge(status_full, on="SK_ID_BUREAU", how="left")

    if add_recent_windows and windows:
        for w in windows:
            recent = bb[bb["MONTHS_BALANCE"] >= -(w - 1)]
            if recent.empty:
                continue
            rdum = pd.get_dummies(
                recent["STATUS"], prefix=f"{prefix}_L{w}M_STATUS", dtype="uint16"
            )
            rdum["SK_ID_BUREAU"] = recent["SK_ID_BUREAU"].values
            ragg = rdum.groupby("SK_ID_BUREAU", as_index=False).sum()
            out = out.merge(ragg, on="SK_ID_BUREAU", how="left")

    onehot_cols = [
        c
        for c in out.columns
        if c.startswith(f"{prefix}_STATUS_") or f"{prefix}_L" in c
    ]
    if onehot_cols:
        out[onehot_cols] = out[onehot_cols].fillna(0).astype("uint16")

    return out


def aggregate_pos_cash(
    pos_df: pd.DataFrame,
    id_col: str = "SK_ID_CURR",
    prefix: str = "POS",
    numeric_stats: List[str] = ["mean", "sum", "min", "max"],
) -> pd.DataFrame:
    """
    Aggregate POS_CASH_balance.csv to 1 row per SK_ID_CURR.

    Features generated:
      - Row count per ID.
      - Numeric columns: mean, sum, min, max (configurable).
      - Categorical columns: one-hot counts (sum of dummies).

    Parameters
    ----------
    pos_df : pd.DataFrame
        The POS_CASH_balance data.
    id_col : str, optional
        The primary ID column name. Defaults to "SK_ID_CURR".
    prefix : str, optional
        Prefix for the newly generated features. Defaults to "POS".
    numeric_stats : List[str], optional
        List of aggregation functions for numeric columns. Defaults to ["mean", "sum", "min", "max"].

    Returns
    -------
    pd.DataFrame
        Aggregated features with one row per SK_ID_CURR.
    """
    pos = _normalize_columns(pos_df)
    id_col = _normalize_col(id_col)

    if id_col not in pos.columns:
        raise KeyError(
            f"Expected {id_col} in POS_CASH dataset. Have: {pos.columns.tolist()}"
        )

    pos = pos[~pos[id_col].isna()].copy()

    def is_identifier(col: str) -> bool:
        c = col.upper()
        return c == id_col or c.startswith("SK_ID") or c.endswith("_ID")

    all_numeric = list(pos.select_dtypes(include=["number", "bool"]).columns)
    num_cols = [c for c in all_numeric if not is_identifier(c)]

    cat_cols = [c for c in pos.select_dtypes(include=["object", "category"]).columns]

    if num_cols:
        num_aggs = {col: numeric_stats for col in num_cols}
        num_agg = pos.groupby(id_col).agg(num_aggs).reset_index()
        num_agg.columns = [
            id_col,
        ] + [f"{prefix}_{c0}_{c1}".upper() for c0, c1 in num_agg.columns[1:]]
    else:
        num_agg = pos[[id_col]].drop_duplicates().copy()

    size_df = pos.groupby(id_col).size().rename(f"{prefix}_RECORDS_COUNT").reset_index()

    if cat_cols:
        dummies = pd.get_dummies(
            pos[cat_cols], prefix=[f"{prefix}_{c}" for c in cat_cols], dtype="uint16"
        )
        dummies[id_col] = pos[id_col].values
        cat_agg = dummies.groupby(id_col, as_index=False).sum()
    else:
        cat_agg = pos[[id_col]].drop_duplicates().copy()

    out = size_df.merge(num_agg, on=id_col, how="left").merge(
        cat_agg, on=id_col, how="left"
    )

    return out


def aggregate_credit_card_balance(ccb: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate credit_card_balance.csv to SK_ID_CURR-level features.

    Features generated:
      - Various statistics (min, max, mean, size) for balance amounts, limits,
        drawings, payments, and DPD (Days Past Due).

    Parameters
    ----------
    ccb : pd.DataFrame
        Raw credit_card_balance data.

    Returns
    -------
    pd.DataFrame
        Aggregated features with one row per SK_ID_CURR.
    """

    c = ccb.copy()
    c = _normalize_columns(c)
    if "SK_ID_CURR" not in c.columns:
        raise KeyError(
            "SK_ID_CURR not found in credit_card_balance after normalization."
        )

    grp = c.groupby("SK_ID_CURR", as_index=True)

    agg_spec = {
        "MONTHS_BALANCE": ["min", "max", "size"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max"],
        "AMT_DRAWINGS_CURRENT": ["mean", "max"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean", "max"],
        "AMT_TOTAL_RECEIVABLE": ["mean", "max"],
        "AMT_RECEIVABLE_PRINCIPAL": ["mean", "max"],
        "AMT_RECIVABLE": ["mean"],
        "AMT_INST_MIN_REGULARITY": ["mean"],
        "CNT_DRAWINGS_ATM_CURRENT": ["mean"],
        "CNT_DRAWINGS_CURRENT": ["mean"],
        "CNT_DRAWINGS_POS_CURRENT": ["mean"],
        "CNT_INSTALMENT_MATURE_CUM": ["max"],
        "SK_DPD": ["mean", "max"],
        "SK_DPD_DEF": ["mean", "max"],
    }
    # Filter spec to only include columns present in the DataFrame
    agg_spec = {k: v for k, v in agg_spec.items() if k in c.columns}

    agg = grp.agg(agg_spec)
    agg.columns = [f"CCB_{col}_{stat}".upper() for col, stat in agg.columns]

    out = agg.reset_index()
    return out


def _safe_ratio(numer: pd.Series, denom: pd.Series) -> pd.Series:
    """
    Safely compute ratio = numer / denom.

    Parameters
    ----------
    numer : pd.Series
        Numerator values.
    denom : pd.Series
        Denominator values.

    Returns
    -------
    pd.Series
        Element-wise ratio, with division-by-zero and infinite values replaced by NaN.
    """
    out = numer.astype("float64") / denom.replace(0, np.nan).astype("float64")
    return out.replace([np.inf, -np.inf], np.nan)


def aggregate_installments_payments(ins: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate installments_payments.csv to SK_ID_CURR-level features.

    Features generated include:
      - Payment differences (over/under-payment) and ratios (paid vs. due).
      - Days difference (late/early payment days).
      - Counts and various statistics (mean, min, max, sum) of installment numbers,
        days, and amounts.

    Parameters
    ----------
    ins : pd.DataFrame
        Raw installments_payments data with multiple rows per loan/customer.

    Returns
    -------
    pd.DataFrame
        One row per SK_ID_CURR with aggregated statistics.
    """
    i = ins.copy()
    i = _normalize_columns(i)
    if "SK_ID_CURR" not in i.columns:
        raise KeyError(
            "SK_ID_CURR not found in installments_payments after normalization."
        )

    if {"AMT_PAYMENT", "AMT_INSTALMENT"}.issubset(i.columns):
        i["PAYMENT_DIFF"] = i["AMT_PAYMENT"] - i["AMT_INSTALMENT"]
        i["PAYMENT_RATIO"] = _safe_ratio(i["AMT_PAYMENT"], i["AMT_INSTALMENT"])
    if {"DAYS_ENTRY_PAYMENT", "DAYS_INSTALMENT"}.issubset(i.columns):
        i["DAYS_PAYMENT_DIFF"] = i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]

    grp = i.groupby("SK_ID_CURR", as_index=True)

    agg_spec = {
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "NUM_INSTALMENT_NUMBER": ["max"],
        "DAYS_INSTALMENT": ["mean", "min", "max"],
        "DAYS_ENTRY_PAYMENT": ["mean", "min", "max"],
        "AMT_INSTALMENT": ["mean", "sum"],
        "AMT_PAYMENT": ["mean", "sum"],
        "PAYMENT_DIFF": ["mean", "min", "max"],
        "PAYMENT_RATIO": ["mean", "min", "max"],
        "DAYS_PAYMENT_DIFF": ["mean", "min", "max"],
    }
    agg_spec = {k: v for k, v in agg_spec.items() if k in i.columns}

    agg = grp.agg(agg_spec)
    agg.columns = [f"INS_{col}_{stat}".upper() for col, stat in agg.columns]

    return agg.reset_index()


def safe_merge(base: pd.DataFrame, *blocks: Tuple[pd.DataFrame | None]) -> pd.DataFrame:
    """
    Safely merges a base DataFrame with multiple feature blocks on 'SK_ID_CURR',
    handling duplicate column names in the blocks by renaming them.

    Parameters
    ----------
    base : pd.DataFrame
        The primary DataFrame (e.g., application_train/test). Must have 'SK_ID_CURR'.
    *blocks : Tuple[pd.DataFrame | None]
        Feature DataFrames to merge.

    Returns
    -------
    pd.DataFrame
        The merged DataFrame.
    """
    out = base.copy()
    for i, blk in enumerate(blocks, start=1):
        if blk is None or blk.empty:
            continue
        if "SK_ID_CURR" not in blk.columns:
            raise KeyError(
                f"Feature block {i} is missing the required 'SK_ID_CURR' column for merging."
            )

        dupes = set(out.columns) & set(blk.columns) - {"SK_ID_CURR"}

        if dupes:
            blk = blk.rename(columns={c: f"{c}__BLK{i}" for c in dupes})

        out = out.merge(blk, on="SK_ID_CURR", how="left")
    return out
