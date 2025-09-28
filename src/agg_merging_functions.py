import pandas as pd
import unicodedata
from difflib import get_close_matches
import re
import pandas as pd
import unicodedata
from difflib import get_close_matches


def _normalize_col(name: str) -> str:
    if not isinstance(name, str):
        name = str(name)
    name = name.replace("\ufeff", "")
    name = unicodedata.normalize("NFKC", name)
    name = "_".join(name.strip().split())
    return name.upper()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [_normalize_col(c) for c in df.columns]
    return df


def _detect_id_column(df: pd.DataFrame, preferred: str | None = None) -> str:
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
    numeric_stats: list[str] = ["mean", "sum", "min", "max"],
) -> pd.DataFrame:
    """
    Robust aggregation for bureau-like tables:
      - Auto-normalizes column names.
      - Auto-detects ID column if not found.
      - Numeric cols -> mean/sum/min/max (configurable)
      - Categorical cols -> one-hot counts
      - Adds total row count per ID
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
        flat_cols = [id_col_final]
        for col, stat in [
            (c0, c1) for (c0, c1) in num_agg.columns if c0 != id_col_final
        ]:
            flat_cols.append(f"{prefix}_{col}_{stat}".upper())
        num_agg.columns = [id_col_final] + flat_cols[1:]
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


import pandas as pd


def aggregate_bureau_balance(
    bb_df: pd.DataFrame,
    prefix: str = "BB",
    add_recent_windows: bool = True,
    windows: tuple[int, ...] = (6, 12),
) -> pd.DataFrame:
    """
    Collapse bureau_balance to 1 row per SK_ID_BUREAU:
      - {prefix}_ROWS_COUNT
      - {prefix}_MONTHS_BALANCE_MIN / MAX / MEAN
      - one-hot counts of STATUS (0..5, 'C', 'X')
      - optional recent windows (e.g., L6M, L12M) one-hot counts by STATUS
    """
    bb = _normalize_columns(bb_df)
    required = {"SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"}
    missing = required - set(bb.columns)
    if missing:
        raise KeyError(
            f"bureau_balance missing: {missing}. Have: {bb.columns.tolist()}"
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
    numeric_stats: list[str] = ["mean", "sum", "min", "max"],
) -> pd.DataFrame:
    """
    Aggregate POS_CASH_balance.csv to 1 row per SK_ID_CURR:
      - Row count
      - Numeric cols -> mean/sum/min/max
      - Categorical cols -> one-hot counts
    """
    pos = _normalize_columns(pos_df)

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
        flat_cols = [id_col]
        for col, stat in [(c0, c1) for (c0, c1) in num_agg.columns if c0 != id_col]:
            flat_cols.append(f"{prefix}_{col}_{stat}".upper())
        num_agg.columns = flat_cols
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
    """Aggregate credit_card_balance.csv to SK_ID_CURR-level features."""

    c = ccb.copy()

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
    agg_spec = {k: v for k, v in agg_spec.items() if k in c.columns}

    agg = grp.agg(agg_spec)
    agg.columns = [f"CCB_{col}_{stat}".upper() for col, stat in agg.columns]

    out = agg.reset_index()
    return out


import pandas as pd
import numpy as np


def _safe_ratio(numer, denom):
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

    Parameters
    ----------
    ins : pd.DataFrame
        Raw installments_payments data with multiple rows per loan/customer.

    Returns
    -------
    pd.DataFrame
        One row per SK_ID_CURR with aggregated statistics:
          - Counts and max of installments
          - Mean/min/max of scheduled vs. actual payment days
          - Sums/means of installment amounts and payments
          - Payment differences (over/under-payment)
          - Ratios (paid vs. due, days late/early)
    """
    i = ins.copy()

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


def safe_merge(base, *blocks):
    out = base.copy()
    for i, blk in enumerate(blocks, start=1):
        if blk is None or blk.empty:
            continue
        dupes = set(out.columns) & set(blk.columns) - {"SK_ID_CURR"}
        if dupes:
            blk = blk.rename(columns={c: f"{c}__blk{i}" for c in dupes})
        out = out.merge(blk, on="SK_ID_CURR", how="left")
    return out
