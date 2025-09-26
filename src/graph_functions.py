import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.impute import SimpleImputer
from scipy.stats import zscore
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import phik
from phik.report import plot_correlation_matrix
from phik import phik_matrix

try:
    from IPython.display import display
except ImportError:

    def display(df):
        print(df.to_string())


sns.set_style("whitegrid")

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

        if train_df[c].notna().sum() < 2:
            print(f"{c}: skipped clipping (not enough non-null values)")
            continue

        lower = train_df[c].quantile(lower_q) if lower_q is not None else None
        upper = train_df[c].quantile(upper_q) if upper_q is not None else None

        before = train_df[c].copy()

        train_df.loc[:, c] = train_df[c].clip(lower=lower, upper=upper)
        n_changed = (before != train_df[c]).sum()

        print(f"{c}: clipped {n_changed} values (lower={lower}, upper={upper})")

    return train_df


def plot_boxplots(df, cols, n=12, figsize=(16, 12), title="Outlier Inspection"):
    """
    Show boxplots for a sample of numeric columns (useful to inspect outliers).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with features.
    cols : list
        List of column names to plot.
    n : int
        Number of columns to plot (sample from cols).
    figsize : tuple
        Figure size.
    title : str
        Main title for the figure.
    """
    sample_cols = cols[:n]
    ncols = 4
    nrows = (len(sample_cols) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=figsize, constrained_layout=True
    )

    palette = sns.color_palette("viridis", n_colors=n)

    for ax, col, color in zip(axes.ravel(), sample_cols, palette):
        sns.boxplot(x=df[col], ax=ax, color=color, fliersize=2)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
    for ax in axes.ravel()[len(sample_cols) :]:
        ax.remove()

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.show()


def plot_target_distribution(
    y: pd.Series, title: str = "Target Distribution"
) -> pd.DataFrame:
    """
    Plot the distribution of the TARGET variable (0 = non-default, 1 = default).

    Parameters
    ----------
    y : pd.Series
        Series containing the TARGET column (binary: 0 = non-default, 1 = default).
    title : str, optional
        Title of the plot (default = "Target Distribution").

    Returns
    -------
    pd.DataFrame
        DataFrame with target values and their percentage distribution.
    """
    df_plot = y.value_counts(normalize=True).sort_index().reset_index()
    df_plot.columns = ["TARGET", "percentage"]
    df_plot["percentage"] *= 100

    plt.figure(figsize=(5, 4))
    ax = sns.barplot(
        data=df_plot,
        x="TARGET",
        y="percentage",
        hue="TARGET",
        palette="viridis",
        legend=False,
    )

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.1f}%",
                (p.get_x() + p.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=10,
            )

    sns.despine(top=True, right=True)

    ax.set_title(title)
    ax.set_xlabel("TARGET")
    ax.set_ylabel("Percentage")

    custom_lines = [
        Line2D([0], [0], color=sns.color_palette("viridis")[1], lw=4),
        Line2D([0], [0], color=sns.color_palette("viridis")[-3], lw=4),
    ]
    ax.legend(custom_lines, ["Non-Default (0)", "Default (1)"], title="Class")

    plt.show()

    return df_plot


def plot_numeric_panel(
    df: pd.DataFrame, features: list, cols: int = 3, bins: int = 50
) -> None:
    """
    ONE big figure: histograms (+KDE) for selected numeric features.
    Histograms use viridis palette, KDE line is red.
    """
    feats = [f for f in features if f in df.columns]
    if not feats:
        print("[info] No numeric features found.")
        return

    n = len(feats)
    rows = int(np.ceil(n / cols))
    palette = sns.color_palette("viridis", n_colors=n)

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col, color in zip(axes, feats, palette):
        x = df[col].dropna()
        if x.empty:
            ax.set_visible(False)
            continue
        nb = bins if x.nunique() > 2 else min(5, x.nunique())
        sns.histplot(x, bins=nb, color=color, ax=ax, stat="density", alpha=0.7)
        sns.kdeplot(x, color="red", ax=ax, lw=1.5)
        ax.set_title(col, fontsize=10, weight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(ax=ax, top=True, right=True)

    for ax in axes[len(feats) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Univariate — Selected Numeric Features", fontsize=16, weight="bold", y=1
    )
    plt.tight_layout()
    plt.show()


def plot_categorical_panel(
    df: pd.DataFrame, features: list, cols: int = 3, top_n: int = 8
) -> None:
    """
    ONE big figure: horizontal bar charts (top_n %) for selected categorical features.
    """
    feats = [f for f in features if f in df.columns]
    if not feats:
        print("[info] No categorical features found.")
        return

    n = len(feats)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 3.8 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, feats):
        vc = (df[col].astype("object").value_counts(normalize=True) * 100).head(top_n)
        if vc.empty:
            ax.set_visible(False)
            continue
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(vc)))
        ax.barh(vc.index.astype(str), vc.values, color=colors)
        for i, v in enumerate(vc.values):
            ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_title(col, fontsize=10, weight="bold")
        ax.set_xlabel("Percentage (%)")
        ax.set_ylabel("")
        sns.despine(ax=ax, top=True, right=True, left=False)

    for ax in axes[len(feats) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Univariate — Selected Categorical Features", fontsize=16, weight="bold", y=1
    )
    plt.tight_layout()
    plt.show()


def plot_bivariate_categoricals(
    df: pd.DataFrame, target: str, cat_features: list, cols: int = 4, top_n: int = 8
) -> None:
    """
    Plot proportional distributions of categorical features against a binary target.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the features and target.
    target : str
        Target column name (usually binary: 0 = non-default, 1 = default).
    cat_features : list
        List of categorical features to plot.
    cols : int, optional (default=4)
        Number of subplot columns.
    top_n : int, optional (default=8)
        Number of most frequent categories to display per feature.
        Less frequent categories are dropped from the plot.

    Notes
    -----
    - Bars show the percentage distribution of `target` within each category.
    - One shared legend is placed on the right side of the figure.
    """
    feats = [f for f in cat_features if f in df.columns]
    if not feats:
        print("[info] No categorical features found.")
        return

    hue_order = (
        sorted(df[target].dropna().unique())
        if df[target].dropna().nunique() == 2
        else None
    )

    n = len(feats)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, feats):
        top_levels = df[col].value_counts().head(top_n).index
        temp = df[df[col].isin(top_levels)]

        ct = pd.crosstab(temp[col], temp[target], normalize="index") * 100
        prop = ct.reset_index().melt(
            id_vars=col, var_name=target, value_name="percentage"
        )

        sns.barplot(
            data=prop,
            x="percentage",
            y=col,
            hue=target,
            hue_order=hue_order,
            palette="viridis",
            ax=ax,
        )

        for p in ax.patches:
            width = p.get_width()
            if np.isfinite(width) and width > 0:
                ax.text(
                    width + 0.8,
                    p.get_y() + p.get_height() / 2,
                    f"{width:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=8,
                )

        ax.set_title(col, fontsize=10, weight="bold")
        ax.set_xlabel("Percentage (%)")
        ax.set_ylabel("")
        ax.set_xlim(0, 100)
        sns.despine(ax=ax, top=True, right=True)

        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    for ax in axes[len(feats) :]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="TARGET",
        loc="center left",
        bbox_to_anchor=(1, 1),
        frameon=True,
    )

    fig.suptitle(
        "Proportional Key Categorical Features vs. Non-Default/Default",
        fontsize=18,
        weight="bold",
        y=1,
    )
    plt.tight_layout()
    plt.show()


def plot_default_rate_by_category(
    df: pd.DataFrame,
    target: str,
    cat_features: list,
    cols: int = 4,
    top_n: int = 8,
) -> None:
    """
    Plot default rate (%) by category for each categorical feature.

    - Default rate = 100 * mean(target) within the category.
    - Shows top_n most frequent categories per feature.
    - Uses viridis consistently and avoids the seaborn 'palette without hue' warning.
    """
    feats = [c for c in cat_features if c in df.columns]
    if not feats:
        print("[info] No categorical features to plot.")
        return

    n = len(feats)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, feats):
        top_levels = df[col].value_counts(dropna=False).head(top_n).index
        dsub = df[df[col].isin(top_levels)].copy()

        agg = (
            dsub.groupby(col, dropna=False)[target]
            .agg(rate=lambda s: s.mean() * 100, n="size")
            .reset_index()
            .sort_values("rate", ascending=False)
        )
        agg[col] = agg[col].astype(str)

        sns.barplot(
            data=agg,
            x="rate",
            y=col,
            hue=col,
            palette="viridis",
            dodge=False,
            legend=False,
            ax=ax,
        )

        for p, (_, r) in zip(ax.patches, agg.iterrows()):
            val = p.get_width()
            ax.text(
                val + 0.4,
                p.get_y() + p.get_height() / 2,
                f"{val:.1f}%  (n={int(r['n'])})",
                va="center",
                ha="left",
                fontsize=8,
            )

        ax.set_title(col, fontsize=10, weight="bold")
        ax.set_xlabel("Default rate (%)")
        ax.set_ylabel("")
        ax.set_xlim(left=0)
        sns.despine(ax=ax, top=True, right=True)

    for ax in axes[len(feats) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Default Rate by Category (Bivariate)", fontsize=16, weight="bold", y=1.02
    )
    plt.tight_layout()
    plt.show()


def plot_binned_default_rate_lines(
    df: pd.DataFrame,
    target: str,
    num_features: list,
    *,
    bins: int = 10,
    min_unique: int = 20,
    winsor: float | None = 0.01,
    drop_small_bins: int = 200,
    title: str = "Binned Default Rate (Numeric → TARGET)",
    cols: int = 3,
) -> None:
    """
    For each numeric feature:
      - (Optionally) winsorize tails.
      - Bin values (quantiles preferred).
      - Compute default rate (%) and n per bin.
      - Plot a line (with markers) across bins, annotated with % and n.
    """
    try:
        cols = int(cols)
        assert cols >= 1
    except Exception:
        raise ValueError(f"`cols` must be a positive integer, got: {cols!r}")

    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found.")
    y = pd.to_numeric(df[target], errors="coerce")
    if y.dropna().nunique() > 2:
        raise ValueError(f"Target '{target}' should be binary (0/1).")

    feats = [c for c in num_features if c in df.columns]
    if not feats:
        print("[info] No numeric features found to plot.")
        return

    num_df = df[feats].apply(pd.to_numeric, errors="coerce")

    nplots = len(feats)
    rows = int(np.ceil(nplots / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, feats):
        s = num_df[col].astype(float)

        if s.dropna().shape[0] < drop_small_bins:
            ax.set_visible(False)
            continue

        if winsor is not None and 0 < winsor < 0.5 and s.notna().sum() > 0:
            lo, hi = s.quantile([winsor, 1 - winsor])
            s = s.clip(lo, hi)

        ser = s.dropna()

        if ser.nunique() >= min_unique:
            b = pd.qcut(ser, q=bins, duplicates="drop")
        else:
            nb = min(bins, max(2, int(ser.nunique())))
            b = pd.cut(ser, bins=nb)

        tmp = pd.DataFrame({col: s, target: y})
        tmp["bin"] = pd.Series(index=tmp.index, dtype="object")
        tmp.loc[ser.index, "bin"] = b.astype(str)
        tmp.loc[tmp[col].isna(), "bin"] = "Missing"

        grp = (
            tmp.groupby("bin", dropna=False)[target]
            .agg(rate=lambda x: 100 * x.mean(), n="size")
            .reset_index()
        )

        non_missing = grp[grp["bin"] != "Missing"].copy()
        try:
            lefts = non_missing["bin"].str.extract(r"[\[\(]([^,]+),")[0].astype(float)
            non_missing = (
                non_missing.assign(_left=lefts)
                .sort_values("_left")
                .drop(columns="_left")
            )
            grp = pd.concat([non_missing, grp[grp["bin"] == "Missing"]], axis=0)
        except Exception:
            pass

        grp = grp[grp["n"] >= drop_small_bins]
        if grp.empty:
            ax.set_visible(False)
            continue

        colors = sns.color_palette("viridis", len(grp))
        ax.plot(range(len(grp)), grp["rate"], marker="o", color=colors[-1], linewidth=2)
        ax.scatter(range(len(grp)), grp["rate"], c=colors, s=55, zorder=3)

        for i, r in grp.iterrows():
            ax.text(
                i,
                r["rate"] + 0.3,
                f"{r['rate']:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
            ax.text(
                i,
                max(0, r["rate"] - 0.3),
                f"n={int(r['n'])}",
                ha="center",
                va="top",
                fontsize=8,
                color="#555",
            )

        ax.set_title(col, fontsize=11, weight="bold")
        ax.set_xlabel("Bins (low to high)")
        ax.set_ylabel("Default rate (%)")
        ax.set_xticks(range(len(grp)))
        ax.set_xticklabels(grp["bin"], rotation=30, ha="right")
        ax.set_ylim(0, max(5, grp["rate"].max() * 1.2))
        sns.despine(ax=ax, top=True, right=True)

    for ax in axes[len(feats) :]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=18, weight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def plot_ccb_usage_vs_default(
    df: pd.DataFrame,
    *,
    target: str = "TARGET",
    balance_col: str = "CCB_AMT_BALANCE_MEAN",
    limit_col: str = "CCB_AMT_CREDIT_LIMIT_ACTUAL_MEAN",
    drawings_col: str | None = "CCB_AMT_DRAWINGS_CURRENT_MEAN",
    bins: int = 8,
    clip_util: tuple[float, float] = (0.0, 1.2),
    clip_intensity: tuple[float, float] = (0.0, 0.6),
    min_bin_n: int = 100,
    show_intensity: bool = True,
) -> None:
    """
    Plot default rate (%) by binned credit-card usage.

    - Left chart: default rate by Utilization = balance / limit.
    - Right chart (optional): default rate by Spend intensity = drawings / limit.

    Bars are annotated with '<rate>% (n=...)'. Viridis palette is used.
    Rows with non-positive `limit` or missing values are dropped.
    """
    needed = [target, balance_col, limit_col]
    if drawings_col:
        needed.append(drawings_col)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in df: {missing}")

    work = df[
        [target, balance_col, limit_col] + ([drawings_col] if drawings_col else [])
    ].copy()

    work = work.replace([np.inf, -np.inf], np.nan)
    work = work[work[limit_col] > 0].dropna(subset=[target, balance_col, limit_col])

    work["UTIL"] = (work[balance_col] / work[limit_col]).clip(*clip_util)
    if drawings_col:
        work = work.dropna(subset=[drawings_col])
        work["INTENS"] = (work[drawings_col] / work[limit_col]).clip(*clip_intensity)

    ncols = 2 if (show_intensity and drawings_col) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 4.5))
    if ncols == 1:
        axes = [axes]

    def _binned_bar(ax, series, title, clip_range):
        edges = np.linspace(clip_range[0], clip_range[1], bins + 1)
        labels = pd.IntervalIndex.from_breaks(edges).astype(str)

        tmp = pd.DataFrame({target: work[target].values, "v": series.values})
        tmp["bin"] = pd.cut(tmp["v"], bins=edges, include_lowest=True)
        grp = (
            tmp.groupby("bin", observed=True)
            .agg(n=(target, "size"), rate=(target, "mean"))
            .reset_index()
        )
        grp = grp[grp["n"] >= min_bin_n]
        grp["rate_pct"] = grp["rate"] * 100
        grp["bin_str"] = grp["bin"].astype(str)

        pal = sns.color_palette("viridis", len(grp))
        sns.barplot(
            data=grp,
            x="bin_str",
            y="rate_pct",
            hue="bin_str",
            palette=pal,
            legend=False,
            ax=ax,
        )

        for i, r in grp.iterrows():
            ax.text(
                i,
                r["rate_pct"] + max(0.3, r["rate_pct"] * 0.02),
                f"{r['rate_pct']:.1f}%\n(n={int(r['n'])})",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_xlabel("Bins (low → high)")
        ax.set_ylabel("Default rate (%)")
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_ylim(0, max(1.1 * grp["rate_pct"].max(), 5))
        for tick in ax.get_xticklabels():
            tick.set_rotation(35)
        sns.despine(ax=ax, top=True, right=True)

    _binned_bar(
        axes[0],
        work["UTIL"],
        f"Default rate by Utilization",
        clip_util,
    )

    if ncols == 2:
        _binned_bar(
            axes[1],
            work["INTENS"],
            f"Default rate by Spend intensity",
            clip_intensity,
        )

    fig.suptitle(
        "Credit-card Usage vs Default (Bivariate)", fontsize=16, weight="bold", y=1.03
    )
    plt.tight_layout()
    plt.show()


def plot_bivariate_numerics(
    df: pd.DataFrame,
    target: str,
    num_features: list,
    *,
    cols: int = 3,
    quantiles: int = 10,
    min_unique: int = 20,
    show_counts: bool = True,
    winsor: float | None = None,
    title: str = "Default Rate by Numeric Feature (Bivariate)",
) -> None:
    """
    Plot default rate (%) across value bins for multiple numeric features.

    Parameters
    ----------
    df : DataFrame
        Must contain `target` and `num_features`.
    target : str
        Binary target (0/1). Uses mean(target) as default rate.
    num_features : list[str]
        Numeric columns to plot.
    cols : int
        Number of subplot columns.
    quantiles : int
        Number of quantile bins (e.g., 10 = deciles). Falls back gracefully.
    min_unique : int
        If a feature has fewer than this many unique values, use equal-width bins.
    show_counts : bool
        Annotate each bar with sample size in the bin.
    winsor : float | None
        If provided, clip both tails at this quantile (e.g., 0.01 → 1%/99%).
    title : str
        Figure title.
    """
    feats = [
        c
        for c in num_features
        if c in df.columns and np.issubdtype(df[c].dtype, np.number)
    ]
    if not feats:
        print("[info] No numeric features found to plot.")
        return

    n = len(feats)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    ylab = "Default rate (%)"

    for ax, col in zip(axes, feats):
        s = df[col].copy()

        if winsor is not None and 0 < winsor < 0.5:
            lo = s.quantile(winsor)
            hi = s.quantile(1 - winsor)
            s = s.clip(lower=lo, upper=hi)

        try:
            if s.dropna().nunique() >= min_unique:
                binned = pd.qcut(s, q=quantiles, duplicates="drop")
            else:
                binned = pd.cut(s, bins=min(quantiles, s.dropna().nunique()))
        except Exception:
            binned = s

        tmp = pd.DataFrame({col: binned, target: df[target]})
        tmp[col] = tmp[col].astype("object")
        tmp.loc[tmp[col].isna(), col] = "Missing"

        grp = (
            tmp.groupby(col, dropna=False)[target].agg(["mean", "count"]).reset_index()
        )
        grp = grp.sort_values(col)

        grp["default_pct"] = grp["mean"] * 100
        grp["label"] = grp["default_pct"].round(1).astype(str) + "%"

        colors = sns.color_palette("viridis", len(grp))

        ax.barh(
            grp[col].astype(str), grp["default_pct"], color=colors, edgecolor="none"
        )

        for y, v in enumerate(grp["default_pct"].values):
            ax.text(v + 0.2, y, grp["label"].iloc[y], va="center", fontsize=9)

        if show_counts:
            for y, n_in_bin in enumerate(grp["count"].values):
                ax.text(
                    0.2, y, f"(n={n_in_bin})", va="center", fontsize=8, color="#FFFFFF"
                )

        ax.set_title(col, fontsize=11, weight="bold")
        ax.set_xlabel(ylab)
        ax.set_ylabel("")
        ax.set_xlim(0, max(10, grp["default_pct"].max() * 1.15))
        sns.despine(ax=ax, top=True, right=True)

    for ax in axes[len(feats) :]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=18, weight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def top_20_spearman_correlation_with_target(
    df: pd.DataFrame,
    target: str = "TARGET",
    method: str = "spearman",
    top_n: int = 20,
    figsize: tuple = (10, 6),
) -> pd.Series:
    """
    Compute and visualize correlations of numeric features with the target.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing features and target.
    target : str, default="TARGET"
        Target column name.
    method : str, default="spearman"
        Correlation method ("pearson" or "spearman").
    top_n : int, default=20
        Number of top features to show in the barplot.
    figsize : tuple, default=(10,6)
        Figure size for barplot.

    Returns
    -------
    correlations : pd.Series
        Sorted correlations of numeric features with the target.
    """

    num_df = df.select_dtypes(include=["number"])

    if target not in num_df.columns:
        raise ValueError(f"Target '{target}' must be numeric and in dataframe")

    corr = (
        num_df.corr(method=method)[target]
        .drop(target)
        .sort_values(key=abs, ascending=False)
    )

    plt.figure(figsize=figsize)
    sns.barplot(
        x=corr.head(top_n).values, y=corr.head(top_n).index, palette="viridis_r"
    )
    plt.title(
        f"Top {top_n} {method.title()} Correlations with {target}",
        fontsize=14,
        weight="bold",
    )
    plt.xlabel("Correlation")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    return corr


def _infer_interval_cols(
    df: pd.DataFrame,
    target: str,
    treat_small_card_target_as_cat: bool = True,
    cat_threshold: int = 10,
):
    """
    Build interval_cols for phik:
    - all numeric columns are candidates
    - if target is numeric but has small cardinality (e.g., 0/1), keep it CATEGORICAL (exclude from interval_cols)
    """
    interval_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in interval_cols and treat_small_card_target_as_cat:
        nunique = df[target].nunique(dropna=True)
        if nunique <= cat_threshold:
            interval_cols.remove(target)
    return interval_cols


def phik_with_target(
    df: pd.DataFrame,
    target: str = "TARGET",
    top_n: int = 20,
    bins: int | dict | None = None,
):
    """
    Compute Phi_k association of all features with target and plot the top ones.
    Works with numeric & categorical without encoding.
    """
    work = df.copy()
    nunique = work.nunique(dropna=False)
    keep = nunique[nunique > 1].index
    work = work[keep]

    if target not in work.columns:
        raise ValueError(f"Target '{target}' not found in df.")

    interval_cols = _infer_interval_cols(work, target)

    if bins is None:
        phi_k = work.phik_matrix(interval_cols=interval_cols)
    else:
        phi_k = work.phik_matrix(interval_cols=interval_cols, bins=bins)

    tgt_assoc = (
        phi_k[target].drop(index=target, errors="ignore").sort_values(ascending=False)
    )

    top = tgt_assoc.head(top_n)
    plot_df = top.reset_index()
    plot_df.columns = ["feature", "value"]

    norm = plt.Normalize(plot_df["value"].min(), plot_df["value"].max())
    color_list = [mcolors.to_hex(cm.viridis_r(norm(v))) for v in plot_df["value"]]
    palette = dict(zip(plot_df["feature"], color_list))

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=plot_df,
        x="value",
        y="feature",
        hue="feature",
        dodge=False,
        palette=palette,
        legend=False,
    )
    plt.title(
        f"Top {top_n} Phi_K associations with {target}",
        fontsize=14,
        weight="bold",
    )
    plt.xlabel("$\\phi_k$ (0–1)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    return phi_k, tgt_assoc


def phik_heatmap(
    df: pd.DataFrame,
    features: list[str] | None = None,
    bins: int | dict | None = None,
    figsize: tuple = (12, 9),
    decimals: int = 2,
):
    """
    Half-matrix Phi_k heatmap (mixed types). Annotates correlation values.
    """
    work = df.copy()
    if features is not None:
        features = [f for f in features if f in work.columns]
        work = work[features]

    target_guess = "TARGET" if "TARGET" in work.columns else None
    interval_cols = (
        _infer_interval_cols(work, target_guess)
        if target_guess
        else work.select_dtypes(include=[np.number]).columns.tolist()
    )

    if bins is None:
        phi_k = work.phik_matrix(interval_cols=interval_cols)
    else:
        phi_k = work.phik_matrix(interval_cols=interval_cols, bins=bins)

    mask = np.triu(np.ones_like(phi_k, dtype=bool))

    plt.figure(figsize=figsize)
    ax = sns.heatmap(
        phi_k.round(decimals),
        cmap="viridis_r",
        vmin=0,
        vmax=1,
        mask=mask,
        annot=True,
        fmt=f".{decimals}f",
        square=True,
        cbar_kws={"shrink": 0.8},
        annot_kws={"fontsize": 9},
    )
    ax.set_title("Phi_K Association Heatmap", fontsize=14, weight="bold")
    plt.tight_layout()
    plt.show()

    return phi_k
