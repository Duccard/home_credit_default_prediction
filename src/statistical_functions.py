# === Imports ===
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
import statsmodels.api as sm
import statsmodels.formula.api as smf

# analysis_script.py


def main(data_path: str):
    data_df = pd.read_parquet(data_path)  # Load data into local variable data_df

    # Pass data_df to all analysis functions
    H1_income(data_df)
    H2_age(data_df)
    H3_prev_status(data_df)
    H4_bureau_debt(data_df)
    H5_ext_sources(data_df)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", required=True, help="Path to cleaned dataset (parquet/csv)"
    )
    args = ap.parse_args()
    main(args.data)


# ========= Helpers =========


def safe_sample(x, n=5000, random_state=42):
    x = pd.Series(x).dropna()
    if len(x) > n:
        return x.sample(n, random_state=random_state)
    return x


def cohens_d(x, y):
    x = pd.Series(x).dropna()
    y = pd.Series(y).dropna()
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    return (x.mean() - y.mean()) / pooled


def rank_biserial_from_u(U, nx, ny):
    return 1 - (2 * U) / (nx * ny)


def cramers_v(confusion):
    chi2 = stats.chi2_contingency(confusion)[0]
    n = confusion.values.sum()
    r, k = confusion.shape
    return np.sqrt(chi2 / (n * (min(k - 1, r - 1))))


def ci_mean_diff(x, y, alpha=0.05):
    c = CompareMeans(DescrStatsW(x), DescrStatsW(y))
    return c.tconfint_diff(alpha=alpha, usevar="unequal")


def wilson_ci(successes, n, alpha=0.05):
    lo, hi = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return lo, hi


def two_proportion_test(success_a, n_a, success_b, n_b):
    count = np.array([success_a, success_b])
    nobs = np.array([n_a, n_b])
    stat, p = proportions_ztest(count, nobs)
    p1_lo, p1_hi = wilson_ci(success_a, n_a)
    p2_lo, p2_hi = wilson_ci(success_b, n_b)
    diff = success_a / n_a - success_b / n_b
    # Conservative Newcombe-Wilson diff CI combination
    diff_lo = diff - np.sqrt(
        (success_a / n_a - p1_lo) ** 2 + (p2_hi - success_b / n_b) ** 2
    )
    diff_hi = diff + np.sqrt(
        (p1_hi - success_a / n_a) ** 2 + (success_b / n_b - p2_lo) ** 2
    )
    return stat, p, (diff_lo, diff_hi)


# --- NEW: mean ± 95% CI plot (MODIFIED to accept data_df) ---
def plot_mean_ci_by_target(data_df, var_name, log_scale=False):
    colors = sns.color_palette("viridis", 2)
    rows = []
    for t in [0, 1]:
        # Use data_df instead of global df
        s = data_df.loc[data_df["TARGET"] == t, var_name].dropna()
        n = len(s)
        mean = s.mean() if n else np.nan
        se = s.sem() if n > 1 else np.nan
        if n > 1 and np.isfinite(se):
            lo, hi = stats.t.interval(0.95, df=n - 1, loc=mean, scale=se)
        else:
            lo, hi = np.nan, np.nan
        rows.append({"TARGET": t, "n": n, "mean": mean, "lo": lo, "hi": hi})

    g = pd.DataFrame(rows)
    x = np.arange(len(g))
    y = g["mean"].values
    yerr = np.vstack([y - g["lo"].values, g["hi"].values - y])
    fig, ax = plt.subplots()
    ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=6, linestyle="none", color=colors[1])
    ax.set_xticks(x, labels=g["TARGET"].astype(str))
    ax.set_xlabel("TARGET (0=non-default, 1=default)")
    ax.set_ylabel(var_name)
    if log_scale:
        ax.set_yscale("log")
    ax.set_title(f"{var_name}: mean ± 95% CI by TARGET")
    plt.show()


def decide_test(data_df, x0, x1, var_name, log_scale=False):
    # Assumption checks
    s0, s1 = safe_sample(x0), safe_sample(x1)
    sh0 = stats.shapiro(s0) if len(s0) >= 3 else None
    sh1 = stats.shapiro(s1) if len(s1) >= 3 else None
    lev = stats.levene(x0, x1, center="median")

    normal_ok = (sh0 is not None and sh0.pvalue > 0.05) and (
        sh1 is not None and sh1.pvalue > 0.05
    )
    equal_var_ok = lev.pvalue > 0.05

    if normal_ok and equal_var_ok:
        test_name = "t-test (equal var)"
        stat, p = stats.ttest_ind(x0, x1, equal_var=True, nan_policy="omit")
        effect = cohens_d(x1, x0)  # positive => TARGET=1 has higher mean
        ci = ci_mean_diff(x1, x0)  # mean(default) - mean(non-default)
    else:
        test_name = "Mann–Whitney U"
        stat, p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        nx, ny = len(pd.Series(x1).dropna()), len(pd.Series(x0).dropna())
        effect = rank_biserial_from_u(stat, nx, ny)
        ci = (np.nan, np.nan)

    print(f"\n[{var_name}]")
    print(
        "  Normality p-values:",
        f"T0={sh0.pvalue:.4g}" if sh0 else "T0=NA",
        f"T1={sh1.pvalue:.4g}" if sh1 else "T1=NA",
    )
    print(f"  Levene p-value: {lev.pvalue:.4g}")
    print(f"  Test: {test_name}  stat={stat:.4g}  p={p:.4g}")
    print(
        f"  Effect size: {'Cohen d' if 't-test' in test_name else 'Rank-biserial'} = {effect:.3f}"
    )
    if not np.isnan(ci[0]):
        print(
            f"  95% CI (mean diff: default - non-default): [{ci[0]:.4g}, {ci[1]:.4g}]"
        )

    # === CI plot instead of boxplot (Pass data_df) ===
    plot_mean_ci_by_target(data_df, var_name, log_scale=log_scale)


# ========= H1. Income & Default Risk (MODIFIED) =========
def H1_income(data_df):
    var = "APP_AMT_INCOME_TOTAL"
    x0 = data_df.loc[data_df["TARGET"] == 0, var]
    x1 = data_df.loc[data_df["TARGET"] == 1, var]
    decide_test(data_df, x0, x1, var, log_scale=True)


# ========= H2. Age & Default Risk (MODIFIED) =========
def H2_age(data_df):
    var = "APP_DAYS_BIRTH_YEARS"
    x0 = data_df.loc[data_df["TARGET"] == 0, var]
    x1 = data_df.loc[data_df["TARGET"] == 1, var]
    decide_test(data_df, x0, x1, var, log_scale=False)

    # Use data_df
    model = smf.logit("TARGET ~ APP_DAYS_BIRTH_YEARS", data=data_df).fit(disp=False)
    OR = np.exp(model.params)
    CI = np.exp(model.conf_int())
    print("\nLogit (Age → TARGET) ORs:")
    print(pd.DataFrame({"OR": OR, "CI_low": CI[0], "CI_high": CI[1]}))


# ========= H3. Loan History & Default Risk (MODIFIED) =========
def H3_prev_status(data_df):
    colors = sns.color_palette("viridis", 2)
    # Use data_df
    cols = [c for c in data_df.columns if c.startswith("PREV_NAME_CONTRACT_STATUS_")]
    if not cols:
        print("No previous contract status dummies present.")
        return

    status_series = pd.Series("None", index=data_df.index)
    for c in cols:
        # Use data_df
        status_series = np.where(
            data_df[c] == 1, c.replace("PREV_NAME_CONTRACT_STATUS_", ""), status_series
        )
    status_series = pd.Series(status_series, index=data_df.index)

    # Use data_df
    tab = pd.crosstab(status_series, data_df["TARGET"])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    print("\n[H3] Chi-square: Loan history status vs TARGET")
    print(tab)
    print(f"chi2={chi2:.4g}, dof={dof}, p={p:.4g}, Cramér's V={cramers_v(tab):.3f}")

    # Focus: Refused vs Others (proportion + Wilson CI bars)
    if "PREV_NAME_CONTRACT_STATUS_Refused" in data_df.columns:
        # Use data_df
        refused = data_df["PREV_NAME_CONTRACT_STATUS_Refused"] == 1
        n_ref, n_non = refused.sum(), (~refused).sum()
        succ_ref = data_df.loc[refused, "TARGET"].sum()
        succ_non = data_df.loc[~refused, "TARGET"].sum()
        z, p2, ci = two_proportion_test(succ_ref, n_ref, succ_non, n_non)
        print(f"\nTwo-proportion z-test (Refused vs. others) on default rate:")
        print(f"  z={z:.4g}, p={p2:.4g}, 95% CI(diff)≈[{ci[0]:.4f}, {ci[1]:.4f}]")

        p_ref = succ_ref / n_ref
        p_non = succ_non / n_non
        lo_ref, hi_ref = wilson_ci(succ_ref, n_ref)
        lo_non, hi_non = wilson_ci(succ_non, n_non)

        fig, ax = plt.subplots()
        cats = ["Refused", "Others"]
        props = [p_ref, p_non]
        yerr = np.array(
            [[p_ref - lo_ref, p_non - lo_non], [hi_ref - p_ref, hi_non - p_non]]
        )
        bar_colors = [colors[0], colors[1]]
        ax.bar(cats, props, yerr=yerr, capsize=6, color=bar_colors)

        # === ANNOTATIONS AND Y-AXIS ZOOM ===
        ax.set_ylim(0, 0.4)  # Zoom y-axis from 0 to 0.4

        # Add annotations for Refused bar
        ax.text(
            x=0,
            y=hi_ref + 0.01,  # Position slightly above the error bar
            s=f"n={n_ref}\n{p_ref:.2%}",  # Format text as sample size and percentage
            ha="center",
            va="bottom",
            fontsize=10,
        )

        # Add annotations for Others bar
        ax.text(
            x=1,
            y=hi_non + 0.01,
            s=f"n={n_non}\n{p_non:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
        # ==================================

        ax.set_title("Default rate by previous status (Wilson 95% CI)")
        ax.set_ylabel("Proportion default")
        plt.show()


# ========= H4. Credit Bureau Debt Burden (MODIFIED) =========
def H4_bureau_debt(data_df):
    debt = "BUREAU_AMT_CREDIT_SUM_DEBT_MEAN"
    active = "BUREAU_CREDIT_ACTIVE_Active"

    # Use data_df and pass it to decide_test
    decide_test(
        data_df,
        data_df.loc[data_df.TARGET == 0, debt],
        data_df.loc[data_df.TARGET == 1, debt],
        debt,
        log_scale=True,
    )
    # Use data_df and pass it to decide_test
    decide_test(
        data_df,
        data_df.loc[data_df.TARGET == 0, active],
        data_df.loc[data_df.TARGET == 1, active],
        active,
        log_scale=False,
    )

    # Use data_df
    model = smf.logit(f"TARGET ~ {debt} + {active}", data=data_df).fit(disp=False)
    OR = np.exp(model.params)
    CI = np.exp(model.conf_int())
    print("\nLogit (Debt & Active loans → TARGET) ORs:")
    print(pd.DataFrame({"OR": OR, "CI_low": CI[0], "CI_high": CI[1]}))

    # OR plot (Keep plot logic)
    or_df = pd.DataFrame(
        {"feature": OR.index, "OR": OR.values, "lo": CI[0].values, "hi": CI[1].values}
    )
    or_df = or_df[or_df["feature"] != "Intercept"]
    fig, ax = plt.subplots()
    ax.errorbar(
        or_df["OR"],
        or_df["feature"],
        xerr=[or_df["OR"] - or_df["lo"], or_df["hi"] - or_df["OR"]],
        fmt="o",
        capsize=6,
    )
    ax.axvline(1, linestyle="--")
    ax.set_title("Odds Ratios (95% CI)")
    ax.set_xlabel("OR")
    plt.show()


# ========= H5. External Credit Scores (MODIFIED) =========
def H5_ext_sources(data_df):
    # Use data_df
    model = smf.logit(
        "TARGET ~ APP_EXT_SOURCE_1 + APP_EXT_SOURCE_2 + APP_EXT_SOURCE_3", data=data_df
    ).fit(disp=False)
    OR = np.exp(model.params)
    CI = np.exp(model.conf_int())
    print("\n[H5] Logistic regression on EXT_SOURCEs (expect OR<1):")
    out = pd.DataFrame(
        {"OR": OR, "CI_low": CI[0], "CI_high": CI[1], "p": model.pvalues}
    )
    print(out)

    # OR plot (Keep plot logic)
    or_df = out.reset_index().rename(columns={"index": "feature"})
    or_df = or_df[or_df["feature"] != "Intercept"]
    fig, ax = plt.subplots()
    ax.errorbar(
        or_df["OR"],
        or_df["feature"],
        xerr=[or_df["OR"] - or_df["CI_low"], or_df["CI_high"] - or_df["OR"]],
        fmt="o",
        capsize=6,
    )
    ax.axvline(1, linestyle="--")
    ax.set_title("EXT_SOURCE Odds Ratios (95% CI)")
    ax.set_xlabel("OR")
    plt.show()
