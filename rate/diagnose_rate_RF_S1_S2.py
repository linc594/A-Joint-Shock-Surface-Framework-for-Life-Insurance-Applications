import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Rate RF S1R/S2R Diagnostic Script
#
# Input:
#   rate_rf_detail.xlsx
#
# Required columns:
#   DATE, Year, Tenor, Residual, RF_Fitted, S1R, S2R
#
# This script does NOT retrain the Random Forest.
# It only diagnoses the output produced by rate_RF.py.
# ============================================================


# =========================
# 0. User settings
# =========================

INPUT_FILE = r"C:\Users\24495\Desktop\experiment\rate\result\Vasicek_Overall\rate_rf_detail.xlsx"
OUTPUT_DIR = "rate_RF_diagnostics"

S2_START_YEAR = 2022
EXPECTED_START = "2019-01"
EXPECTED_END = "2024-12"

# Keep the tenor order consistent across tables and figures.
TENOR_ORDER = ["SR_3M", "SR_1Y", "SR_2Y", "SR_5Y", "SR_7Y", "SR_10Y"]

# If your Excel file uses different tenor labels, set TENOR_ORDER = None
# to use the labels found in the input file.


# =========================
# 1. Helper functions
# =========================

def safe_mean_abs(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) == 0:
        return np.nan
    return values.abs().mean()


def safe_positive_share(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) == 0:
        return np.nan
    return (values > 0).mean()


def safe_negative_share(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) == 0:
        return np.nan
    return (values < 0).mean()


def save_heatmap(pivot, title, colorbar_label, output_path, cmap="coolwarm",
                 center_zero=False):
    """Save a heatmap using matplotlib only."""
    if pivot.empty:
        return

    data = pivot.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11, 5.5))

    if center_zero:
        finite = np.abs(data[np.isfinite(data)])
        vmax = finite.max() if finite.size else 1.0
        if vmax == 0:
            vmax = 1.0
        image = ax.imshow(
            data,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax
        )
    else:
        image = ax.imshow(
            data,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap
        )

    ax.set_title(title)
    ax.set_xlabel(pivot.columns.name or "Year")
    ax.set_ylabel(pivot.index.name or "Tenor")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([str(x) for x in pivot.index])

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(colorbar_label)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_line_plot(sub, value_col, title, ylabel, output_path,
                   start_year=None):
    fig, ax = plt.subplots(figsize=(11, 5))

    for tenor in tenors:
        temp = sub[sub["Tenor"] == tenor].sort_values("DATE")
        if start_year is not None:
            temp = temp[temp["Year"] >= start_year]

        if not temp.empty:
            ax.plot(
                temp["DATE"],
                temp[value_col],
                linewidth=1.5,
                label=str(tenor)
            )

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.legend(title="Tenor", ncol=3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# =========================
# 2. Load and validate data
# =========================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}\n"
        "Place rate_rf_detail.xlsx in the same directory as this script, "
        "or update INPUT_FILE at the top of the script."
    )

df = pd.read_excel(INPUT_FILE)

required_cols = [
    "DATE", "Year", "Tenor", "Residual",
    "RF_Fitted", "S1R", "S2R"
]

missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

df = df[required_cols].copy()

df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
for col in ["Year", "Residual", "RF_Fitted", "S1R", "S2R"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Tenor"] = df["Tenor"].astype(str)

if df["DATE"].isna().any():
    raise ValueError("DATE contains values that cannot be parsed as dates.")

df["Year_from_DATE"] = df["DATE"].dt.year

# Record mismatches before using the year field.
year_mismatch_count = int(
    (df["Year"].notna() & (df["Year"] != df["Year_from_DATE"])).sum()
)

# Use the date-derived year for all subsequent grouping.
df["Year"] = df["Year_from_DATE"].astype(int)
df = df.drop(columns=["Year_from_DATE"])

df = df.sort_values(["Tenor", "DATE"]).reset_index(drop=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)

observed_tenors = sorted(df["Tenor"].dropna().unique().tolist())

if TENOR_ORDER is None:
    tenors = observed_tenors
else:
    tenors = [t for t in TENOR_ORDER if t in observed_tenors]
    extra_tenors = [t for t in observed_tenors if t not in tenors]
    tenors.extend(extra_tenors)

if not tenors:
    raise ValueError("No tenor values were found in the input file.")


# =========================
# 3. Data integrity checks
# =========================

check_rows = []

def add_check(name, value, status, details=""):
    check_rows.append({
        "Check": name,
        "Value": value,
        "Status": status,
        "Details": details
    })


add_check(
    "Total observations",
    len(df),
    "INFO"
)

add_check(
    "Number of tenors",
    len(observed_tenors),
    "PASS" if len(observed_tenors) == 6 else "WARNING",
    f"Observed tenors: {', '.join(observed_tenors)}"
)

add_check(
    "Duplicate Tenor-DATE rows",
    int(df.duplicated(["Tenor", "DATE"]).sum()),
    "PASS" if not df.duplicated(["Tenor", "DATE"]).any() else "FAIL"
)

add_check(
    "Year-DATE consistency mismatches",
    year_mismatch_count,
    "PASS" if year_mismatch_count == 0 else "WARNING"
)

expected_months = pd.period_range(
    EXPECTED_START,
    EXPECTED_END,
    freq="M"
)

for tenor in tenors:
    sub = df[df["Tenor"] == tenor].copy()
    observed_periods = pd.PeriodIndex(sub["DATE"], freq="M")
    missing_months = expected_months.difference(observed_periods)
    extra_months = observed_periods.difference(expected_months)

    add_check(
        f"{tenor}: observation count",
        len(sub),
        "PASS" if len(sub) == len(expected_months) else "WARNING",
        f"Expected {len(expected_months)} monthly observations."
    )

    add_check(
        f"{tenor}: missing months",
        len(missing_months),
        "PASS" if len(missing_months) == 0 else "WARNING",
        ", ".join(str(x) for x in missing_months[:12])
    )

    add_check(
        f"{tenor}: months outside expected range",
        len(extra_months),
        "PASS" if len(extra_months) == 0 else "WARNING",
        ", ".join(str(x) for x in extra_months[:12])
    )

numeric_cols = ["Residual", "RF_Fitted", "S1R"]
for col in numeric_cols:
    missing_count = int(df[col].isna().sum())
    add_check(
        f"{col}: missing values",
        missing_count,
        "PASS" if missing_count == 0 else "FAIL"
    )

# S2R should be undefined before 2022 and populated from 2022 onward.
pre_period = df["Year"] < S2_START_YEAR
post_period = df["Year"] >= S2_START_YEAR

pre_s2_nonmissing = int(df.loc[pre_period, "S2R"].notna().sum())
post_s2_missing = int(df.loc[post_period, "S2R"].isna().sum())

add_check(
    "S2R values before 2022",
    pre_s2_nonmissing,
    "PASS" if pre_s2_nonmissing == 0 else "WARNING",
    "Expected NaN before 2022."
)

add_check(
    "S2R missing values from 2022 onward",
    post_s2_missing,
    "PASS" if post_s2_missing == 0 else "WARNING",
    "Expected a monthly S2R value from 2022 onward."
)

# Verify S1R = RF_Fitted.
s1_diff = (df["S1R"] - df["RF_Fitted"]).abs()
s1_max_diff = float(s1_diff.max()) if s1_diff.notna().any() else np.nan

add_check(
    "Maximum absolute difference: S1R vs RF_Fitted",
    s1_max_diff,
    "PASS" if pd.notna(s1_max_diff) and s1_max_diff < 1e-10 else "WARNING"
)

# Verify S2R = Residual - S1R in the defined period.
defined_s2 = df.loc[post_period & df["S2R"].notna()].copy()
if not defined_s2.empty:
    s2_diff = (
        defined_s2["S2R"]
        - (defined_s2["Residual"] - defined_s2["S1R"])
    ).abs()
    s2_max_diff = float(s2_diff.max())
else:
    s2_max_diff = np.nan

add_check(
    "Maximum absolute difference: S2R vs Residual-S1R",
    s2_max_diff,
    "PASS" if pd.notna(s2_max_diff) and s2_max_diff < 1e-10 else "WARNING"
)

data_check_df = pd.DataFrame(check_rows)
data_check_df.to_csv(
    os.path.join(OUTPUT_DIR, "rate_diagnostic_data_check.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 4. RF performance by tenor
# =========================

performance_rows = []

for tenor in tenors:
    sub = df[df["Tenor"] == tenor].dropna(
        subset=["Residual", "S1R"]
    )

    errors = sub["Residual"] - sub["S1R"]

    rmse = np.sqrt(np.mean(errors ** 2)) if len(errors) else np.nan
    mae = np.mean(np.abs(errors)) if len(errors) else np.nan

    denominator = np.sum(
        (sub["Residual"] - sub["Residual"].mean()) ** 2
    )

    r2 = (
        1 - np.sum(errors ** 2) / denominator
        if len(sub) > 0 and denominator > 0
        else np.nan
    )

    performance_rows.append({
        "Tenor": tenor,
        "N": len(sub),
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

performance_df = pd.DataFrame(performance_rows)
performance_df.to_csv(
    os.path.join(OUTPUT_DIR, "RF_performance_by_tenor.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 5. Annual S1R summary
# =========================

s1_rows = []

for (tenor, year), group in df.groupby(["Tenor", "Year"]):
    values = group["S1R"].dropna()

    if values.empty:
        continue

    s1_rows.append({
        "Tenor": tenor,
        "Year": year,
        "N": len(values),
        "Mean": values.mean(),
        "Std": values.std(ddof=1),
        "Mean_Absolute_Value": values.abs().mean(),
        "Min": values.min(),
        "Max": values.max(),
        "Range": values.max() - values.min()
    })

s1_annual_df = pd.DataFrame(s1_rows)
s1_annual_df["Tenor"] = pd.Categorical(
    s1_annual_df["Tenor"], categories=tenors, ordered=True
)
s1_annual_df = s1_annual_df.sort_values(
    ["Tenor", "Year"]
).reset_index(drop=True)

s1_annual_df.to_csv(
    os.path.join(OUTPUT_DIR, "S1R_annual_summary.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 6. Annual S2R summary
# =========================

s2_rows = []

s2_df = df[df["Year"] >= S2_START_YEAR].copy()

for (tenor, year), group in s2_df.groupby(["Tenor", "Year"]):
    values = group["S2R"].dropna()

    if values.empty:
        continue

    s2_rows.append({
        "Tenor": tenor,
        "Year": year,
        "N": len(values),
        "Mean": values.mean(),
        "Std": values.std(ddof=1),
        "Mean_Absolute_Value": values.abs().mean(),
        "Min": values.min(),
        "Max": values.max(),
        "Max_Absolute_Value": values.abs().max(),
        "Positive_Share": (values > 0).mean(),
        "Negative_Share": (values < 0).mean(),
        "Zero_Share": (values == 0).mean()
    })

s2_annual_df = pd.DataFrame(s2_rows)

if not s2_annual_df.empty:
    s2_annual_df["Tenor"] = pd.Categorical(
        s2_annual_df["Tenor"], categories=tenors, ordered=True
    )
    s2_annual_df = s2_annual_df.sort_values(
        ["Tenor", "Year"]
    ).reset_index(drop=True)

s2_annual_df.to_csv(
    os.path.join(OUTPUT_DIR, "S2R_annual_summary.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 7. Tenor-level summaries
# =========================

s1_tenor_rows = []
s2_tenor_rows = []

for tenor in tenors:
    s1_values = df.loc[df["Tenor"] == tenor, "S1R"].dropna()

    s1_tenor_rows.append({
        "Tenor": tenor,
        "N": len(s1_values),
        "Mean": s1_values.mean() if len(s1_values) else np.nan,
        "Std": s1_values.std(ddof=1) if len(s1_values) > 1 else np.nan,
        "Mean_Absolute_Value": s1_values.abs().mean() if len(s1_values) else np.nan,
        "Min": s1_values.min() if len(s1_values) else np.nan,
        "Max": s1_values.max() if len(s1_values) else np.nan
    })

    s2_values = df.loc[
        (df["Tenor"] == tenor) & (df["Year"] >= S2_START_YEAR),
        "S2R"
    ].dropna()

    s2_tenor_rows.append({
        "Tenor": tenor,
        "N": len(s2_values),
        "Mean": s2_values.mean() if len(s2_values) else np.nan,
        "Std": s2_values.std(ddof=1) if len(s2_values) > 1 else np.nan,
        "Mean_Absolute_Value": s2_values.abs().mean() if len(s2_values) else np.nan,
        "Min": s2_values.min() if len(s2_values) else np.nan,
        "Max": s2_values.max() if len(s2_values) else np.nan,
        "Positive_Share": (s2_values > 0).mean() if len(s2_values) else np.nan,
        "Negative_Share": (s2_values < 0).mean() if len(s2_values) else np.nan
    })

s1_tenor_df = pd.DataFrame(s1_tenor_rows)
s2_tenor_df = pd.DataFrame(s2_tenor_rows)

s1_tenor_df.to_csv(
    os.path.join(OUTPUT_DIR, "S1R_tenor_summary.csv"),
    index=False,
    encoding="utf-8-sig"
)

s2_tenor_df.to_csv(
    os.path.join(OUTPUT_DIR, "S2R_tenor_summary.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 8. Monthly time-series figures
# =========================

# S1R: all months, all tenors in one figure.
save_line_plot(
    df,
    "S1R",
    "Monthly S1R by Tenor",
    "S1R",
    os.path.join(FIGURE_DIR, "S1R_monthly_all_tenors.png")
)

# S2R: only its defined period.
save_line_plot(
    df[df["Year"] >= S2_START_YEAR],
    "S2R",
    "Monthly S2R by Tenor (2022-2024)",
    "S2R",
    os.path.join(FIGURE_DIR, "S2R_monthly_all_tenors.png"),
    start_year=S2_START_YEAR
)

# Individual plots for each tenor.
for tenor in tenors:
    sub = df[df["Tenor"] == tenor].sort_values("DATE")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(sub["DATE"], sub["Residual"], label="Residual", linewidth=1.2)
    ax.plot(sub["DATE"], sub["S1R"], label="S1R", linewidth=2)
    ax.set_title(f"{tenor}: Residual and S1R")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURE_DIR, f"{tenor}_Residual_vs_S1R.png"),
        dpi=300
    )
    plt.close(fig)

    sub_s2 = sub[sub["Year"] >= S2_START_YEAR].copy()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        sub_s2["DATE"],
        sub_s2["S2R"],
        label="S2R",
        linewidth=1.5,
        marker="o",
        markersize=2.5
    )
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.set_title(f"{tenor}: Monthly S2R (2022-2024)")
    ax.set_xlabel("Date")
    ax.set_ylabel("S2R")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURE_DIR, f"{tenor}_S2R_monthly.png"),
        dpi=300
    )
    plt.close(fig)


# =========================
# 9. Heatmaps
# =========================

# S1R annual mean absolute value.
if not s1_annual_df.empty:
    s1_heatmap = s1_annual_df.pivot(
        index="Tenor",
        columns="Year",
        values="Mean_Absolute_Value"
    ).reindex(tenors)

    save_heatmap(
        s1_heatmap,
        "S1R Annual Mean Absolute Value",
        "Mean Absolute S1R",
        os.path.join(FIGURE_DIR, "S1R_annual_amplitude_heatmap.png"),
        cmap="viridis"
    )

# S2R annual mean absolute value.
if not s2_annual_df.empty:
    s2_heatmap = s2_annual_df.pivot(
        index="Tenor",
        columns="Year",
        values="Mean_Absolute_Value"
    ).reindex(tenors)

    save_heatmap(
        s2_heatmap,
        "S2R Annual Mean Absolute Value (2022-2024)",
        "Mean Absolute S2R",
        os.path.join(FIGURE_DIR, "S2R_annual_amplitude_heatmap.png"),
        cmap="viridis"
    )

# S2R annual signed mean.
if not s2_annual_df.empty:
    s2_mean_heatmap = s2_annual_df.pivot(
        index="Tenor",
        columns="Year",
        values="Mean"
    ).reindex(tenors)

    save_heatmap(
        s2_mean_heatmap,
        "S2R Annual Mean (2022-2024)",
        "Mean S2R",
        os.path.join(FIGURE_DIR, "S2R_annual_mean_heatmap.png"),
        cmap="coolwarm",
        center_zero=True
    )


# =========================
# 10. Annual amplitude bar charts
# =========================

for metric, title, filename, source_df in [
    (
        "Mean_Absolute_Value",
        "S1R Annual Mean Absolute Value",
        "S1R_annual_amplitude.png",
        s1_annual_df
    ),
    (
        "Mean_Absolute_Value",
        "S2R Annual Mean Absolute Value",
        "S2R_annual_amplitude.png",
        s2_annual_df
    )
]:
    if source_df.empty:
        continue

    fig, ax = plt.subplots(figsize=(11, 5))

    years = sorted(source_df["Year"].unique())
    x = np.arange(len(years))
    width = 0.8 / max(len(tenors), 1)

    for i, tenor in enumerate(tenors):
        values = []
        for year in years:
            row = source_df[
                (source_df["Tenor"] == tenor) &
                (source_df["Year"] == year)
            ]
            values.append(
                row[metric].iloc[0] if not row.empty else np.nan
            )

        ax.bar(
            x + (i - (len(tenors) - 1) / 2) * width,
            values,
            width=width,
            label=str(tenor)
        )

    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.legend(title="Tenor", ncol=3)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300
    )
    plt.close(fig)


# =========================
# 11. S2R distribution boxplots
# =========================

if not s2_df["S2R"].dropna().empty:
    box_data = [
        s2_df.loc[s2_df["Tenor"] == tenor, "S2R"].dropna().values
        for tenor in tenors
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(
        box_data,
        labels=tenors,
        showmeans=True
    )
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.set_title("S2R Distribution by Tenor (2022-2024)")
    ax.set_xlabel("Tenor")
    ax.set_ylabel("S2R")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURE_DIR, "S2R_distribution_by_tenor.png"),
        dpi=300
    )
    plt.close(fig)


# =========================
# 12. Combined Excel summary
# =========================

summary_file = os.path.join(
    OUTPUT_DIR,
    "rate_diagnostic_summary.xlsx"
)

with pd.ExcelWriter(summary_file, engine="openpyxl") as writer:
    data_check_df.to_excel(
        writer, sheet_name="Data_Check", index=False
    )
    performance_df.to_excel(
        writer, sheet_name="RF_Performance", index=False
    )
    s1_annual_df.to_excel(
        writer, sheet_name="S1R_Annual", index=False
    )
    s2_annual_df.to_excel(
        writer, sheet_name="S2R_Annual", index=False
    )
    s1_tenor_df.to_excel(
        writer, sheet_name="S1R_by_Tenor", index=False
    )
    s2_tenor_df.to_excel(
        writer, sheet_name="S2R_by_Tenor", index=False
    )


# =========================
# 13. Console report
# =========================

print("\n===================================================")
print("Rate RF S1R/S2R Diagnostic Completed")
print("===================================================")

print(f"\nInput file: {INPUT_FILE}")
print(f"Output directory: {OUTPUT_DIR}")

print("\nObserved tenors:")
for tenor in tenors:
    print(f"  - {tenor}")

print("\nRF performance by tenor:")
print(performance_df.to_string(index=False))

print("\nS1R annual summary:")
print(s1_annual_df.to_string(index=False))

print("\nS2R annual summary:")
print(s2_annual_df.to_string(index=False))

print("\nData checks:")
print(data_check_df.to_string(index=False))

print("\nGenerated files:")
print("  rate_diagnostic_data_check.csv")
print("  RF_performance_by_tenor.csv")
print("  S1R_annual_summary.csv")
print("  S2R_annual_summary.csv")
print("  S1R_tenor_summary.csv")
print("  S2R_tenor_summary.csv")
print("  rate_diagnostic_summary.xlsx")
print("  figures/ (diagnostic plots)")

print("\nNote:")
print("  RMSE and R2 are in-sample fit statistics.")
print("  S2R is analyzed only for years 2022-2024.")
print("  This script performs descriptive diagnostics, not causal identification.")
