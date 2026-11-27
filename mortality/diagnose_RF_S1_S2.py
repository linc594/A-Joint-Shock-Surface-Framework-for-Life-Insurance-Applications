import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Independent diagnostic script for RF-based S1/S2
# This script DOES NOT retrain the Random Forest.
# It reads RF_S1_full.csv and checks residuals, fitted S1,
# and S2 = residual - S1 for 2022-2024.
# ============================================================

# 1. Paths: edit INPUT_FILE if your CSV is stored elsewhere.
INPUT_FILE = r"C:\Users\24495\Desktop\experiment\mortality\RF_S1_full.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(INPUT_FILE), "RF_diagnostics")

# Focus age range for detailed checks
FOCUS_AGE_MIN = 75
FOCUS_AGE_MAX = 85
S2_YEARS = [2022, 2023, 2024]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. Read and validate data
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

required = ["Age", "Year", "residual", "S1_RF"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(
        f"Missing required columns: {missing}\n"
        f"Columns found: {list(df.columns)}"
    )

# Convert required columns to numeric without silently accepting bad values.
for col in ["Age", "Year", "residual", "S1_RF"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[["Age", "Year", "residual", "S1_RF"]].isna().any().any():
    bad = df[df[["Age", "Year", "residual", "S1_RF"]].isna().any(axis=1)]
    bad.to_csv(os.path.join(OUTPUT_DIR, "rows_with_missing_required_values.csv"), index=False)
    raise ValueError(
        "Missing/non-numeric values found in Age, Year, residual, or S1_RF. "
        "See rows_with_missing_required_values.csv."
    )

df["Age"] = df["Age"].astype(int)
df["Year"] = df["Year"].astype(int)

# Recompute S2 from the defining identity rather than trusting a stored column.
df["S2_check"] = np.nan
mask_s2 = df["Year"].isin(S2_YEARS)
df.loc[mask_s2, "S2_check"] = (
    df.loc[mask_s2, "residual"] - df.loc[mask_s2, "S1_RF"]
)

if "S2_RF" in df.columns:
    df["S2_difference_vs_stored"] = np.nan
    valid_stored = mask_s2 & df["S2_RF"].notna()
    df.loc[valid_stored, "S2_difference_vs_stored"] = (
        df.loc[valid_stored, "S2_RF"] - df.loc[valid_stored, "S2_check"]
    )

# ------------------------------------------------------------
# 3. Basic data integrity checks
# ------------------------------------------------------------
duplicate_mask = df.duplicated(["Age", "Year"], keep=False)
duplicates = df.loc[duplicate_mask].sort_values(["Age", "Year"])
duplicates.to_csv(os.path.join(OUTPUT_DIR, "duplicate_age_year_rows.csv"), index=False)

zero_residual = df[np.isclose(df["residual"], 0.0, atol=1e-15)].copy()
zero_residual.to_csv(os.path.join(OUTPUT_DIR, "zero_or_near_zero_residual_rows.csv"), index=False)

integrity = {
    "n_rows": len(df),
    "n_ages": df["Age"].nunique(),
    "age_min": df["Age"].min(),
    "age_max": df["Age"].max(),
    "year_min": df["Year"].min(),
    "year_max": df["Year"].max(),
    "duplicate_age_year_rows": int(duplicate_mask.sum()),
    "zero_or_near_zero_residual_rows": len(zero_residual),
    "S2_rows_in_2022_2024": int(mask_s2.sum()),
}
if "S2_RF" in df.columns:
    integrity["max_abs_S2_identity_difference"] = (
        df.loc[mask_s2 & df["S2_RF"].notna(), "S2_difference_vs_stored"].abs().max()
        if (mask_s2 & df["S2_RF"].notna()).any() else np.nan
    )

pd.DataFrame([integrity]).to_csv(
    os.path.join(OUTPUT_DIR, "data_integrity_summary.csv"), index=False
)

print("\n============================")
print("DATA INTEGRITY")
print("============================")
for key, value in integrity.items():
    print(f"{key}: {value}")

if duplicate_mask.any():
    print("\nWARNING: duplicate Age-Year combinations were found. "
          "Review duplicate_age_year_rows.csv before interpreting age curves.")

# ------------------------------------------------------------
# 4. Row-level diagnostic tables
# ------------------------------------------------------------
# Full dataset with recomputed S2; S2 is populated only for 2022-2024.
df.to_csv(os.path.join(OUTPUT_DIR, "diagnostic_full_data.csv"), index=False)

# High-age detailed table, sorted by year and age.
focus = df[
    df["Age"].between(FOCUS_AGE_MIN, FOCUS_AGE_MAX)
].copy()
focus = focus[focus["Year"].isin(S2_YEARS)].sort_values(["Year", "Age"])
focus.to_csv(os.path.join(OUTPUT_DIR, "high_age_detail_75_85.csv"), index=False)

# Largest absolute S2 values: useful for tracing peaks/valleys to original residuals.
s2_df = df.loc[mask_s2].copy()
s2_df["abs_S2"] = s2_df["S2_check"].abs()
largest_s2 = s2_df.sort_values("abs_S2", ascending=False).head(30)
largest_s2.to_csv(os.path.join(OUTPUT_DIR, "largest_absolute_S2_observations.csv"), index=False)

# Largest absolute fitting errors across all years.
df["fit_error"] = df["residual"] - df["S1_RF"]
df["abs_fit_error"] = df["fit_error"].abs()
largest_fit_errors = df.sort_values("abs_fit_error", ascending=False).head(30)
largest_fit_errors.to_csv(
    os.path.join(OUTPUT_DIR, "largest_absolute_fit_errors_all_years.csv"), index=False
)

# ------------------------------------------------------------
# 5. Summary statistics by year and age band
# ------------------------------------------------------------
def summarize_group(group, group_cols):
    out = group.groupby(group_cols, dropna=False).agg(
        n=("residual", "size"),
        residual_mean=("residual", "mean"),
        residual_sd=("residual", "std"),
        residual_min=("residual", "min"),
        residual_max=("residual", "max"),
        S1_mean=("S1_RF", "mean"),
        S1_sd=("S1_RF", "std"),
        fit_error_mean=("fit_error", "mean"),
        fit_error_sd=("fit_error", "std"),
        fit_error_rmse=("fit_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        fit_error_mae=("fit_error", lambda x: float(np.mean(np.abs(x)))),
    )
    return out.reset_index()

annual_summary = summarize_group(df, ["Year"])
annual_summary.to_csv(os.path.join(OUTPUT_DIR, "annual_fit_summary.csv"), index=False)

# S2-only summary by year
s2_summary = s2_df.groupby("Year").agg(
    n=("S2_check", "size"),
    S2_mean=("S2_check", "mean"),
    S2_sd=("S2_check", "std"),
    S2_min=("S2_check", "min"),
    S2_max=("S2_check", "max"),
    S2_median=("S2_check", "median"),
    positive_n=("S2_check", lambda x: int((x > 0).sum())),
    negative_n=("S2_check", lambda x: int((x < 0).sum())),
    near_zero_n=("S2_check", lambda x: int(np.isclose(x, 0, atol=1e-12).sum())),
    S2_rmse=("S2_check", lambda x: float(np.sqrt(np.mean(np.square(x))))),
    S2_mae=("S2_check", lambda x: float(np.mean(np.abs(x)))),
).reset_index()
s2_summary.to_csv(os.path.join(OUTPUT_DIR, "S2_summary_by_year.csv"), index=False)

df["AgeBand"] = pd.cut(
    df["Age"],
    bins=[-1, 17, 39, 59, 74, 85, 200],
    labels=["0-17", "18-39", "40-59", "60-74", "75-85", "86+"]
)
ageband_summary = df[df["Year"].isin(S2_YEARS)].groupby(
    ["Year", "AgeBand"], observed=False
).agg(
    n=("residual", "size"),
    residual_mean=("residual", "mean"),
    S1_mean=("S1_RF", "mean"),
    S2_mean=("S2_check", "mean"),
    S2_sd=("S2_check", "std"),
    S2_min=("S2_check", "min"),
    S2_max=("S2_check", "max"),
    S2_mae=("S2_check", lambda x: float(np.mean(np.abs(x)))),
).reset_index()
ageband_summary.to_csv(os.path.join(OUTPUT_DIR, "S2_summary_by_age_band.csv"), index=False)

# ------------------------------------------------------------
# 6. Numerical comparison of original residual and S1 by age/year
# ------------------------------------------------------------
age_year = df.pivot(index="Age", columns="Year", values="residual")
age_year.to_csv(os.path.join(OUTPUT_DIR, "original_residual_age_year_matrix.csv"))

s1_age_year = df.pivot(index="Age", columns="Year", values="S1_RF")
s1_age_year.to_csv(os.path.join(OUTPUT_DIR, "S1_age_year_matrix.csv"))

s2_age_year = s2_df.pivot(index="Age", columns="Year", values="S2_check")
s2_age_year.to_csv(os.path.join(OUTPUT_DIR, "S2_age_year_matrix.csv"))

# ------------------------------------------------------------
# 7. Figures: annual residual vs S1 curves
# ------------------------------------------------------------
for year in sorted(df["Year"].unique()):
    part = df[df["Year"] == year].sort_values("Age")
    plt.figure(figsize=(10, 6))
    plt.plot(part["Age"], part["residual"], marker="o", markersize=3,
             linewidth=1.5, label="Original residual")
    plt.plot(part["Age"], part["S1_RF"], linewidth=2, label="RF S1")
    plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.xlabel("Age")
    plt.ylabel("Residual / S1")
    plt.title(f"Original Residual vs RF S1 by Age ({year})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"residual_vs_S1_{year}.png"), dpi=300)
    plt.close()

# Focused high-age residual vs S1 curves for 2022-2024.
for year in S2_YEARS:
    part = focus[focus["Year"] == year].sort_values("Age")
    if part.empty:
        continue
    plt.figure(figsize=(10, 6))
    plt.plot(part["Age"], part["residual"], marker="o", markersize=4,
             linewidth=1.5, label="Original residual")
    plt.plot(part["Age"], part["S1_RF"], marker="s", markersize=3,
             linewidth=2, label="RF S1")
    plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.xlabel("Age")
    plt.ylabel("Residual / S1")
    plt.title(f"High-Age Original Residual vs RF S1 ({year}, ages {FOCUS_AGE_MIN}-{FOCUS_AGE_MAX})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"high_age_residual_vs_S1_{year}.png"), dpi=300)
    plt.close()

# S2 curves for 2022-2024, using recomputed S2.
plt.figure(figsize=(11, 6))
for year in S2_YEARS:
    part = s2_df[s2_df["Year"] == year].sort_values("Age")
    if not part.empty:
        plt.plot(part["Age"], part["S2_check"], marker="o", markersize=3,
                 linewidth=1.5, label=str(year))
plt.axhline(0, color="black", linewidth=0.9, linestyle="--")
plt.xlabel("Age")
plt.ylabel("S2 = residual - RF S1")
plt.title("S2 Curves by Age (2022-2024)")
plt.grid(True, alpha=0.3)
plt.legend(title="Year")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "S2_curves_recomputed.png"), dpi=300)
plt.close()

# S2 heatmap, with common age ordering.
s2_matrix = s2_df.pivot(index="Age", columns="Year", values="S2_check").sort_index()
if not s2_matrix.empty:
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(
        s2_matrix.to_numpy(),
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="viridis"
    )
    ax.set_xticks(np.arange(len(s2_matrix.columns)))
    ax.set_xticklabels(s2_matrix.columns.astype(str))
    # Keep age labels readable without forcing every age label.
    tick_positions = np.arange(0, len(s2_matrix.index), max(1, len(s2_matrix.index) // 18))
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(s2_matrix.index.to_numpy()[tick_positions])
    ax.set_xlabel("Year")
    ax.set_ylabel("Age")
    ax.set_title("Recomputed S2 Heatmap: Age x Year (2022-2024)")
    fig.colorbar(im, ax=ax, label="S2 = residual - RF S1")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "S2_heatmap_recomputed.png"), dpi=300)
    plt.close(fig)

# S2 distribution by year.
plt.figure(figsize=(9, 6))
data_by_year = [
    s2_df.loc[s2_df["Year"] == year, "S2_check"].dropna().to_numpy()
    for year in S2_YEARS
]
labels = [str(year) for year, values in zip(S2_YEARS, data_by_year) if len(values) > 0]
data_by_year = [values for values in data_by_year if len(values) > 0]
if data_by_year:
    plt.boxplot(data_by_year, labels=labels, showmeans=True)
    plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.xlabel("Year")
    plt.ylabel("S2")
    plt.title("S2 Distribution by Year")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "S2_distribution_by_year.png"), dpi=300)
    plt.close()

# ------------------------------------------------------------
# 8. Console summary
# ------------------------------------------------------------
print("\n============================")
print("ANNUAL FIT SUMMARY")
print("============================")
print(annual_summary.to_string(index=False, float_format=lambda x: f"{x:.8g}"))

print("\n============================")
print("S2 SUMMARY BY YEAR")
print("============================")
print(s2_summary.to_string(index=False, float_format=lambda x: f"{x:.8g}"))

print("\n============================")
print("S2 SUMMARY BY AGE BAND")
print("============================")
print(ageband_summary.to_string(index=False, float_format=lambda x: f"{x:.8g}"))

print("\n============================")
print("LARGEST ABSOLUTE S2 OBSERVATIONS")
print("============================")
cols_to_show = ["Age", "Year", "residual", "S1_RF", "S2_check", "abs_S2"]
print(largest_s2[cols_to_show].head(15).to_string(
    index=False, float_format=lambda x: f"{x:.8g}"
))

print("\n============================")
print("OUTPUT")
print("============================")
print(f"All diagnostic files saved to:\n{OUTPUT_DIR}")
print("No Random Forest model was trained or changed.")
