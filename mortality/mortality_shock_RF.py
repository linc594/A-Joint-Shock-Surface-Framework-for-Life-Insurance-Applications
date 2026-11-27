
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# =====================================================
# 1. Read residual data
# =====================================================

INPUT_FILE = (
    r"C:\Users\24495\Desktop\experiment\mortality"
    r"\CBD_residuals.csv"
)

df = pd.read_csv(INPUT_FILE)

# =====================================================
# 2. Keep post-2019 observations
# =====================================================

df = df[
    (df["Year"] >= 2019)
    & (df["Year"] <= 2024)
].copy()

df["Age"] = pd.to_numeric(df["Age"], errors="raise")
df["Year"] = pd.to_numeric(df["Year"], errors="raise")
df["residual"] = pd.to_numeric(
    df["residual"], errors="raise"
)

df = df.sort_values(
    ["Age", "Year"]
).reset_index(drop=True)

if df.empty:
    raise ValueError(
        "No observations found for 2019-2024."
    )

if df[["Age", "Year", "residual"]].isna().any().any():
    raise ValueError(
        "Age, Year, or residual contains missing values."
    )

# Check whether Age-Year combinations are unique.
if df.duplicated(["Age", "Year"]).any():
    raise ValueError(
        "Duplicate Age-Year observations detected. "
        "Please check CBD_residuals.csv before proceeding."
    )

original_n = len(df)

print("\n============================")
print("Residual Data")
print("============================")
print(f"Observations: {original_n}")
print(f"Age range: {df['Age'].min()} - {df['Age'].max()}")
print(f"Year range: {df['Year'].min()} - {df['Year'].max()}")

# =====================================================
# 3. Features and target
# =====================================================

X = df[
    [
        "Age",
        "Year"
    ]
]

y = df["residual"]

# =====================================================
# 4. Random Forest
# =====================================================

rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=6,
    random_state=42,
    n_jobs=-1
)

rf.fit(X, y)

# =====================================================
# 5. In-sample evaluation
# =====================================================

y_pred = rf.predict(X)

rmse = np.sqrt(
    mean_squared_error(y, y_pred)
)

r2 = r2_score(
    y,
    y_pred
)

print("\n============================")
print("Random Forest Performance")
print("============================")
print(f"RMSE : {rmse:.8f}")
print(f"R²   : {r2:.6f}")

# =====================================================
# 6. Feature importance
# =====================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = (
    importance
    .sort_values(
        "Importance",
        ascending=False
    )
)

importance.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nFeature importance saved.")

# =====================================================
# 7. SHAP analysis
# =====================================================

explainer = shap.TreeExplainer(rf)

shap_values = explainer.shap_values(X)

# =====================================================
# 8. SHAP summary plot
# =====================================================

plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values,
    X,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_summary.png",
    dpi=300
)
plt.close()

print("shap_summary.png saved.")

# =====================================================
# 9. SHAP dependence: Age
# =====================================================

plt.figure(figsize=(8, 6))

shap.dependence_plot(
    "Age",
    shap_values,
    X,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_age.png",
    dpi=300
)
plt.close()

print("shap_age.png saved.")

# =====================================================
# 10. SHAP dependence: Year
# =====================================================

plt.figure(figsize=(8, 6))

shap.dependence_plot(
    "Year",
    shap_values,
    X,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_year.png",
    dpi=300
)
plt.close()

print("shap_year.png saved.")

# =====================================================
# 11. Construct S1 and S2 using RF predictions
#
# S1: RF-fitted residual structure, 2019-2024
# S2: Remaining residual, 2022-2024 only
# =====================================================

# Preserve the original residual and all original columns.
# Each input observation receives exactly one RF prediction.
df["S1_RF"] = y_pred

# S2 is defined only for 2022-2024.
# No S2 values are constructed for 2019-2021.
df["S2_RF"] = np.nan

s2_mask = df["Year"].between(2022, 2024)

df.loc[s2_mask, "S2_RF"] = (
    df.loc[s2_mask, "residual"]
    - df.loc[s2_mask, "S1_RF"]
)

# -----------------------------------------------------
# 11.1 Full-resolution S1 dataset: 2019-2024
# -----------------------------------------------------

S1_full = df.copy()

S1_full.to_csv(
    "RF_S1_full.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    f"RF_S1_full.csv saved: "
    f"{len(S1_full)} rows"
)

# -----------------------------------------------------
# 11.2 Full-resolution S2 dataset: 2022-2024 only
# -----------------------------------------------------

S2_full = df.loc[s2_mask].copy()

S2_full.to_csv(
    "RF_S2_full.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    f"RF_S2_full.csv saved: "
    f"{len(S2_full)} rows"
)

# Verify the row counts and decomposition identity.
assert len(S1_full) == original_n

assert len(S2_full) == int(s2_mask.sum())

assert np.allclose(
    S2_full["residual"].to_numpy()
    - S2_full["S1_RF"].to_numpy(),
    S2_full["S2_RF"].to_numpy()
)

print("S1/S2 row-count and decomposition checks passed.")

# =====================================================
# 12. Annual summary
# =====================================================

annual_summary = (
    df.groupby("Year")
    .agg(
        Observation_Count=("residual", "size"),
        Residual_Mean=("residual", "mean"),
        Residual_SD=("residual", "std"),
        S1_Mean=("S1_RF", "mean"),
        S1_SD=("S1_RF", "std"),
        S1_Min=("S1_RF", "min"),
        S1_Max=("S1_RF", "max"),
        S2_Mean=("S2_RF", "mean"),
        S2_SD=("S2_RF", "std"),
        S2_Min=("S2_RF", "min"),
        S2_Max=("S2_RF", "max")
    )
    .reset_index()
)

annual_summary.to_csv(
    "RF_S1_annual_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("RF_S1_annual_summary.csv saved.")

# =====================================================
# 13. Six-year mean S1 curve by age
# =====================================================

S1_age_mean = (
    S1_full.groupby("Age")
    .agg(
        S1_Mean_2019_2024=("S1_RF", "mean"),
        S1_SD_2019_2024=("S1_RF", "std"),
        Observation_Count=("S1_RF", "size")
    )
    .reset_index()
)

S1_age_mean.to_csv(
    "RF_S1_age_mean_2019_2024.csv",
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(10, 6))

plt.plot(
    S1_age_mean["Age"],
    S1_age_mean["S1_Mean_2019_2024"],
    linewidth=2
)

plt.xlabel("Age")
plt.ylabel("Mean RF Prediction")
plt.title("Mean S1 Curve (2019-2024)")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "RF_S1_age_mean_2019_2024.png",
    dpi=300
)

plt.close()

print("RF_S1_age_mean_2019_2024.png saved.")

# =====================================================
# 14. S1 annual curves by age
#
# Each line represents one year, 2019-2024.
# =====================================================

plt.figure(figsize=(12, 7))

for year in sorted(S1_full["Year"].unique()):
    yearly = (
        S1_full[S1_full["Year"] == year]
        .sort_values("Age")
    )

    plt.plot(
        yearly["Age"],
        yearly["S1_RF"],
        linewidth=1.8,
        label=str(int(year))
    )

plt.xlabel("Age")
plt.ylabel("RF Prediction (S1)")
plt.title("Annual S1 Curves by Age (2019-2024)")
plt.legend(title="Year", ncol=2)
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "RF_S1_annual_curves.png",
    dpi=300
)

plt.close()

print("RF_S1_annual_curves.png saved.")

# =====================================================
# 15. S1 heatmap: Age x Year
# =====================================================

S1_pivot = S1_full.pivot(
    index="Age",
    columns="Year",
    values="S1_RF"
).sort_index()

plt.figure(figsize=(11, 9))

im = plt.imshow(
    S1_pivot.to_numpy(),
    aspect="auto",
    origin="lower",
    interpolation="nearest"
)

plt.colorbar(
    im,
    label="RF Prediction (S1)"
)

plt.xticks(
    ticks=np.arange(len(S1_pivot.columns)),
    labels=[
        str(int(year))
        for year in S1_pivot.columns
    ]
)

# Avoid displaying every age label when there are many ages.
n_ages = len(S1_pivot.index)
step = max(1, int(np.ceil(n_ages / 20)))

age_positions = np.arange(0, n_ages, step)

plt.yticks(
    ticks=age_positions,
    labels=[
        f"{S1_pivot.index[i]:g}"
        for i in age_positions
    ]
)

plt.xlabel("Year")
plt.ylabel("Age")
plt.title("S1 Heatmap: Age x Year")
plt.tight_layout()

plt.savefig(
    "RF_S1_heatmap.png",
    dpi=300
)

plt.close()

print("RF_S1_heatmap.png saved.")

# Save the exact matrix used in the heatmap.
S1_pivot.to_csv(
    "RF_S1_heatmap_data.csv",
    encoding="utf-8-sig"
)

# =====================================================
# 16. S2 annual curves by age: 2022-2024 only
# =====================================================

plt.figure(figsize=(12, 7))

for year in sorted(S2_full["Year"].unique()):
    yearly = (
        S2_full[S2_full["Year"] == year]
        .sort_values("Age")
    )

    plt.plot(
        yearly["Age"],
        yearly["S2_RF"],
        linewidth=1.8,
        label=str(int(year))
    )

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Age")
plt.ylabel("Residual - RF Prediction (S2)")
plt.title("Annual S2 Curves by Age (2022-2024)")
plt.legend(title="Year")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "RF_S2_annual_curves_2022_2024.png",
    dpi=300
)

plt.close()

print("RF_S2_annual_curves_2022_2024.png saved.")

# =====================================================
# 17. S2 heatmap: Age x Year, 2022-2024 only
# =====================================================

S2_pivot = S2_full.pivot(
    index="Age",
    columns="Year",
    values="S2_RF"
).sort_index()

plt.figure(figsize=(8, 9))

im = plt.imshow(
    S2_pivot.to_numpy(),
    aspect="auto",
    origin="lower",
    interpolation="nearest"
)

plt.colorbar(
    im,
    label="S2: Residual - RF Prediction"
)

plt.xticks(
    ticks=np.arange(len(S2_pivot.columns)),
    labels=[
        str(int(year))
        for year in S2_pivot.columns
    ]
)

n_ages_s2 = len(S2_pivot.index)
step_s2 = max(1, int(np.ceil(n_ages_s2 / 20)))

age_positions_s2 = np.arange(0, n_ages_s2, step_s2)

plt.yticks(
    ticks=age_positions_s2,
    labels=[
        f"{S2_pivot.index[i]:g}"
        for i in age_positions_s2
    ]
)

plt.xlabel("Year")
plt.ylabel("Age")
plt.title("S2 Heatmap: Age x Year (2022-2024)")
plt.tight_layout()

plt.savefig(
    "RF_S2_heatmap_2022_2024.png",
    dpi=300
)

plt.close()

print("RF_S2_heatmap_2022_2024.png saved.")

S2_pivot.to_csv(
    "RF_S2_heatmap_data_2022_2024.csv",
    encoding="utf-8-sig"
)

# =====================================================
# 18. Compare annual mean residual, S1 and S2
#
# S2 is intentionally absent before 2022.
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    annual_summary["Year"],
    annual_summary["Residual_Mean"],
    marker="o",
    linewidth=2,
    label="Original Residual Mean"
)

plt.plot(
    annual_summary["Year"],
    annual_summary["S1_Mean"],
    marker="s",
    linewidth=2,
    label="S1: RF Prediction Mean"
)

plt.plot(
    annual_summary["Year"],
    annual_summary["S2_Mean"],
    marker="^",
    linewidth=2,
    label="S2: Remaining Residual Mean"
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Year")
plt.ylabel("Annual Mean")
plt.title("Annual Mean Comparison: Residual, S1 and S2")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "RF_S1_S2_annual_mean_comparison.png",
    dpi=300
)

plt.close()

print("RF_S1_S2_annual_mean_comparison.png saved.")

# =====================================================
# 19. Final summary
# =====================================================

print("\n============================")
print("Final Output Summary")
print("============================")
print(f"Input residual observations (2019-2024): {original_n}")
print(f"S1 observations (2019-2024): {len(S1_full)}")
print(f"S2 observations (2022-2024): {len(S2_full)}")

print("\nS1 is constructed from RF predictions.")
print("S2 is constructed only for 2022-2024:")
print("S2 = original residual - RF prediction.")

print("\nAll files generated.")
