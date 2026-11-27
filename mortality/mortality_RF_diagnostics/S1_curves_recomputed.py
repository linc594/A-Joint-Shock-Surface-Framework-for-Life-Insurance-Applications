
# -*- coding: utf-8 -*-
"""
Plot S1 curves by age for 2019-2024.
Input format:
Age, 2019, 2020, 2021, 2022, 2023, 2024
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. User settings
# ============================================================

INPUT_FILE = r"C:\Users\24495\Desktop\experiment\mortality\mortality_RF_diagnostics\LC\S1_age_year_matrix.csv"

OUTPUT_DIR = r"C:\Users\24495\Desktop\experiment\mortality\mortality_RF_diagnostics\LC\S1_curves_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

YEARS = [2019, 2020, 2021, 2022, 2023, 2024]

# ============================================================
# 2. Load data
# ============================================================

df = pd.read_csv(INPUT_FILE)

# Remove empty columns
df = df.dropna(axis=1, how="all")

# Identify age column
age_col = next(
    (c for c in df.columns if str(c).strip().lower() == "age"),
    None
)

if age_col is None:
    raise ValueError("Age column not found.")

df = df.rename(columns={age_col: "Age"})

# Identify year columns
year_columns = {}

for year in YEARS:
    candidates = [
        c for c in df.columns
        if str(c).strip() == str(year)
    ]

    if not candidates:
        raise ValueError(f"Year column {year} not found.")

    year_columns[year] = candidates[0]

# Convert to numeric
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

for year, col in year_columns.items():
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["Age"])
df["Age"] = df["Age"].astype(int)

df = df.sort_values("Age")

# ============================================================
# 3. Plot S1 curves
# ============================================================

plt.figure(figsize=(11, 6))

for year in YEARS:

    col = year_columns[year]

    part = df[["Age", col]].dropna().sort_values("Age")

    if not part.empty:

        plt.plot(
            part["Age"],
            part[col],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=str(year)
        )

plt.axhline(
    0,
    color="black",
    linewidth=0.9,
    linestyle="--"
)

plt.xlabel("Age")
plt.ylabel("S1 (RF fitted component)")
plt.title("S1 Curves by Age (2019-2024)")

plt.grid(True, alpha=0.3)
plt.legend(title="Year")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "S1_curves_recomputed.png"),
    dpi=300
)

plt.close()

print("S1 curves successfully generated.")
print(
    "Output:",
    os.path.join(OUTPUT_DIR, "S1_curves_recomputed.png")
)
