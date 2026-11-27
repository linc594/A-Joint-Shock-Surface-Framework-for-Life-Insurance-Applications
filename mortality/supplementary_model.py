
import numpy as np
import pandas as pd

# =====================================================
# 0. Configuration
# =====================================================

INPUT_FILE = r"mortality.xlsx"
OUTPUT_FILE = "LC_CBD_trend_results.xlsx"

TRAIN_YEARS = [2015, 2016, 2017, 2018]
ALL_YEARS = list(range(2015, 2025))

LC_AGE_MIN = 0
LC_AGE_MAX = 84

CBD_AGE_MIN = 50
CBD_AGE_MAX = 84

EPS = 1e-10


# =====================================================
# 1. Read and validate data
# =====================================================

df = pd.read_excel(INPUT_FILE)

required_cols = {"Age", "Year", "qx"}
missing_cols = required_cols - set(df.columns)

if missing_cols:
    raise ValueError(
        f"Missing required columns: {missing_cols}"
    )

df = df[["Age", "Year", "qx"]].copy()
df = df[df["Age"] <= 84].copy()

df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["qx"] = pd.to_numeric(df["qx"], errors="coerce")

df = df.dropna(subset=["Age", "Year", "qx"])

df["Age"] = df["Age"].astype(int)
df["Year"] = df["Year"].astype(int)

# This script assumes qx is a probability in (0, 1),
# not a percentage such as 5.2.
if not df["qx"].between(0, 1, inclusive="neither").all():
    raise ValueError(
        "qx must be strictly between 0 and 1. "
        "Please check whether qx is stored as a probability "
        "or as a percentage."
    )

if df.duplicated(["Age", "Year"]).any():
    raise ValueError(
        "Duplicate Age-Year observations found. "
        "Please select the intended country/aggregate first."
    )

df = df.sort_values(["Year", "Age"]).reset_index(drop=True)

print("Input data shape:", df.shape)
print("Available years:", sorted(df["Year"].unique()))
print("Available ages:", df["Age"].min(), "-", df["Age"].max())


# =====================================================
# 2. Helper functions
# =====================================================

def make_matrix(data, ages, years):
    """Create a complete age-by-year qx matrix."""

    subset = data[
        data["Age"].isin(ages)
        & data["Year"].isin(years)
    ]

    matrix = subset.pivot(
        index="Age",
        columns="Year",
        values="qx"
    )

    matrix = matrix.reindex(
        index=ages,
        columns=years
    )

    if matrix.isna().any().any():
        missing_count = int(matrix.isna().sum().sum())
        raise ValueError(
            f"Missing Age-Year cells: {missing_count}. "
            "The selected model requires a complete matrix. "
            "Check the source data before proceeding."
        )

    return matrix.astype(float)


def annual_mse(actual, predicted):
    """MSE on the original qx scale."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(np.mean((actual - predicted) ** 2))


def report_mse(model_name, actual_matrix, trend_matrix):
    """Print annual training MSE and overall MSE."""

    rows = []

    print("\n" + "=" * 65)
    print(model_name, "- TRAINING FIT MSE")
    print("=" * 65)

    for year in TRAIN_YEARS:
        mse = annual_mse(
            actual_matrix[year].values,
            trend_matrix[year].values
        )

        rows.append({
            "Model": model_name,
            "Year": year,
            "MSE": mse
        })

        print(f"{year} MSE: {mse:.12g}")

    overall_mse = annual_mse(
        actual_matrix[TRAIN_YEARS].to_numpy().ravel(),
        trend_matrix[TRAIN_YEARS].to_numpy().ravel()
    )

    rows.append({
        "Model": model_name,
        "Year": "Overall",
        "MSE": overall_mse
    })

    print("-" * 65)
    print(f"Overall MSE: {overall_mse:.12g}")

    return pd.DataFrame(rows)


def build_trend_output(model_name, trend_matrix):
    """Convert a trend matrix into long-format output."""

    result = (
        trend_matrix
        .rename_axis(index="Age", columns="Year")
        .stack()
        .rename("qx_trend")
        .reset_index()
    )

    result.insert(0, "Model", model_name)

    return result


def extrapolate_drift(values, train_years, all_years):
    """
    Random walk with drift:
        k[t] = k[t-1] + drift + innovation

    Drift is estimated as the mean of annual differences.
    Future values use the conditional expectation:
        E[k[T+h] | information through T] = k[T] + h * drift

    No future random innovations are simulated.
    """

    values = np.asarray(values, dtype=float)
    years = np.asarray(train_years, dtype=int)

    if len(values) != len(years):
        raise ValueError("Factor values and years do not match.")

    if len(values) < 2:
        raise ValueError(
            "At least two annual factor observations are required."
        )

    year_diffs = np.diff(years)

    if not np.all(year_diffs == 1):
        raise ValueError(
            "Training years must be consecutive for this implementation."
        )

    # Average annual change in the factor
    drift = float(np.mean(np.diff(values)))

    result = {}

    for year, value in zip(train_years, values):
        result[year] = float(value)

    last_year = train_years[-1]
    last_value = float(values[-1])

    for year in all_years:
        if year > last_year:
            result[year] = (
                last_value + (year - last_year) * drift
            )

    return result, drift


# =====================================================
# 3. Lee-Carter-type model for qx
#
# log(qx) = ax + bx * kt + error
#
# Training: 2015-2018
# Future kt: random walk with drift, conditional mean
# =====================================================

lc_ages = sorted(
    df.loc[
        df["Age"].between(LC_AGE_MIN, LC_AGE_MAX),
        "Age"
    ].unique()
)

if not set(TRAIN_YEARS).issubset(set(df["Year"])):
    raise ValueError("Some Lee-Carter training years are missing.")

lc_q_train = make_matrix(
    df,
    lc_ages,
    TRAIN_YEARS
)

log_q_train = np.log(lc_q_train.to_numpy())

# Age-specific average log mortality
ax = log_q_train.mean(axis=1)

# Remove age-specific means
centered = log_q_train - ax[:, None]

# Rank-one singular value decomposition
U, singular_values, Vt = np.linalg.svd(
    centered,
    full_matrices=False
)

# First component only
u1 = U[:, 0]
s1 = singular_values[0]
v1 = Vt[0, :]

# Standardizing constraints:
# sum(bx) = 1
# sum(kt) = 0 (up to numerical precision)
sum_u1 = float(u1.sum())

if abs(sum_u1) < 1e-12:
    raise ValueError(
        "Lee-Carter normalization failed: sum of first "
        "left singular vector is too close to zero."
    )

bx = u1 / sum_u1
kt_train = s1 * sum_u1 * v1

# Normalize sign for a reproducible parameter presentation
if np.corrcoef(
    np.arange(len(kt_train)),
    kt_train
)[0, 1] < 0:
    bx = -bx
    kt_train = -kt_train

# Estimate drift and extrapolate kt through 2024
kt_all, lc_drift = extrapolate_drift(
    kt_train,
    TRAIN_YEARS,
    ALL_YEARS
)

lc_parameter_age = pd.DataFrame({
    "Age": lc_ages,
    "ax": ax,
    "bx": bx
})

lc_parameter_time = pd.DataFrame({
    "Year": ALL_YEARS,
    "kt": [kt_all[y] for y in ALL_YEARS],
    "Period": [
        "Training" if y in TRAIN_YEARS else "Extrapolation"
        for y in ALL_YEARS
    ]
})

lc_parameter_summary = pd.DataFrame({
    "Parameter": [
        "Training start",
        "Training end",
        "Number of training years",
        "Number of ages",
        "Sum of bx",
        "Mean of training kt",
        "Estimated kt drift"
    ],
    "Value": [
        TRAIN_YEARS[0],
        TRAIN_YEARS[-1],
        len(TRAIN_YEARS),
        len(lc_ages),
        bx.sum(),
        kt_train.mean(),
        lc_drift
    ]
})

# Generate trend for all ages and years
lc_trend_values = np.zeros(
    (len(lc_ages), len(ALL_YEARS))
)

for j, year in enumerate(ALL_YEARS):
    log_q_hat = ax + bx * kt_all[year]
    lc_trend_values[:, j] = np.exp(log_q_hat)

lc_trend_matrix = pd.DataFrame(
    lc_trend_values,
    index=lc_ages,
    columns=ALL_YEARS
)

# Training-period fitted MSE on the qx scale
lc_mse = report_mse(
    "Lee-Carter-type qx model",
    lc_q_train,
    lc_trend_matrix[TRAIN_YEARS]
)

print("\n" + "=" * 65)
print("LEE-CARTER-TYPE PARAMETERS")
print("=" * 65)

print("\nAge parameters (ax, bx):")
print(lc_parameter_age.to_string(index=False))

print("\nTime factors (kt):")
print(lc_parameter_time.to_string(index=False))

print("\nSummary:")
print(lc_parameter_summary.to_string(index=False))


# =====================================================
# 4. CBD model for ages 50-84
#
# logit(qx) = kappa1[t]
#             + (Age - mean_age) * kappa2[t]
#             + error
#
# Estimate two factors separately for each training year.
# Extrapolate each factor using random walk with drift.
# =====================================================

cbd_ages = sorted(
    df.loc[
        df["Age"].between(CBD_AGE_MIN, CBD_AGE_MAX),
        "Age"
    ].unique()
)

if len(cbd_ages) == 0:
    raise ValueError("No observations found in the CBD age range.")

cbd_q_train = make_matrix(
    df,
    cbd_ages,
    TRAIN_YEARS
)

cbd_age_center = float(np.mean(cbd_ages))
cbd_age_effect = np.asarray(cbd_ages, dtype=float) - cbd_age_center

# Design matrix for each year's cross-sectional fit
X_cbd = np.column_stack([
    np.ones(len(cbd_ages)),
    cbd_age_effect
])

kappa1_train = []
kappa2_train = []

for year in TRAIN_YEARS:
    q = cbd_q_train[year].to_numpy()

    # Logit transformation
    logit_q = np.log(q / (1.0 - q))

    # OLS estimation for the two annual CBD factors
    beta, _, _, _ = np.linalg.lstsq(
        X_cbd,
        logit_q,
        rcond=None
    )

    kappa1_train.append(float(beta[0]))
    kappa2_train.append(float(beta[1]))

kappa1_train = np.asarray(kappa1_train)
kappa2_train = np.asarray(kappa2_train)

# Extrapolate both factors independently
kappa1_all, cbd_drift1 = extrapolate_drift(
    kappa1_train,
    TRAIN_YEARS,
    ALL_YEARS
)

kappa2_all, cbd_drift2 = extrapolate_drift(
    kappa2_train,
    TRAIN_YEARS,
    ALL_YEARS
)

cbd_parameter_time = pd.DataFrame({
    "Year": ALL_YEARS,
    "kappa1": [kappa1_all[y] for y in ALL_YEARS],
    "kappa2": [kappa2_all[y] for y in ALL_YEARS],
    "Period": [
        "Training" if y in TRAIN_YEARS else "Extrapolation"
        for y in ALL_YEARS
    ]
})

cbd_parameter_summary = pd.DataFrame({
    "Parameter": [
        "Training start",
        "Training end",
        "Number of training years",
        "Age minimum",
        "Age maximum",
        "Age center",
        "Estimated kappa1 drift",
        "Estimated kappa2 drift"
    ],
    "Value": [
        TRAIN_YEARS[0],
        TRAIN_YEARS[-1],
        len(TRAIN_YEARS),
        min(cbd_ages),
        max(cbd_ages),
        cbd_age_center,
        cbd_drift1,
        cbd_drift2
    ]
})

# Generate CBD trend for ages 50-84 and years 2015-2024
cbd_trend_values = np.zeros(
    (len(cbd_ages), len(ALL_YEARS))
)

for j, year in enumerate(ALL_YEARS):
    eta = (
        kappa1_all[year]
        + cbd_age_effect * kappa2_all[year]
    )

    # Inverse-logit transformation
    cbd_trend_values[:, j] = 1.0 / (1.0 + np.exp(-eta))

cbd_trend_matrix = pd.DataFrame(
    cbd_trend_values,
    index=cbd_ages,
    columns=ALL_YEARS
)

cbd_mse = report_mse(
    "CBD (ages 50-84)",
    cbd_q_train,
    cbd_trend_matrix[TRAIN_YEARS]
)

print("\n" + "=" * 65)
print("CBD PARAMETERS")
print("=" * 65)

print("\nAnnual factors:")
print(cbd_parameter_time.to_string(index=False))

print("\nSummary:")
print(cbd_parameter_summary.to_string(index=False))


# =====================================================
# 5. Export results
# =====================================================

OUTPUT_YEARS = list(range(2019, 2025))


def build_residual_output(df, trend_matrix, output_years):
    """
    Build a year-first residual table.

    residual = qx - qx_pred
    relative_residual = residual / qx_pred
    """

    # Convert trend matrix to long format
    pred = (
        trend_matrix
        .rename_axis(index="Age", columns="Year")
        .stack()
        .rename("qx_pred")
        .reset_index()
    )

    pred["Year"] = pred["Year"].astype(int)
    pred["Age"] = pred["Age"].astype(int)

    pred = pred[pred["Year"].isin(output_years)].copy()

    # Actual observed mortality probabilities
    actual = df[["Year", "Age", "qx"]].copy()
    actual["Year"] = actual["Year"].astype(int)
    actual["Age"] = actual["Age"].astype(int)
    actual = actual[actual["Year"].isin(output_years)].copy()

    # Merge observed and predicted values
    result = actual.merge(
        pred,
        on=["Year", "Age"],
        how="inner",
        validate="one_to_one"
    )

    # Calculate residuals
    result["residual"] = result["qx"] - result["qx_pred"]

    result["relative_residual"] = (
        result["residual"]
        / result["qx_pred"].replace(0, np.nan)
    )

    # Sort by year first, then age
    result = result[
        [
            "Year",
            "Age",
            "qx",
            "qx_pred",
            "residual",
            "relative_residual"
        ]
    ].sort_values(
        ["Year", "Age"]
    ).reset_index(drop=True)

    return result


# Build separate residual tables
lc_residual_output = build_residual_output(
    df,
    lc_trend_matrix,
    OUTPUT_YEARS
)

cbd_residual_output = build_residual_output(
    df,
    cbd_trend_matrix,
    OUTPUT_YEARS
)

# Export as separate CSV files
lc_residual_output.to_csv(
    "LC_residuals.csv",
    index=False,
    encoding="utf-8-sig"
)

cbd_residual_output.to_csv(
    "CBD_residuals.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("RESIDUAL CSV FILES SAVED")
print("=" * 65)

print("\n1. LC_residuals.csv")
print("   Model: Lee-Carter-type qx")
print("   Ages:", lc_residual_output["Age"].min(),
      "-", lc_residual_output["Age"].max())
print("   Years:", OUTPUT_YEARS)
print("   Rows:", len(lc_residual_output))

print("\n2. CBD_residuals.csv")
print("   Model: CBD")
print("   Ages:", cbd_residual_output["Age"].min(),
      "-", cbd_residual_output["Age"].max())
print("   Years:", OUTPUT_YEARS)
print("   Rows:", len(cbd_residual_output))

print("\nLee-Carter-type preview:")
print(lc_residual_output.head(10).to_string(index=False))

print("\nCBD preview:")
print(cbd_residual_output.head(10).to_string(index=False))


# Keep the original Excel export for parameters and training MSE
lc_trend_output = build_trend_output(
    "Lee-Carter-type qx",
    lc_trend_matrix
)

cbd_trend_output = build_trend_output(
    "CBD_50_84",
    cbd_trend_matrix
)

trend_output = pd.concat(
    [lc_trend_output, cbd_trend_output],
    ignore_index=True
)

mse_output = pd.concat(
    [lc_mse, cbd_mse],
    ignore_index=True
)

with pd.ExcelWriter(OUTPUT_FILE) as writer:
    trend_output.to_excel(
        writer,
        sheet_name="Trend",
        index=False
    )

    mse_output.to_excel(
        writer,
        sheet_name="Training_MSE",
        index=False
    )

    lc_parameter_age.to_excel(
        writer,
        sheet_name="LC_Age_Params",
        index=False
    )

    lc_parameter_time.to_excel(
        writer,
        sheet_name="LC_Time_Params",
        index=False
    )

    lc_parameter_summary.to_excel(
        writer,
        sheet_name="LC_Summary",
        index=False
    )

    cbd_parameter_time.to_excel(
        writer,
        sheet_name="CBD_Time_Params",
        index=False
    )

    cbd_parameter_summary.to_excel(
        writer,
        sheet_name="CBD_Summary",
        index=False
    )

print("\nExcel parameter and MSE results saved to:", OUTPUT_FILE)