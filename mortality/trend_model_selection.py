import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error
)

from scipy.optimize import curve_fit

# =====================================================
# 1. Read Data
# =====================================================

df = pd.read_excel(r"C:\Users\24495\Desktop\experiment\mortality.xlsx")

# remove 85+
df = df[df["Age"] <= 84].copy()

# =====================================================
# 2. Train / Validation Split
# =====================================================

train = df[df["Year"] <= 2017].copy()
valid = df[df["Year"] == 2018].copy()

# =====================================================
# 3. Evaluation Function
# =====================================================

def evaluate_model(name, y_true, y_pred):

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"MSE  : {mse:.10f}")
    print(f"RMSE : {rmse:.10f}")

    return {
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
    }


# =====================================================
# Model 1
# Gompertz
#
# log(qx)=a+b*Age
# =====================================================

m1 = LinearRegression()

X_train = train[["Age"]]
y_train = np.log(train["qx"])

m1.fit(X_train, y_train)

pred_log = m1.predict(valid[["Age"]])

valid_m1 = valid.copy()

valid_m1["qx_pred"] = np.exp(pred_log)

valid_m1["residual"] = (
    valid_m1["qx"] -
    valid_m1["qx_pred"]
)

result1 = evaluate_model(
    "Model 1 : Gompertz",
    valid_m1["qx"],
    valid_m1["qx_pred"]
)


# =====================================================
# Model 2
# Gompertz + Time Drift
#
# log(qx)=a+b*Age+c*Year
# =====================================================

m2 = LinearRegression()

X_train = train[["Age","Year"]]
y_train = np.log(train["qx"])

m2.fit(X_train, y_train)

pred_log = m2.predict(
    valid[["Age","Year"]]
)

valid_m2 = valid.copy()

valid_m2["qx_pred"] = np.exp(pred_log)

valid_m2["residual"] = (
    valid_m2["qx"] -
    valid_m2["qx_pred"]
)

result2 = evaluate_model(
    "Model 2 : Gompertz + Drift",
    valid_m2["qx"],
    valid_m2["qx_pred"]
)


# =====================================================
# Model 3
# Gompertz-Makeham
#
# q=A+exp(B+C*Age+D*Year)
# =====================================================

def makeham_model(X, A, B, C, D):

    age = X[:,0]
    year = X[:,1]

    return (
        A +
        np.exp(
            B +
            C*age +
            D*(year-2015)
        )
    )

X_train_np = train[
    ["Age","Year"]
].values

y_train_np = train["qx"].values

params, _ = curve_fit(
    makeham_model,
    X_train_np,
    y_train_np,
    p0=[0.0001,-9,0.08,-0.01],
    maxfev=50000
)

X_valid_np = valid[
    ["Age","Year"]
].values

pred = makeham_model(
    X_valid_np,
    *params
)

valid_m3 = valid.copy()

valid_m3["qx_pred"] = pred

valid_m3["residual"] = (
    valid_m3["qx"] -
    valid_m3["qx_pred"]
)

result3 = evaluate_model(
    "Model 3 : Gompertz-Makeham",
    valid_m3["qx"],
    valid_m3["qx_pred"]
)

# =====================================================
# Model 4
# LC-Lite
#
# log(qx)=a+b*Age+c*Year+d*Age*Year
# =====================================================

train["AgeYear"] = (
    train["Age"] *
    (train["Year"] - 2015)
)

valid["AgeYear"] = (
    valid["Age"] *
    (valid["Year"] - 2015)
)

m4 = LinearRegression()

X_train = train[
    ["Age","Year","AgeYear"]
]

y_train = np.log(train["qx"])

m4.fit(X_train, y_train)

pred_log = m4.predict(
    valid[
        ["Age","Year","AgeYear"]
    ]
)

valid_m4 = valid.copy()

valid_m4["qx_pred"] = np.exp(pred_log)

valid_m4["residual"] = (
    valid_m4["qx"] -
    valid_m4["qx_pred"]
)

result4 = evaluate_model(
    "Model 4 : LC-Lite",
    valid_m4["qx"],
    valid_m4["qx_pred"]
)

# =====================================================
# Summary Table
# =====================================================

summary = pd.DataFrame([
    result1,
    result2,
    result3,
    result4
])

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(summary)

summary.to_excel(
    "trend_model_comparison.xlsx",
    index=False
)

print("\nSaved:")
print("trend_model_comparison.xlsx")