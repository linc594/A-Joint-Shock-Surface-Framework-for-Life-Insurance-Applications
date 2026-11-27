import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# =====================================================
# 1. Read residual data
# =====================================================

df = pd.read_excel(
    r"C:\Users\24495\Desktop\experiment\mortality\residual_table.xlsx"
)
# =====================================================
# 2. Keep post-2019 observations
# =====================================================

df = df[
    (df["Year"] >= 2019)
    & (df["Year"] <= 2024)
].copy()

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
# 11. Construct S1M
#
# Covid shock:
# mean residual during 2019-2024
# =====================================================

S1M = (
    df
    .groupby("Age")["residual"]
    .mean()
    .reset_index()
)

S1M.columns = [
    "Age",
    "S1M"
]

S1M.to_csv(
    "S1M_curve.csv",
    index=False
)

print("S1M_curve.csv saved.")

# =====================================================
# 12. Plot S1M
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    S1M["Age"],
    S1M["S1M"],
    linewidth=2
)

plt.xlabel("Age")
plt.ylabel("Covid Shock (S1M)")
plt.title("Mortality Covid Shock Curve")

plt.grid(True)

plt.tight_layout()
plt.savefig(
    "S1M_curve.png",
    dpi=300
)
plt.close()

print("S1M_curve.png saved.")

# =====================================================
# 13. Construct S2M
#
# War incremental shock:
#
# mean(2022-2024)
# -
# mean(2019-2021)
# =====================================================

before_war = (
    df[
        df["Year"].between(2019, 2021)
    ]
    .groupby("Age")["residual"]
    .mean()
)

after_war = (
    df[
        df["Year"].between(2022, 2024)
    ]
    .groupby("Age")["residual"]
    .mean()
)

S2M = pd.DataFrame({
    "Age": before_war.index,
    "S2M":
        after_war.values
        -
        before_war.values
})

S2M.to_csv(
    "S2M_curve.csv",
    index=False
)

print("S2M_curve.csv saved.")

# =====================================================
# 14. Plot S2M
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    S2M["Age"],
    S2M["S2M"],
    linewidth=2
)

plt.xlabel("Age")
plt.ylabel("War Shock (S2M)")
plt.title("Incremental Mortality Shock of Russo-Ukrainian War")

plt.grid(True)

plt.tight_layout()
plt.savefig(
    "S2M_curve.png",
    dpi=300
)
plt.close()

print("S2M_curve.png saved.")

# =====================================================
# Finished
# =====================================================

print("\n============================")
print("All files generated.")
print("============================")