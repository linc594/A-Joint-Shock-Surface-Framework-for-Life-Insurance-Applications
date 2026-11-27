import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import curve_fit

# ====================================================
# 1. 参数设置
# ====================================================

TRAIN_END_YEAR = 2018
# 如果要试 2019:
# TRAIN_END_YEAR = 2019

# ====================================================
# 2. 读取数据
# ====================================================

df = pd.read_excel(
    r"C:\Users\24495\Desktop\experiment\mortality.xlsx"
)

# ====================================================
# 3. 划分训练集和预测集
# ====================================================

train_df = df[
    (df["Year"] >= 2015)
    & (df["Year"] <= TRAIN_END_YEAR)
    & (df["Age"] < 85)
].copy()

test_df = df[
    (df["Year"] > TRAIN_END_YEAR)
    & (df["Year"] <= 2024)
].copy()

# ====================================================
# 4. Gompertz-Makeham + Trend
#
# ====================================================

def makeham_model(X, A, B, C, D):

    age, year = X

    return (
        A +
        np.exp(
            B +
            C*age +
            D*(year-2015)
        )
    )

# ====================================================
# 5. 拟合
# ====================================================

ages = train_df["Age"].values
years = train_df["Year"].values

qx = train_df["qx"].values


params, _ = curve_fit(
    makeham_model,
    (ages, years),
    qx,
    p0=[0.0001,-9,0.08,-0.01],
    maxfev=50000
)

A, B, C, D = params

print("\n============================")
print("Fitted Parameters")
print("============================")
print(f"A = {A}")
print(f"B = {B}")
print(f"C = {C}")
print(f"D = {D}")

# ====================================================
# 6. 预测
# ====================================================

pred_list = []

for _, row in test_df.iterrows():

    age = row["Age"]
    year = row["Year"]

    if age >= 85:

        pred = 1.0

    else:

        pred = makeham_model(
            (np.array([age]),
             np.array([year])),
            A, B, C, D
        )[0]

    pred_list.append(pred)

test_df["qx_pred"] = pred_list

# ====================================================
# 7. 残差
# ====================================================

test_df["absolute_residual"] = (
    test_df["qx"] -
    test_df["qx_pred"]
)

test_df["relative_residual"] = (
    test_df["qx"] -
    test_df["qx_pred"]
) / test_df["qx_pred"]

# ====================================================
# 8. 输出完整残差表
# ====================================================

output_cols = [
    "Year",
    "Age",
    "qx",
    "qx_pred",
    "absolute_residual",
    "relative_residual"
]

test_df[output_cols].to_excel(
    "residual_table.xlsx",
    index=False
)

print(
    "\nresidual_table.xlsx 已生成"
)

# ====================================================
# 9. 年度汇总
# ====================================================

summary = (
    test_df
    .groupby("Year")
    .agg(
        MeanAbsResidual=(
            "absolute_residual",
            lambda x: np.mean(np.abs(x))
        ),
        RMSE=(
            "absolute_residual",
            lambda x: np.sqrt(
                np.mean(x**2)
            )
        ),
        MeanRelativeResidual=(
            "relative_residual",
            lambda x: np.mean(
                np.abs(x)
            )
        )
    )
    .reset_index()
)

summary.to_excel(
    "summary.xlsx",
    index=False
)

print(
    "summary.xlsx 已生成"
)

# ====================================================
# 10. 热力图
# ====================================================

pivot_abs = test_df.pivot(
    index="Year",
    columns="Age",
    values="absolute_residual"
)

plt.figure(figsize=(16,6))

sns.heatmap(
    pivot_abs,
    cmap="RdBu_r",
    center=0
)

plt.title(
    f"Gompertz-Makeham Residual Heatmap ({TRAIN_END_YEAR} Training End)"
)

plt.xlabel("Age")
plt.ylabel("Year")

plt.tight_layout()
plt.show()

# ====================================================
# 11. 相对残差热力图
# ====================================================

pivot_rel = test_df.pivot(
    index="Year",
    columns="Age",
    values="relative_residual"
)

plt.figure(figsize=(16,6))

sns.heatmap(
    pivot_rel,
    cmap="RdBu_r",
    center=0
)

plt.title(
    f"Relative Residual Heatmap ({TRAIN_END_YEAR} Training End)"
)

plt.xlabel("Age")
plt.ylabel("Year")

plt.tight_layout()
plt.show()

print("\n全部完成")