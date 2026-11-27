import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# =====================================================
# 1. 读取数据
# =====================================================

df = pd.read_csv(
    r"C:\Users\24495\Desktop\experiment\ECB Data Portal.csv"
)

# 日期格式

df["DATE"] = pd.to_datetime(df["DATE"])

df = df.sort_values("DATE").reset_index(drop=True)

# =====================================================
# 2. 参数设置
# =====================================================

TRAIN_END_YEAR = 2018

TENORS = [
    "SR_3M",
    "SR_1Y",
    "SR_2Y",
    "SR_5Y",
    "SR_7Y",
    "SR_10Y"
]

# =====================================================
# 3. 提取年份
# =====================================================

df["Year"] = df["DATE"].dt.year

# =====================================================
# 4. 保存结果
# =====================================================

all_residuals = []

parameter_results = []

# =====================================================
# 5. 每个期限单独拟合 AR(1)
# =====================================================

for tenor in TENORS:

    temp = df[["DATE", "Year", tenor]].copy()

    temp = temp.rename(
        columns={tenor: "Rate"}
    )

    temp["LagRate"] = temp["Rate"].shift(1)

    temp = temp.dropna().reset_index(drop=True)

    # ============================================
    # train
    # ============================================

    train = temp[
        temp["Year"] <= TRAIN_END_YEAR
    ].copy()

    # ============================================
    # test
    # ============================================

    test = temp[
        temp["Year"] > TRAIN_END_YEAR
    ].copy()

    # ============================================
    # AR(1)
    # ============================================

    model = LinearRegression()

    model.fit(
        train[["LagRate"]],
        train["Rate"]
    )

    alpha = model.intercept_
    phi = model.coef_[0]

    parameter_results.append(
        {
            "Tenor": tenor,
            "Alpha": alpha,
            "Phi": phi
        }
    )

    # ============================================
    # One-Step Forecast
    # 使用真实上一期
    # ============================================

    test["Predicted"] = model.predict(
        test[["LagRate"]]
    )

    # ============================================
    # Residual
    # ============================================

    test["Actual"] = test["Rate"]

    test["AbsoluteResidual"] = (
        test["Actual"]
        - test["Predicted"]
    )

    test["RelativeResidual"] = (
        test["Actual"]
        - test["Predicted"]
    ) / np.where(
        np.abs(test["Predicted"]) < 1e-8,
        np.nan,
        np.abs(test["Predicted"])
    )

    test["Tenor"] = tenor

    all_residuals.append(
        test[
            [
                "DATE",
                "Year",
                "Tenor",
                "Actual",
                "Predicted",
                "AbsoluteResidual",
                "RelativeResidual"
            ]
        ]
    )

# =====================================================
# 6. 合并残差表
# =====================================================

residual_df = pd.concat(
    all_residuals,
    ignore_index=True
)

# =====================================================
# 7. 输出残差表
# =====================================================

residual_df.to_excel(
    "rate_residual_table.xlsx",
    index=False
)

print(
    "rate_residual_table.xlsx 已生成"
)

# =====================================================
# 8. summary
# =====================================================

summary_list = []

for (year, tenor), group in residual_df.groupby(
    ["Year", "Tenor"]
):

    rmse = np.sqrt(
        np.mean(
            group["AbsoluteResidual"]**2
        )
    )

    mean_abs = np.mean(
        np.abs(
            group["AbsoluteResidual"]
        )
    )

    mean_rel = np.mean(
        np.abs(
            group["RelativeResidual"]
        )
    )

    summary_list.append(
        {
            "Year": year,
            "Tenor": tenor,
            "MeanAbsResidual": mean_abs,
            "RMSE": rmse,
            "MeanRelativeResidual": mean_rel
        }
    )

summary_df = pd.DataFrame(
    summary_list
)

summary_df.to_excel(
    "rate_summary.xlsx",
    index=False
)

print(
    "rate_summary.xlsx 已生成"
)

# =====================================================
# 9. 参数表
# =====================================================

parameter_df = pd.DataFrame(
    parameter_results
)

parameter_df.to_excel(
    "rate_parameters.xlsx",
    index=False
)

print(
    "rate_parameters.xlsx 已生成"
)

# =====================================================
# 10. 输出参数
# =====================================================

print("\n============================")
print("AR(1) PARAMETERS")
print("============================")

print(parameter_df)

print("\n完成")