import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import matplotlib.pyplot as plt


# ====================================================
# 1. 读取数据
# ====================================================

df = pd.read_csv(
    r"C:\Users\24495\Desktop\experiment\rate\Vasicek_NS_results\Vasicek_Overall_predictions.csv"
)


# ====================================================
# 2. 日期格式
# ====================================================

df["DATE"] = pd.to_datetime(df["DATE"])

df = df.sort_values(
    ["Tenor", "DATE"]
).reset_index(drop=True)


# ====================================================
# 3. 输出容器
# ====================================================

all_detail = []
all_shock = []
summary = []


# ====================================================
# 4. 循环处理每个期限
# ====================================================

tenors = sorted(df["Tenor"].unique())

for tenor in tenors:

    print(f"\nProcessing {tenor} ...")

    sub = df[
        df["Tenor"] == tenor
    ].copy()

    sub = sub.sort_values("DATE").reset_index(drop=True)

    # ============================================
    # Time Index
    # 2019-01 -> 1
    # ...
    # 2024-12 -> 72
    # ============================================

    sub["TimeIndex"] = np.arange(
        1,
        len(sub) + 1
    )

    X = sub[["TimeIndex"]]
    y = sub["Residual"]

    # ============================================
    # RF
    # ============================================

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=4,
        random_state=42
    )

    rf.fit(X, y)

    fitted = rf.predict(X)

    sub["RF_Fitted"] = fitted

    # ============================================
    # Performance
    # ============================================

    rmse = np.sqrt(
        mean_squared_error(
            y,
            fitted
        )
    )

    r2 = r2_score(
        y,
        fitted
    )

    summary.append({
        "Tenor": tenor,
        "RMSE": rmse,
        "R2": r2
    })

    # ============================================
    # S1R
    # RF Extracted Component
    # ============================================

    sub["S1R"] = sub["RF_Fitted"]

    # ============================================
    # S2R
    # Residual Component
    #
    # S2R = Residual - S1R
    #
    # Defined only for 2022-2024
    # ============================================

    sub["S2R"] = np.nan

    war_period = sub["Year"].between(
        2022,
        2024
    )

    sub.loc[
        war_period,
        "S2R"
    ] = (
        sub.loc[war_period, "Residual"]
        -
        sub.loc[war_period, "S1R"]
    )

    # ============================================
    # Detail Output
    # ============================================

    detail_cols = [
        "DATE",
        "Year",
        "Tenor",
        "Residual",
        "RF_Fitted",
        "S1R",
        "S2R"
    ]

    all_detail.append(
        sub[detail_cols]
    )

    # ============================================
    # Shock Output
    # ============================================

    shock_cols = [
        "DATE",
        "Year",
        "Tenor",
        "S1R",
        "S2R"
    ]

    all_shock.append(
        sub[shock_cols]
    )

    # ============================================
    # Figure
    # ============================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        sub["DATE"],
        sub["Residual"],
        label="Residual"
    )

    plt.plot(
        sub["DATE"],
        sub["RF_Fitted"],
        linewidth=3,
        label="RF Fitted"
    )

    plt.title(
        f"{tenor} Shock Extraction"
    )

    plt.xlabel("Date")
    plt.ylabel("Residual")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{tenor}_RF_Shock.png",
        dpi=300
    )

    plt.close()


# ====================================================
# 5. 合并输出
# ====================================================

detail_df = pd.concat(
    all_detail,
    ignore_index=True
)

shock_df = pd.concat(
    all_shock,
    ignore_index=True
)

summary_df = pd.DataFrame(summary)


# ====================================================
# 6. Excel输出
# ====================================================

detail_df.to_excel(
    "rate_rf_detail.xlsx",
    index=False
)

shock_df.to_excel(
    "rate_shock_curve.xlsx",
    index=False
)

summary_df.to_excel(
    "rate_rf_summary.xlsx",
    index=False
)


# ====================================================
# 7. 完成
# ====================================================

print("\n===================================")
print("Rate Shock Analysis Completed")
print("===================================")

print("\nGenerated Files:")

print("1. rate_rf_detail.xlsx")
print("2. rate_shock_curve.xlsx")
print("3. rate_rf_summary.xlsx")

print("\nFigures:")

for tenor in tenors:
    print(f"{tenor}_RF_Shock.png")
