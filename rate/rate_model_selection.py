import pandas as pd
import numpy as np

from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ====================================================
# 1. 读取数据
# ====================================================

df = pd.read_csv(
    r"C:\Users\24495\Desktop\experiment\ECB Data Portal.csv"
)

df["DATE"] = pd.to_datetime(df["DATE"])

df["Year"] = df["DATE"].dt.year
df["Month"] = df["DATE"].dt.month

# ====================================================
# 2. 时间索引
# ====================================================

df = df.sort_values("DATE").reset_index(drop=True)

df["t"] = np.arange(len(df))

# ====================================================
# 3. Train / Validation
# ====================================================

train = df[
    (df["Year"] >= 2015)
    & (df["Year"] <= 2017)
].copy()

valid = df[
    (df["Year"] == 2018)
].copy()

# ====================================================
# 4. 利率列
# ====================================================

rate_cols = [
    "SR_3M",
    "SR_1Y",
    "SR_2Y",
    "SR_5Y",
    "SR_7Y",
    "SR_10Y"
]

# ====================================================
# 5. 输出容器
# ====================================================

comparison_results = []

parameter_results = []

# ====================================================
# 6. 模型定义
# ====================================================

def exponential_model(t, a, b, c):
    return a + b*np.exp(c*t)

def logistic_model(t, L, K, a, b):
    return L + K/(1 + np.exp(-(a+b*t)))

# ====================================================
# 7. 主循环
# ====================================================

for tau in rate_cols:

    print("\n===================================")
    print(tau)
    print("===================================")

    y_train = train[tau].values
    y_valid = valid[tau].values

    t_train = train["t"].values
    t_valid = valid["t"].values

    model_scores = []

    # =================================================
    # MODEL 1 : LINEAR
    # =================================================

    X_train = t_train.reshape(-1,1)
    X_valid = t_valid.reshape(-1,1)

    model = LinearRegression()

    model.fit(X_train, y_train)

    pred = model.predict(X_valid)

    mse = mean_squared_error(y_valid, pred)
    rmse = np.sqrt(mse)

    model_scores.append(
        ["Linear", mse, rmse]
    )

    parameter_results.append(
        [tau,"Linear","Intercept",model.intercept_]
    )

    parameter_results.append(
        [tau,"Linear","Slope",model.coef_[0]]
    )

    # =================================================
    # MODEL 2 : QUADRATIC
    # =================================================

    X_train_q = pd.DataFrame({
        "t":t_train,
        "t2":t_train**2
    })

    X_valid_q = pd.DataFrame({
        "t":t_valid,
        "t2":t_valid**2
    })

    model_q = LinearRegression()

    model_q.fit(
        X_train_q,
        y_train
    )

    pred = model_q.predict(X_valid_q)

    mse = mean_squared_error(y_valid,pred)
    rmse = np.sqrt(mse)

    model_scores.append(
        ["Quadratic",mse,rmse]
    )

    parameter_results.append(
        [tau,"Quadratic","Intercept",
         model_q.intercept_]
    )

    parameter_results.append(
        [tau,"Quadratic","t",
         model_q.coef_[0]]
    )

    parameter_results.append(
        [tau,"Quadratic","t2",
         model_q.coef_[1]]
    )

    # =================================================
    # MODEL 3 : EXPONENTIAL
    # =================================================

    try:

        params,_ = curve_fit(
            exponential_model,
            t_train,
            y_train,
            maxfev=50000
        )

        pred = exponential_model(
            t_valid,
            *params
        )

        mse = mean_squared_error(
            y_valid,
            pred
        )

        rmse = np.sqrt(mse)

        model_scores.append(
            ["Exponential",mse,rmse]
        )

        names = ["a","b","c"]

        for n,v in zip(names,params):

            parameter_results.append(
                [tau,"Exponential",n,v]
            )

    except:

        model_scores.append(
            ["Exponential",
             np.nan,
             np.nan]
        )

    # =================================================
    # MODEL 4 : LOGISTIC
    # =================================================

    try:

        params,_ = curve_fit(
            logistic_model,
            t_train,
            y_train,
            p0=[
                np.min(y_train),
                np.max(y_train),
                0,
                0.1
            ],
            maxfev=100000
        )

        pred = logistic_model(
            t_valid,
            *params
        )

        mse = mean_squared_error(
            y_valid,
            pred
        )

        rmse = np.sqrt(mse)

        model_scores.append(
            ["Logistic",
             mse,
             rmse]
        )

        names = [
            "L",
            "K",
            "a",
            "b"
        ]

        for n,v in zip(names,params):

            parameter_results.append(
                [tau,"Logistic",n,v]
            )

    except:

        model_scores.append(
            ["Logistic",
             np.nan,
             np.nan]
        )

    # =================================================
    # MODEL 5 : AR(1)+TREND
    # =================================================

    train_ar = train[
        ["t",tau]
    ].copy()

    train_ar["lag"] = (
        train_ar[tau]
        .shift(1)
    )

    train_ar = train_ar.dropna()

    X_train_ar = train_ar[
        ["t","lag"]
    ]

    y_train_ar = train_ar[tau]

    model_ar = LinearRegression()

    model_ar.fit(
        X_train_ar,
        y_train_ar
    )

    valid_ar = valid[
        ["t",tau]
    ].copy()

    valid_ar["lag"] = (
        df[tau]
        .shift(1)
        .loc[valid_ar.index]
        .values
    )

    X_valid_ar = valid_ar[
        ["t","lag"]
    ]

    pred = model_ar.predict(
        X_valid_ar
    )

    mse = mean_squared_error(
        y_valid,
        pred
    )

    rmse = np.sqrt(mse)

    model_scores.append(
        ["AR1",
         mse,
         rmse]
    )

    parameter_results.append(
        [tau,
         "AR1",
         "Intercept",
         model_ar.intercept_]
    )

    parameter_results.append(
        [tau,
         "AR1",
         "Trend",
         model_ar.coef_[0]]
    )

    parameter_results.append(
        [tau,
         "AR1",
         "Phi",
         model_ar.coef_[1]]
    )

    # =================================================
    # Ranking
    # =================================================

    score_df = pd.DataFrame(
        model_scores,
        columns=[
            "Model",
            "MSE",
            "RMSE"
        ]
    )

    score_df = score_df.sort_values(
        "RMSE"
    )

    score_df["Rank"] = (
        np.arange(
            len(score_df)
        ) + 1
    )

    print(
        "Best Model:",
        score_df.iloc[0]["Model"]
    )

    for _,row in score_df.iterrows():

        comparison_results.append(
            [
                tau,
                row["Model"],
                row["MSE"],
                row["RMSE"],
                row["Rank"]
            ]
        )

# ====================================================
# 8. 保存结果
# ====================================================

comparison_df = pd.DataFrame(
    comparison_results,
    columns=[
        "Tau",
        "Model",
        "MSE",
        "RMSE",
        "Rank"
    ]
)

parameter_df = pd.DataFrame(
    parameter_results,
    columns=[
        "Tau",
        "Model",
        "Parameter",
        "Value"
    ]
)

comparison_df.to_excel(
    "2017_model_comparison.xlsx",
    index=False
)

parameter_df.to_excel(
    "2017_model_parameters.xlsx",
    index=False
)

print("\n===================================")
print("FINISHED")
print("===================================")
print("model_comparison.xlsx")
print("model_parameters.xlsx")