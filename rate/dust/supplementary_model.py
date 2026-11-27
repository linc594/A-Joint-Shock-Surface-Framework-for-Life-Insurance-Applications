
"""
新增利率趋势模型：Vasicek-type + Nelson-Siegel

训练期：2015-2018
预测及残差分析期：2019-2024

输出：
1. Vasicek_trend_predictions.csv
2. Nelson_Siegel_trend_predictions.csv
3. Vasicek_parameters.csv
4. Nelson_Siegel_parameters.csv
5. Interest_rate_MSE_summary.csv
6. Nelson_Siegel_lambda_sensitivity.csv

原有趋势模型选择脚本不会被修改。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


# ============================================================
# 1. 配置
# ============================================================

# 修改为你的 ECB 利率数据文件路径
INPUT_FILE = r"ECB Data Portal.csv"

# 输出文件夹：默认在输入文件所在目录创建
OUTPUT_DIR = None

DATE_COL = "DATE"

TENORS = [
    "SR_3M",
    "SR_1Y",
    "SR_2Y",
    "SR_5Y",
    "SR_7Y",
    "SR_10Y",
]

TRAIN_START = "2015-01-01"
TRAIN_END = "2018-12-31"

FORECAST_START = "2019-01-01"
FORECAST_END = "2024-12-31"

# Nelson-Siegel 主模型与敏感性分析参数
NS_LAMBDA_MAIN = 0.5
NS_LAMBDA_SENSITIVITY = [0.3, 0.5, 0.7]

# Vasicek-type 离散时间 AR(1) 的 b 参数约束
B_MIN = 1e-6
B_MAX = 0.9999

# 相对残差的分母接近零时，输出 NaN
ZERO_TOL = 1e-12


# ============================================================
# 2. 读取及检查数据
# ============================================================

input_path = Path(INPUT_FILE)

if not input_path.exists():
    raise FileNotFoundError(
        f"找不到输入文件：{input_path.resolve()}\n"
        "请修改代码开头的 INPUT_FILE。"
    )

if OUTPUT_DIR is None:
    output_dir = input_path.parent / "Vasicek_NS_results"
else:
    output_dir = Path(OUTPUT_DIR)

output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_path)

required_cols = [DATE_COL] + TENORS
missing_cols = [c for c in required_cols if c not in df.columns]

if missing_cols:
    raise ValueError(
        f"输入文件缺少以下列：{missing_cols}\n"
        f"实际列名为：{df.columns.tolist()}"
    )

df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

for col in TENORS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = (
    df.dropna(subset=[DATE_COL])
      .sort_values(DATE_COL)
      .drop_duplicates(subset=[DATE_COL], keep="last")
      .reset_index(drop=True)
)

# 训练和预测所需期限均须有数据。
# 不对缺失利率进行插值，避免人为制造趋势。
df = df.dropna(subset=TENORS).reset_index(drop=True)

train_mask = (
    (df[DATE_COL] >= TRAIN_START)
    & (df[DATE_COL] <= TRAIN_END)
)

forecast_mask = (
    (df[DATE_COL] >= FORECAST_START)
    & (df[DATE_COL] <= FORECAST_END)
)

train_df = df.loc[train_mask].copy().reset_index(drop=True)
forecast_df = df.loc[forecast_mask].copy().reset_index(drop=True)

if len(train_df) < 3:
    raise ValueError("2015-2018 训练期有效观测不足。")

if len(forecast_df) == 0:
    raise ValueError("2019-2024 预测期没有有效观测。")

if train_df[DATE_COL].dt.year.nunique() < 3:
    raise ValueError("训练期覆盖的年份过少，请检查日期和输入文件。")

# 原始数据为百分数。
# 模型内部统一转换为小数，例如 0.5% -> 0.005。
rates_decimal = df[TENORS].to_numpy(dtype=float) / 100.0

train_positions = np.flatnonzero(train_mask.to_numpy())
forecast_positions = np.flatnonzero(forecast_mask.to_numpy())

train_rates = rates_decimal[train_positions, :]
forecast_rates = rates_decimal[forecast_positions, :]

train_dates = df.loc[train_mask, DATE_COL].reset_index(drop=True)
forecast_dates = df.loc[forecast_mask, DATE_COL].reset_index(drop=True)

if train_positions[-1] >= forecast_positions[0]:
    raise ValueError("训练期与预测期的日期顺序不正确。")

print("=" * 70)
print("数据检查")
print("=" * 70)
print(f"输入文件：{input_path.resolve()}")
print(f"训练期观测数：{len(train_df)}")
print(f"预测期观测数：{len(forecast_df)}")
print(f"训练期：{train_dates.min().date()} 至 {train_dates.max().date()}")
print(f"预测期：{forecast_dates.min().date()} 至 {forecast_dates.max().date()}")
print(f"期限顺序：{TENORS}")
print("模型内部利率单位：小数")
print("结果文件中的利率单位：百分数")


# ============================================================
# 3. 通用函数：趋势预测结果
# ============================================================

def make_prediction_table(dates, actual_decimal, predicted_decimal):
    """
    按指定格式生成结果表。

    Residual = Actual - Predicted
    RelativeResidual = Residual / Predicted

    输出的 Actual、Predicted、Residual 使用百分数。
    """
    rows = []

    for i, date in enumerate(dates):
        for j, tenor in enumerate(TENORS):
            actual_pct = actual_decimal[i, j] * 100.0
            predicted_pct = predicted_decimal[i, j] * 100.0
            residual_pct = actual_pct - predicted_pct

            if abs(predicted_pct) <= ZERO_TOL:
                relative_residual = np.nan
            else:
                relative_residual = residual_pct / predicted_pct

            rows.append({
                "DATE": date,
                "Year": int(date.year),
                "Tenor": tenor,
                "Actual": actual_pct,
                "Predicted": predicted_pct,
                "Residual": residual_pct,
                "RelativeResidual": relative_residual,
            })

    result = pd.DataFrame(
        rows,
        columns=[
            "DATE",
            "Year",
            "Tenor",
            "Actual",
            "Predicted",
            "Residual",
            "RelativeResidual",
        ],
    )

    result["Tenor"] = pd.Categorical(
        result["Tenor"],
        categories=TENORS,
        ordered=True,
    )

    result = (
        result.sort_values(["DATE", "Tenor"])
              .reset_index(drop=True)
    )

    result["Tenor"] = result["Tenor"].astype(str)

    return result


# ============================================================
# 4. 通用函数：MSE / RMSE
# ============================================================

mse_rows = []


def append_mse_rows(model, scope, actual_pct, predicted_pct, dates):
    """
    记录各期限 MSE、该时段总体 MSE，以及 RMSE。

    MSE 在百分数单位下计算，单位为“百分点平方”。
    Scope:
        TrainingDiagnostic
        ForecastAnnual
        ForecastOverall
    """
    actual_pct = np.asarray(actual_pct, dtype=float)
    predicted_pct = np.asarray(predicted_pct, dtype=float)
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)

    residual = actual_pct - predicted_pct

    def add_row(scope_name, tenor, err, n):
        mse = float(np.mean(np.square(err)))
        mse_rows.append({
            "Model": model,
            "Scope": scope_name,
            "Tenor": tenor,
            "N": int(n),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
        })

    # 每个期限的 MSE
    for j, tenor in enumerate(TENORS):
        valid = np.isfinite(residual[:, j])
        if valid.any():
            add_row(
                scope,
                tenor,
                residual[valid, j],
                valid.sum(),
            )

    # 六个期限合并后的总体 MSE
    valid_all = np.isfinite(residual)
    if valid_all.any():
        add_row(
            scope,
            "Overall",
            residual[valid_all],
            valid_all.sum(),
        )

    # 对预测期额外计算各自然年的 MSE
    if scope == "ForecastAnnual":
        for year in sorted(dates.dt.year.unique()):
            year_mask = dates.dt.year.to_numpy() == year
            year_residual = residual[year_mask, :]

            for j, tenor in enumerate(TENORS):
                valid = np.isfinite(year_residual[:, j])
                if valid.any():
                    add_row(
                        f"Year_{year}",
                        tenor,
                        year_residual[valid, j],
                        valid.sum(),
                    )

            valid_all_year = np.isfinite(year_residual)
            if valid_all_year.any():
                add_row(
                    f"Year_{year}",
                    "Overall",
                    year_residual[valid_all_year],
                    valid_all_year.sum(),
                )


# ============================================================
# 5. Vasicek-type 模型
# ============================================================

def fit_vasicek_type(y):
    """
    离散时间均值回复模型：

        r[t+1] = a + b * r[t] + epsilon[t+1]

    约束 0 < b < 1，以保证均值回复。
    theta = a / (1-b)
    kappa = -ln(b) / dt

    利率数据为月度数据，dt = 1/12 年。
    """
    y = np.asarray(y, dtype=float)

    x = y[:-1]
    target = y[1:]

    if len(y) < 3:
        raise ValueError("Vasicek-type 拟合所需观测不足。")

    def sse_for_b(b):
        a = np.mean(target - b * x)
        residual = target - (a + b * x)
        return np.sum(residual ** 2)

    opt = minimize_scalar(
        sse_for_b,
        bounds=(B_MIN, B_MAX),
        method="bounded",
        options={"xatol": 1e-12},
    )

    b = float(opt.x)
    a = float(np.mean(target - b * x))
    theta = float(a / (1.0 - b))

    residual = target - (a + b * x)
    innovation_sd = float(np.std(residual, ddof=2))

    dt = 1.0 / 12.0
    kappa = float(-np.log(b) / dt)

    # 连续时间 OU/Vasicek 波动率参数的对应估计
    if kappa > 0 and (1.0 - b ** 2) > 0:
        sigma = innovation_sd * np.sqrt(
            2.0 * kappa / (1.0 - b ** 2)
        )
    else:
        sigma = np.nan

    return {
        "a": a,
        "b": b,
        "theta": theta,
        "kappa_annual": kappa,
        "innovation_sd_monthly": innovation_sd,
        "sigma_annual": float(sigma),
        "training_one_step_prediction": a + b * x,
        "training_one_step_actual": target,
    }


vasicek_forecast_decimal = np.zeros_like(forecast_rates)
vasicek_param_rows = []

for j, tenor in enumerate(TENORS):
    y_train = train_rates[:, j]
    fit = fit_vasicek_type(y_train)

    a = fit["a"]
    b = fit["b"]
    theta = fit["theta"]

    # 预测从最后一个训练期观测之后开始。
    # 条件均值递推，不模拟随机创新。
    previous = y_train[-1]

    for h in range(len(forecast_rates)):
        previous = a + b * previous
        vasicek_forecast_decimal[h, j] = previous

    vasicek_param_rows.append({
        "Model": "Vasicek-type",
        "Tenor": tenor,
        "TrainingStart": train_dates.min(),
        "TrainingEnd": train_dates.max(),
        "a_monthly": a * 100.0,
        "b_monthly": b,
        "theta_percent": theta * 100.0,
        "kappa_annual": fit["kappa_annual"],
        "innovation_sd_monthly_percent": (
            fit["innovation_sd_monthly"] * 100.0
        ),
        "sigma_annual_percent": fit["sigma_annual"] * 100.0,
        "LastTrainingRate_percent": y_train[-1] * 100.0,
    })

    # 训练期一步预测诊断（第一个月没有滞后预测）
    train_actual_pct = (
        fit["training_one_step_actual"] * 100.0
    )
    train_predicted_pct = (
        fit["training_one_step_prediction"] * 100.0
    )

    train_residual_pct = train_actual_pct - train_predicted_pct
    train_mse = float(np.mean(train_residual_pct ** 2))

    mse_rows.append({
        "Model": "Vasicek-type",
        "Scope": "TrainingDiagnostic",
        "Tenor": tenor,
        "N": len(train_residual_pct),
        "MSE": train_mse,
        "RMSE": float(np.sqrt(train_mse)),
    })

vasicek_result = make_prediction_table(
    forecast_dates,
    forecast_rates,
    vasicek_forecast_decimal,
)

vasicek_result.to_csv(
    output_dir / "Vasicek_trend_predictions.csv",
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d %H:%M:%S",
)

pd.DataFrame(vasicek_param_rows).to_csv(
    output_dir / "Vasicek_parameters.csv",
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d",
)

append_mse_rows(
    "Vasicek-type",
    "ForecastAnnual",
    forecast_rates * 100.0,
    vasicek_forecast_decimal * 100.0,
    forecast_dates,
)

append_mse_rows(
    "Vasicek-type",
    "ForecastOverall",
    forecast_rates * 100.0,
    vasicek_forecast_decimal * 100.0,
    forecast_dates,
)


# ============================================================
# 6. Nelson-Siegel 模型
# ============================================================

# 期限统一以“年”为单位。
# 3M = 0.25 年。
TENOR_YEARS = np.array(
    [0.25, 1.0, 2.0, 5.0, 7.0, 10.0],
    dtype=float,
)


def ns_loadings(tenor_years, lam):
    """
    标准 Nelson-Siegel loading：

        L1(tau) = (1-exp(-lambda*tau))/(lambda*tau)
        L2(tau) = L1(tau)-exp(-lambda*tau)

        y(tau) = beta1 + beta2*L1 + beta3*L2
    """
    x = lam * np.asarray(tenor_years, dtype=float)

    # expm1 在 x 较小时数值上更稳定
    l1 = -np.expm1(-x) / x
    l2 = l1 - np.exp(-x)

    return np.column_stack([
        np.ones_like(x),
        l1,
        l2,
    ])


def fit_ns_factors(rate_matrix, lam):
    """
    对每个月的六个期限做横截面最小二乘，
    得到 beta1、beta2、beta3。
    """
    loadings = ns_loadings(TENOR_YEARS, lam)

    factors = []
    fitted = []

    for row in rate_matrix:
        beta, _, _, _ = np.linalg.lstsq(
            loadings,
            row,
            rcond=None,
        )

        factors.append(beta)
        fitted.append(loadings @ beta)

    return np.asarray(factors), np.asarray(fitted)


def forecast_ns_factors(training_factors, n_forecast):
    """
    以训练期月度因子变化均值作为确定性漂移：

        beta[T+h] = beta[T] + h * mean(delta beta)

    不引入随机创新。
    """
    training_factors = np.asarray(training_factors, dtype=float)

    last_beta = training_factors[-1]
    mean_monthly_drift = np.mean(
        np.diff(training_factors, axis=0),
        axis=0,
    )

    steps = np.arange(1, n_forecast + 1, dtype=float)

    forecast_factors = (
        last_beta[None, :]
        + steps[:, None] * mean_monthly_drift[None, :]
    )

    return forecast_factors, last_beta, mean_monthly_drift


def run_ns_for_lambda(lam):
    """
    针对一个 lambda：
    1. 估计训练期因子；
    2. 外推预测期因子；
    3. 生成收益率曲线；
    4. 返回训练拟合与预测结果。
    """
    training_factors, training_fitted = fit_ns_factors(
        train_rates,
        lam,
    )

    forecast_factors, last_beta, drift = forecast_ns_factors(
        training_factors,
        len(forecast_rates),
    )

    loadings = ns_loadings(TENOR_YEARS, lam)

    forecast_fitted = forecast_factors @ loadings.T

    return {
        "lambda": lam,
        "training_factors": training_factors,
        "training_fitted": training_fitted,
        "forecast_factors": forecast_factors,
        "forecast_fitted": forecast_fitted,
        "last_beta": last_beta,
        "mean_monthly_drift": drift,
    }


# 主模型
ns_main = run_ns_for_lambda(NS_LAMBDA_MAIN)
ns_forecast_decimal = ns_main["forecast_fitted"]

ns_result = make_prediction_table(
    forecast_dates,
    forecast_rates,
    ns_forecast_decimal,
)

ns_result.to_csv(
    output_dir / "Nelson_Siegel_trend_predictions.csv",
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d %H:%M:%S",
)

# 参数输出：固定 lambda、训练期末因子、月度平均漂移
ns_param_rows = []

for i, factor_name in enumerate(["beta1_level", "beta2_slope", "beta3_curvature"]):
    ns_param_rows.append({
        "Model": "Nelson-Siegel",
        "Parameter": factor_name,
        "Value": ns_main["last_beta"][i] * 100.0,
        "Unit": "percent",
        "Lambda": NS_LAMBDA_MAIN,
        "TrainingStart": train_dates.min(),
        "TrainingEnd": train_dates.max(),
        "MeanMonthlyDrift_percent": (
            ns_main["mean_monthly_drift"][i] * 100.0
        ),
    })

ns_param_rows.append({
    "Model": "Nelson-Siegel",
    "Parameter": "lambda",
    "Value": NS_LAMBDA_MAIN,
    "Unit": "per year",
    "Lambda": NS_LAMBDA_MAIN,
    "TrainingStart": train_dates.min(),
    "TrainingEnd": train_dates.max(),
    "MeanMonthlyDrift_percent": np.nan,
})

pd.DataFrame(ns_param_rows).to_csv(
    output_dir / "Nelson_Siegel_parameters.csv",
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d",
)

# 训练期横截面拟合 MSE
append_mse_rows(
    "Nelson-Siegel",
    "TrainingDiagnostic",
    train_rates * 100.0,
    ns_main["training_fitted"] * 100.0,
    train_dates,
)

# 预测期 MSE
append_mse_rows(
    "Nelson-Siegel",
    "ForecastAnnual",
    forecast_rates * 100.0,
    ns_forecast_decimal * 100.0,
    forecast_dates,
)

append_mse_rows(
    "Nelson-Siegel",
    "ForecastOverall",
    forecast_rates * 100.0,
    ns_forecast_decimal * 100.0,
    forecast_dates,
)


# ============================================================
# 7. Nelson-Siegel lambda 敏感性分析
# ============================================================

sensitivity_rows = []

for lam in NS_LAMBDA_SENSITIVITY:
    result = run_ns_for_lambda(lam)

    # 对每个 lambda，计算 2019-2024 总体预测误差
    residual_pct = (
        forecast_rates - result["forecast_fitted"]
    ) * 100.0

    # 各期限 MSE
    for j, tenor in enumerate(TENORS):
        mse = np.mean(residual_pct[:, j] ** 2)

        sensitivity_rows.append({
            "Lambda": lam,
            "Scope": "ForecastOverall",
            "Tenor": tenor,
            "N": len(forecast_dates),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "IsMainModel": lam == NS_LAMBDA_MAIN,
        })

    # 六个期限合并后的总体 MSE
    overall_mse = np.mean(residual_pct ** 2)

    sensitivity_rows.append({
        "Lambda": lam,
        "Scope": "ForecastOverall",
        "Tenor": "Overall",
        "N": residual_pct.size,
        "MSE": float(overall_mse),
        "RMSE": float(np.sqrt(overall_mse)),
        "IsMainModel": lam == NS_LAMBDA_MAIN,
    })

pd.DataFrame(sensitivity_rows).to_csv(
    output_dir / "Nelson_Siegel_lambda_sensitivity.csv",
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 8. 汇总并保存 MSE
# ============================================================

mse_summary = pd.DataFrame(mse_rows)

if not mse_summary.empty:
    mse_summary = mse_summary[
        [
            "Model",
            "Scope",
            "Tenor",
            "N",
            "MSE",
            "RMSE",
        ]
    ]

    mse_summary.to_csv(
        output_dir / "Interest_rate_MSE_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 9. 输出检查与结果摘要
# ============================================================

print("\n" + "=" * 70)
print("实验完成")
print("=" * 70)

print(f"\n输出目录：{output_dir.resolve()}")

print("\nVasicek-type 参数：")
print(pd.DataFrame(vasicek_param_rows).to_string(index=False))

print("\nNelson-Siegel 主模型参数：")
print(pd.DataFrame(ns_param_rows).to_string(index=False))

print("\n2019-2024 预测期总体 MSE：")
print(
    mse_summary[
        (mse_summary["Scope"] == "ForecastOverall")
        & (mse_summary["Tenor"] == "Overall")
    ].to_string(index=False)
)

print("\nNelson-Siegel lambda 敏感性分析：")
print(
    pd.DataFrame(sensitivity_rows)
    .query("Tenor == 'Overall'")
    .to_string(index=False)
)

print("\n已生成文件：")
for filename in [
    "Vasicek_trend_predictions.csv",
    "Nelson_Siegel_trend_predictions.csv",
    "Vasicek_parameters.csv",
    "Nelson_Siegel_parameters.csv",
    "Interest_rate_MSE_summary.csv",
    "Nelson_Siegel_lambda_sensitivity.csv",
]:
    print(f" - {output_dir / filename}")
