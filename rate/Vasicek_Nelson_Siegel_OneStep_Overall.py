"""Vasicek-type and Nelson-Siegel interest-rate trend models.
Train: 2015-2018; evaluation: 2019-2024.
Outputs four prediction CSVs, two parameter CSVs, and MSE summary.
Input/output rates are percent; internal model rates are decimals.
Residual = Actual - Predicted. Nelson-Siegel lambda fixed at 0.5.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# -------------------- Configuration --------------------
INPUT_FILE = r"ECB Data Portal.csv"
OUTPUT_DIR = None
DATE_COL = "DATE"
TENORS = ["SR_3M", "SR_1Y", "SR_2Y", "SR_5Y", "SR_7Y", "SR_10Y"]
TENOR_YEARS = np.array([0.25, 1., 2., 5., 7., 10.])
TRAIN_START, TRAIN_END = "2015-01-01", "2018-12-31"
FORECAST_START, FORECAST_END = "2019-01-01", "2024-12-31"
NS_LAMBDA = 0.5
B_MIN, B_MAX = 1e-6, 0.9999
ZERO_TOL = 1e-12

# -------------------- Load and validate data --------------------
input_path = Path(INPUT_FILE)
if not input_path.exists():
    raise FileNotFoundError(f"找不到输入文件：{input_path.resolve()}；请修改 INPUT_FILE。")
output_dir = (input_path.parent / "Vasicek_NS_results") if OUTPUT_DIR is None else Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(input_path)
missing = [c for c in [DATE_COL] + TENORS if c not in df.columns]
if missing:
    raise ValueError(f"输入文件缺少列：{missing}；实际列名：{df.columns.tolist()}")
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
for c in TENORS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = (df.dropna(subset=[DATE_COL]).sort_values(DATE_COL)
        .drop_duplicates(subset=[DATE_COL], keep="last").reset_index(drop=True))
df = df.dropna(subset=TENORS).reset_index(drop=True)
train_mask = df[DATE_COL].between(TRAIN_START, TRAIN_END)
test_mask = df[DATE_COL].between(FORECAST_START, FORECAST_END)
train_df, test_df = df.loc[train_mask].copy(), df.loc[test_mask].copy()
if len(train_df) < 3 or train_df[DATE_COL].dt.year.nunique() < 3:
    raise ValueError("2015-2018 训练期有效观测不足，请检查数据。")
if test_df.empty:
    raise ValueError("2019-2024 预测期没有有效观测。")
train_idx, test_idx = np.flatnonzero(train_mask), np.flatnonzero(test_mask)
rates = df[TENORS].to_numpy(float) / 100.0
train_rates, test_rates = rates[train_idx], rates[test_idx]
train_dates = df.loc[train_mask, DATE_COL].reset_index(drop=True)
test_dates = df.loc[test_mask, DATE_COL].reset_index(drop=True)
if train_idx[-1] >= test_idx[0]:
    raise ValueError("训练期与预测期日期顺序不正确。")
if not df[DATE_COL].dt.to_period("M").diff().dropna().eq(1).all():
    print("警告：数据存在缺月/不规则月度间隔；单步预测将使用上一条有效观测。")
print(f"训练期 {len(train_df)} 条：{train_dates.min().date()} 至 {train_dates.max().date()}")
print(f"预测期 {len(test_df)} 条：{test_dates.min().date()} 至 {test_dates.max().date()}")
print(f"输出目录：{output_dir.resolve()}；NS lambda={NS_LAMBDA}")

# -------------------- Shared output functions --------------------
def prediction_table(dates, actual, predicted):
    rows = []
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.shape != (len(dates), len(TENORS)):
        raise ValueError(f"预测矩阵形状不一致：actual={actual.shape}, predicted={predicted.shape}")
    for i, date in enumerate(dates):
        for j, tenor in enumerate(TENORS):
            a, p = actual[i, j] * 100, predicted[i, j] * 100
            e = a - p
            rows.append({"DATE": date, "Year": int(date.year), "Tenor": tenor,
                         "Actual": a, "Predicted": p, "Residual": e,
                         "RelativeResidual": e / p if abs(p) > ZERO_TOL else np.nan})
    out = pd.DataFrame(rows)
    out["Tenor"] = pd.Categorical(
        out["Tenor"],
        categories=TENORS,
        ordered=True
    )
    # 先按期限排序，再在每个期限内部按日期升序排列
    out = out.sort_values(["Tenor", "DATE"]).reset_index(drop=True)
    out["Tenor"] = out["Tenor"].astype(str)
    return out

mse_rows = []
def add_mse(model, scope, actual_pct, pred_pct, dates=None, annual=False):
    residual = np.asarray(actual_pct) - np.asarray(pred_pct)
    def add(scope_name, tenor, vals):
        vals = np.asarray(vals).ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size:
            mse = float(np.mean(vals ** 2))
            mse_rows.append({"Model": model, "Scope": scope_name, "Tenor": tenor,
                             "N": int(vals.size), "MSE": mse, "RMSE": float(np.sqrt(mse))})
    for j, tenor in enumerate(TENORS): add(scope, tenor, residual[:, j])
    add(scope, "Overall", residual)
    if annual and dates is not None:
        dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        for year in sorted(dates.dt.year.unique()):
            yr = residual[dates.dt.year.to_numpy() == year]
            for j, tenor in enumerate(TENORS): add(f"Year_{year}", tenor, yr[:, j])
            add(f"Year_{year}", "Overall", yr)

def save_pred(filename, actual, predicted):
    prediction_table(test_dates, actual, predicted).to_csv(
        output_dir / filename, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")

# -------------------- Vasicek-type --------------------
def fit_vasicek(y):
    y = np.asarray(y, dtype=float)
    x, target = y[:-1], y[1:]
    def sse(b):
        a = np.mean(target - b*x)
        return np.sum((target - (a + b*x))**2)
    opt = minimize_scalar(sse, bounds=(B_MIN, B_MAX), method="bounded", options={"xatol": 1e-12})
    b = float(opt.x); a = float(np.mean(target - b*x)); theta = a/(1-b)
    resid = target - (a+b*x); innov_sd = float(np.std(resid, ddof=2))
    kappa = float(-np.log(b)*12)
    sigma = innov_sd*np.sqrt(2*kappa/(1-b*b)) if kappa > 0 and 1-b*b > 0 else np.nan
    return {"a":a, "b":b, "theta":theta, "kappa":kappa, "innov_sd":innov_sd,
            "sigma":float(sigma), "train_actual":target, "train_pred":a+b*x}

vas_one = np.zeros_like(test_rates); vas_overall = np.zeros_like(test_rates); vas_params = []
for j, tenor in enumerate(TENORS):
    y = train_rates[:, j]; f = fit_vasicek(y); a, b = f["a"], f["b"]
    # One-step: each prediction uses previous month's actual rate.
    prev = y[-1]
    for h, pos in enumerate(test_idx):
        vas_one[h, j] = a + b*prev
        prev = rates[pos, j]
    # Overall: recursively propagate the conditional mean without updating with test actuals.
    prev = y[-1]
    for h in range(len(test_rates)):
        prev = a + b*prev; vas_overall[h, j] = prev
    vas_params.append({"Model":"Vasicek-type", "Tenor":tenor,
        "TrainingStart":train_dates.min(), "TrainingEnd":train_dates.max(),
        "a_monthly":a*100, "b_monthly":b, "theta_percent":f["theta"]*100,
        "kappa_annual":f["kappa"], "innovation_sd_monthly_percent":f["innov_sd"]*100,
        "sigma_annual_percent":f["sigma"]*100, "LastTrainingRate_percent":y[-1]*100,
        "Constraint_b":"0 < b < 1", "OneStepMethod":"Previous month's actual rate",
        "OverallMethod":"Recursive conditional-mean extrapolation"})
    err=(f["train_actual"]-f["train_pred"])*100
    mse=float(np.mean(err**2))
    mse_rows.append({"Model":"Vasicek-type OneStep", "Scope":"TrainingDiagnostic", "Tenor":tenor,
                     "N":len(err), "MSE":mse, "RMSE":float(np.sqrt(mse))})
save_pred("Vasicek_OneStep_predictions.csv", test_rates, vas_one)
save_pred("Vasicek_Overall_predictions.csv", test_rates, vas_overall)
pd.DataFrame(vas_params).to_csv(output_dir/"Vasicek_parameters.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
add_mse("Vasicek-type OneStep", "ForecastOverall", test_rates*100, vas_one*100, test_dates, annual=True)
add_mse("Vasicek-type Overall", "ForecastOverall", test_rates*100, vas_overall*100, test_dates, annual=True)

# -------------------- Nelson-Siegel --------------------
def ns_loadings(tenors, lam):
    x = lam*np.asarray(tenors, dtype=float)
    l1 = -np.expm1(-x)/x
    l2 = l1-np.exp(-x)
    return np.column_stack([np.ones_like(x), l1, l2])

def fit_ns_factors(rate_matrix, lam):
    load = ns_loadings(TENOR_YEARS, lam); factors=[]; fitted=[]
    for row in np.asarray(rate_matrix, dtype=float):
        beta, *_ = np.linalg.lstsq(load, row, rcond=None)
        factors.append(beta); fitted.append(load @ beta)
    return np.asarray(factors), np.asarray(fitted)

def fit_factor_ar1(factors):
    names=["beta1_level", "beta2_slope", "beta3_curvature"]; out=[]
    for k, name in enumerate(names):
        x, y = factors[:-1, k], factors[1:, k]
        design=np.column_stack([np.ones(len(x)), x])
        c, phi = np.linalg.lstsq(design, y, rcond=None)[0]
        resid=y-(c+phi*x)
        out.append({"Factor":name, "Intercept":float(c), "AR1Coefficient":float(phi),
                    "InnovationSD":float(np.std(resid, ddof=2)), "TrainingN":len(y)})
    return out

# Estimate factors for each observed month using fixed lambda; parameters use training factors only.
all_factors, all_curve_fitted = fit_ns_factors(rates, NS_LAMBDA)
train_factors = all_factors[train_idx]
train_curve_fitted = all_curve_fitted[train_idx]
load = ns_loadings(TENOR_YEARS, NS_LAMBDA)

# NS OneStep: separate AR(1) for each factor; use previous month's actual estimated factors.
ns_ar_params = fit_factor_ar1(train_factors)
ns_one_factors = np.zeros((len(test_rates), 3))
for h, pos in enumerate(test_idx):
    previous_factor = all_factors[pos-1]
    for k, p in enumerate(ns_ar_params):
        ns_one_factors[h, k] = p["Intercept"] + p["AR1Coefficient"]*previous_factor[k]
ns_one = ns_one_factors @ load.T

# NS Overall: extrapolate factors using the mean monthly change in training-period factors.
last_beta = train_factors[-1]
mean_drift = np.mean(np.diff(train_factors, axis=0), axis=0)
steps = np.arange(1, len(test_rates)+1, dtype=float)
ns_over_factors = last_beta[None, :] + steps[:, None]*mean_drift[None, :]
ns_overall = ns_over_factors @ load.T

save_pred("Nelson_Siegel_OneStep_predictions.csv", test_rates, ns_one)
save_pred("Nelson_Siegel_Overall_predictions.csv", test_rates, ns_overall)

ns_params=[]
for i, name in enumerate(["beta1_level", "beta2_slope", "beta3_curvature"]):
    ns_params.append({"Model":"Nelson-Siegel", "ParameterSet":"OverallFactorDrift", "Parameter":name,
        "Value":last_beta[i]*100, "Unit":"percent", "Lambda":NS_LAMBDA,
        "TrainingStart":train_dates.min(), "TrainingEnd":train_dates.max(),
        "MeanMonthlyDrift_percent":mean_drift[i]*100, "AR1Intercept":np.nan,
        "AR1Coefficient":np.nan, "InnovationSD_percent":np.nan})
for p in ns_ar_params:
    ns_params.append({"Model":"Nelson-Siegel", "ParameterSet":"OneStepFactorAR1", "Parameter":p["Factor"],
        "Value":np.nan, "Unit":"factor-specific", "Lambda":NS_LAMBDA,
        "TrainingStart":train_dates.min(), "TrainingEnd":train_dates.max(),
        "MeanMonthlyDrift_percent":np.nan, "AR1Intercept":p["Intercept"]*100,
        "AR1Coefficient":p["AR1Coefficient"], "InnovationSD_percent":p["InnovationSD"]*100})
ns_params.append({"Model":"Nelson-Siegel", "ParameterSet":"FixedSpecification", "Parameter":"lambda",
    "Value":NS_LAMBDA, "Unit":"per year", "Lambda":NS_LAMBDA,
    "TrainingStart":train_dates.min(), "TrainingEnd":train_dates.max(),
    "MeanMonthlyDrift_percent":np.nan, "AR1Intercept":np.nan,
    "AR1Coefficient":np.nan, "InnovationSD_percent":np.nan})
pd.DataFrame(ns_params).to_csv(output_dir/"Nelson_Siegel_parameters.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

# NS curve fit diagnostic is cross-sectional, not a dynamic forecast error.
add_mse("Nelson-Siegel CurveFit", "TrainingCurveFit", train_rates*100, train_curve_fitted*100, train_dates)
for k, p in enumerate(ns_ar_params):
    x, y = train_factors[:-1, k], train_factors[1:, k]
    pred = p["Intercept"]+p["AR1Coefficient"]*x
    err=(y-pred)*100; mse=float(np.mean(err**2))
    mse_rows.append({"Model":"Nelson-Siegel OneStepFactorAR1", "Scope":"TrainingFactorDiagnostic",
                     "Tenor":p["Factor"], "N":len(err), "MSE":mse, "RMSE":float(np.sqrt(mse))})
add_mse("Nelson-Siegel OneStep", "ForecastOverall", test_rates*100, ns_one*100, test_dates, annual=True)
add_mse("Nelson-Siegel Overall", "ForecastOverall", test_rates*100, ns_overall*100, test_dates, annual=True)

# -------------------- Save MSE summary and report files --------------------
mse_summary=pd.DataFrame(mse_rows, columns=["Model", "Scope", "Tenor", "N", "MSE", "RMSE"])
mse_summary.to_csv(output_dir/"Interest_rate_MSE_summary.csv", index=False, encoding="utf-8-sig")
files=["Vasicek_OneStep_predictions.csv", "Vasicek_Overall_predictions.csv",
       "Nelson_Siegel_OneStep_predictions.csv", "Nelson_Siegel_Overall_predictions.csv",
       "Vasicek_parameters.csv", "Nelson_Siegel_parameters.csv", "Interest_rate_MSE_summary.csv"]
print("\n完成。输出文件：")
for f in files: print(" -", output_dir/f)
print("\n2019-2024 Overall MSE summary (overall tenor rows):")
print(mse_summary[(mse_summary.Scope=="ForecastOverall") & (mse_summary.Tenor=="Overall")].to_string(index=False))
print("\n注意：单步预测和总体外推属于不同预测协议，MSE 不应直接作为同一条件下的模型排名。")
