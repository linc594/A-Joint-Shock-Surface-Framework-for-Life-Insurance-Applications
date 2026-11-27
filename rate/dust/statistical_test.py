import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kruskal
from statsmodels.stats.diagnostic import acorr_ljungbox
import ruptures as rpt
import matplotlib.pyplot as plt

# =====================================================
# 1. 读取数据
# =====================================================

shock = pd.read_excel(r"C:\Users\24495\Desktop\articles\article_4\experiment\rate\result\rate_shock_curve.xlsx")
detail = pd.read_excel(r"C:\Users\24495\Desktop\articles\article_4\experiment\rate\result\rate_rf_detail.xlsx")

shock["DATE"] = pd.to_datetime(shock["DATE"])
detail["DATE"] = pd.to_datetime(detail["DATE"])

shock = shock.sort_values(["Tenor", "DATE"]).reset_index(drop=True)
detail = detail.sort_values(["Tenor", "DATE"]).reset_index(drop=True)

tenors = sorted(shock["Tenor"].unique())
print(f"Tenors: {tenors}")
print(f"Date range: {shock['DATE'].min()} to {shock['DATE'].max()}")
print(f"Observations per tenor: {shock.groupby('Tenor').size().to_dict()}")

# =====================================================
# 2. 构造事件指示变量
# =====================================================
# COVID 窗口：2020-01 到 2022-01
# 战争窗口：2022-02 到 2024-12

def covid_indicator(date):
    return 1 if pd.Timestamp("2020-01-01") <= date <= pd.Timestamp("2022-01-31") else 0

def war_indicator(date):
    return 1 if date >= pd.Timestamp("2022-02-01") else 0

shock["D_COVID"] = shock["DATE"].apply(covid_indicator)
shock["D_War"] = shock["DATE"].apply(war_indicator)

detail["D_COVID"] = detail["DATE"].apply(covid_indicator)
detail["D_War"] = detail["DATE"].apply(war_indicator)

# =====================================================
# 3. 分析 1: S1R 与事件指示变量的相关性检验
# =====================================================

results_corr = []
for tenor, group in shock.groupby("Tenor"):
    group = group.sort_values("DATE")
    s1r = group["S1R"].values
    d_covid = group["D_COVID"].values
    d_war = group["D_War"].values

    if len(s1r) >= 5 and s1r.std() > 0:
        r_covid, p_covid = pearsonr(s1r, d_covid)
        r_war, p_war = pearsonr(s1r, d_war)
        rho_covid, p_rho_covid = spearmanr(s1r, d_covid)
        rho_war, p_rho_war = spearmanr(s1r, d_war)
    else:
        r_covid = p_covid = r_war = p_war = np.nan
        rho_covid = p_rho_covid = rho_war = p_rho_war = np.nan

    results_corr.append({
        "Tenor": tenor,
        "r_COVID": r_covid,
        "p_COVID": p_covid,
        "rho_COVID": rho_covid,
        "p_rho_COVID": p_rho_covid,
        "r_War": r_war,
        "p_War": p_war,
        "rho_War": rho_war,
        "p_rho_War": p_rho_war,
    })

results_corr = pd.DataFrame(results_corr)
results_corr.to_csv("rate_analysis1_correlation.csv", index=False)

print("\n============================")
print("Analysis 1: S1R vs event indicators")
print("============================")
print(results_corr)

# =====================================================
# 4. 分析 2: 结构性断点检验（月度数据）
# =====================================================

breakpoint_results = []
for tenor, group in shock.groupby("Tenor"):
    group = group.sort_values("DATE")
    signal = group["S1R"].values.reshape(-1, 1)
    dates = group["DATE"].values

    if len(signal) >= 10:
        algo = rpt.Pelt(model="rbf").fit(signal)
        breakpoints = algo.predict(pen=1.0)
        bp_dates = [dates[i] for i in breakpoints if i < len(dates)]
    else:
        breakpoints = []
        bp_dates = []

    breakpoint_results.append({
        "Tenor": tenor,
        "Breakpoints": breakpoints,
        "Breakpoint_Dates": bp_dates,
    })

breakpoint_results = pd.DataFrame(breakpoint_results)
breakpoint_results.to_csv("rate_analysis2_breakpoints.csv", index=False)

print("\n============================")
print("Analysis 2: Structural breakpoints")
print("============================")
for _, row in breakpoint_results.iterrows():
    print(f"{row['Tenor']}: {row['Breakpoint_Dates']}")

# =====================================================
# 5. 分析 3: S2R 在不同 Tenor 上的差异检验
# =====================================================

s2r_values = shock.groupby("Tenor")["S2R"].first()
print("\n============================")
print("Analysis 3: S2R across tenors")
print("============================")
print(s2r_values)

# Kruskal-Wallis（注意：这里只有 6 个标量，功效有限）
if len(s2r_values) >= 3:
    stat, p = kruskal(*[shock[shock["Tenor"] == t]["S2R"].values for t in tenors])
    print(f"Kruskal-Wallis: stat = {stat:.4f}, p = {p:.4f}")

# =====================================================
# 6. 可视化
# =====================================================

fig, axes = plt.subplots(len(tenors), 1, figsize=(12, 3 * len(tenors)), sharex=True)
if len(tenors) == 1:
    axes = [axes]

for ax, tenor in zip(axes, tenors):
    group = shock[shock["Tenor"] == tenor].sort_values("DATE")
    ax.plot(group["DATE"], group["S1R"], label="S1R", linewidth=2)
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2022-01-31"),
               alpha=0.2, color="blue", label="COVID window")
    ax.axvspan(pd.Timestamp("2022-02-01"), pd.Timestamp("2024-12-31"),
               alpha=0.2, color="red", label="War window")
    ax.set_title(f"{tenor} - S1R time series")
    ax.set_ylabel("S1R")
    ax.legend(loc="upper left")

plt.tight_layout()
plt.savefig("rate_S1R_timeseries.png", dpi=300)
plt.close()

print("\nrate_S1R_timeseries.png saved.")

# =====================================================
# 7. 汇总输出
# =====================================================

print("\n============================")
print("Summary")
print("============================")
print("Analysis 1 (correlation): rate_analysis1_correlation.csv")
print("Analysis 2 (breakpoints): rate_analysis2_breakpoints.csv")
print("Analysis 3 (S2R across tenors): printed above")
print("Figure: rate_S1R_timeseries.png")