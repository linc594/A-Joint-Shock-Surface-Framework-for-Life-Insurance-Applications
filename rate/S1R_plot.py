import pandas as pd
import matplotlib.pyplot as plt

# =====================================
# Read Data
# =====================================

df = pd.read_excel(
    r"C:\Users\24495\Desktop\experiment\rate\result\rate_shock_curve.xlsx"
)

df["DATE"] = pd.to_datetime(df["DATE"])

# =====================================
# Plot
# =====================================

plt.figure(figsize=(11,6))

order = [
    "SR_3M",
    "SR_1Y",
    "SR_2Y",
    "SR_5Y",
    "SR_7Y",
    "SR_10Y"
]

for tenor in order:

    sub = df[df["Tenor"]==tenor]

    plt.plot(
        sub["DATE"],
        sub["S1R"],
        linewidth=2,
        label=tenor.replace("SR_","")
    )

# =====================================
# COVID Period
# =====================================

#plt.axvspan(
    #pd.Timestamp("2020-03-01"),
    #pd.Timestamp("2021-12-31"),
    #alpha=0.15
#)

# =====================================

plt.xlabel("Year")

plt.ylabel("Extracted Shock (S1R)")

plt.title("Time-varying Interest-rate Shock (S1R)")

plt.legend(
    title="Maturity",
    ncol=3
)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "Figure_S1R_TimeSeries.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()