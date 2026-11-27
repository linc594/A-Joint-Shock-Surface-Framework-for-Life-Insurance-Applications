import pandas as pd
import matplotlib.pyplot as plt

# =====================================

df = pd.read_excel(
    r"C:\Users\24495\Desktop\experiment\rate\result\rate_shock_curve.xlsx"
)

# 每个期限只保留一个

bar = (
    df.groupby("Tenor")
      .first()
      .reset_index()
)

order = [
    "SR_3M",
    "SR_1Y",
    "SR_2Y",
    "SR_5Y",
    "SR_7Y",
    "SR_10Y"
]

bar = (
    bar.set_index("Tenor")
       .loc[order]
       .reset_index()
)

# =====================================

plt.figure(figsize=(8,5))

plt.bar(

    bar["Tenor"].str.replace("SR_",""),

    bar["S2R"]

)

plt.xlabel("Maturity")

plt.ylabel("Average Shift (S2R)")

plt.title("Average Conflict-related Interest-rate Shock")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "Figure_S2R_Bar.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()