# Joint_Shock_Surface.py



import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D


# ============================================================
# File Path
# ============================================================

S1M_FILE = r"C:\Users\24495\Desktop\experiment\joint\S1M_curve.csv"
S2M_FILE = r"C:\Users\24495\Desktop\experiment\joint\S2M_curve.csv"
RATE_FILE = r"C:\Users\24495\Desktop\experiment\joint\rate_shock_curve.xlsx"

OUTPUT_FOLDER = "Joint_Output"

EXCEL_FOLDER = os.path.join(OUTPUT_FOLDER, "Excel")
FIGURE_FOLDER = os.path.join(OUTPUT_FOLDER, "Figures")

os.makedirs(EXCEL_FOLDER, exist_ok=True)
os.makedirs(FIGURE_FOLDER, exist_ok=True)


# ============================================================
# Read Data
# ============================================================

print("=" * 60)
print("Reading files ...")
print("=" * 60)

S1M = pd.read_csv(S1M_FILE)
S2M = pd.read_csv(S2M_FILE)
Rate = pd.read_excel(RATE_FILE)

Rate["DATE"] = pd.to_datetime(Rate["DATE"])

print("Mortality S1:", len(S1M))
print("Mortality S2:", len(S2M))
print("Rate:", len(Rate))

print()


# ============================================================
# Mortality Dictionary
# ============================================================

S1M_dict = dict(zip(S1M["Age"], S1M["S1M"]))
S2M_dict = dict(zip(S2M["Age"], S2M["S2M"]))


# ============================================================
# Tenor List
# ============================================================

TENOR_LIST = sorted(Rate["Tenor"].unique())

print("Tenors")

for t in TENOR_LIST:
    print(t)

print()


# ============================================================
# Summary Container
# ============================================================

summary = []


# ============================================================
# Function:
# Build Joint Surface
# ============================================================

def build_joint_surface(rate_df,
                        mortality_dict,
                        shock_type):
    """
    Parameters
    ----------
    rate_df

    mortality_dict

    shock_type

    Returns
    -------
    DataFrame
    """

    records = []

    for _, r in rate_df.iterrows():

        date = r["DATE"]
        year = r["Year"]
        tenor = r["Tenor"]

        if shock_type == "Covid":

            rate_shock = r["S1R"]

        else:

            rate_shock = r["S2R"]

        for age in mortality_dict.keys():

            mortality_shock = mortality_dict[age]

            joint = mortality_shock * rate_shock

            records.append({

                "Age": age,

                "DATE": date,

                "Year": year,

                "Tenor": tenor,

                "MortalityShock": mortality_shock,

                "RateShock": rate_shock,

                "JointShock": joint

            })

    return pd.DataFrame(records)


# ============================================================
# Function:
# Draw 3D Surface
# ============================================================

def draw_surface(df,
                 title,
                 save_name):

    pivot = df.pivot(index="Age",
                     columns="DATE",
                     values="JointShock")

    X = np.arange(len(pivot.columns))
    Y = np.arange(len(pivot.index))

    X, Y = np.meshgrid(X, Y)

    Z = pivot.values

    fig = plt.figure(figsize=(11, 8))

    ax = fig.add_subplot(111,
                         projection="3d")

    surf = ax.plot_surface(

        X,
        Y,
        Z,

        cmap="viridis",

        linewidth=0,

        antialiased=True

    )

    ax.set_title(title,
                 fontsize=14)

    ax.set_xlabel("Month")

    ax.set_ylabel("Age")

    ax.set_zlabel("Joint Shock")

    ax.view_init(
        elev=30,
        azim=-60
    )

    fig.colorbar(
        surf,
        shrink=0.6,
        aspect=15
    )

    plt.tight_layout()

    plt.savefig(
        save_name,
        dpi=300
    )

    plt.close()


    # ============================================================
# Main Loop
# ============================================================

print("=" * 60)
print("Constructing Joint Shock Surface ...")
print("=" * 60)

for tenor in TENOR_LIST:

    print(f"\nProcessing {tenor} ...")

    rate_tenor = Rate[Rate["Tenor"] == tenor].copy()

    # ========================================================
    # Covid Joint
    # ========================================================

    covid_df = build_joint_surface(
        rate_df=rate_tenor,
        mortality_dict=S1M_dict,
        shock_type="Covid"
    )

    covid_excel = os.path.join(
        EXCEL_FOLDER,
        f"Joint_Covid_{tenor}.xlsx"
    )

    covid_df.to_excel(
        covid_excel,
        index=False
    )

    covid_fig = os.path.join(
        FIGURE_FOLDER,
        f"Joint_Covid_{tenor}.png"
    )

    draw_surface(
        covid_df,
        title=f"Covid Joint Shock Surface ({tenor})",
        save_name=covid_fig
    )

    # ========================================================
    # War Joint
    # ========================================================

    war_df = build_joint_surface(
        rate_df=rate_tenor,
        mortality_dict=S2M_dict,
        shock_type="War"
    )

    war_excel = os.path.join(
        EXCEL_FOLDER,
        f"Joint_War_{tenor}.xlsx"
    )

    war_df.to_excel(
        war_excel,
        index=False
    )

    war_fig = os.path.join(
        FIGURE_FOLDER,
        f"Joint_War_{tenor}.png"
    )

    draw_surface(
        war_df,
        title=f"War Joint Shock Surface ({tenor})",
        save_name=war_fig
    )

    # ========================================================
    # Summary
    # ========================================================

    summary.append({

        "Tenor": tenor,

        "Covid_Min": covid_df["JointShock"].min(),
        "Covid_Max": covid_df["JointShock"].max(),
        "Covid_Mean": covid_df["JointShock"].mean(),
        "Covid_STD": covid_df["JointShock"].std(),

        "War_Min": war_df["JointShock"].min(),
        "War_Max": war_df["JointShock"].max(),
        "War_Mean": war_df["JointShock"].mean(),
        "War_STD": war_df["JointShock"].std()

    })

    print("  Covid Surface Done")
    print("  War Surface Done")


# ============================================================
# Save Summary
# ============================================================

summary_df = pd.DataFrame(summary)

summary_file = os.path.join(
    OUTPUT_FOLDER,
    "Joint_Summary.xlsx"
)

summary_df.to_excel(
    summary_file,
    index=False
)


# ============================================================
# Print Summary
# ============================================================

print("\n")
print("=" * 60)
print("Joint Shock Surface Completed")
print("=" * 60)

print(summary_df)

print("\nOutputs:")

print(f"Excel Folder : {EXCEL_FOLDER}")
print(f"Figure Folder: {FIGURE_FOLDER}")
print(f"Summary      : {summary_file}")

print("\nFinished Successfully!")