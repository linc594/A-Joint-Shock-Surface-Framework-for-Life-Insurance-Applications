
from pathlib import Path
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------- Configuration -----------------------------
INPUT_DIR = Path(".")  # directory containing input xlsx files
OUTPUT_DIR = Path("rate_multimodel_diagnostics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Vasicek_OneStep": r"C:\Users\24495\Desktop\experiment\rate\RF_results\Vasicek_OneStep\rate_rf_detail.xlsx",
    "NelsonSiegel_OneStep": r"C:\Users\24495\Desktop\experiment\rate\RF_results\Nelson_Siegel_OneStep\rate_rf_detail.xlsx",
    "Vasicek_Overall": r"C:\Users\24495\Desktop\experiment\rate\RF_results\Vasicek_Overall\rate_rf_detail.xlsx",
    "NelsonSiegel_Overall": r"C:\Users\24495\Desktop\experiment\rate\RF_results\Nelson_Siegel_Overall\rate_rf_detail.xlsx",
}

GROUPS = {
    "One-Step": ["Vasicek_OneStep", "NelsonSiegel_OneStep"],
    "Overall": ["Vasicek_Overall", "NelsonSiegel_Overall"],
}
COMPONENTS = ["S1R", "S2R"]
KEYS = ["DATE", "Tenor"]
S2_START_YEAR = 2022
ZERO_TOL = 1e-12  # values within this tolerance are assigned sign 0


# ----------------------------- Data loading ------------------------------
def load_one_model(model_name: str, filename: str) -> pd.DataFrame:
    path = INPUT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file for {model_name}: {path.resolve()}\n"
            "Please edit FILES at the top of the script to match your filenames."
        )

    df = pd.read_excel(path)
    required = ["DATE", "Year", "Tenor", "Residual", "RF_Fitted", "S1R", "S2R"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{filename}: missing required columns: {missing}")

    df = df[required].copy()
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    if df["DATE"].isna().any():
        bad = df.loc[df["DATE"].isna()].index.tolist()[:10]
        raise ValueError(f"{filename}: invalid DATE values at rows {bad}")

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    for c in ["Residual", "RF_Fitted", "S1R", "S2R"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Tenor"] = df["Tenor"].astype(str).str.strip()
    if df["Tenor"].isna().any() or (df["Tenor"] == "").any():
        raise ValueError(f"{filename}: empty Tenor value detected.")

    duplicates = df.duplicated(KEYS, keep=False)
    if duplicates.any():
        sample = df.loc[duplicates, KEYS].head(10)
        raise ValueError(
            f"{filename}: duplicate DATE-Tenor keys detected:\n{sample.to_string(index=False)}"
        )

    # Basic identity checks; report only, do not rewrite supplied values.
    s1_rf_diff = (df["S1R"] - df["RF_Fitted"]).abs()
    max_s1_rf = s1_rf_diff.max(skipna=True)
    if pd.notna(max_s1_rf) and max_s1_rf > 1e-8:
        warnings.warn(
            f"{model_name}: S1R differs from RF_Fitted (max abs diff={max_s1_rf:.3e})."
        )

    has_s2 = df["S2R"].notna()
    if has_s2.any():
        reconstruction = (df.loc[has_s2, "S1R"] + df.loc[has_s2, "S2R"]
                          - df.loc[has_s2, "Residual"]).abs()
        max_reconstruction = reconstruction.max()
        if pd.notna(max_reconstruction) and max_reconstruction > 1e-8:
            warnings.warn(
                f"{model_name}: S1R + S2R differs from Residual "
                f"(max abs diff={max_reconstruction:.3e})."
            )

    df["Model"] = model_name
    return df


def validate_alignment(data: dict[str, pd.DataFrame]) -> None:
    """Verify shared date-tenor panel and component availability across models."""
    model_names = list(data)
    reference = data[model_names[0]].set_index(KEYS).sort_index()

    for name in model_names[1:]:
        current = data[name].set_index(KEYS).sort_index()
        if not reference.index.equals(current.index):
            missing_current = reference.index.difference(current.index)
            extra_current = current.index.difference(reference.index)
            raise ValueError(
                f"Panel mismatch between {model_names[0]} and {name}.\n"
                f"Missing keys in {name}: {list(missing_current[:10])}\n"
                f"Extra keys in {name}: {list(extra_current[:10])}"
            )

        # Compare S2R availability on the same panel
        ref_missing = reference["S2R"].isna()
        cur_missing = current["S2R"].isna()
        if not ref_missing.equals(cur_missing):
            raise ValueError(f"S2R missingness pattern differs between {model_names[0]} and {name}.")

    # Each month should have all tenor observations, and Year should agree with DATE.
    for name, df in data.items():
        wrong_year = df["Year"].notna() & (df["Year"].astype(int) != df["DATE"].dt.year)
        if wrong_year.any():
            raise ValueError(f"{name}: Year column does not match DATE year.")


# ----------------------------- Metrics -----------------------------------
def sign_values(series: pd.Series) -> np.ndarray:
    arr = series.to_numpy(dtype=float)
    signs = np.zeros(arr.shape, dtype=int)
    finite = np.isfinite(arr)
    signs[finite & (arr > ZERO_TOL)] = 1
    signs[finite & (arr < -ZERO_TOL)] = -1
    signs[~finite] = 99  # missing marker, excluded before metric calculation
    return signs


def pair_metrics(a: pd.Series, b: pd.Series) -> dict:
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(joined)
    if n == 0:
        return {"N": 0, "Pearson": np.nan, "Spearman": np.nan,
                "Cosine": np.nan, "Sign_Agreement": np.nan,
                "MAE_Difference": np.nan, "RMSE_Difference": np.nan}

    x = joined["a"].to_numpy(dtype=float)
    y = joined["b"].to_numpy(dtype=float)

    pearson = joined["a"].corr(joined["b"], method="pearson")
    spearman = joined["a"].corr(joined["b"], method="spearman")

    denom = np.linalg.norm(x) * np.linalg.norm(y)
    cosine = float(np.dot(x, y) / denom) if denom > 0 else np.nan

    sx = sign_values(joined["a"])
    sy = sign_values(joined["b"])
    sign_agreement = float(np.mean(sx == sy))

    diff = x - y
    return {
        "N": n,
        "Pearson": pearson,
        "Spearman": spearman,
        "Cosine": cosine,
        "Sign_Agreement": sign_agreement,
        "MAE_Difference": float(np.mean(np.abs(diff))),
        "RMSE_Difference": float(np.sqrt(np.mean(diff ** 2))),
    }


def calculate_pairwise(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    records = []
    for group_name, models in GROUPS.items():
        for component in COMPONENTS:
            # S2R is available only from 2022 onward by design
            model_series = {}
            for model in models:
                df = data[model]
                if component == "S2R":
                    df = df[df["Year"] >= S2_START_YEAR]
                model_series[model] = df.set_index(KEYS)[component].sort_index()

            for model_a, model_b in combinations(models, 2):
                metrics = pair_metrics(model_series[model_a], model_series[model_b])
                records.append({
                    "Model_Group": group_name,
                    "Component": component,
                    "Model_A": model_a,
                    "Model_B": model_b,
                    **metrics,
                })
    return pd.DataFrame(records)


# ----------------------------- Consensus ---------------------------------
def annual_sign_consensus(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Exact all-model sign consensus per month-tenor cell, aggregated by year.
    For two-model Overall group, this is pairwise sign agreement.
    """
    records = []
    for group_name, models in GROUPS.items():
        for component in COMPONENTS:
            pieces = []
            for model in models:
                df = data[model].copy()
                if component == "S2R":
                    df = df[df["Year"] >= S2_START_YEAR]
                pieces.append(df.set_index(KEYS)[component].rename(model))

            wide = pd.concat(pieces, axis=1)
            wide = wide.dropna(subset=models)
            if wide.empty:
                continue
            signs = pd.DataFrame({m: sign_values(wide[m]) for m in models}, index=wide.index)
            all_same = signs.eq(signs.iloc[:, 0], axis=0).all(axis=1)
            years = pd.Series(wide.index.get_level_values("DATE").year, index=wide.index)

            for year in sorted(years.unique()):
                mask = years == year
                records.append({
                    "Model_Group": group_name,
                    "Component": component,
                    "Year": int(year),
                    "N_MonthTenor_Cells": int(mask.sum()),
                    "All_Model_Sign_Consensus": float(all_same.loc[mask].mean()),
                })
    return pd.DataFrame(records)


def tenor_component_summary(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-model, per-year, per-tenor component summaries for descriptive output."""
    records = []
    for group_name, models in GROUPS.items():
        for model in models:
            df = data[model].copy()
            for component in COMPONENTS:
                part = df.dropna(subset=[component]).copy()
                if component == "S2R":
                    part = part[part["Year"] >= S2_START_YEAR]
                grouped = part.groupby(["Year", "Tenor"])[component]
                for (year, tenor), values in grouped:
                    records.append({
                        "Model_Group": group_name,
                        "Model": model,
                        "Component": component,
                        "Year": int(year),
                        "Tenor": tenor,
                        "N": int(values.count()),
                        "Mean": float(values.mean()),
                        "Mean_Absolute_Value": float(values.abs().mean()),
                        "Std": float(values.std(ddof=1)) if values.count() > 1 else np.nan,
                        "Positive_Share": float((values > ZERO_TOL).mean()),
                        "Negative_Share": float((values < -ZERO_TOL).mean()),
                    })
    return pd.DataFrame(records)


# ----------------------------- Figures -----------------------------------
def make_pairwise_heatmap(pairwise: pd.DataFrame, group_name: str,
                          component: str, metric: str) -> None:
    subset = pairwise[
        (pairwise["Model_Group"] == group_name) &
        (pairwise["Component"] == component)
    ]
    models = GROUPS[group_name]
    matrix = pd.DataFrame(np.nan, index=models, columns=models, dtype=float)
    np.fill_diagonal(matrix.values, 1.0)

    for _, row in subset.iterrows():
        matrix.loc[row["Model_A"], row["Model_B"]] = row[metric]
        matrix.loc[row["Model_B"], row["Model_A"]] = row[metric]

    plt.figure(figsize=(7.2, 5.8))
    sns.heatmap(matrix, annot=True, fmt=".2f", vmin=-1, vmax=1,
                cmap="vlag", square=True, linewidths=0.5,
                mask=matrix.isna())
    plt.title(f"{group_name}: {component} pairwise {metric.replace('_', ' ')}")
    plt.tight_layout()
    safe_group = group_name.replace("-", "_")
    plt.savefig(OUTPUT_DIR / f"{safe_group}_{component}_{metric}_heatmap.png",
                dpi=300, bbox_inches="tight")
    plt.close()


def make_annual_consensus_figure(consensus: pd.DataFrame) -> None:
    if consensus.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, component in zip(axes, COMPONENTS):
        part = consensus[consensus["Component"] == component]
        for group_name in GROUPS:
            grp = part[part["Model_Group"] == group_name]
            if not grp.empty:
                ax.plot(grp["Year"], grp["All_Model_Sign_Consensus"],
                        marker="o", linewidth=1.8, label=group_name)
        ax.set_title(component)
        ax.set_xlabel("Year")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(sorted(part["Year"].unique()))
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("All-model sign consensus")
    axes[1].legend(frameon=False)
    fig.suptitle("Annual sign consensus across models")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "annual_sign_consensus_S1R_S2R.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- Main --------------------------------------
def main():
    data = {name: load_one_model(name, filename) for name, filename in FILES.items()}
    validate_alignment(data)

    pairwise = calculate_pairwise(data)
    consensus = annual_sign_consensus(data)
    tenor_summary = tenor_component_summary(data)

    pairwise.to_csv(OUTPUT_DIR / "pairwise_consistency_metrics.csv",
                    index=False, encoding="utf-8-sig")
    consensus.to_csv(OUTPUT_DIR / "annual_sign_consensus.csv",
                     index=False, encoding="utf-8-sig")
    tenor_summary.to_csv(OUTPUT_DIR / "model_year_tenor_component_summary.csv",
                         index=False, encoding="utf-8-sig")

    # Main One-Step figures
    for component in COMPONENTS:
        for metric in ["Pearson", "Sign_Agreement"]:
            make_pairwise_heatmap(pairwise, "One-Step", component, metric)

    # Separate Overall diagnostic figures (extension group)
    for component in COMPONENTS:
        for metric in ["Pearson", "Sign_Agreement"]:
            make_pairwise_heatmap(pairwise, "Overall", component, metric)

    make_annual_consensus_figure(consensus)

    print("\n=== Pairwise consistency metrics ===")
    print(pairwise.round(4).to_string(index=False))
    print("\n=== Annual all-model sign consensus ===")
    print(consensus.round(4).to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
