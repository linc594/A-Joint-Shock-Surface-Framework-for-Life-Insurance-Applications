import argparse, itertools, logging, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

YEARS = {"S1": list(range(2019, 2025)), "S2": list(range(2022, 2025))}
TAUS = [0.01, 0.05, 0.10]
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOG = logging.getLogger("cross_model")


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def year_from_col(c):
    m = re.search(r"(?:19|20)\d{2}", str(c))
    return int(m.group()) if m else None


def load_matrix(path, component):
    """Accept wide Age x year matrix, index-saved matrix, or long Age-Year-Value CSV."""
    df = pd.read_csv(path).dropna(axis=1, how="all")
    cols = list(df.columns)
    normalized = {norm(c): c for c in cols}
    agecol = next((c for c in cols if norm(c) in {"age", "ages", "agegroup", "ageclass"}), None)
    yearcol = normalized.get("year")
    valcol = normalized.get(norm(component)) or normalized.get("value") or normalized.get("residual")
    if agecol is not None and yearcol is not None and valcol is not None:
        out = df[[agecol, yearcol, valcol]].copy()
        out.columns = ["Age", "Year", "Value"]
        out["Age"] = pd.to_numeric(out["Age"], errors="coerce")
        out["Year"] = pd.to_numeric(out["Year"], errors="coerce")
        out["Value"] = pd.to_numeric(out["Value"], errors="coerce")
        out = out.dropna(subset=["Age", "Year"])
        out["Age"], out["Year"] = out["Age"].astype(int), out["Year"].astype(int)
        return out
    if agecol is None:
        unnamed = [c for c in cols if norm(c).startswith("unnamed")]
        agecol = unnamed[0] if unnamed else cols[0]
    yc = [(c, year_from_col(c)) for c in cols]
    yc = [(c, y) for c, y in yc if y is not None]
    if not yc:
        raise ValueError(f"Year columns not found in {path}; columns={cols}")
    wide = df[[agecol] + [c for c, _ in yc]].rename(columns={agecol: "Age"})
    wide["Age"] = pd.to_numeric(wide["Age"], errors="coerce")
    wide = wide.dropna(subset=["Age"])
    wide["Age"] = wide["Age"].astype(int)
    long = wide.melt(id_vars="Age", var_name="_year_col", value_name="Value")
    lookup = {str(c): y for c, y in yc}
    long["Year"] = long["_year_col"].map(lookup).astype(int)
    long["Value"] = pd.to_numeric(long["Value"], errors="coerce")
    return long[["Age", "Year", "Value"]]


def align(input_root, models, component, ages, years):
    parts = []
    for model in models:
        p = input_root / model / f"{component}_age_year_matrix.csv"
        d = load_matrix(p, component)
        d = d[d["Age"].between(*ages) & d["Year"].isin(years)]
        if d.duplicated(["Age", "Year"]).any():
            raise ValueError(f"Duplicate Age-Year rows in {p}")
        parts.append(d.rename(columns={"Value": model})[["Age", "Year", model]])
        LOG.info("%s %s: %d records", model, component, len(d))
    result = parts[0]
    for d in parts[1:]:
        result = result.merge(d, on=["Age", "Year"], how="inner")
    result = result.sort_values(["Year", "Age"]).reset_index(drop=True)
    expected_ages = set(range(ages[0], ages[1] + 1))
    for year in years:
        got = set(result.loc[result.Year == year, "Age"])
        if got != expected_ages:
            raise ValueError(f"{component}/{year}: incomplete common age range; missing={sorted(expected_ages-got)}")
    if result[models].isna().any().any():
        raise ValueError(f"{component}: missing values after align; undefined S2 should not be zero-filled")
    return result


def corr(x, y, method="pearson"):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(pd.Series(x).corr(pd.Series(y), method=method))


def cosine(x, y):
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / den) if den else np.nan


def metrics(x, y, component, year, a, b):
    diff = x-y
    rmse = float(np.sqrt(np.mean(diff**2)))
    pooled_sd = np.sqrt((np.var(x) + np.var(y))/2)
    return dict(Component=component, Year=year, Model_A=a, Model_B=b, N=len(x),
                Pearson_r=corr(x,y), Spearman_rho=corr(x,y,"spearman"),
                Cosine_similarity=cosine(x,y), Sign_agreement=float(np.mean(np.sign(x)==np.sign(y))),
                MAE_difference=float(np.mean(np.abs(diff))), RMSE_difference=rmse,
                Standardized_RMSE_symmetric=float(rmse/pooled_sd) if pooled_sd else np.nan)


def pairwise_tables(d, component, models, years):
    annual, panel = [], []
    for year in years:
        sub = d[d.Year == year].sort_values("Age")
        for a,b in itertools.combinations(models,2):
            annual.append(metrics(sub[a].to_numpy(float),sub[b].to_numpy(float),component,year,a,b))
    for a,b in itertools.combinations(models,2):
        panel.append(metrics(d[a].to_numpy(float),d[b].to_numpy(float),component,"ALL",a,b))
    annual = pd.DataFrame(annual); panel = pd.DataFrame(panel)
    summary=[]
    for year,g in annual.groupby("Year"):
        row={"Component":component,"Year":year,"Pair_count":len(g)}
        for m in ["Pearson_r","Spearman_rho","Cosine_similarity","Sign_agreement","Standardized_RMSE_symmetric"]:
            row["Mean_"+m]=g[m].mean()
        row["Min_Pearson_r"]=g.Pearson_r.min()
        row["Min_Sign_agreement"]=g.Sign_agreement.min()
        summary.append(row)
    return annual,panel,pd.DataFrame(summary)


def sign3(d, component, models, years):
    if len(models)!=3: return pd.DataFrame()
    rows=[]
    for year in years+["ALL"]:
        sub=d if year=="ALL" else d[d.Year==year]
        s=np.sign(sub[models].to_numpy(float))
        rows.append(dict(Component=component,Year=year,N=len(sub),
          All_three_sign_agreement=float(np.mean((s[:,0]==s[:,1])&(s[:,1]==s[:,2]))),
          All_three_positive=float(np.mean(np.all(s>0,axis=1))),
          All_three_negative=float(np.mean(np.all(s<0,axis=1))),
          At_least_two_positive=float(np.mean(np.sum(s>0,axis=1)>=2)),
          At_least_two_negative=float(np.mean(np.sum(s<0,axis=1)>=2))))
    return pd.DataFrame(rows)


def nearzero(d, component, models, years):
    rows=[]
    for year in years:
        sub=d[d.Year==year].sort_values("Age")
        for a,b in itertools.combinations(models,2):
            x,y=sub[a].to_numpy(float),sub[b].to_numpy(float)
            for tau in TAUS:
                mask=(np.abs(x)>tau*np.std(x))&(np.abs(y)>tau*np.std(y))
                n=int(mask.sum())
                rows.append(dict(Component=component,Year=year,Model_A=a,Model_B=b,Tau=tau,
                  N_total=len(x),N_retained=n,Retention_rate=n/len(x),
                  Sign_agreement_filtered=float(np.mean(np.sign(x[mask])==np.sign(y[mask]))) if n else np.nan,
                  Pearson_filtered=corr(x[mask],y[mask]) if n>1 else np.nan,
                  Cosine_filtered=cosine(x[mask],y[mask]) if n else np.nan))
    return pd.DataFrame(rows)


def common_signal(d, component, models):
    out=d[["Age","Year"]].copy()
    v=d[models].to_numpy(float); c=v.mean(axis=1)
    out["Common_Signal"]=c
    out["Cross_model_SD"]=v.std(axis=1)
    out["Cross_model_RMSE"]=np.sqrt(((v-c[:,None])**2).mean(axis=1))
    for i,m in enumerate(models): out[m+"_Deviation"]=v[:,i]-c
    rows=[]
    for year,g in list(out.groupby("Year"))+[("ALL",out)]:
        row=dict(Component=component,Year=year,N=len(g),
          Common_Signal_Mean=g.Common_Signal.mean(),Common_Signal_SD=g.Common_Signal.std(ddof=0),
          Mean_Model_Deviation_SD=g.Cross_model_SD.mean(),Mean_Model_Deviation_RMSE=g.Cross_model_RMSE.mean())
        for m in models:
            row[m+"_Deviation_Mean"]=g[m+"_Deviation"].mean()
            row[m+"_Deviation_RMSE"]=np.sqrt(np.mean(g[m+"_Deviation"].to_numpy(float)**2))
        rows.append(row)
    return out,pd.DataFrame(rows)


def plots(d, annual, sign, common, models, component, years, figdir):
    figdir.mkdir(parents=True,exist_ok=True)
    for metric in ["Pearson_r","Spearman_rho","Cosine_similarity","Sign_agreement","Standardized_RMSE_symmetric"]:
        col="Mean_"+metric
        if col in annual:
            fig,ax=plt.subplots(figsize=(8,5))
            ax.plot(annual.Year.astype(int),annual[col],marker="o")
            ax.set(title=f"{component}: annual cross-model {metric}",xlabel="Year",ylabel=metric.replace("_"," "))
            ax.grid(alpha=.3);fig.tight_layout();fig.savefig(figdir/f"{component}_annual_{metric}.png",dpi=300);plt.close(fig)
    pairs=list(itertools.combinations(models,2))
    fig,axes=plt.subplots(1,len(pairs),figsize=(6*len(pairs),5),squeeze=False)
    for ax,(a,b) in zip(axes[0],pairs):
        x,y=d[a].to_numpy(float),d[b].to_numpy(float);ax.scatter(x,y,s=18,alpha=.65)
        lo=min(x.min(),y.min());hi=max(x.max(),y.max())
        if lo==hi: lo-=1e-12;hi+=1e-12
        ax.plot([lo,hi],[lo,hi],"--")
        ax.set(title=f"{a} vs {b}",xlabel=a,ylabel=b);ax.grid(alpha=.25)
    fig.suptitle(f"{component}: cross-model scatter");fig.tight_layout()
    fig.savefig(figdir/f"{component}_cross_model_scatter.png",dpi=300);plt.close(fig)
    for name,col in [("common_signal","Common_Signal")]+[(m+"_deviation",m+"_Deviation") for m in models]:
        if col not in common: continue
        p=common.pivot(index="Age",columns="Year",values=col).sort_index()
        fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(p.to_numpy(float),aspect="auto",origin="lower")
        ax.set(title=f"{component}: {name.replace('_',' ')}",xlabel="Year",ylabel="Age")
        ax.set_xticks(range(len(p.columns)));ax.set_xticklabels(p.columns.astype(str))
        step=max(1,len(p.index)//10);pos=np.arange(0,len(p.index),step)
        ax.set_yticks(pos);ax.set_yticklabels([str(p.index[i]) for i in pos])
        fig.colorbar(im,ax=ax,label=col);fig.tight_layout()
        fig.savefig(figdir/f"{component}_{name}_heatmap.png",dpi=300);plt.close(fig)
    if not sign.empty:
        s=sign[sign.Year!="ALL"]
        fig,ax=plt.subplots(figsize=(8,5))
        for col,label in [("All_three_sign_agreement","All-three agreement"),("All_three_positive","All positive"),("All_three_negative","All negative")]:
            ax.plot(s.Year.astype(int),s[col],marker="o",label=label)
        ax.set(title=f"{component}: three-model sign agreement",xlabel="Year",ylabel="Proportion",ylim=(0,1))
        ax.grid(alpha=.3);ax.legend();fig.tight_layout()
        fig.savefig(figdir/f"{component}_three_model_sign_agreement.png",dpi=300);plt.close(fig)


def run_exp(root,out,name,models,ages):
    base=out/name
    (base/"tables").mkdir(parents=True,exist_ok=True);(base/"figures").mkdir(parents=True,exist_ok=True)
    summary_lines=[f"Experiment: {name}",f"Models: {models}",f"Age range: {ages}"]
    for component,years in YEARS.items():
        d=align(root,models,component,ages,years)
        tab=base/"tables";fig=base/"figures"
        d.to_csv(tab/f"aligned_panel_{component}.csv",index=False)
        annual,panel,annual_summary=pairwise_tables(d,component,models,years)
        annual.to_csv(tab/f"pairwise_metrics_{component}_annual.csv",index=False)
        panel.to_csv(tab/f"pairwise_metrics_{component}_panel.csv",index=False)
        annual_summary.to_csv(tab/f"annual_metrics_{component}.csv",index=False)
        panel.to_csv(tab/f"panel_metrics_{component}.csv",index=False)
        s3=sign3(d,component,models,years);s3.to_csv(tab/f"three_model_sign_agreement_{component}.csv",index=False)
        nz=nearzero(d,component,models,years);nz.to_csv(tab/f"near_zero_sensitivity_{component}.csv",index=False)
        common,cs=common_signal(d,component,models)
        common.to_csv(tab/f"common_signal_panel_{component}.csv",index=False)
        cs.to_csv(tab/f"common_signal_summary_{component}.csv",index=False)
        plots(d,annual_summary,s3,common,models,component,years,fig)
        summary_lines += [f"\n{component}: years={years}; observations={len(d)}",
                          "\nAnnual pairwise metrics:\n"+annual.to_string(index=False),
                          "\nPanel pairwise metrics:\n"+panel.to_string(index=False)]
    (base/"experiment_summary.txt").write_text("\n".join(summary_lines),encoding="utf-8")
    LOG.info("Finished %s",name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
    "--input-root",
    type=Path,
    default=Path(r"C:\Users\24495\Desktop\experiment\mortality\mortality_RF_diagnostics")
    )
    parser.add_argument("--output-root",type=Path,default=Path("cross_model_diagnostics"))
    parser.add_argument("--experiment",choices=["all","exp1","exp2"],default="all")
    args=parser.parse_args()
    root=args.input_root.resolve();out=args.output_root.resolve()
    if args.experiment in ("all","exp1"):
        run_exp(root,out,"EXP1_GM_LC_AGE_0_84",["GM","LC"],(0,84))
    if args.experiment in ("all","exp2"):
        run_exp(root,out,"EXP2_GM_LC_CBD_AGE_50_84",["GM","LC","CBD"],(50,84))
    LOG.info("All requested experiments completed.")


if __name__=="__main__":
    main()
