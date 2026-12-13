import numpy as np, pandas as pd
from Code.Recursive_Evaluation.survey_date import *
d = pd.read_csv("/tmp/michigan_distribution_monthly.csv", index_col=0); d.index = pd.PeriodIndex(d.index, freq="M")
mic = pd.read_csv("/tmp/michigan_micro_monthly.csv", header=[0,1], index_col=0); mic.index = pd.PeriodIndex(mic.index, freq="M")
n = mic[("michigan_1yr","n")]
f = michigan_features("Input/Data")
PER = {"2002-07":("2002-01","2007-12"),"2008-14":("2008-01","2014-12"),"2015-19":("2015-01","2019-12"),"2020-24":("2020-01","2024-12"),"all":("2002-01","2024-12")}
print("pump rule, recursive, gain in MSE against no-change; noise share of monthly change where it has a formula")
for c in ["p50","p25","p75","mean_trim","sh_le0","sh_6_10","sh_gt10"]:
    df = pd.DataFrame({"y": d[c], "g": f.gas_chg}).dropna()
    yv, g, idx = df.y.to_numpy(), df.g.to_numpy(), df.index
    p = np.full(len(yv), np.nan)
    for t in range(24, len(yv)):
        dy = np.diff(yv[:t]); A = np.column_stack([np.ones(t-1), g[1:t]]); co = np.linalg.lstsq(A, dy, rcond=None)[0]
        p[t] = yv[t-1] + co[0] + co[1]*g[t]
    nc = np.r_[np.nan, yv[:-1]]; out = []
    for k,(a,b) in PER.items():
        m = (idx>=a)&(idx<=b); out.append(1-((yv-p)[m]**2).sum()/((yv-nc)[m]**2).sum())
    extra = ""
    if c.startswith("sh_"):
        pr = df.y/100; v = (pr*(1-pr)/n.reindex(idx))*1e4; noise = (v + v.shift(1))["2002-01":"2024-12"].mean()
        tot = ((yv-nc)[(idx>="2002-01")]**2).mean(); extra = f"| binomial noise share {noise/tot:.2f}"
    print(f"  {c:10s}", " ".join(f"{k} {v:+.2f}" for k,v in zip(PER,out)), extra)
