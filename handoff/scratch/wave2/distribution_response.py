import numpy as np, pandas as pd, statsmodels.api as sm
from Code.Recursive_Evaluation.survey_date import *
m = pd.read_csv("Input/Data/raw/surveys/michigan/michigan_individual.csv", low_memory=False)
m.columns = [c.strip() for c in m.columns]
for c in m.columns: m[c] = pd.to_numeric(m[c], errors="coerce")
m["month"] = pd.PeriodIndex(pd.to_datetime(m.YYYYMM.astype(int).astype(str), format="%Y%m"), freq="M")
def wq(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]; vals, idx = np.unique(x, return_inverse=True)
    wk = np.bincount(idx, weights=w); cum = np.cumsum(wk); tgt = cum[-1]*q
    j = min(np.searchsorted(cum, tgt), len(vals)-1); below = cum[j-1] if j > 0 else 0.0
    return vals[j] - 0.5 + (tgt - below)/wk[j]
rows = []
for month, g in m.groupby("month"):
    w_all = g.WT.to_numpy(float)
    v = g[(g.PX1 > -90) & (g.PX1 < 96)]; x, w = v.PX1.to_numpy(float), v.WT.to_numpy(float)
    xt = np.clip(x, -10, 30)
    rows.append(dict(month=month, p25=wq(x,w,.25), p50=wq(x,w,.5), p75=wq(x,w,.75), p90=wq(x,w,.9),
        mean_trim=np.average(xt, weights=w),
        sh_le0=100*w[x<=0].sum()/w.sum(), sh_1_3=100*w[(x>=1)&(x<=3)].sum()/w.sum(), sh_4_5=100*w[(x>=4)&(x<=5)].sum()/w.sum(),
        sh_6_10=100*w[(x>=6)&(x<=10)].sum()/w.sum(), sh_gt10=100*w[x>10].sum()/w.sum(),
        sh_dk=100*w_all[(g.PX1>=96).to_numpy()|(g.PX1<-90).to_numpy()].sum()/w_all.sum()))
d = pd.DataFrame(rows).set_index("month")
f = michigan_features("Input/Data")
df = d.diff().join(f[["gas_chg","cpi_yoy"]]).dropna()["1992-02":"2024-12"]
df["up"] = df.gas_chg.clip(lower=0); df["down"] = df.gas_chg.clip(upper=0)
print("levels, mean 1992-2024:"); print(d.mean().round(2).to_string())
print("\nresponse to a 10 percent pump price rise during the month (robust t), full sample / CPI<=2 / CPI>2 ; and up vs down")
for c in d.columns:
    out = []
    for lab, mask in (("all", df.cpi_yoy > -99), ("low", df.cpi_yoy <= 2), ("high", df.cpi_yoy > 2)):
        s = df[mask]; r = sm.OLS(s[c], sm.add_constant(s[["gas_chg"]])).fit(cov_type="HC1")
        out.append(f"{lab} {10*r.params.iloc[1]:+.2f} ({r.tvalues.iloc[1]:+.1f}) R2 {r.rsquared:.2f}")
    r = sm.OLS(df[c], sm.add_constant(df[["up","down"]])).fit(cov_type="HC1")
    t = r.t_test("up - down = 0")
    out.append(f"| up {10*r.params['up']:+.2f} down {10*r.params['down']:+.2f} (diff t {float(np.ravel(t.tvalue)[0]):+.1f})")
    print(f"  {c:10s}", "  ".join(out))
d.to_csv("/tmp/michigan_distribution_monthly.csv")
