import numpy as np, pandas as pd
from Code.Recursive_Evaluation.survey_date import load_michigan_monthly
m = pd.read_csv("Input/Data/raw/surveys/michigan/michigan_individual.csv", low_memory=False)
m.columns = [c.strip() for c in m.columns]
for c in m.columns: m[c] = pd.to_numeric(m[c], errors="coerce")
m["month"] = pd.PeriodIndex(pd.to_datetime(m.YYYYMM.astype(int).astype(str), format="%Y%m"), freq="M")
def wmedian(x, w):
    o = np.argsort(x); x, w = x[o], w[o]
    vals, idx = np.unique(x, return_inverse=True)
    wk = np.bincount(idx, weights=w); cum = np.cumsum(wk); half = cum[-1] / 2
    j = np.searchsorted(cum, half); below = cum[j-1] if j > 0 else 0.0
    return vals[j] - 0.5 + (half - below) / wk[j]
rng = np.random.default_rng(0)
pub = load_michigan_monthly("Input/Data/raw")
out = {}
for var, name in (("PX1","michigan_1yr"),("PX5","michigan_5yr")):
    v = m[(m[var] > -90) & (m[var] < 96)]
    rows = []
    for month, g in v.groupby("month"):
        x, w = g[var].to_numpy(float), g.WT.to_numpy(float)
        boot = [wmedian(x[i], w[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(300))]
        rows.append((month, len(x), wmedian(x, w), np.std(boot)))
    r = pd.DataFrame(rows, columns=["month","n","median","se"]).set_index("month")
    r["published"] = pub[name].reindex(r.index); out[name] = r
    d = r.published.diff()
    print(name, "corr with published %.3f, mean abs diff %.3f" % (r["median"].corr(r.published), (r["median"]-r.published).abs().mean()))
    for a,b in (("1992-02","2024-12"),("2002-01","2014-12"),("2015-01","2019-12"),("2020-01","2024-12")):
        dd = d[a:b].dropna(); noise = (r.se**2 + r.se.shift(1)**2)[a:b].mean()
        ac = dd.autocorr(); implied = -dd.autocov(1) if hasattr(dd,"autocov") else -np.cov(dd[1:], dd.shift(1)[1:])[0,1]
        print(f"   {a} {b}: var(change) {dd.var():.4f} | bootstrap noise in change {noise:.4f} (share {noise/dd.var():.2f}) | autocorr of change {ac:+.2f} -> noise implied by autocovariance {2*max(-np.cov(dd.iloc[1:], dd.shift(1).iloc[1:])[0,1],0):.4f}")
pd.concat(out, axis=1).to_csv("/tmp/michigan_micro_monthly.csv")
