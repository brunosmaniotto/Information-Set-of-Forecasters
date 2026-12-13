import numpy as np, pandas as pd
from Code.Recursive_Evaluation.survey_date import *
f = michigan_features("Input/Data")
for col in ("michigan_1yr","michigan_5yr"):
    y = load_michigan_monthly("Input/Data/raw")[col]
    df = pd.DataFrame({"y": y, "g": f.gas_chg}).dropna()["1992-01":]
    yv, g = df.y.to_numpy(), df.g.to_numpy(); idx = df.index
    s0 = np.searchsorted(idx, pd.Period("2002-01", freq="M"))
    print(col, "autocorr of monthly change %.2f" % pd.Series(np.diff(yv)).autocorr())
    def run(K, use_gas=True, choose=False):
        e = []; L = yv[0]; Ls = [L]
        # filtered level through t-1 computed with expanding beta
        errs = {}
        for t in range(1, len(yv)):
            if t >= 24 and use_gas:
                dy = np.diff(yv[:t]); A = np.column_stack([np.ones(t-1), g[1:t]]); c = np.linalg.lstsq(A, dy, rcond=None)[0]
            else: c = np.zeros(2)
            pred = L + c[1]*g[t]
            if t >= s0: e.append(yv[t]-pred)
            L = pred + K*(yv[t]-pred)
        return np.array(e)
    e_nc = run(1.0, use_gas=False)
    for K in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2):
        a, b = run(K, False), run(K, True)
        per = lambda e: [round(1-(e[m]**2).sum()/(e_nc[m]**2).sum(),2) for m in [(idx[s0:].year<=2007),(idx[s0:].year>=2008)&(idx[s0:].year<=2014),(idx[s0:].year>=2015)&(idx[s0:].year<=2019),(idx[s0:].year>=2020)]]
        print(f"  gain K={K:.1f}: smoothing only R2 {1-(a**2).sum()/(e_nc**2).sum():+.3f} {per(a)} | with pump R2 {1-(b**2).sum()/(e_nc**2).sum():+.3f} {per(b)}")
