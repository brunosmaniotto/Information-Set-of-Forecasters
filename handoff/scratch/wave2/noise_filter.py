import numpy as np, pandas as pd
from Code.Recursive_Evaluation.survey_date import *
f = michigan_features("Input/Data")
mic = pd.read_csv("/tmp/michigan_micro_monthly.csv", header=[0,1], index_col=0); mic.index = pd.PeriodIndex(mic.index, freq="M")
sce = pd.read_csv("/tmp/sce_monthly.csv", index_col=0); sce.index = pd.PeriodIndex(sce.index, freq="M")
BEST = {"michigan_1yr": "same, noise variance from trailing year", "michigan_5yr": "trailing noise, constant signal variance"}
PER = {"2002-07":("2002-01","2007-12"),"2008-14":("2008-01","2014-12"),"2015-19":("2015-01","2019-12"),"2020-24":("2020-01","2024-12"),"all":("2002-01","2024-12")}
def kalman(y, g, se2, W=36, q_mode="rolling", use_gas=True, se_mode="actual", start=24, floor=0.001, bw=None):
    n = len(y); s = np.full(n, np.nan); pred = np.full(n, np.nan); K = np.full(n, np.nan)
    s_prev, P_prev = y[0], se2[0]; s[0] = s_prev
    for t in range(1, n):
        if t >= start and use_gas:
            b0 = 1 if bw is None else max(1, t-bw)
            dy = np.diff(y[:t])[b0-1:]; A = np.column_stack([np.ones(len(dy)), g[b0:t]]); c = np.linalg.lstsq(A, dy, rcond=None)[0]
            beta, const = c[1], c[0]
        else: beta, const = 0.0, 0.0
        # measurement variance known in real time
        if se_mode == "actual": r = se2[t]
        else: r = np.nanmean(se2[max(0,t-12):t])
        # signal variance from past data only
        if t >= start:
            lo = max(1, t-W) if q_mode == "rolling" else 1
            res = np.diff(y[:t])[lo-1:] - const - beta*g[lo:t]
            noise = (se2[lo:t] + se2[lo-1:t-1])
            q = max(np.mean(res**2) - np.mean(noise), floor)
        else: q = 0.05
        a = s_prev + const + beta*g[t]; P = P_prev + q
        pred[t] = a; K[t] = P/(P+r)
        s_prev = a + K[t]*(y[t]-a); P_prev = (1-K[t])*P; s[t] = s_prev
    return s, pred, K
for col in ("michigan_1yr","michigan_5yr"):
    y = load_michigan_monthly("Input/Data/raw")[col]
    df = pd.DataFrame({"y": y, "g": f.gas_chg, "se": mic[(col,"se")]}).dropna()["1992-01":"2024-12"]
    yv, g, se2, idx = df.y.to_numpy(), df.g.to_numpy(), df.se.to_numpy()**2, df.index
    nc = np.r_[np.nan, yv[:-1]]
    def score(pred, label, extra=""):
        out = []
        for k,(a,b) in PER.items():
            m = (idx>=a)&(idx<=b); out.append(1-((yv-pred)[m]**2).sum()/((yv-nc)[m]**2).sum())
        print(f"  {label:46s}", " ".join(f"{k} {v:+.3f}" for k,v in zip(PER,out)), extra)
    print(col)
    # pump rule (no filtering): K=1
    def rule():
        p = np.full(len(yv), np.nan)
        for t in range(24, len(yv)):
            dy = np.diff(yv[:t]); A = np.column_stack([np.ones(t-1), g[1:t]]); c = np.linalg.lstsq(A, dy, rcond=None)[0]
            p[t] = yv[t-1] + c[0] + c[1]*g[t]
        return p
    score(rule(), "pump rule, no filter")
    res = {}
    for label, kw in (("filter, no pump, rolling signal variance", dict(use_gas=False)),
                      ("filter + pump, constant signal variance", dict(q_mode="expanding")),
                      ("filter + pump, rolling 36m signal variance", dict()),
                      ("filter + pump, rolling 24m", dict(W=24)),
                      ("filter + pump, rolling 60m", dict(W=60)),
                      ("same, noise variance from trailing year", dict(se_mode="trailing")),
                      ("trailing noise, constant signal variance", dict(se_mode="trailing", q_mode="expanding")),
                      ("trailing noise, pump coefficient rolling 60m", dict(se_mode="trailing", bw=60)),
                      ("trailing noise, pump coefficient rolling 36m", dict(se_mode="trailing", bw=36)),
                      ("trailing noise, coef 60m, signal var 60m", dict(se_mode="trailing", bw=60, W=60)),
                      ("trailing noise, no pump", dict(se_mode="trailing", use_gas=False))):
        s, pred, K = kalman(yv, g, se2, **kw); res[label] = (s, pred, K)
        m = (idx>="2002-01")
        score(pred, label, f"| mean gain K {np.nanmean(K[m]):.2f} (2015-19: {np.nanmean(K[(idx>='2015-01')&(idx<='2019-12')]):.2f})")
    s, pred, K = res[BEST[col]]
    out = pd.DataFrame({"published": yv, "filtered": s, "one_step_forecast": pred, "gain": K, "se": df.se.to_numpy()}, index=idx)
    out.to_csv(f"/tmp/filtered_{col}.csv")
    if col == "michigan_1yr":
        j = out.join(sce)["2013-07":"2024-12"]
        for h in (1, 3, 6):
            print(f"  corr with NY Fed 1yr, {h}-month changes: published {j.published.diff(h).corr(j.sce_1yr.diff(h)):.2f} filtered {j.filtered.diff(h).corr(j.sce_1yr.diff(h)):.2f}")
        print("  sd of monthly change 2002-24: published %.3f filtered %.3f" % (out.published["2002":].diff().std(), out.filtered["2002":].diff().std()))
