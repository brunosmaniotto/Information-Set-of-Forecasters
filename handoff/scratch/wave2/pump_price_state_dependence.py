import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
from Code.Recursive_Evaluation.survey_date import *
f = michigan_features("Input/Data").copy()
y = load_michigan_monthly("Input/Data/raw")["michigan_1yr"]
df = f.join(pd.DataFrame({"dy": y.diff(), "ylag": y.shift(1)})).dropna(subset=["dy","gas_chg"])
gas = None
# states known in real time
df["infl_high"] = (df.cpi_yoy > 3).astype(float)
df["x_infl"] = df.gas_chg * (df.cpi_yoy - 2.5)
df["x_infl_hi"] = df.gas_chg * df.infl_high
df["x_gashigh"] = df.gas_chg * (df.gas_vs_3yr > 0)
df["x_gas12"] = df.gas_chg * df.gas_chg_12m/10
df["x_ylag"] = df.gas_chg * (df.ylag - 3.0)
df["x_abs"] = df.gas_chg * df.gas_chg.abs()/10
df["x_up"] = df.gas_chg_up
def oos(cols, label, start="2002-01", window=None):
    idx=df.index; s=np.searchsorted(idx,pd.Period(start,freq="M")); e0=[];e1=[]
    for t in range(s,len(df)):
        tr=df.iloc[:t] if window is None else df.iloc[max(0,t-window):t]
        r=np.linalg.lstsq(np.column_stack([np.ones(len(tr)),tr[cols]]),tr.dy,rcond=None)[0]
        e1.append(df.dy.iloc[t]-np.r_[1.0,df[cols].iloc[t].values]@r); e0.append(df.dy.iloc[t])
    e0=pd.Series(np.array(e0)**2,index=idx[s:]);e1=pd.Series(np.array(e1)**2,index=idx[s:])
    per=[round(1-e1[a:b].sum()/e0[a:b].sum(),2) for (a,b) in (("2002-01","2007-12"),("2008-01","2014-12"),("2015-01","2019-12"),("2020-01","2025-12"),("2002-01","2024-12"))]
    print(f"{label:34s} R2 {1-e1.sum()/e0.sum():+.3f}", per)
print("in-sample 1992-2025 interactions:")
for c in ["x_infl","x_infl_hi","x_gashigh","x_gas12","x_ylag","x_abs","x_up"]:
    r = sm.OLS(df.dy, sm.add_constant(df[["gas_chg", c]])).fit(cov_type="HC1")
    print(f"  {c:12s} b_gas {r.params.iloc[1]:.4f} b_int {r.params.iloc[2]:+.4f} t {r.tvalues.iloc[2]:+.1f} R2 {r.rsquared:.3f}")
print("OOS (expanding unless noted); periods 02-07, 08-14, 15-19, 20-25, 02-24")
oos(["gas_chg"],"pump")
for c in ["x_infl","x_infl_hi","x_gashigh","x_gas12","x_ylag","x_abs","x_up"]:
    oos(["gas_chg",c], "pump + "+c)
oos(["gas_chg","x_ylag","x_infl"],"pump + ylag + infl")
for w in (36,60,84,120): oos(["gas_chg"],f"pump rolling {w}",window=w)
oos(["gas_chg_usd"],"usd"); 
# pass-through by level of last Michigan reading and by inflation regime
for lab, m in (("cpi_yoy<=2",df.cpi_yoy<=2),("2<cpi<=3",(df.cpi_yoy>2)&(df.cpi_yoy<=3)),("3<cpi<=4",(df.cpi_yoy>3)&(df.cpi_yoy<=4)),("cpi>4",df.cpi_yoy>4)):
    d=df[m]; r=sm.OLS(d.dy,sm.add_constant(d[["gas_chg"]])).fit(cov_type="HC1"); print(f"  {lab:10s} n {len(d):3d} b {r.params.iloc[1]:.4f} (se {r.bse.iloc[1]:.4f}) R2 {r.rsquared:.2f}")
for lab, m in (("ylag<=2.7",df.ylag<=2.7),("2.7<ylag<=3.1",(df.ylag>2.7)&(df.ylag<=3.1)),("3.1<ylag<=3.6",(df.ylag>3.1)&(df.ylag<=3.6)),("ylag>3.6",df.ylag>3.6)):
    d=df[m]; r=sm.OLS(d.dy,sm.add_constant(d[["gas_chg"]])).fit(cov_type="HC1"); print(f"  {lab:14s} n {len(d):3d} b {r.params.iloc[1]:.4f} (se {r.bse.iloc[1]:.4f}) R2 {r.rsquared:.2f}")
