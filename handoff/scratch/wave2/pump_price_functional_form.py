import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
from Code.Recursive_Evaluation.monthly import *
from Code.Recursive_Evaluation.monthly import _eia_series, _within_month
raw = Path("Input/Data/raw")
sv = load_michigan_monthly(raw)
y = sv["michigan_1yr"].dropna()
g = _within_month(_eia_series(raw/"monthly"/"eia_gasoline_regular_weekly.xls"), 21)
df = pd.DataFrame({"dy": y.diff()})
df["pct"] = 100*(np.log(g.early)-np.log(g.full.shift(1)))
df["usd"] = g.early-g.full.shift(1)
df["level"] = g.full.shift(1)
df["pct_pos"] = df.pct.clip(lower=0); df["pct_neg"] = df.pct.clip(upper=0)
df["pct_x_level"] = df.pct*(df.level-df.level.expanding().mean())
df["big"] = df.pct*(df.pct.abs()>5)
df["dev"] = y.shift(1)-y.shift(1).rolling(24).mean()
# 12m gas change, level of gas vs 12m avg
df["g12"] = 100*(np.log(g.full.shift(1))-np.log(g.full.shift(13)))
df = df[df.index>="1992-01"].dropna()
print(df[["pct","usd","level"]].describe().round(2))
def oos(cols, label, start="2002-01", window=None):
    idx=df.index; s=np.searchsorted(idx,pd.Period(start,freq="M")); e0=[];e1=[]
    for t in range(s,len(df)):
        tr=df.iloc[:t] if window is None else df.iloc[max(0,t-window):t]
        r=sm.OLS(tr.dy,sm.add_constant(tr[cols])).fit()
        e1.append(df.dy.iloc[t]-np.r_[1.0,df[cols].iloc[t].values]@r.params.values); e0.append(df.dy.iloc[t])
    e0=pd.Series(np.array(e0)**2,index=idx[s:]);e1=pd.Series(np.array(e1)**2,index=idx[s:])
    per={k: round(1-e1[a:b].sum()/e0[a:b].sum(),2) for k,(a,b) in {"02-07":("2002-01","2007-12"),"08-14":("2008-01","2014-12"),"15-19":("2015-01","2019-12"),"20-25":("2020-01","2025-12")}.items()}
    print(f"{label:38s} R2 {1-e1.sum()/e0.sum():+.3f}", per)
oos(["pct"],"pct"); oos(["usd"],"usd"); oos(["pct_pos","pct_neg"],"asym"); oos(["pct","pct_x_level"],"pct x level")
oos(["pct","dev"],"pct + mean reversion"); oos(["usd","dev"],"usd + mean reversion"); oos(["dev"],"mean reversion only")
oos(["pct","big"],"pct + big moves"); oos(["pct","g12"],"pct + 12m"); 
oos(["pct"],"pct rolling 120",window=120); oos(["pct"],"pct rolling 60",window=60); oos(["usd"],"usd rolling 120",window=120)
# rolling coefficient
for a,b in (("1992-01","2001-12"),("2002-01","2007-12"),("2008-01","2014-12"),("2015-01","2019-12"),("2020-01","2022-12"),("2023-01","2025-12")):
    d=df[a:b]; r=sm.OLS(d.dy,sm.add_constant(d[["pct"]])).fit(); r2=sm.OLS(d.dy,sm.add_constant(d[["usd"]])).fit()
    print(a,b,"pct b %.3f t %.1f R2 %.2f | usd b %.2f t %.1f R2 %.2f | sd dy %.2f sd pct %.1f"%(r.params.iloc[1],r.tvalues.iloc[1],r.rsquared,r2.params.iloc[1],r2.tvalues.iloc[1],r2.rsquared,d.dy.std(),d.pct.std()))
print(df["2025-01":"2025-12"][["dy","pct"]].round(2).T)
print(y["2024-10":"2025-12"].T)
