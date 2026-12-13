import numpy as np, pandas as pd, statsmodels.api as sm
from Code.Recursive_Evaluation.survey_date import *
t = pd.read_excel("Input/Data/raw/monthly/frbny_sce_data.xlsx", sheet_name="Inflation expectations", header=None, engine="calamine")
print(t.iloc[3].tolist())
d = t.iloc[4:].copy(); d.index = pd.PeriodIndex(pd.to_datetime(d[0].astype(int).astype(str), format="%Y%m"), freq="M")
sce = pd.DataFrame({"sce_1yr": pd.to_numeric(d[1]), "sce_3yr": pd.to_numeric(d[2])})
f = michigan_features("Input/Data")
mich = load_michigan_monthly("Input/Data/raw")
df = f.join(sce.diff().add_prefix("d_")).join(mich.diff().add_prefix("d_"))
df = df["2013-07":"2025-12"].dropna(subset=["d_sce_1yr"])
print(len(df), df.index[0], df.index[-1], "sd d_sce_1yr %.3f d_sce_3yr %.3f d_mich %.3f; corr(d_sce,d_mich) %.2f" % (df.d_sce_1yr.std(), df.d_sce_3yr.std(), df.d_michigan_1yr.std(), df.d_sce_1yr.corr(df.d_michigan_1yr)))
for tg in ("d_sce_1yr","d_sce_3yr","d_michigan_1yr"):
    for a,b in (("2013-07","2025-12"),("2013-07","2019-12"),("2020-01","2025-12")):
        s = df[a:b]; r = sm.OLS(s[tg], sm.add_constant(s[["gas_chg"]])).fit(cov_type="HC1")
        print(f"  {tg:15s} {a} {b} b {r.params.iloc[1]:.4f} t {r.tvalues.iloc[1]:.1f} R2 {r.rsquared:.2f}")
    # OOS expanding from 2018-01
    s0 = np.searchsorted(df.index, pd.Period("2018-01", freq="M")); e0=[]; e1=[]
    for i in range(s0, len(df)):
        tr = df.iloc[:i]; c = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), tr.gas_chg]), tr[tg], rcond=None)[0]
        e1.append(df[tg].iloc[i] - c[0] - c[1]*df.gas_chg.iloc[i]); e0.append(df[tg].iloc[i])
    e0, e1 = np.array(e0), np.array(e1)
    print(f"  {tg:15s} OOS 2018-2025 n {len(e0)} rmse no-change {np.sqrt((e0**2).mean()):.3f} pump {np.sqrt((e1**2).mean()):.3f} R2 {1-(e1**2).sum()/(e0**2).sum():+.3f}")
sce.to_csv("/tmp/sce_monthly.csv")
