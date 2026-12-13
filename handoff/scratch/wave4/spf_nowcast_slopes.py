"""Exploratory: SPF term structure with the current-quarter forecast (CPI2), medians of the individual file."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/mnt/project-files/forecasters-rebuild/wave4/scripts")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import survey_date as sd
import sections as S

x = pd.read_excel(f"{S.RAW}/surveys/spf/Individual_CPI.xlsx", engine="calamine")
for c in x.columns: x[c] = pd.to_numeric(x[c], errors="coerce")
x["q"] = pd.PeriodIndex.from_fields(year=x.YEAR.astype(int), quarter=x.QUARTER.astype(int), freq="Q")
med = x.groupby("q")[["CPI2", "CPI3", "CPI4", "CPI6"]].median()["1991Q4":]
lev = sd.load_spf_levels(S.RAW); sf = sd.spf_features(S.DATA)
sets = ["energy", "consumer_prices", "all"]
targets = [("spf_nowcast", med.CPI2.dropna(), sf, "Q", sets),
           ("spf_nowcast_minus_1q", (med.CPI2 - med.CPI3).dropna(), sf, "Q", sets),
           ("spf_nowcast_minus_1yr", (med.CPI2 - lev["spf_1yr"]).dropna(), sf, "Q", sets),
           ("spf_nowcast_minus_10yr", (med.CPI2 - lev["spf_10yr"]).dropna(), sf, "Q", sets),
           ("spf_1q_minus_10yr", (med.CPI3 - lev["spf_10yr"]).dropna(), sf, "Q", sets),
           ("spf_4q_ahead_minus_10yr", (med.CPI6 - lev["spf_10yr"]).dropna(), sf, "Q", sets)]
res = Parallel(n_jobs=4)(delayed(S.run)(*t) for t in targets)
t = pd.DataFrame([r for rows in res for r in rows]); t.to_csv("/tmp/sections/scores_spf_slopes.csv", index=False)
pd.set_option("display.width", 250)
print(t[t.period.isin(["2002-2024", "2002-2019"])].round(3).to_string(index=False))
