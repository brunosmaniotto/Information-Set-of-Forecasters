"""Before the preliminary reading is out (information of day 7): forecast the preliminary."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from Code.Recursive_Evaluation import noise_filter as nf, preliminary as pre, survey_date as sd
from Code.Recursive_Evaluation.stats import diebold_mariano
raw = "Input/Data/raw"
p7 = Path("Output/NoiseFilter/pump_day7_to_2026.csv")
if p7.exists():
    pump = pd.read_csv(p7, index_col=0)["gas_chg"]; pump.index = pd.PeriodIndex(pump.index, freq="M")
else:
    pump = sd.michigan_features("Input/Data", cutoff_day=7, sample_end="2026-11")["gas_chg"]; pump.to_frame().to_csv(p7)
prelim = pre.load_preliminary(raw)
final = sd.load_michigan_monthly(raw); final.index = pd.PeriodIndex(final.index, freq="M")
PER = {"2002-2024": ("2002-01", "2024-12"), "2002-2007": ("2002-01", "2007-12"), "2008-2014": ("2008-01", "2014-12"), "2015-2019": ("2015-01", "2019-12"),
       "2020-2024": ("2020-01", "2024-12"), "2025-2026": ("2025-01", "2026-12")}
rows = []
for name, col in (("michigan_1yr", "prelim_1yr"), ("michigan_5yr", "prelim_5yr")):
    y = final[name].dropna()["1992-01":]
    boot = pd.read_csv(f"Output/NoiseFilter/bootstrap_{name}_median.csv", index_col=0); boot.index = pd.PeriodIndex(boot.index, freq="M")
    r = nf.trailing_variance(boot["se"]).reindex(y.index).ffill()
    fc = {"own past": nf.own_past_rule(y), "pump rule, day 7": nf.pump_rule(y, pump),
          "moving variance, pump day 7": nf.ucsv_filter(y, pump, r)["forecast"], "moving variance, no pump": nf.ucsv_filter(y, None, r)["forecast"],
          "fixed variance, pump day 7": nf.recursive_filter(y, pump, r, "pump", refit_every=3)["forecast"].astype(float)}
    for k, f in fc.items():
        for target, t in (("preliminary", prelim[col]), ("final", y)):
            for per, (a, b) in PER.items():
                m = pd.DataFrame({"t": t, "f": f, "n": y.shift(1)})[a:b].dropna()
                if len(m) < 12: continue
                rows.append(dict(series=name, target=target, forecast=k, period=per, n=len(m), gain=1 - ((m.t - m.f) ** 2).sum() / ((m.t - m.n) ** 2).sum(),
                                 p=diebold_mariano(m.t.to_numpy(), m.f.to_numpy(), m.n.to_numpy())["p_value"]))
res = pd.DataFrame(rows); res.to_csv("/tmp/scratch/before_prelim.csv", index=False)
pd.set_option("display.width", 250)
w = res.pivot_table(index=["series", "target", "forecast"], columns="period", values="gain", sort=False).round(2)
pv = res[res.period == "2002-2024"].set_index(["series", "target", "forecast"]).p.round(3)
w["p 2002-24"] = pv
print(w.to_string())
