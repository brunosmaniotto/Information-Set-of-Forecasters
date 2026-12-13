"""Exact timing: every nowcast uses what was known the day before that month's preliminary release,
and the sampling variance comes from individual answers at least two months old."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from Code.Recursive_Evaluation import noise_filter as nf, preliminary as pre, survey_date as sd
from Code.Recursive_Evaluation.stats import diebold_mariano
raw = "Input/Data/raw"
rel = pd.read_csv(f"{raw}/surveys/michigan/michigan_preliminary_release_days.csv", index_col=0)["day"]
rel.index = pd.PeriodIndex(rel.index, freq="M")
final = sd.load_michigan_monthly(raw); final.index = pd.PeriodIndex(final.index, freq="M")
months = final.index[final.index >= pd.Period("1992-01", freq="M")]
day = rel.reindex(months).fillna(13.0)
pump = {}
for m in months:
    first = m.to_timestamp(); prev_first = (m - 1).to_timestamp(); prev_last = first - pd.Timedelta(days=1)
    asof = first + pd.Timedelta(days=int(day[m]) - 2)                      # the day before the release
    pump[m] = sd.daily_block(raw, prev_last, asof, prev_first - pd.Timedelta(days=1), prev_last, include_now=True)["gas_chg"]
pump = pd.Series(pump); pump.to_frame("gas_chg").to_csv("Output/NoiseFilter/pump_before_release.csv")
prelim = pre.load_preliminary(raw)
PER = {"2002-2024": ("2002-01", "2024-12"), "2002-2019": ("2002-01", "2019-12"), "2020-2024": ("2020-01", "2024-12"), "2025-2026": ("2025-01", "2026-12"), "2002-2026": ("2002-01", "2026-12")}
rows = []
for name, col in (("michigan_1yr", "prelim_1yr"), ("michigan_5yr", "prelim_5yr")):
    y = final[name].dropna()["1992-01":]
    boot = pd.read_csv(f"Output/NoiseFilter/bootstrap_{name}_median.csv", index_col=0); boot.index = pd.PeriodIndex(boot.index, freq="M")
    r = (boot["se"] ** 2).shift(2).rolling(12, min_periods=3).mean().reindex(y.index).ffill()
    filt = {"moving variance": nf.ucsv_filter(y, pump, r), "fixed variance": nf.recursive_filter(y, pump, r, "pump", refit_every=3)}
    prev = y.shift(1)
    for k, f in filt.items():
        d = pd.DataFrame({"final": y, "prev": prev, "prelim": prelim[col], "r": r, "now": f["forecast"].astype(float), "K": f["gain"].astype(float)}).dropna()
        d = d[(d.K > 0) & (d.K < 1)]
        d["comb"], _ = pre.combine(d.prelim, d.now, d.K, d.r, 0.6)
        for per, (a, b) in PER.items():
            g = d[a:b]
            if len(g) < 20: continue
            mse = lambda t, c: float(((g[t] - g[c]) ** 2).mean())
            rows.append(dict(series=name, filter=k, period=per, n=len(g),
                             before_prelim_target_prelim=1 - mse("prelim", "now") / mse("prelim", "prev"),
                             p1=diebold_mariano(g.prelim.to_numpy(), g.now.to_numpy(), g.prev.to_numpy())["p_value"],
                             before_prelim_target_final=1 - mse("final", "now") / mse("final", "prev"),
                             after_prelim_vs_prelim=1 - mse("final", "comb") / mse("final", "prelim"),
                             p2=diebold_mariano(g.final.to_numpy(), g.comb.to_numpy(), g.prelim.to_numpy())["p_value"]))
res = pd.DataFrame(rows); res.to_csv("/tmp/scratch/exact_timing.csv", index=False)
pd.set_option("display.width", 250); print(res.round(3).to_string(index=False))
print("release day used: median %.0f, min %.0f, max %.0f; missing filled with 13: %d" % (day.median(), day.min(), day.max(), rel.reindex(months).isna().sum()))
