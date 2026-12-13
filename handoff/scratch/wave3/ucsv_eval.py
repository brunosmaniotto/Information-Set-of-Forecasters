import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from Code.Recursive_Evaluation import noise_filter as nf
from Code.Recursive_Evaluation.run_noise_filter_groups import load_groups
from Code.Recursive_Evaluation.stats import diebold_mariano
x = load_groups("Input/Data/raw/surveys/michigan/michigan_subgroups_2026-12-13.csv")["1992-01":]
pump = pd.read_csv("Output/NoiseFilter/pump_to_2026.csv", index_col=0); pump.index = pd.PeriodIndex(pump.index, freq="M"); pump = pump["gas_chg"]
PER = {"2002-24": ("2002-01", "2024-12"), "02-07": ("2002-01", "2007-12"), "08-14": ("2008-01", "2014-12"), "15-19": ("2015-01", "2019-12"), "20-24": ("2020-01", "2024-12"), "2025": ("2025-01", "2025-12"), "2026": ("2026-01", "2026-12")}
for name, var in (("michigan_1yr", "px1"), ("michigan_5yr", "px5")):
    boot = pd.read_csv(f"Output/NoiseFilter/bootstrap_{name}_median.csv", index_col=0); boot.index = pd.PeriodIndex(boot.index, freq="M")
    y = x[f"{var}_med_all"]; r = nf.trailing_variance(boot["se"]).reindex(y.index).ffill(); nc = y.shift(1)
    fc = {"own past": nf.own_past_rule(y), "pump rule": nf.pump_rule(y, pump)}
    for v in ("level", "pump"):
        for seed in (0, 1):
            t = time.time(); f = nf.ucsv_filter(y, pump if v == "pump" else None, r, seed=seed); fc[f"moving variance, {v}, seed {seed}"] = f.forecast
        f.insert(0, "published", y); f.to_csv(f"Output/NoiseFilter/ucsv_{name}_{v}.csv")
        print(name, v, "%.1fs" % (time.time() - t), "gain by period:", {k: round(f.gain[a:b].mean(), 2) for k, (a, b) in PER.items()}, "| filtered var 2002-24 %.4f vs sampling %.4f" % ((f.filtered_sd["2002":"2024"]**2).mean(), r["2002":"2024"].mean()))
    for v in ("pump", "pump_jump"):
        old = pd.read_csv(f"Output/NoiseFilter/filter_{name}_median_{v}.csv", index_col=0); old.index = pd.PeriodIndex(old.index, freq="M"); fc[f"fixed variance, {v} (to 2025)"] = old.forecast
    for k, p in fc.items():
        row = []
        for per, (lo, hi) in PER.items():
            m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "n"])[lo:hi].dropna()
            row.append(1 - ((m.y-m.p)**2).sum()/((m.y-m.n)**2).sum() if len(m) > 5 else np.nan)
        m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "n"])["2002-01":"2024-12"].dropna()
        m2 = pd.concat([y, p, nc], axis=1, keys=["y", "p", "n"])["2002-01":"2026-10"].dropna()
        print(f"   {k:34s}", " ".join(f"{per} {v:+.2f}" for per, v in zip(PER, row)), "| DM p %.3f | 2002-2026: %+.2f" % (diebold_mariano(m.y.to_numpy(), m.p.to_numpy(), m.n.to_numpy())["p_value"], 1 - ((m2.y-m2.p)**2).sum()/((m2.y-m2.n)**2).sum()))
