import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import noise_filter as nf
d = pd.read_csv("/tmp/sce/sce_micro.csv").drop_duplicates(["date", "userid"])
d["month"] = pd.PeriodIndex(pd.to_datetime(d.date.astype(int).astype(str), format="%Y%m"), freq="M")
pump = pd.read_csv("Output/NoiseFilter/pump.csv", index_col=0); pump.index = pd.PeriodIndex(pump.index, freq="M"); pump = pump["gas_chg"]
def wmed(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w); return x[np.searchsorted(c, 0.5 * c[-1])]
PER = {"2016-2019": ("2016-01", "2019-12"), "2020-2025": ("2020-01", "2025-12"), "2016-2025": ("2016-01", "2025-12")}
for var, name in (("Q9_mean", "sce_1yr"), ("Q9c_mean", "sce_3yr")):
    b = pd.read_csv(f"/tmp/sce/noise_{name}.csv", index_col=0); b.index = pd.PeriodIndex(b.index, freq="M")
    y = b.value; r = nf.trailing_variance(b.se).bfill(); nc = y.shift(1)
    f = nf.recursive_filter(y, pump, r, "pump_jump", "2016-01")
    row = []
    for per, (lo, hi) in PER.items():
        m = pd.concat([y, f.forecast, nc], axis=1, keys=["y", "p", "n"])[lo:hi].dropna(); row.append(1 - ((m.y-m.p)**2).sum()/((m.y-m.n)**2).sum())
    print(name, "pump_jump forecast gain", " ".join(f"{per} {v:+.2f}" for per, v in zip(PER, row)), "| mean gain %.2f" % f.gain["2016":].mean())
def split(var, seed):
    v = d.dropna(subset=[var, "weight"])[["month", "userid", "weight", var]]
    rng = np.random.default_rng(seed); users = v.userid.unique(); inA = set(users[rng.random(len(users)) < 0.5])
    a, bb = v[v.userid.isin(inA)], v[~v.userid.isin(inA)]
    med = lambda df: df.groupby("month").apply(lambda g: wmed(g[var].to_numpy(), g.weight.to_numpy()))
    ya, yb = med(a), med(bb)
    rng2 = np.random.default_rng(seed + 1); se = {}
    for m, g in a.groupby("month"):
        x, w = g[var].to_numpy(), g.weight.to_numpy()
        se[m] = np.std([wmed(x[j], w[j]) for j in (rng2.integers(0, len(x), len(x)) for _ in range(100))], ddof=1)
    se = pd.Series(se); r = nf.trailing_variance(se).reindex(ya.index).bfill()
    f = nf.recursive_filter(ya, pump, r, "pump_jump", first_forecast="2016-01", refit_every=6)
    rows = []
    for k, (lo, hi) in PER.items():
        m = pd.concat([ya, yb, f.filtered], axis=1, keys=["a", "b", "f"])[lo:hi].dropna()
        rows.append({"var": var, "seed": seed, "period": k, "mse_raw": ((m.a-m.b)**2).mean(), "mse_filtered": ((m.f-m.b)**2).mean()})
    return rows
res = Parallel(n_jobs=4)(delayed(split)(v, s) for v in ("Q9_mean", "Q9c_mean") for s in range(12))
s = pd.DataFrame([r for rows in res for r in rows]); g = s.groupby(["var", "period"], sort=False).mean(numeric_only=True)
g["cut_in_error"] = 1 - (g.mse_filtered - g.mse_raw/2) / (g.mse_raw/2); print(g.round(4).to_string())
