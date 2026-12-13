"""NY Fed SCE with persistent sampling error: forecasts of the next published median and the split-user check."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import noise_filter as nf
from Code.Recursive_Evaluation.stats import diebold_mariano

d = pd.read_csv("/tmp/sce/sce_micro.csv").drop_duplicates(["date", "userid"])
d["month"] = pd.PeriodIndex(pd.to_datetime(d.date.astype(int).astype(str), format="%Y%m"), freq="M")
pump = pd.read_csv("Output/NoiseFilter/pump.csv", index_col=0); pump.index = pd.PeriodIndex(pump.index, freq="M"); pump = pump["gas_chg"]
def wmed(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w); return x[np.searchsorted(c, 0.5 * c[-1])]
PER = {"2016-2019": ("2016-01", "2019-12"), "2020-2025": ("2020-01", "2025-12"), "2016-2025": ("2016-01", "2025-12")}
RHO = {}
print("forecasts of the next published median, gain against no-change")
for var, name in (("Q9_mean", "sce_1yr"), ("Q9c_mean", "sce_3yr")):
    b = pd.read_csv(f"/tmp/sce/noise_{name}.csv", index_col=0); b.index = pd.PeriodIndex(b.index, freq="M")
    pre = b[:"2015-12"]; rho = 1 - (pre.se_change**2).mean() / (pre.se**2 + pre.se.shift(1)**2).mean(); RHO[var] = rho
    full = 1 - (b.se_change**2).mean() / (b.se**2 + b.se.shift(1)**2).mean()
    y = b.value; r = nf.trailing_variance(b.se).bfill(); nc = y.shift(1)
    fc = {"own past": nf.own_past_rule(y, "2016-01"), "pump rule": nf.pump_rule(y, pump, "2016-01")}
    for v in ("level", "pump"):
        fc[f"filter {v}, independent error"] = nf.recursive_filter(y, pump, r, v, "2016-01").forecast
        f = nf.recursive_filter(y, pump, r, v, "2016-01", rho=rho); fc[f"filter {v}, persistent error"] = f.forecast
        fc[f"filter {v}, independent error, no drift"] = nf.recursive_filter(y, pump, r, v, "2016-01", drift=False).forecast
        fc[f"filter {v}, persistent error, no drift"] = nf.recursive_filter(y, pump, r, v, "2016-01", rho=rho, drift=False).forecast
        f.insert(0, "published", y); f.to_csv(f"/tmp/sce/filter_{name}_{v}.csv")
    print(f"{name}: correlation of sampling error between adjacent months, to 2015: {rho:.2f} (whole sample {full:.2f})")
    for k, p in fc.items():
        row = []
        for per, (lo, hi) in PER.items():
            m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "n"])[lo:hi].dropna(); row.append(1 - ((m.y-m.p)**2).sum()/((m.y-m.n)**2).sum())
        m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "n"])["2016-01":"2025-12"].dropna()
        print(f"   {k:36s}", " ".join(f"{per} {v:+.2f}" for per, v in zip(PER, row)), "| DM p %.3f" % diebold_mariano(m.y.to_numpy(), m.p.to_numpy(), m.n.to_numpy())["p_value"])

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
    rows = []
    for variant in ("level", "pump"):
        for label, rho, dr in (("independent, no drift", 0.0, False), ("persistent, no drift", RHO[var], False)):
            f = nf.recursive_filter(ya, pump, r, variant, first_forecast="2016-01", refit_every=6, rho=rho, drift=dr)
            for k, (lo, hi) in PER.items():
                m = pd.concat([ya, yb, f.filtered, se, f.filtered_sd], axis=1, keys=["a", "b", "f", "se", "fsd"])[lo:hi].dropna()
                rows.append({"var": var, "seed": seed, "variant": variant, "error": label, "period": k, "mse_raw": ((m.a-m.b)**2).mean(),
                             "mse_filtered": ((m.f-m.b)**2).mean(), "filter_variance": (m.fsd**2).mean(), "gain": f.gain[lo:hi].mean()})
    return rows
res = Parallel(n_jobs=4)(delayed(split)(v, s) for v in ("Q9_mean", "Q9c_mean") for s in range(12))
s = pd.DataFrame([r for rows in res for r in rows]); s.to_csv("/tmp/sce/split_ar_nodrift.csv", index=False)
g = s.groupby(["var", "variant", "error", "period"], sort=False).mean(numeric_only=True).drop(columns="seed")
g["cut_in_distance"] = 1 - g.mse_filtered / g.mse_raw
g["cut_in_error"] = 1 - (g.mse_filtered - g.mse_raw/2) / (g.mse_raw/2)
pd.set_option("display.width", 220); print(g.round(4).to_string())
