"""NY Fed SCE: sampling noise of the monthly medians (panel survey), and the split-user check of the filter."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import noise_filter as nf

d = pd.read_csv("/tmp/sce/sce_micro.csv").drop_duplicates(["date", "userid"])
d["month"] = pd.PeriodIndex(pd.to_datetime(d.date.astype(int).astype(str), format="%Y%m"), freq="M")
pub = pd.read_csv("/tmp/sce_monthly.csv", index_col=0); pub.index = pd.PeriodIndex(pub.index, freq="M")
pump = pd.read_csv("Output/NoiseFilter/pump.csv", index_col=0); pump.index = pd.PeriodIndex(pump.index, freq="M"); pump = pump["gas_chg"]
print("months", d.month.min(), d.month.max(), "respondents a month %.0f" % d.groupby("month").userid.count().mean(), "| published columns", list(pub.columns))

def wmed(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w)
    return x[np.searchsorted(c, 0.5 * c[-1])]

def medians(df, var):
    return df.groupby("month").apply(lambda g: wmed(g[var].to_numpy(), g.weight.to_numpy()))

def noise(var, draws=300, seed=0):
    """Bootstrap over respondents: se of the level, and se of the monthly change keeping each respondent's two answers together."""
    v = d.dropna(subset=[var, "weight"])[["month", "userid", "weight", var]]
    months = sorted(v.month.unique()); by = {m: g for m, g in v.groupby("month")}
    rng = np.random.default_rng(seed); rows = []
    for i, m in enumerate(months):
        g = by[m]; x, w = g[var].to_numpy(), g.weight.to_numpy()
        lev = [wmed(x[j], w[j]) for j in (rng.integers(0, len(x), len(x)) for _ in range(draws))]
        row = {"month": m, "n": len(x), "value": wmed(x, w), "se": np.std(lev, ddof=1)}
        if i and months[i-1] == m - 1:
            p = by[m-1]; both = pd.merge(p, g, on="userid", how="outer", suffixes=("_0", "_1"))
            x0, w0, x1, w1 = (both[c].to_numpy() for c in (var+"_0", "weight_0", var+"_1", "weight_1"))
            ch = []
            for _ in range(draws):
                j = rng.integers(0, len(both), len(both)); a, b = ~np.isnan(x0[j]), ~np.isnan(x1[j])
                ch.append(wmed(x1[j][b], w1[j][b]) - wmed(x0[j][a], w0[j][a]))
            row["se_change"] = np.std(ch, ddof=1); row["overlap"] = (both[var+"_0"].notna() & both[var+"_1"].notna()).sum() / len(g)
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")

PER = {"2013-2019": ("2013-07", "2019-12"), "2020-2024": ("2020-01", "2024-12"), "2013-2025": ("2013-07", "2025-12")}
out = {}
for var, name in (("Q9_mean", "sce_1yr"), ("Q9c_mean", "sce_3yr"), ("Q8v2part2", "sce_1yr_point")):
    b = noise(var); out[name] = b
    p = pub[name].reindex(b.index) if name in pub.columns else None
    if p is not None: print(f"{name}: replicated vs published corr {b.value.corr(p):.3f}, mean abs diff {(b.value-p).abs().mean():.3f}")
    for k, (lo, hi) in PER.items():
        m = b[lo:hi]; ch = m.value.diff()
        print(f"  {name} {k}: n {m.n.mean():.0f} overlap {m.overlap.mean():.2f} | se level {np.sqrt((m.se**2).mean()):.3f} | sd change {np.sqrt((ch**2).mean()):.3f} | noise share of change: panel bootstrap {(m.se_change**2).mean()/(ch**2).mean():.2f}; if samples were independent {((m.se**2)+(m.se.shift(1)**2)).mean()/(ch**2).mean():.2f} | autocorr of change {ch.autocorr():+.2f}")
    b.to_csv(f"/tmp/sce/noise_{name}.csv")

# split-user check: respondents assigned to half A or B for their whole tenure, so the halves share no one
def split(var, seed):
    v = d.dropna(subset=[var, "weight"])[["month", "userid", "weight", var]]
    rng = np.random.default_rng(seed); users = v.userid.unique(); inA = set(users[rng.random(len(users)) < 0.5])
    a, bb = v[v.userid.isin(inA)], v[~v.userid.isin(inA)]
    ya, yb = medians(a, var), medians(bb, var)
    # sampling variance of A's median by bootstrap (100 draws), trailing mean
    rng2 = np.random.default_rng(seed + 1); se = {}
    for m, g in a.groupby("month"):
        x, w = g[var].to_numpy(), g.weight.to_numpy()
        se[m] = np.std([wmed(x[j], w[j]) for j in (rng2.integers(0, len(x), len(x)) for _ in range(100))], ddof=1)
    se = pd.Series(se); r = nf.trailing_variance(se).reindex(ya.index).bfill()
    rows = []
    for variant in ("level", "pump"):
        f = nf.recursive_filter(ya, pump, r, variant, first_forecast="2016-01", refit_every=6)
        for k, (lo, hi) in {"2016-2019": ("2016-01", "2019-12"), "2020-2025": ("2020-01", "2025-12"), "2016-2025": ("2016-01", "2025-12")}.items():
            m = pd.concat([ya, yb, f.filtered, f.forecast, se], axis=1, keys=["a", "b", "f", "p", "se"])[lo:hi].dropna()
            rows.append({"var": var, "seed": seed, "variant": variant, "period": k, "mse_raw": ((m.a-m.b)**2).mean(), "mse_filtered": ((m.f-m.b)**2).mean(),
                         "mse_forecast": ((m.p-m.b)**2).mean(), "noise_a": (m.se**2).mean(), "gain": f.gain[lo:hi].mean(),
                         "ac1_of_a_minus_b": (m.a-m.b).autocorr()})
    return rows
res = Parallel(n_jobs=4)(delayed(split)(v, s) for v in ("Q9_mean", "Q9c_mean") for s in range(12))
s = pd.DataFrame([r for rows in res for r in rows]); s.to_csv("/tmp/sce/split.csv", index=False)
g = s.groupby(["var", "variant", "period"], sort=False).mean(numeric_only=True).drop(columns="seed")
g["cut_in_distance"] = 1 - g.mse_filtered / g.mse_raw
pd.set_option("display.width", 220); print(g.round(4).to_string())
