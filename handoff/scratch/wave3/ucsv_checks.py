import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import noise_filter as nf
from Code.Recursive_Evaluation.run_noise_filter_groups import load_groups, shares, PARTITIONS
NP = 20000
pump = pd.read_csv("Output/NoiseFilter/pump_to_2026.csv", index_col=0); pump.index = pd.PeriodIndex(pump.index, freq="M"); pump = pump["gas_chg"]
PER = {"2002-2007": ("2002-01", "2007-12"), "2008-2014": ("2008-01", "2014-12"), "2015-2019": ("2015-01", "2019-12"), "2020-2024": ("2020-01", "2024-12"), "2002-2024": ("2002-01", "2024-12")}

# 1. split-sample check, Michigan
micro = nf.load_michigan_micro("Input/Data/raw")
def one(name, var, seed):
    a, b = nf.split_halves(nf.valid_answers(micro, var), seed)
    ba = nf.bootstrap_monthly(a, "median", draws=200, seed=seed); yb = nf.bootstrap_monthly(b, "median", draws=2, seed=seed)["value"]
    ya, ra = ba["value"], nf.trailing_variance(ba["se"])
    rows = []
    for v in ("level", "pump"):
        f = nf.ucsv_filter(ya, pump if v == "pump" else None, ra, n_particles=NP, seed=seed)
        for per, (lo, hi) in PER.items():
            m = pd.concat([ya, yb, f.filtered, f.forecast, f.filtered_sd], axis=1, keys=["a", "b", "f", "p", "sd"])[lo:hi].dropna()
            rows.append({"series": name, "variant": v, "period": per, "seed": seed, "mse_raw": ((m.a-m.b)**2).mean(), "mse_filtered": ((m.f-m.b)**2).mean(), "mse_forecast": ((m.p-m.b)**2).mean(), "filter_variance": (m.sd**2).mean()})
    return rows
res = Parallel(n_jobs=3)(delayed(one)(n, v, s) for n, v in (("michigan_1yr", "PX1"), ("michigan_5yr", "PX5")) for s in range(20))
s = pd.DataFrame([r for rows in res for r in rows]); s.to_csv("Output/NoiseFilter/split_sample_ucsv.csv", index=False)
g = s.groupby(["series", "variant", "period"], sort=False).mean(numeric_only=True)
g["cut_error"] = 1 - (g.mse_filtered - g.mse_raw/2)/(g.mse_raw/2); g["cut_error_forecast"] = 1 - (g.mse_forecast - g.mse_raw/2)/(g.mse_raw/2); g["error_from_split"] = g.mse_filtered - g.mse_raw/2
pd.set_option("display.width", 200); print("SPLIT SAMPLE, moving variance"); print(g[["cut_error", "cut_error_forecast", "filter_variance", "error_from_split"]].round(4).to_string())
w = s[s.period == "2002-2024"]; print((w.mse_filtered < w.mse_raw).groupby([w.series, w.variant]).mean().to_string())

# 2. groups
x = load_groups("Input/Data/raw/surveys/michigan/michigan_subgroups_2026-12-13.csv")["1992-01":]
P2 = dict(PER); P2.update({"2025": ("2025-01", "2025-12"), "2026": ("2026-01", "2026-12"), "2002-2026": ("2002-01", "2026-12")})
rows = []
for name, var in (("michigan_1yr", "px1"), ("michigan_5yr", "px5")):
    boot = pd.read_csv(f"Output/NoiseFilter/bootstrap_{name}_median.csv", index_col=0); boot.index = pd.PeriodIndex(boot.index, freq="M")
    r_all = nf.trailing_variance(boot["se"]).reindex(x.index).ffill(); sh = shares(x, var)
    for group in ["all"] + [g_ for gs in PARTITIONS.values() for g_ in gs]:
        y = x[f"{var}_med_{group}"]
        r = r_all if group == "all" else r_all * ((x[f"{var}_r50_{group}"] / x[f"{var}_r50_all"])**2).shift(1).rolling(12, min_periods=3).mean() / sh[group]
        nc = y.shift(1)
        fc = {"own past": nf.own_past_rule(y), "pump rule": nf.pump_rule(y, pump), "moving variance, level": nf.ucsv_filter(y, None, r, n_particles=NP).forecast, "moving variance, pump": nf.ucsv_filter(y, pump, r, n_particles=NP).forecast}
        for k, p in fc.items():
            row = {"series": name, "group": group, "forecast": k, "share": sh.get(group, 1.0), "noise_share": (r + r.shift(1))["2002-01":"2024-12"].mean() / (y.diff()["2002-01":"2024-12"]**2).mean()}
            for per, (lo, hi) in P2.items():
                m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "n"])[lo:hi].dropna(); row[per] = 1 - ((m.y-m.p)**2).sum()/((m.y-m.n)**2).sum()
            rows.append(row)
t = pd.DataFrame(rows); t.to_csv("Output/NoiseFilter/groups_ucsv.csv", index=False)
print("GROUPS, moving variance")
for name in ("michigan_1yr", "michigan_5yr"):
    d = t[t.series == name]; p = d.pivot(index="group", columns="forecast", values="2002-2024"); p["noise share"] = d.groupby("group").noise_share.first(); p["share"] = d.groupby("group").share.first()
    print(name); print(p.round(2).sort_values("noise share").to_string())
    gg = d[d.group != "all"]
    for f in fc:
        q = gg[gg.forecast == f]
        print(f"  {f}: median gain 2002-2024 {q['2002-2024'].median():+.2f}, positive in {(q['2002-2024']>0).sum()}/15; by period medians", {k: round(q[k].median(), 2) for k in ("2002-2007", "2008-2014", "2015-2019", "2020-2024", "2025", "2026")}, "positive groups 2026:", int((q['2026'] > 0).sum()), "2025:", int((q['2025'] > 0).sum()), "| corr gain-noise share %.2f" % q["2002-2024"].corr(q.noise_share))

# 3. SCE
d = pd.read_csv("/tmp/sce/sce_micro.csv").drop_duplicates(["date", "userid"])
d["month"] = pd.PeriodIndex(pd.to_datetime(d.date.astype(int).astype(str), format="%Y%m"), freq="M")
def wmed(xx, w):
    o = np.argsort(xx); xx, w = xx[o], w[o]; c = np.cumsum(w); return xx[np.searchsorted(c, 0.5 * c[-1])]
SP = {"2016-2019": ("2016-01", "2019-12"), "2020-2025": ("2020-01", "2025-12"), "2016-2025": ("2016-01", "2025-12")}
RHO = {}
print("SCE, moving variance: forecasts of the next published median, gain against no-change")
for var, name in (("Q9_mean", "sce_1yr"), ("Q9c_mean", "sce_3yr")):
    b = pd.read_csv(f"/tmp/sce/noise_{name}.csv", index_col=0); b.index = pd.PeriodIndex(b.index, freq="M")
    pre = b[:"2015-12"]; rho = 1 - (pre.se_change**2).mean() / (pre.se**2 + pre.se.shift(1)**2).mean(); RHO[var] = rho
    y = b.value; r = nf.trailing_variance(b.se).bfill(); nc = y.shift(1)
    for label, kw in (("level, independent error", dict(pump=None, rho=0.0)), ("level, persistent error", dict(pump=None, rho=rho)), ("pump, independent error", dict(pump=pump, rho=0.0)), ("pump, persistent error", dict(pump=pump, rho=rho))):
        f = nf.ucsv_filter(y, kw["pump"], r, rho=kw["rho"], n_particles=NP)
        row = []
        for per, (lo, hi) in SP.items():
            m = pd.concat([y, f.forecast, nc], axis=1, keys=["y", "p", "n"])[lo:hi].dropna(); row.append(1 - ((m.y-m.p)**2).sum()/((m.y-m.n)**2).sum())
        print(f"   {name} {label:28s}", " ".join(f"{per} {v:+.2f}" for per, v in zip(SP, row)), "| gain %.2f / %.2f" % (f.gain["2016":"2019"].mean(), f.gain["2020":"2025"].mean()))
def split(var, seed):
    v = d.dropna(subset=[var, "weight"])[["month", "userid", "weight", var]]
    rng = np.random.default_rng(seed); users = v.userid.unique(); inA = set(users[rng.random(len(users)) < 0.5])
    a, bb = v[v.userid.isin(inA)], v[~v.userid.isin(inA)]
    med = lambda df: df.groupby("month").apply(lambda g_: wmed(g_[var].to_numpy(), g_.weight.to_numpy()))
    ya, yb = med(a), med(bb)
    rng2 = np.random.default_rng(seed + 1); se = {}
    for m, g_ in a.groupby("month"):
        xx, w = g_[var].to_numpy(), g_.weight.to_numpy()
        se[m] = np.std([wmed(xx[j], w[j]) for j in (rng2.integers(0, len(xx), len(xx)) for _ in range(100))], ddof=1)
    se = pd.Series(se); r = nf.trailing_variance(se).reindex(ya.index).bfill()
    rows = []
    for label, kw in (("level, independent", dict(pump=None, rho=0.0)), ("level, persistent", dict(pump=None, rho=RHO[var])), ("pump, independent", dict(pump=pump, rho=0.0)), ("pump, persistent", dict(pump=pump, rho=RHO[var]))):
        f = nf.ucsv_filter(ya, kw["pump"], r, rho=kw["rho"], n_particles=NP, seed=seed)
        for k, (lo, hi) in SP.items():
            m = pd.concat([ya, yb, f.filtered], axis=1, keys=["a", "b", "f"])[lo:hi].dropna()
            rows.append({"var": var, "filter": label, "period": k, "seed": seed, "mse_raw": ((m.a-m.b)**2).mean(), "mse_filtered": ((m.f-m.b)**2).mean()})
    return rows
res = Parallel(n_jobs=3)(delayed(split)(v, s_) for v in ("Q9_mean", "Q9c_mean") for s_ in range(12))
s = pd.DataFrame([r for rows in res for r in rows]); s.to_csv("/tmp/sce/split_ucsv.csv", index=False)
g = s.groupby(["var", "filter", "period"], sort=False).mean(numeric_only=True); g["cut_in_error"] = 1 - (g.mse_filtered - g.mse_raw/2)/(g.mse_raw/2)
print(g["cut_in_error"].unstack("period").round(3).to_string())
