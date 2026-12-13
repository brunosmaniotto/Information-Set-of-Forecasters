"""SPF individual panel: replicate the median, sampling and composition noise of its quarterly change."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from Code.Recursive_Evaluation.survey_date import load_spf_levels
raw = "Input/Data/raw"
x = pd.read_excel(f"{raw}/surveys/spf/Individual_CPI.xlsx", engine="calamine")
x10 = pd.read_excel(f"{raw}/surveys/spf/Individual_CPI10.xlsx", engine="calamine")
for c in x.columns: x[c] = pd.to_numeric(x[c], errors="coerce")
for c in x10.columns: x10[c] = pd.to_numeric(x10[c], errors="coerce")
x["q"] = pd.PeriodIndex.from_fields(year=x.YEAR.astype(int), quarter=x.QUARTER.astype(int), freq="Q")
x10["q"] = pd.PeriodIndex.from_fields(year=x10.YEAR.astype(int), quarter=x10.QUARTER.astype(int), freq="Q")
x["one"] = 100*(((1+x.CPI3/100)*(1+x.CPI4/100)*(1+x.CPI5/100)*(1+x.CPI6/100))**0.25-1)
ind = {"spf_1yr": x[["q","ID","one"]].rename(columns={"one":"v"}).dropna(), "spf_10yr": x10[["q","ID","CPI10"]].rename(columns={"CPI10":"v"}).dropna()}
pub = load_spf_levels(raw)
rng = np.random.default_rng(0)
PER = {"1992-2001":("1992Q1","2001Q4"),"2002-2014":("2002Q1","2014Q4"),"2015-2019":("2015Q1","2019Q4"),"2020-2025":("2020Q1","2025Q4"),"2002-2025":("2002Q1","2025Q4")}
out = {}
for name, d in ind.items():
    d = d[d.q >= "1991Q4"]
    wide = d.pivot_table(index="q", columns="ID", values="v")
    med = wide.median(axis=1); n = wide.notna().sum(axis=1)
    p = pub[name].reindex(med.index)
    print(f"\n{name}: forecasters per quarter mean {n['2002Q1':].mean():.1f}; replicated median vs published: corr {med.corr(p):.4f}, mean abs diff {(med-p).abs().mean():.4f}")
    rows = []
    qs = wide.index
    for i in range(1, len(qs)):
        a, b = wide.iloc[i-1], wide.iloc[i]
        both = a.notna() & b.notna()
        ch_all = b.median() - a.median()
        ch_stay = b[both].median() - a[both].median()
        # bootstrap of the level (iid) and of the change (resample forecasters, keeping each one's pair)
        ids = np.where(a.notna() | b.notna())[0]; av, bv = a.to_numpy(), b.to_numpy()
        lev, chg = [], []
        for _ in range(500):
            j = rng.choice(ids, len(ids))
            lev.append(np.nanmedian(bv[j])); chg.append(np.nanmedian(bv[j]) - np.nanmedian(av[j]))
        rows.append((qs[i], b.notna().sum(), both.sum(), ch_all, ch_stay, np.nanstd(lev), np.nanstd(chg), (b[both]-a[both]).median(), b.std()))
    r = pd.DataFrame(rows, columns=["q","n","stayers","change","change_stayers","se_level","se_change","median_revision","dispersion"]).set_index("q")
    out[name] = r
    for k,(lo,hi) in PER.items():
        m = r[lo:hi]
        if len(m) < 8: continue
        v = (m.change**2).mean()
        print(f"  {k}: n {m.n.mean():.0f} stayers {m.stayers.mean():.0f} | sd change {np.sqrt(v):.3f} | se level {np.sqrt((m.se_level**2).mean()):.3f} | noise share of change: bootstrap pairs {((m.se_change**2).mean())/v:.2f}, independent samples {2*(m.se_level**2).mean()/v:.2f} | composition (all minus stayers) share {((m.change-m.change_stayers)**2).mean()/v:.2f} | corr(change, stayers change) {m.change.corr(m.change_stayers):.2f} | autocorr of change {m.change.autocorr():+.2f}")
pd.concat(out, axis=1).to_csv("/tmp/spf_panel_noise.csv")
