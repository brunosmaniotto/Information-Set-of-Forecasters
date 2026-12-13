"""Exploratory: the rationality gap rebuilt in real time. Benchmarks known on the survey date:
B0 = inflation of the last twelve months in the vintage of that date (no-change in inflation);
B1 = survey minus its error as predicted by all variables (median of models), i.e. a real-time
machine-learning forecast of inflation. Scratch, not in the repo."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from Code.Recursive_Evaluation import survey_date as sd, stats

DATA, RAW = "Input/Data", "Input/Data/raw"
real_m, real_q = sd.realized_inflation(RAW)
f = pd.read_csv("Output/SurveyDate_errors_v3/forecasts.csv")
f = f[(f.feature_set == "all") & (f.model == "median_of_models")]
mich = sd.load_michigan_monthly(RAW)["michigan_1yr"]; spf = sd.load_spf_levels(RAW)["spf_1yr"]
mf = sd.michigan_features(DATA, 21, "1992-01", "2026-10"); sf = sd.spf_features(DATA)


def rule(dy, x, first, min_n=40):
    """Recursive least squares of next change on today's gap; forecast of the change."""
    out = pd.Series(np.nan, index=dy.index)
    for i, t in enumerate(dy.index):
        if t < first: continue
        a = pd.concat([dy.iloc[:i], x.shift(1).iloc[:i]], axis=1).dropna()
        if len(a) < min_n or not np.isfinite(x.shift(1).iloc[i]): continue
        X = np.column_stack([np.ones(len(a)), a.iloc[:, 1]]); b = np.linalg.lstsq(X, a.iloc[:, 0], rcond=None)[0]
        out.iloc[i] = b[0] + b[1] * x.shift(1).iloc[i]
    return out


rows = []
for name, s, real, feats, tgt, freq, lo, hi in (("Michigan 1yr", mich, real_m, mf, "michigan_1yr_error", "M", "2002-01", "2024-12"),
                                               ("SPF 1yr", spf, real_q, sf, "spf_1yr_error", "Q", "2002Q1", "2024Q4")):
    g = f[f.target == tgt].copy(); g.index = pd.PeriodIndex(g.period, freq=freq)
    b0 = feats["cpi_yoy"]; b1 = (s.reindex(g.index) - g.forecast)
    d = pd.DataFrame({"s": s, "pi": real.reindex(s.index), "b0": b0.reindex(s.index), "b1": b1.reindex(s.index)})
    e = d[lo:hi].dropna(subset=["s", "pi", "b0", "b1"])
    r = {"survey": name, "n": len(e), "rmse survey": stats.rmse(e.pi.values, e.s.values), "bias survey": (e.s - e.pi).mean()}
    for b, lab in (("b0", "past-year inflation"), ("b1", "machine learning")):
        r[f"rmse {lab}"] = stats.rmse(e.pi.values, e[b].values)
        r[f"rmse half-half with {lab}"] = stats.rmse(e.pi.values, (0.5 * e.s + 0.5 * e[b]).values)
        gap = d.s - d[b]
        r[f"gap {lab}: mean"] = gap[lo:hi].mean(); r[f"gap {lab}: sd"] = gap[lo:hi].std()
        r[f"gap {lab}: autocorr"] = gap[lo:hi].autocorr()
        r[f"gap {lab}: corr with survey error"] = gap[lo:hi].corr((d.s - d.pi)[lo:hi])
        # does the survey move toward the benchmark? next change of the survey on today's gap, recursive
        dy = d.s.diff()
        first = pd.Period(lo, freq=freq) if b == "b0" else pd.Period("2008-01" if freq == "M" else "2012Q1", freq=freq)
        p = rule(dy, gap, first, 40 if freq == "M" else 30)
        m = pd.concat([dy, p], axis=1, keys=["dy", "p"])[str(first):hi].dropna()
        r[f"gap {lab}: gain for next survey change"] = 1 - ((m.dy - m.p) ** 2).sum() / (m.dy ** 2).sum()
        r[f"gap {lab}: p"] = stats.diebold_mariano(m.dy.values, m.p.values, np.zeros(len(m)))["p_value"]
        r[f"gap {lab}: n"] = len(m)
        a = pd.concat([dy, gap.shift(1)], axis=1).dropna()[lo:hi]
        r[f"gap {lab}: in-sample slope"] = np.polyfit(a.iloc[:, 1], a.iloc[:, 0], 1)[0]
    rows.append(r)
t = pd.DataFrame(rows).set_index("survey").T
t.to_csv("/tmp/sections/rationality_gap.csv"); print(t.round(3).to_string())
