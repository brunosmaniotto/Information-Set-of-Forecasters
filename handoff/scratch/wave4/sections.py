"""Exploratory: are the thesis sections on disagreement and the term structure fixable?
Targets rebuilt with the corrected data, dated to the survey (Michigan: day before the preliminary
release; SPF: deadline), recursive forecasts against no-change, 2002-2024. Scratch, not in the repo."""
import json, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import survey_date as sd, noise_filter as nf, stats
from Code.Recursive_Evaluation.engine import N_TRIALS, recursive_predict, tune

DATA, RAW, OUT = "Input/Data", "Input/Data/raw", Path("/tmp/sections")
SMALL = ["ols", "ridge", "elastic_net", "random_forest", "lightgbm"]


def wsd(x, w):
    keep = (x >= -5) & (x <= 25)
    m = np.average(x[keep], weights=w[keep])
    return float(np.sqrt(np.average((x[keep] - m) ** 2, weights=w[keep])))


def wiqr(x, w):
    return nf.weighted_quantile(x, w, 0.75) - nf.weighted_quantile(x, w, 0.25)


def michigan_series():
    micro = nf.load_michigan_micro(RAW)
    jobs = [(h, var, st) for h, var in (("1yr", "PX1"), ("5yr", "PX5")) for st in ("iqr", "sd")]
    def one(h, var, st):
        f = OUT / f"boot_{h}_{st}.csv"
        if f.exists():
            b = pd.read_csv(f, index_col=0); b.index = pd.PeriodIndex(b.index, freq="M"); return (h, st), b
        nf.STATISTICS["iqr"], nf.STATISTICS["sd"] = wiqr, wsd      # set here: the workers import the module afresh
        b = nf.bootstrap_monthly(nf.valid_answers(micro, var), st, draws=200); b.to_csv(f); return (h, st), b
    return dict(Parallel(n_jobs=4)(delayed(one)(*j) for j in jobs))


def spf_series():
    x = pd.read_excel(f"{RAW}/surveys/spf/Individual_CPI.xlsx", engine="calamine")
    x10 = pd.read_excel(f"{RAW}/surveys/spf/Individual_CPI10.xlsx", engine="calamine")
    for d in (x, x10):
        for c in d.columns: d[c] = pd.to_numeric(d[c], errors="coerce")
        d["q"] = pd.PeriodIndex.from_fields(year=d.YEAR.astype(int), quarter=d.QUARTER.astype(int), freq="Q")
    x["one"] = 100 * (((1 + x.CPI3 / 100) * (1 + x.CPI4 / 100) * (1 + x.CPI5 / 100) * (1 + x.CPI6 / 100)) ** 0.25 - 1)
    out = {}
    for name, d, col in (("1yr", x, "one"), ("10yr", x10, "CPI10")):
        g = d.dropna(subset=[col]).groupby("q")[col]
        out[name] = pd.DataFrame({"iqr": g.quantile(0.75) - g.quantile(0.25), "sd": g.std(), "n": g.count()})
    return out


def run(name, y, features, freq, sets):
    """Recursive forecasts of one target; returns rows of scores."""
    start = pd.Period("2002-01", freq="M") if freq == "M" else pd.Period("2002Q1", freq="Q")
    step = 3 if freq == "M" else 4
    preds = {}
    def data_for(key):
        kw = {"columns": ["gas_chg"]} if key == "pump" else ({} if key == "all" else {"categories": [key]})
        return sd._target_data(name, name, y, features, start, kw.get("categories"), kw.get("columns"))
    base = data_for("all")
    idx = base.quarters[base.eval_start:]
    actual = base.y[base.eval_start:]
    for b in ("no_change", "ar_direct"):
        preds[("own", b)] = recursive_predict(base, "own", b, refit_every=1)
    for key in sets:
        d = data_for(key)
        models = ["ols"] if key == "pump" else SMALL
        ps = []
        for m in models:
            params = {} if m == "ols" else tune(d, "macro_own", m, n_trials=N_TRIALS[m], cv_step=2 * step if freq == "M" else step, seed=42)
            ps.append(recursive_predict(d, "macro_own", m, params, refit_every=step, seed=42))
        preds[(key, "median")] = np.median(ps, axis=0)
    pd.DataFrame({f"{a}|{b}": v for (a, b), v in preds.items()}, index=idx.astype(str)).assign(actual=actual).to_csv(OUT / f"forecasts_{name}.csv")
    rows = []
    years = idx.year
    for per, (a, z) in {"2002-2024": (2002, 2024), "2002-2019": (2002, 2019), "2020-2024": (2020, 2024), "2002-2026": (2002, 2026)}.items():
        m = (years >= a) & (years <= z)
        if m.sum() < 12 or (per == "2002-2026" and years.max() < 2025):
            continue
        nc, ar = preds[("own", "no_change")][m], preds[("own", "ar_direct")][m]
        for (key, model), p in preds.items():
            if model == "no_change":
                continue
            rows.append({"target": name, "period": per, "n": int(m.sum()), "information": key if key != "own" else "own past",
                         "gain": stats.oos_r2(actual[m], p[m], nc), "p": stats.diebold_mariano(actual[m], p[m], nc)["p_value"],
                         "gain_vs_own_past": np.nan if key == "own" else stats.oos_r2(actual[m], p[m], ar),
                         "p_vs_own_past": np.nan if key == "own" else stats.diebold_mariano(actual[m], p[m], ar)["p_value"],
                         "rmse_no_change": stats.rmse(actual[m], nc)})
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    boot = michigan_series()
    spf = spf_series()
    mich = sd.load_michigan_monthly(RAW)
    lev = sd.load_spf_levels(RAW)
    mf24 = sd.michigan_features(DATA, sd.BEFORE_RELEASE, "1992-01", "2024-12")
    slope_m = (mich["michigan_1yr"] - mich["michigan_5yr"]).dropna()["1992-01":]
    mf26 = sd.michigan_features(DATA, sd.BEFORE_RELEASE, "1992-01", str(slope_m.index[-1]))
    sf = sd.spf_features(DATA)
    mid = pd.Series({q: mich["michigan_1yr"].get(pd.Period(f"{q.year}-{3 * q.quarter - 1:02d}", freq="M"), np.nan) for q in lev.index})
    targets = [
        ("michigan_iqr_1yr", boot[("1yr", "iqr")]["value"], mf24, "M", ["pump", "energy", "all"]),
        ("michigan_iqr_5yr", boot[("5yr", "iqr")]["value"], mf24, "M", ["pump", "energy", "all"]),
        ("michigan_sd_1yr", boot[("1yr", "sd")]["value"], mf24, "M", ["pump", "energy", "all"]),
        ("michigan_sd_5yr", boot[("5yr", "sd")]["value"], mf24, "M", ["pump", "energy", "all"]),
        ("michigan_slope_1yr_minus_5yr", slope_m, mf26, "M", ["pump", "energy", "all"]),
        ("spf_iqr_1yr", spf["1yr"]["iqr"], sf, "Q", ["energy", "consumer_prices", "all"]),
        ("spf_iqr_10yr", spf["10yr"]["iqr"], sf, "Q", ["energy", "consumer_prices", "all"]),
        ("spf_slope_1yr_minus_10yr", (lev["spf_1yr"] - lev["spf_10yr"]).dropna(), sf, "Q", ["energy", "consumer_prices", "all"]),
        ("michigan_minus_spf_1yr", (mid - lev["spf_1yr"]).dropna(), sf, "Q", ["energy", "consumer_prices", "other_survey", "all"]),
    ]
    res = Parallel(n_jobs=4, verbose=5)(delayed(run)(*t) for t in targets)
    table = pd.DataFrame([r for rows in res for r in rows])
    table.to_csv(OUT / "scores.csv", index=False)
    print(table[table.period == "2002-2024"].round(3).to_string())

    # sampling error of household disagreement, and the filter
    pump = mf24["gas_chg"]
    rows = []
    for (h, st), b in boot.items():
        y = b["value"]; r = nf.trailing_variance(b["se"]).reindex(y.index).ffill()
        d = y.diff()["2002-01":"2024-12"]
        row = {"series": f"michigan_{st}_{h}", "mean": y["2002-01":"2024-12"].mean(), "sd_change": d.std(), "se": np.sqrt((b["se"]["2002-01":"2024-12"] ** 2).mean()),
               "noise_share_of_change": (r + r.shift(1))["2002-01":"2024-12"].mean() / (d ** 2).mean()}
        fc = {"own past": nf.own_past_rule(y), "fixed, level": nf.recursive_filter(y, None, r, "level")["forecast"],
              "moving, level": nf.ucsv_filter(y, None, r)["forecast"], "moving, pump": nf.ucsv_filter(y, pump, r)["forecast"]}
        nc = y.shift(1)
        for k, p in fc.items():
            m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "nc"])["2002-01":"2024-12"].dropna()
            row[f"gain {k}"] = 1 - ((m.y - m.p) ** 2).sum() / ((m.y - m.nc) ** 2).sum()
            row[f"p {k}"] = stats.diebold_mariano(m.y.to_numpy(), m.p.to_numpy(), m.nc.to_numpy())["p_value"]
        rows.append(row)
    noise = pd.DataFrame(rows); noise.to_csv(OUT / "disagreement_noise.csv", index=False)
    print(noise.round(3).T.to_string())
