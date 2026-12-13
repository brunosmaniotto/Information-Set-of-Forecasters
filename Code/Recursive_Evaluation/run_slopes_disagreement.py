"""Horizons and people: the term structure of each survey, disagreement within
each survey, and the gap between the two surveys, forecast at the survey date.

    python -m Code.Recursive_Evaluation.run_slopes_disagreement --jobs 4

Each target is forecast recursively against the no-change forecast with the
information of its date: the day before the preliminary release for the
Michigan survey, the deadline for the SPF. Household disagreement comes from
the individual answers, with a bootstrap standard error, so that the share of
its monthly movement that is sampling error can be stated and the filter of
noise_filter.py applied to it. Writes scores.csv, disagreement_noise.csv and
the forecasts of every target to Output/SlopesDisagreement.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import noise_filter as nf
from . import stats
from . import survey_date as sd
from .engine import N_TRIALS, recursive_predict, tune

SMALL = ["ols", "ridge", "elastic_net", "random_forest", "lightgbm"]
PERIODS = {"2002-2024": (2002, 2024), "2002-2019": (2002, 2019), "2020-2024": (2020, 2024), "2002-2026": (2002, 2026)}


def weighted_iqr(x: np.ndarray, w: np.ndarray) -> float:
    return nf.weighted_quantile(x, w, 0.75) - nf.weighted_quantile(x, w, 0.25)


def weighted_sd(x: np.ndarray, w: np.ndarray) -> float:
    """Standard deviation of the answers between -5 and 25, which keeps the few extreme answers out."""
    keep = (x >= -5) & (x <= 25)
    m = np.average(x[keep], weights=w[keep])
    return float(np.sqrt(np.average((x[keep] - m) ** 2, weights=w[keep])))


DISPERSION = {"iqr": weighted_iqr, "sd": weighted_sd}


def household_dispersion(raw_dir: str, out: Path, draws: int, jobs: int) -> dict:
    """Monthly value and bootstrap standard error of each dispersion measure, by horizon."""
    micro = nf.load_michigan_micro(raw_dir)

    def one(horizon, var, stat):
        path = out / f"bootstrap_{horizon}_{stat}.csv"
        if path.exists():
            b = pd.read_csv(path, index_col=0)
            b.index = pd.PeriodIndex(b.index, freq="M")
            return (horizon, stat), b
        nf.STATISTICS.update(DISPERSION)        # in the worker: it imports the module afresh
        b = nf.bootstrap_monthly(nf.valid_answers(micro, var), stat, draws=draws)
        b.to_csv(path)
        return (horizon, stat), b

    tasks = [(h, var, st) for h, var in (("1yr", "PX1"), ("5yr", "PX5")) for st in DISPERSION]
    return dict(Parallel(n_jobs=jobs)(delayed(one)(*t) for t in tasks))


def spf_individual(raw_dir: str):
    """Medians by horizon and dispersion of the individual SPF forecasts of CPI inflation.

    CPI2 is the current quarter, CPI3 to CPI6 the next four; the one-year
    forecast of a forecaster is the geometric mean of CPI3 to CPI6.
    """
    x = pd.read_excel(f"{raw_dir}/surveys/spf/Individual_CPI.xlsx", engine="calamine")
    x10 = pd.read_excel(f"{raw_dir}/surveys/spf/Individual_CPI10.xlsx", engine="calamine")
    for d in (x, x10):
        for c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["q"] = pd.PeriodIndex.from_fields(year=d.YEAR.astype(int), quarter=d.QUARTER.astype(int), freq="Q")
    x["one"] = 100 * (((1 + x.CPI3 / 100) * (1 + x.CPI4 / 100) * (1 + x.CPI5 / 100) * (1 + x.CPI6 / 100)) ** 0.25 - 1)
    medians = x.groupby("q")[["CPI2", "CPI3", "CPI6"]].median()["1991Q4":]
    spread = {}
    for name, d, col in (("1yr", x, "one"), ("10yr", x10, "CPI10")):
        g = d.dropna(subset=[col]).groupby("q")[col]
        spread[name] = (g.quantile(0.75) - g.quantile(0.25))["1991Q4":]
    return medians, spread


def run(name, y, features, freq, sets, out):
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
    pd.DataFrame({f"{a}|{b}": v for (a, b), v in preds.items()}, index=idx.astype(str)).assign(actual=actual).to_csv(out / f"forecasts_{name}.csv")
    rows = []
    years = idx.year
    for per, (a, z) in PERIODS.items():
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



def targets(data_dir: str, boot: dict):
    raw = str(Path(data_dir) / "raw")
    mich = sd.load_michigan_monthly(raw)
    lev = sd.load_spf_levels(raw)
    med, spread = spf_individual(raw)
    slope = (mich["michigan_1yr"] - mich["michigan_5yr"]).dropna()["1992-01":]
    last_micro = str(boot[("1yr", "iqr")].index[-1])
    mf_micro = sd.michigan_features(data_dir, sd.BEFORE_RELEASE, "1992-01", last_micro)
    mf_all = sd.michigan_features(data_dir, sd.BEFORE_RELEASE, "1992-01", str(slope.index[-1]))
    sf = sd.spf_features(data_dir)
    middle = pd.Series({q: mich["michigan_1yr"].get(pd.Period(f"{q.year}-{3 * q.quarter - 1:02d}", freq="M"), np.nan)
                        for q in lev.index})
    m_sets, s_sets = ["pump", "energy", "all"], ["energy", "consumer_prices", "all"]
    out = [(f"michigan_{st}_{h}", boot[(h, st)]["value"], mf_micro, "M", m_sets) for h in ("1yr", "5yr") for st in DISPERSION]
    out += [("michigan_slope_1yr_5yr", slope, mf_all, "M", m_sets),
            ("spf_iqr_1yr", spread["1yr"], sf, "Q", s_sets),
            ("spf_iqr_10yr", spread["10yr"], sf, "Q", s_sets),
            ("spf_nowcast", med.CPI2.dropna(), sf, "Q", s_sets),
            ("spf_slope_nowcast_1q", (med.CPI2 - med.CPI3).dropna(), sf, "Q", s_sets),
            ("spf_slope_nowcast_1yr", (med.CPI2 - lev["spf_1yr"]).dropna(), sf, "Q", s_sets),
            ("spf_slope_nowcast_10yr", (med.CPI2 - lev["spf_10yr"]).dropna(), sf, "Q", s_sets),
            ("spf_slope_1q_10yr", (med.CPI3 - lev["spf_10yr"]).dropna(), sf, "Q", s_sets),
            ("spf_slope_4q_10yr", (med.CPI6 - lev["spf_10yr"]).dropna(), sf, "Q", s_sets),
            ("spf_slope_1yr_10yr", (lev["spf_1yr"] - lev["spf_10yr"]).dropna(), sf, "Q", s_sets),
            ("michigan_minus_spf_1yr", (middle - lev["spf_1yr"]).dropna(), sf, "Q", s_sets + ["other_survey"])]
    return out, mf_micro["gas_chg"]


def disagreement_noise(boot: dict, pump: pd.Series) -> pd.DataFrame:
    """Share of the monthly change of each household measure that is sampling error, and the filter's gain."""
    rows = []
    for (h, st), b in boot.items():
        y = b["value"]
        r = nf.trailing_variance(b["se"]).reindex(y.index).ffill()
        d = y.diff()["2002-01":"2024-12"]
        row = {"series": f"michigan_{st}_{h}", "mean": y["2002-01":"2024-12"].mean(), "sd_change": d.std(),
               "se": float(np.sqrt((b["se"]["2002-01":"2024-12"] ** 2).mean())),
               "noise_share_of_change": (r + r.shift(1))["2002-01":"2024-12"].mean() / (d ** 2).mean()}
        forecasts = {"own_past": nf.own_past_rule(y), "filter_fixed": nf.recursive_filter(y, None, r, "level")["forecast"],
                     "filter_moving": nf.ucsv_filter(y, None, r)["forecast"],
                     "filter_moving_pump": nf.ucsv_filter(y, pump, r)["forecast"]}
        nc = y.shift(1)
        for k, p in forecasts.items():
            m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "nc"])["2002-01":"2024-12"].dropna()
            row[f"gain_{k}"] = 1 - ((m.y - m.p) ** 2).sum() / ((m.y - m.nc) ** 2).sum()
            row[f"p_{k}"] = stats.diebold_mariano(m.y.to_numpy(), m.p.to_numpy(), m.nc.to_numpy())["p_value"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/SlopesDisagreement")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    boot = household_dispersion(str(Path(args.data_dir) / "raw"), out, args.draws, args.jobs)
    todo, pump = targets(args.data_dir, boot)
    results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run)(*t, out) for t in todo)
    table = pd.DataFrame([r for rows in results for r in rows])
    table.to_csv(out / "scores.csv", index=False)
    disagreement_noise(boot, pump).to_csv(out / "disagreement_noise.csv", index=False)
    print(table[table.period == "2002-2024"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
