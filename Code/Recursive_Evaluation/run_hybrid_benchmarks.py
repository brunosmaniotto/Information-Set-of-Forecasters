"""Benchmarks that combine a model with what forecasters know.

    python -m Code.Recursive_Evaluation.run_hybrid_benchmarks --jobs 4

Models of the public record lose to the Survey of Professional Forecasters
(run_inflation_race, run_model_crowd, run_model_crowd_long). The literature
closes the distance by handing the model part of the forecasters' knowledge.
This runner builds that ladder for year-ahead CPI inflation, in real time:

    record     an elastic net on the public record alone
    endpoint   models that return to the long-run forecast published by the
               survey one quarter earlier (Faust and Wright 2013; Wright
               2013): the glide path, an autoregression and a VAR estimated
               on the gap between inflation and that forecast, and an elastic
               net that forecasts the deviation of inflation from the glide
               path
    survey     the machine given the survey of the same quarter (Bianchi,
               Ludvigson and Ma 2022): an elastic net with the survey, the
               survey's forecast for the current quarter and the last survey
               among the predictors; the same with the weight on the survey
               fixed at one; the survey with a rolling intercept and slope;
               and the glide path started from the survey's own forecast of
               the current quarter, which uses the two ends of the survey's
               path and not its year-ahead forecast

Each rung also has the machine-learning models of the rest of the paper
(ridge, elastic net, random forest and boosted trees on the survey-date
variables since 1992, expanding sample, median of the four) with the same
addition: the long-run forecast and the glide path among the predictors, the
deviation from the glide path as the target, or the survey among the
predictors. If run_inflation_race, run_model_crowd and run_model_crowd_long
have been run, their forecasts join the table as the first rung.

    staff      the forecast of the Federal Reserve staff (Greenbook, later
               Tealbook) dated last before each survey date, from the file
               the Philadelphia Fed publishes with a five-year lag
               (Input/Data/raw/surveys/greenbook/GBweb_Row_Format.xlsx). It
               was not public at the time: an outside judgmental benchmark.

Every rolling elastic net is estimated on a rolling window of the quarters whose
outcome is known. The window (24, 32, 40 quarters or all) and the penalty are
chosen at each date by the squared error of the real-time forecasts of the
last sixteen scored quarters. Two sets of predictors: `long`, available from
1981 (run_model_crowd_long), and `rich`, the survey-date variables from 1992.

Writes hybrid_forecasts.csv and hybrid_scores.csv to Output/InflationRace.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import inflation_race as ir
from . import stats
from . import survey_date as sd
from . import run_model_crowd_long as lc
from .run_model_crowd import glide

WINDOWS = (24, 32, 40, None)
ALPHAS = tuple(np.logspace(-2, 1, 8))
L1 = (0.2, 0.8)
DELAY = 5                    # quarters until the outcome of a survey quarter is known
MIN_TRAIN = 20
SELECT_ON = 16
PERIODS = {"1981-2019": ("1981", "2019"), "1981-2001": ("1981", "2001"), "1995-2018": ("1995Q1", "2018Q2"), "1992-2019": ("1992", "2019"), "2002-2019": ("2002", "2019"),
           "2020-2024": ("2020", "2024"), "1992-2024": ("1992", "2024")}


def elastic_net_forecasts(y: pd.Series, X: pd.DataFrame, window, alpha: float, l1: float) -> pd.Series:
    """Real-time forecasts of y from X: at each date, an elastic net on the last `window` rows whose outcome is known."""
    from sklearn.linear_model import ElasticNet
    out = pd.Series(np.nan, index=X.index)
    ok = X.notna().all(axis=1)
    Xv, yv = X.to_numpy(float), y.reindex(X.index).to_numpy(float)
    for i in range(len(X)):
        if not ok.iloc[i]:
            continue
        rows = np.flatnonzero(ok.to_numpy()[:max(0, i - DELAY + 1)] & np.isfinite(yv[:max(0, i - DELAY + 1)]))
        if window is not None:
            rows = rows[-window:]
        if len(rows) < MIN_TRAIN:
            continue
        mu, sdv = Xv[rows].mean(axis=0), Xv[rows].std(axis=0)
        sdv[sdv == 0] = 1.0
        model = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000).fit((Xv[rows] - mu) / sdv, yv[rows])
        out.iloc[i] = float(model.predict(((Xv[i] - mu) / sdv)[None, :])[0])
    return out


def select_in_real_time(candidates: pd.DataFrame, y: pd.Series) -> pd.Series:
    """At each date the candidate with the lowest squared error over the last SELECT_ON quarters whose outcome is known."""
    err = candidates.sub(y.reindex(candidates.index), axis=0) ** 2
    out = pd.Series(np.nan, index=candidates.index)
    default = candidates.columns[len(candidates.columns) // 2]
    for i, t in enumerate(candidates.index):
        if candidates.iloc[i].isna().all():
            continue
        past = err.iloc[:max(0, i - DELAY + 1)].dropna(how="all").iloc[-SELECT_ON:]
        usable = [c for c in candidates.columns if np.isfinite(candidates.iloc[i][c])]
        if len(past) >= 8:
            score = past[usable].mean()[lambda s: past[usable].notna().sum() >= 8]
            pick = score.idxmin() if len(score) else (default if default in usable else usable[0])
        else:
            pick = default if default in usable else usable[0]
        out.iloc[i] = candidates.iloc[i][pick]
    return out


def machine(y: pd.Series, X: pd.DataFrame, base: pd.Series = None) -> pd.Series:
    """Elastic net with window and penalty chosen in real time; with `base`, it forecasts y - base and adds base back."""
    target = y if base is None else y - base.reindex(y.index)
    cands = pd.DataFrame({(w, a, l): elastic_net_forecasts(target, X, w, a, l) for w in WINDOWS for a in ALPHAS for l in L1})
    f = select_in_real_time(cands, target)
    return f if base is None else f + base.reindex(f.index)


def rolling_line(y: pd.Series, s: pd.Series, window: int = 40) -> pd.Series:
    """The survey with an intercept and a slope estimated on the last `window` quarters whose outcome is known."""
    out = pd.Series(np.nan, index=s.index)
    yv = y.reindex(s.index)
    for i in range(len(s)):
        past = pd.concat([yv, s], axis=1).iloc[:max(0, i - DELAY + 1)].dropna().iloc[-window:]
        if len(past) >= MIN_TRAIN and np.isfinite(s.iloc[i]):
            b = np.linalg.lstsq(np.column_stack([np.ones(len(past)), past.iloc[:, 1]]), past.iloc[:, 0], rcond=None)[0]
            out.iloc[i] = b[0] + b[1] * s.iloc[i]
    return out


def engine_forecast(data_dir: str, model: str, base: pd.Series = None, extra: pd.DataFrame = None) -> pd.Series:
    """One machine-learning model of the paper on the survey-date variables plus `extra`; with `base`, around that forecast."""
    from .engine import N_TRIALS, recursive_predict, tune
    warnings.filterwarnings("ignore")
    raw = str(Path(data_dir) / "raw")
    _, real = sd.realized_inflation(raw)
    feats = sd.spf_features(data_dir)
    if extra is not None:
        feats = feats.join(extra.reindex(feats.index))
    survey = sd.load_spf_levels(raw)["spf_1yr"].dropna()
    start = base if base is not None else pd.Series(0.0, index=survey.index)
    d = sd._error_target_data("inflation", "inflation", start, real, feats, DELAY, pd.Period("2002Q1", freq="Q"), None, None)
    params = tune(d, "macro", model, n_trials=N_TRIALS[model], cv_step=4, seed=42)
    idx = d.quarters[d.eval_start:]
    return start.reindex(idx) - pd.Series(recursive_predict(d, "macro", model, params, refit_every=4, seed=42), index=idx)


def staff_forecast(raw: str, dates: pd.Series) -> pd.Series:
    """Year-ahead CPI inflation in the last staff forecast dated on or before each survey date.

    The file gives annualized quarterly inflation for the quarter of the forecast (F0) and the nine after.
    The survey's year-ahead forecast is the average of the four quarters after the survey quarter, so a
    staff forecast made k quarters before the survey quarter contributes F(1+k) to F(4+k)."""
    path = Path(raw) / "surveys" / "greenbook" / "GBweb_Row_Format.xlsx"
    if not path.exists():
        return pd.Series(np.nan, index=dates.index)
    g = pd.read_excel(path, sheet_name="gPCPI", engine="calamine")
    g["made"] = pd.to_datetime(g["GBdate"].astype(int).astype(str), format="%Y%m%d")
    year = g["DATE"].astype(float).round(1)
    g["q"] = [pd.Period(year=int(v), quarter=int(round(10 * (v - int(v)))), freq="Q") for v in year]
    g = g.sort_values("made")
    out = {}
    for t, asof in dates.items():
        past = g[g.made <= asof]
        if past.empty:
            continue
        last = past.iloc[-1]
        k = (t - last.q).n
        cols = [f"gPCPIF{h + k}" for h in range(1, 5)]
        if k < 0 or k > 1 or any(c not in g.columns for c in cols) or last[cols].isna().any():
            continue
        out[t] = 100 * (float(np.prod(1 + last[cols].astype(float) / 100)) ** 0.25 - 1)
    return pd.Series(out).reindex(dates.index)


def date_row(raw: str, t: pd.Period, asof: pd.Timestamp, ten_year: pd.Series) -> dict:
    """Predictors of the survey date, and the models estimated on the gap between inflation and the long-run forecast."""
    warnings.filterwarnings("ignore")
    cpi, d = ir.monthly_data(raw, asof, start="1960-01")
    core = np.log(sd._vintage(sd._rtdsm(raw, "rtdsm_pcpixmvmd.xlsx"), "PCPIX", asof, False))
    last_complete = asof.to_period("M") - 1
    x = lc.predictors(d, core, lc.unrevised(raw)[:last_complete], max(0, (last_complete - d.index[-1]).n))
    row = {f"x: {k}": v for k, v in x.iloc[-1].items()}
    # the long-run forecast known each month: the survey of the quarter before from 1992, a slow average of inflation earlier
    slow = d.infl.ewm(alpha=0.02, adjust=False).mean()
    known = ten_year.shift(1)[:t]
    tau = pd.Series([known.get(m.asfreq("Q"), np.nan) for m in d.index], index=d.index).fillna(slow)
    anchor = float(known.get(t, np.nan))
    if np.isfinite(anchor):
        gap = d.assign(infl=d.infl - tau)
        g = gap.infl.to_numpy()
        lags = 6
        Xg = np.column_stack([g[lags - l:len(g) - l] for l in range(1, lags + 1)])
        b = np.linalg.lstsq(Xg, g[lags:], rcond=None)[0]
        hist, path = list(g[-lags:]), []
        for _ in range(30):
            path.append(float(np.dot(b, hist[::-1][:lags]))); hist.append(path[-1])
        row["autoregression on the gap"] = ir.year_ahead(cpi, np.array(path) + anchor, t)
        row["VAR on the gap"] = ir.year_ahead(cpi, ir.bvar_path(gap, 30, lags=6) + anchor, t)
        row["glide path"] = glide(float(d.infl.iloc[-3:].mean()), anchor, ir.GLIDE_RHO)
    return row


def assemble(data_dir: str, jobs: int):
    raw = str(Path(data_dir) / "raw")
    _, realized = sd.realized_inflation(raw)
    levels = sd.load_spf_levels(raw)
    survey = levels["spf_1yr"].dropna()
    deadlines = sd.load_spf_deadlines(raw)["deadline"]
    quarters = [t for t in survey.index if t <= pd.Period("2025Q4", freq="Q")]
    rows = Parallel(n_jobs=jobs, verbose=1)(delayed(date_row)(raw, t, lc.survey_date(t, deadlines, 10), levels["spf_10yr"]) for t in quarters)
    D = pd.DataFrame(rows, index=pd.PeriodIndex(quarters, freq="Q"))
    ind = pd.read_excel(f"{raw}/surveys/spf/Individual_CPI.xlsx", engine="calamine")
    for c in ind.columns:
        ind[c] = pd.to_numeric(ind[c], errors="coerce")
    ind["q"] = pd.PeriodIndex.from_fields(year=ind.YEAR.astype(int), quarter=ind.QUARTER.astype(int), freq="Q")
    D["survey"], D["nowcast"] = survey, ind.groupby("q").CPI2.median()
    D["last survey"] = survey.shift(1)
    D["long-run forecast"] = levels["spf_10yr"].shift(1)
    D["realized"] = realized
    D["staff"] = staff_forecast(raw, pd.Series({t: lc.survey_date(t, deadlines, 10) for t in D.index}))
    return D, sd.spf_features(data_dir)


def build(D: pd.DataFrame, rich: pd.DataFrame, jobs: int, data_dir: str, out_dir: Path) -> pd.DataFrame:
    y = D["realized"]
    long = D[[c for c in D.columns if c.startswith("x: ")]].rename(columns=lambda c: c[3:])
    long = long.drop(columns=["mich"]).assign(mich=long["mich"]).dropna(axis=1, how="all")
    sets = {"long": long, "rich": rich.reindex(D.index).dropna(axis=1, thresh=int(0.8 * rich.shape[0]))}
    sv = D[["survey", "nowcast", "last survey"]]
    jobs_list = []
    for name, Z in sets.items():
        Z = Z.loc[:, Z.notna().mean() > 0.5]
        with_anchor = Z.assign(**{"long-run forecast": D["long-run forecast"]})
        jobs_list += [(f"record: elastic net, {name}", Z, None),
                      (f"endpoint: elastic net around the glide path, {name}", with_anchor, D["glide path"]),
                      (f"survey: elastic net with the survey, {name}", pd.concat([sv, Z], axis=1), None),
                      (f"survey: elastic net correcting the survey, {name}", Z.assign(**{"nowcast less survey": D["nowcast"] - D["survey"], "last survey less survey": D["last survey"] - D["survey"]}), D["survey"])]
    out = Parallel(n_jobs=jobs, verbose=1)(delayed(machine)(y, X, base) for _, X, base in jobs_list)
    F = pd.DataFrame({name: f for (name, _, _), f in zip(jobs_list, out)})
    F = F.rename(columns=lambda c: c.replace("elastic net", "rolling elastic net"))
    anchor = D[["long-run forecast", "glide path"]].rename(columns={"long-run forecast": "spf_long_run", "glide path": "glide_path"})
    sv2 = D[["survey", "nowcast", "last survey"]].rename(columns={"survey": "spf_now_1yr", "nowcast": "spf_now_quarter", "last survey": "spf_last_1yr"})
    engine = [("endpoint: machine learning with the long-run forecast", None, anchor),
              ("endpoint: machine learning around the glide path", D["glide path"].dropna(), anchor[["spf_long_run"]]),
              ("survey: machine learning with the survey", None, sv2)]
    from .run_inflation_race import ML
    got = Parallel(n_jobs=jobs, verbose=1)(delayed(engine_forecast)(data_dir, m, base, extra) for _, base, extra in engine for m in ML)
    for i, (name, _, _) in enumerate(engine):
        F[name] = pd.concat(got[i * len(ML):(i + 1) * len(ML)], axis=1).median(axis=1)
    earlier = out_dir / "forecasts_SPF.csv"
    if earlier.exists():
        e = pd.read_csv(earlier, index_col=0); e.index = pd.PeriodIndex(e.index, freq="Q")
        F["record: machine learning"] = e["machine learning, no survey"]
        if "machine learning correcting the survey" in e:
            F["survey: machine learning correcting the survey"] = e["machine learning correcting the survey"]
    for label, file in (("record: median of the models since 2002", "model_crowd_forecasts.csv"), ("record: median of the models since 1981", "long_crowd_forecasts.csv")):
        if (out_dir / file).exists():
            e = pd.read_csv(out_dir / file, index_col=0); e.index = pd.PeriodIndex(e.index, freq="Q")
            F[label] = e.median(axis=1)
    F["endpoint: glide path"], F["endpoint: autoregression on the gap"], F["endpoint: VAR on the gap"] = D["glide path"], D["autoregression on the gap"], D["VAR on the gap"]
    F["survey: glide path from the survey's forecast of the current quarter"] = [glide(n, a, ir.GLIDE_RHO) for n, a in zip(D["nowcast"], D["long-run forecast"])]
    F["survey: rolling intercept and slope"] = rolling_line(y, D["survey"])
    F["staff: Federal Reserve staff forecast"] = D["staff"]
    F["survey"], F["realized"] = D["survey"], y
    return F


def score(F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for per, (a, z) in PERIODS.items():
        for c in F.columns:
            if c in ("survey", "realized"):
                continue
            m = F[[c, "survey", "realized"]].sort_index()[a:z].dropna()
            if len(m) < 16:
                continue
            yv, p, s = m.realized.to_numpy(), m[c].to_numpy(), m.survey.to_numpy()
            b, se = ir.newey_west(yv - p, np.column_stack([np.ones(len(yv)), s - p]), DELAY - 1)
            rows.append({"period": per, "forecast": c, "rung": c.split(":")[0], "quarters": len(m), "first": str(m.index[0]),
                         "rmse": stats.rmse(yv, p), "rmse survey": stats.rmse(yv, s), "ratio": stats.rmse(yv, p) / stats.rmse(yv, s),
                         "mse ratio": (stats.rmse(yv, p) / stats.rmse(yv, s)) ** 2, "bias": float((p - yv).mean()),
                         "p beats survey": stats.diebold_mariano(yv, p, s, DELAY)["p_value"],
                         "p survey beats": stats.diebold_mariano(yv, s, p, DELAY)["p_value"],
                         "weight on survey": float(b[1]), "t weight zero": float(b[1] / se[1]), "t weight one": float((b[1] - 1) / se[1])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/InflationRace")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D, rich = assemble(args.data_dir, args.jobs)
    D.to_csv(out / "hybrid_data.csv")
    F = build(D, rich, args.jobs, args.data_dir, out)
    F.to_csv(out / "hybrid_forecasts.csv")
    table = score(F)
    table.to_csv(out / "hybrid_scores.csv", index=False)
    pd.set_option("display.width", 250)
    print(table[["period", "forecast", "quarters", "first", "rmse", "rmse survey", "ratio", "mse ratio", "bias", "p beats survey", "p survey beats", "weight on survey", "t weight zero"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
