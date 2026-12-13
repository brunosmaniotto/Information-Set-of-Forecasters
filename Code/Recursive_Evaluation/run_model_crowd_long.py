"""The crowd of models against the crowd of forecasters since 1981.

    python -m Code.Recursive_Evaluation.fetch_alfred --only GS10 TB3MS WTISPLC
    python -m Code.Recursive_Evaluation.run_model_crowd_long --jobs 4

run_model_crowd starts in 2002, because the variables of the survey-date
information sets start in 1992. The models here need none of them, so the
comparison with the Survey of Professional Forecasters can start with its
first CPI forecast, in 1981Q3. They use, as it stood at the survey date:

    four series   the consumer price index, the unemployment rate, industrial
                  production and payroll employment
    wide          these, core prices, the ten-year and three-month Treasury
                  yields and the price of oil (the last three are not revised)
    with the      these and the median one-year expectation of the Michigan
    household     survey, monthly since 1978 (used in regressions once ten
    survey        years of outcomes are known, the wide set before)

    direct     the average inflation of the next fifteen months regressed on
               the data of the month: ten curves by least squares, and ridge,
               random forest and boosted trees on each set of predictors
    var        VARs with a Minnesota prior, two or four variables, three or
               twelve lags
    glide      the last three months of inflation decaying, at three speeds,
               to the mean inflation of the last ten years, to a slow
               exponential average, or to the household median
    smoothing  exponential smoothing with three fixed gains and with the gain
               chosen on the last ten years
    past       inflation of the past year, headline and core
    survey     the household median itself

Every estimated model comes twice: on all data since 1960 and on the last
twenty years. The true survey deadlines are known from 1990Q3. Before that
the models are given the data of the tenth of the middle month of the quarter
(`--early-day`), which holds the consumer prices of two months before.

Writes long_crowd_forecasts.csv, long_crowd_members.csv, long_crowd_curve.csv,
long_crowd.csv and long_individuals.csv to Output/InflationRace.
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
from .run_model_crowd import GLIDE_SPEEDS, SMOOTHING_GAINS, glide, smoothed, summarize
from .run_spf_individuals import individual_panel, individual_scores, past_top_median

PERIODS = {"1981-2019": ("1981", "2019"), "1981-2001": ("1981", "2001"), "2002-2019": ("2002", "2019"),
           "2020-2024": ("2020", "2024"), "1981-2024": ("1981", "2024"), "1986-2019": ("1986", "2019"), "1991-2019": ("1991", "2019")}
FIRST_KNOWN_DEADLINE = pd.Period("1990Q3", freq="Q")
HORIZON = 15                 # months of inflation between the last known price and the end of the target year
WINDOWS = {"since 1960": None, "last twenty years": 240}
FOUR = ["p12", "p3", "p1", "u", "du12", "ip12", "emp12"]
WIDE = FOUR + ["core12", "y10", "y3m", "slope", "dy10", "oil12"]
HOUSEHOLD = WIDE + ["mich"]
CURVES = {"inflation, unemployment": ["p12", "u"], "inflation, change in unemployment": ["p12", "du12"],
          "inflation, unemployment, employment": ["p12", "p3", "u", "emp12"], "inflation, production": ["p12", "p3", "ip12"],
          "inflation, unemployment, oil": ["p12", "u", "oil12"], "inflation, core, unemployment": ["p12", "core12", "u"],
          "inflation, unemployment, yield curve": ["p12", "u", "slope"], "inflation, ten-year yield": ["p12", "y10"],
          "inflation, household survey": ["p12", "mich"], "household survey, unemployment": ["mich", "u"]}
SETS = {"four series": FOUR, "wide": WIDE, "with the household survey": HOUSEHOLD}
LEARNERS = ("ridge", "random forest", "boosted trees")
MIN_TRAIN = 120              # months of known outcomes before the household survey enters a regression
BEYOND_FOUR = ("unemployment, oil", "core", "yield", "household", "wide")     # marks of a model that uses more than the four series


def uses_household_survey(name: str) -> bool:
    return "household" in name


def four_series_only(name: str) -> bool:
    return not any(k in name for k in BEYOND_FOUR)


def survey_date(quarter: pd.Period, deadlines: pd.Series, early_day: int) -> pd.Timestamp:
    """The deadline of the survey, or a day of the middle month of the quarter where it is not known."""
    if quarter >= FIRST_KNOWN_DEADLINE and quarter in deadlines.index:
        return deadlines[quarter]
    return (quarter.asfreq("M", how="start") + 1).to_timestamp() + pd.Timedelta(days=early_day - 1)


def unrevised(raw_dir: str) -> pd.DataFrame:
    """Monthly series that are never revised: Treasury yields, the price of oil, the household median."""
    folder = Path(raw_dir) / "monthly" / "fred_monthly"
    cols = {}
    for name, series in (("y10", "GS10"), ("y3m", "TB3MS"), ("oil", "WTISPLC")):
        t = pd.read_csv(folder / f"{series}.csv")
        cols[name] = pd.Series(t["value"].to_numpy(), index=pd.PeriodIndex(t["date"], freq="M"))
    cols["mich"] = sd.load_michigan_monthly(raw_dir)["michigan_1yr"]
    return pd.DataFrame(cols)


def predictors(d: pd.DataFrame, core: pd.Series = None, extra: pd.DataFrame = None, ahead: int = 0) -> pd.DataFrame:
    """What the direct models see each month.

    `d` holds the four monthly series. `core` is the log core price index of the same vintage. `extra`
    holds the unrevised series; when the consumer prices of month m are the last known, the yields, the
    oil price and the household median of month m + `ahead` are known too, and that month is used."""
    x = pd.DataFrame({"p12": d.infl.rolling(12).mean(), "p3": d.infl.rolling(3).mean(), "p1": d.infl,
                      "u": d.u, "du12": d.u - d.u.shift(12), "ip12": d.ip.rolling(12).mean(), "emp12": d.emp.rolling(12).mean()})
    if core is not None:
        x["core12"] = (100 * (core - core.shift(12))).reindex(x.index)
    if extra is not None:
        e = extra.shift(-ahead)
        x["y10"], x["y3m"], x["slope"] = e.y10.reindex(x.index), e.y3m.reindex(x.index), (e.y10 - e.y3m).reindex(x.index)
        x["dy10"] = (e.y10 - e.y10.shift(12)).reindex(x.index)
        x["oil12"] = (100 * np.log(e.oil / e.oil.shift(12))).reindex(x.index)
        x["mich"] = e.mich.reindex(x.index)
    return x.dropna(subset=FOUR)


def direct_models(x: pd.DataFrame, d: pd.DataFrame, window, seed: int = 0) -> dict:
    """Forecasts of average inflation over the next HORIZON months, from regressions on the months whose outcome is known."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z = d.infl.rolling(HORIZON).mean().shift(-HORIZON).reindex(x.index)
    now = x.iloc[[-1]]

    def sample(cols):
        """Months with the outcome and these predictors; past inflation stands in for the household survey while it is short."""
        if "mich" in cols and (x[cols].notna().all(axis=1) & z.notna()).sum() < MIN_TRAIN:
            cols = list(dict.fromkeys("p12" if c == "mich" else c for c in cols))
        cols = [c for c in cols if c in x.columns and np.isfinite(now[c].iloc[0])]
        train = x[x[cols].notna().all(axis=1) & z.notna()]
        return cols, (train if window is None else train.iloc[-window:])

    out = {}
    for name, wanted in CURVES.items():
        cols, train = sample(wanted)
        X = np.column_stack([np.ones(len(train)), train[cols].to_numpy()])
        out[f"direct: curve, {name}"] = float(np.r_[1.0, now[cols].to_numpy()[0]] @ np.linalg.lstsq(X, z[train.index].to_numpy(), rcond=None)[0])
    for sname, wanted in SETS.items():
        cols, train = sample([c for c in wanted if c in x.columns])
        learners = {"ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))),
                    "random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=1),
                    "boosted trees": LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=10, subsample=0.8,
                                                   subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=1, verbose=-1)}
        for name in LEARNERS:
            out[f"direct: {name}, {sname}"] = float(learners[name].fit(train[cols].to_numpy(), z[train.index].to_numpy()).predict(now[cols].to_numpy())[0])
    return out


def one_quarter(raw: str, t: pd.Period, asof: pd.Timestamp) -> dict:
    """Every model's forecast of the inflation that the survey of quarter `t` refers to, with the data of `asof`."""
    warnings.filterwarnings("ignore")
    cpi, d = ir.monthly_data(raw, asof, start="1960-01")
    core = np.log(sd._vintage(sd._rtdsm(raw, "rtdsm_pcpixmvmd.xlsx"), "PCPIX", asof, False))
    extra = unrevised(raw)
    last_complete = asof.to_period("M") - 1
    ahead = max(0, (last_complete - d.index[-1]).n)
    x = predictors(d, core, extra[:last_complete], ahead)
    row = {}
    for wname, window in WINDOWS.items():
        dw = d if window is None else d.iloc[-window:]
        for name, z in direct_models(x, d, window).items():
            row[f"{name}, {wname}"] = ir.year_ahead(cpi, np.repeat(z, 30), t)
        for label, cols in (("two", ["infl", "u"]), ("four", ["infl", "u", "ip", "emp"])):
            for lags in (3, 12):
                row[f"var: {label} variables, {lags} lags, {wname}"] = ir.year_ahead(cpi, ir.bvar_path(dw[cols], 30, lags=lags), t)
    recent = float(d.infl.iloc[-3:].mean())
    household = float(extra.mich[:last_complete].dropna().iloc[-1])
    anchors = {"ten-year mean": float(d.infl.iloc[-120:].mean()), "slow average": smoothed(d.infl, 0.02), "household survey": household}
    for rho in GLIDE_SPEEDS:
        for name, anchor in anchors.items():
            row[f"glide: {rho:.2f}, {name}"] = glide(recent, anchor, rho)
    for g in SMOOTHING_GAINS:
        row[f"smoothing: gain {g}"] = ir.year_ahead(cpi, np.repeat(smoothed(d.infl, g), 30), t)
    row["smoothing: gain chosen"] = ir.year_ahead(cpi, np.repeat(ir.smoothed_level(d.infl), 30), t)
    row["past: headline"] = 100 * (np.exp(cpi.iloc[-1] - cpi.iloc[-13]) - 1)
    row["past: core"] = 100 * (np.exp(core.iloc[-1] - core.iloc[-13]) - 1)
    row["survey: household survey"] = household
    return row


def individuals(panel: pd.DataFrame, crowd: pd.Series, realized: pd.Series) -> pd.DataFrame:
    """Share of the forecasters who beat the median of all and the median of the models, and persistence, by period."""
    others = pd.concat([panel.median(axis=1).rename("median of forecasters"), crowd.rename("median of the models")], axis=1)
    top = past_top_median(panel, realized)
    rows = []
    for per, (a, z) in PERIODS.items():
        scores = individual_scores(panel[a:z], others[a:z], realized, 12 if per == "2020-2024" else 20)
        g = pd.concat([top.rename("top"), others["median of forecasters"].rename("all"), realized.rename("realized")], axis=1).sort_index()[a:z].dropna()
        rows.append({"period": per, "forecasters": len(scores),
                     "share beating median of forecasters": float((scores["ratio to median of forecasters"] < 1).mean()),
                     "share beating median of the models": float((scores["ratio to median of the models"] < 1).mean()),
                     "median ratio to median of the models": float(scores["ratio to median of the models"].median()),
                     "rmse past top third": stats.rmse(g.realized.to_numpy(), g.top.to_numpy()),
                     "rmse median of all": stats.rmse(g.realized.to_numpy(), g["all"].to_numpy()),
                     "p top beats all": stats.diebold_mariano(g.realized.to_numpy(), g.top.to_numpy(), g["all"].to_numpy(), 5)["p_value"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/InflationRace")
    ap.add_argument("--early-day", type=int, default=10, help="day of the middle month used before the deadlines are known")
    ap.add_argument("--prefix", default="long")
    ap.add_argument("--reuse", action="store_true", help="score the saved forecasts instead of rebuilding them")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = str(Path(args.data_dir) / "raw")
    _, realized = sd.realized_inflation(raw)
    survey = sd.load_spf_levels(raw)["spf_1yr"].dropna()
    deadlines = sd.load_spf_deadlines(raw)["deadline"]
    quarters = [t for t in survey.index if t <= pd.Period("2025Q4", freq="Q")]
    saved = out / f"{args.prefix}_crowd_forecasts.csv"
    if args.reuse and saved.exists():
        F = pd.read_csv(saved, index_col=0)
        F.index = pd.PeriodIndex(F.index, freq="Q")
    else:
        rows = Parallel(n_jobs=args.jobs, verbose=1)(delayed(one_quarter)(raw, t, survey_date(t, deadlines, args.early_day)) for t in quarters)
        F = pd.DataFrame(rows, index=pd.PeriodIndex(quarters, freq="Q"))
        F.to_csv(saved)
    panel = individual_panel(raw)
    subsets = {"median of the models that use no survey": [c for c in F.columns if not uses_household_survey(c)],
               "median of the models on four series": [c for c in F.columns if four_series_only(c)]}
    members, summary, curves = summarize(F, survey, realized, panel, periods=PERIODS, subsets=subsets)
    members.to_csv(out / f"{args.prefix}_crowd_members.csv", index=False)
    summary.to_csv(out / f"{args.prefix}_crowd.csv", index=False)
    curves.to_csv(out / f"{args.prefix}_crowd_curve.csv", index=False)
    ind = individuals(panel, F.median(axis=1), realized)
    ind.to_csv(out / f"{args.prefix}_individuals.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).T.to_string())
    print(curves.round(3).to_string(index=False))
    print(ind.round(3).T.to_string())
    print(members.groupby(["period", "class"]).rmse.agg(["count", "min", "median", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
