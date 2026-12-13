"""The surveys against model benchmarks for year-ahead CPI inflation, in real time.

    python -m Code.Recursive_Evaluation.run_inflation_race --jobs 4

For each survey: every benchmark of inflation_race.py, the survey itself, the
survey less its own mean error of the last ten years (known at each date), and,
if run_survey_date has been run on the error targets, the survey as corrected
by machine learning. For each forecast and period: root mean squared error,
its ratio to the survey's, one-sided Diebold-Mariano tests both ways, and the
weight on the survey in a regression of realized inflation on the survey and
the model (Newey-West). Writes scores.csv and forecasts_<survey>.csv to
Output/InflationRace.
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
from .engine import N_TRIALS, recursive_predict, tune

ML = ["ridge", "elastic_net", "random_forest", "lightgbm"]
PERIODS = {"2002-2024": ("2002", "2024"), "2002-2019": ("2002", "2019"), "2020-2024": ("2020", "2024")}
MODELS = ["small VAR", "smoothed inflation", "glide path", "Phillips curves", "machine learning, no survey"]


def setup(data_dir: str, freq: str):
    raw = str(Path(data_dir) / "raw")
    real_m, real_q = sd.realized_inflation(raw)
    if freq == "M":
        survey = sd.load_michigan_monthly(raw)["michigan_1yr"].dropna()
        return survey, real_m, sd.michigan_features(data_dir, 21, "1992-01", str(survey.index[-1])), 13, pd.Period("2002-01", freq="M"), 3
    return sd.load_spf_levels(raw)["spf_1yr"].dropna(), real_q, sd.spf_features(data_dir), 5, pd.Period("2002Q1", freq="Q"), 4


def direct_forecast(data_dir: str, freq: str, model: str, columns):
    """Realized inflation regressed on features of the survey date, without the survey, recursively."""
    survey, real, feats, delay, start, step = setup(data_dir, freq)
    zero = pd.Series(0.0, index=survey.index)            # the "error" of a forecast of zero is minus inflation
    d = sd._error_target_data("inflation", "inflation", zero, real, feats, delay, start, None, columns)
    params = {} if model == "ols" else tune(d, "macro", model, n_trials=N_TRIALS[model],
                                            cv_step=2 * step if freq == "M" else step, seed=42)
    p = recursive_predict(d, "macro", model, params, refit_every=step, seed=42)
    return pd.Series(-p, index=d.quarters[d.eval_start:])


def iterated_forecasts(data_dir: str, freq: str) -> pd.DataFrame:
    """Benchmarks that need the price index of each date: VAR, smoothed inflation, glide path, past year."""
    raw = str(Path(data_dir) / "raw")
    survey, real, feats, delay, start, step = setup(data_dir, freq)
    deadlines = sd.load_spf_deadlines(raw)["deadline"]
    ten_year = sd.load_spf_levels(raw)["spf_10yr"]
    rows = {}
    for t in feats.index[feats.index >= start]:
        asof = t.to_timestamp() + pd.Timedelta(days=20) if freq == "M" else deadlines[t]
        cpi, d = ir.monthly_data(raw, asof)
        anchor = feats.loc[t, "spf_10yr_latest"] if freq == "M" else ten_year.shift(1).get(t, np.nan)
        rows[t] = {"small VAR": ir.year_ahead(cpi, ir.bvar_path(d, 30), t),
                   "smoothed inflation": ir.year_ahead(cpi, np.repeat(ir.smoothed_level(d["infl"]), 30), t),
                   "glide path": ir.glide_path(feats.loc[t, "cpi_3m_ann"], anchor),
                   "past-year inflation": feats.loc[t, "cpi_yoy"]}
    return pd.DataFrame(rows).T


def score(F: pd.DataFrame, label: str, delay: int) -> list:
    rows = []
    for per, (a, z) in PERIODS.items():
        m = F[a:z].dropna()
        y, s = m["realized"].to_numpy(), m["survey"].to_numpy()
        for c in F.columns:
            if c == "realized":
                continue
            p = m[c].to_numpy()
            row = {"survey": label, "period": per, "n": len(m), "forecast": c, "rmse": stats.rmse(y, p), "bias": float((p - y).mean())}
            if c != "survey":
                row["ratio_to_survey"] = row["rmse"] / stats.rmse(y, s)
                row["p_model_beats_survey"] = stats.diebold_mariano(y, p, s, delay)["p_value"]
                row["p_survey_beats_model"] = stats.diebold_mariano(y, s, p, delay)["p_value"]
                b, se = ir.newey_west(y - p, np.column_stack([np.ones(len(y)), s - p]), delay - 1)
                row.update(weight_on_survey=b[1], t_weight_zero=b[1] / se[1], t_weight_one=(b[1] - 1) / se[1])
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/InflationRace")
    ap.add_argument("--errors-dir", default="Output/SurveyDate_errors_v3",
                    help="run_survey_date output for the error targets (optional)")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(f, "ols", cols, "pc: " + name) for f in "MQ" for name, cols in ir.PHILLIPS.items()]
    tasks += [(f, m, None, "ml: " + m) for f in "MQ" for m in ML]
    direct = Parallel(n_jobs=args.jobs, verbose=5)(delayed(direct_forecast)(args.data_dir, f, m, c) for f, m, c, _ in tasks)
    errors = Path(args.errors_dir) / "forecasts.csv"
    corrected = pd.read_csv(errors) if errors.exists() else None
    rows = []
    for freq, label, target in (("M", "Michigan", "michigan_1yr_error"), ("Q", "SPF", "spf_1yr_error")):
        survey, real, feats, delay, start, step = setup(args.data_dir, freq)
        F = iterated_forecasts(args.data_dir, freq)
        mine = {name: r for (f, m, c, name), r in zip(tasks, direct) if f == freq}
        F["Phillips curves"] = pd.DataFrame({k: v for k, v in mine.items() if k.startswith("pc: ")}).mean(axis=1)
        F["machine learning, no survey"] = pd.DataFrame({k: v for k, v in mine.items() if k.startswith("ml: ")}).median(axis=1)
        F["average of the models"] = F[MODELS].mean(axis=1)
        if corrected is not None:
            g = corrected[(corrected.target == target) & (corrected.feature_set == "all") & (corrected.model == "median_of_models")].copy()
            g.index = pd.PeriodIndex(g.period, freq=freq)
            F["machine learning correcting the survey"] = survey.reindex(g.index) - g.forecast
        F["survey"] = survey
        F["survey less its bias of the last ten years"] = survey - ir.trailing_bias(survey, real, delay, 120 if freq == "M" else 40)
        F["realized"] = real
        if freq == "Q":       # households on the professionals' target: the Michigan reading known at the SPF deadline
            raw = str(Path(args.data_dir) / "raw")
            mich = sd.load_michigan_monthly(raw)["michigan_1yr"]
            deadlines = sd.load_spf_deadlines(raw)["deadline"]
            F["Michigan reading known at the deadline"] = pd.Series({q: mich.get(deadlines[q].to_period("M") - 1, np.nan) for q in F.index})
        F.to_csv(out / f"forecasts_{label}.csv")
        rows += score(F, label, delay)
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.csv", index=False)
    pd.set_option("display.width", 250)
    print(table[["survey", "period", "n", "forecast", "rmse", "ratio_to_survey", "p_model_beats_survey", "p_survey_beats_model", "weight_on_survey"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
