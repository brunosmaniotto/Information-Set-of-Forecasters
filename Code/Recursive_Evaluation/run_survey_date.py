"""Recursive evaluation with the information set dated to the survey.

    python -m Code.Recursive_Evaluation.run_survey_date --jobs 4

Targets: the Michigan medians by month (features on day 21 of the survey
month, and on other days with --cutoffs) and the SPF medians by quarter
(features on the survey deadline). With --targets michigan_1yr_error
spf_1yr_error the target is the error of the one-year forecast, which is the
test of efficiency: the benchmarks are then zero and the mean of past errors. Each is run by category of information
and with everything together, against the no-change forecast and the
regression on the survey's own past.

Writes Output/SurveyDate/results.csv (one row per target, cutoff, feature
set and model) and forecasts.csv.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import stats
from .engine import N_TRIALS, recursive_predict, tune
from .survey_date import (CATEGORIES, build_michigan_error_monthly, build_michigan_monthly,
                          build_spf_deadline, build_spf_error_deadline)

MICHIGAN = ["michigan_1yr", "michigan_5yr"]
SPF = ["spf_1yr", "spf_10yr"]
# The targets ending in _first measure realized inflation with the first-release CPI.
ERRORS = ["michigan_1yr_error", "spf_1yr_error", "michigan_1yr_error_first", "spf_1yr_error_first"]
MONTHLY = MICHIGAN + ["michigan_1yr_error", "michigan_1yr_error_first"]
# Benchmarks: for a survey reading, its last value and the regression on its
# own past; for a forecast error, zero (the survey is right) and the mean of
# the errors known so far (a constant bias).
BENCHMARKS = {"level": ("no_change", "ar_direct"), "error": ("zero", "hist_mean")}
SMALL_MODELS = ["ols", "ridge", "elastic_net", "random_forest", "lightgbm"]
ALL_MODELS = ["ols", "ridge", "lasso", "elastic_net", "random_forest", "xgboost", "lightgbm",
              "gpr_matern25", "rolling_enet", "tvp"]
PERIODS = {"2002-2007": ("2002", "2007"), "2008-2014": ("2008", "2014"),
           "2015-2019": ("2015", "2019"), "2020-": ("2020", "2030")}


def build(target, data_dir, cutoff, feature_set, eval_start=None):
    kwargs = {}
    if feature_set == "pump":
        kwargs["columns"] = ["gas_chg"]
    elif feature_set != "all":
        kwargs["categories"] = [feature_set]
    if target.startswith("michigan_1yr_error"):
        return build_michigan_error_monthly(Path(data_dir), cutoff_day=cutoff, first_release=target.endswith("_first"),
                                            eval_start=eval_start or "2002-01", **kwargs)
    if target.startswith("spf_1yr_error"):
        return build_spf_error_deadline(Path(data_dir), days_before=cutoff, first_release=target.endswith("_first"),
                                        eval_start=eval_start or "2002Q1", **kwargs)
    if target in MICHIGAN:
        return build_michigan_monthly(target, Path(data_dir), cutoff_day=cutoff,
                                      eval_start=eval_start or "2002-01", **kwargs)
    return build_spf_deadline(target, Path(data_dir), days_before=cutoff,
                              eval_start=eval_start or "2002Q1", **kwargs)


def _task(target, cutoff, feature_set, model, data_dir, out_dir, seed):
    cache = Path(out_dir) / "tasks" / f"{target}__{cutoff}__{feature_set}__{model}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    monthly = target in MONTHLY
    step = 3 if monthly else 4
    out = {"target": target, "cutoff": cutoff, "feature_set": feature_set, "model": model}
    try:
        data = build(target, data_dir, cutoff, feature_set)
        out.update(n_features=data.X.shape[1], kind=data.spec.kind, delay=data.spec.delay)
        if model in ("no_change", "ar_direct", "hist_mean", "zero"):
            p = recursive_predict(data, "own", model, refit_every=1)
            params = {}
        else:
            params = {} if model == "ols" else tune(
                data, "macro_own", model, n_trials=N_TRIALS[model],
                cv_step=2 * step if monthly else step, seed=seed)
            p = recursive_predict(data, "macro_own", model, params, refit_every=step, seed=seed)
        out.update(params=params, forecasts=[float(v) for v in p],
                   periods=[str(q) for q in data.quarters[data.eval_start:]],
                   actual=[float(v) for v in data.y[data.eval_start:]], error=None)
    except Exception as exc:
        out["error"] = repr(exc)[:300]
    out["seconds"] = round(time.time() - t0, 1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def summarise(results, out_dir):
    """Accuracy of every run against the two benchmarks, whole sample and by period."""
    ok = [r for r in results if not r.get("error")]
    bench = {(r["target"], r["cutoff"], r["model"]): r for r in ok if r["feature_set"] == "own"}
    rows, forecasts = [], []
    groups = {}
    for r in ok:
        groups.setdefault((r["target"], r["cutoff"], r["feature_set"]), []).append(r)
    for (target, cutoff, feature_set), members in groups.items():
        if feature_set == "own":
            continue
        runs = list(members)
        if len(members) >= 3:
            median = dict(members[0])
            median.update(model="median_of_models",
                          forecasts=list(np.median([m["forecasts"] for m in members], axis=0)))
            runs.append(median)
        for r in runs:
            y, p = np.array(r["actual"]), np.array(r["forecasts"])
            idx = pd.PeriodIndex(r["periods"], freq="M" if target in MONTHLY else "Q")
            first, second = BENCHMARKS[r["kind"]]
            h = r["delay"]
            row = {"target": target, "cutoff": cutoff, "feature_set": feature_set,
                   "model": r["model"], "n": len(y), "n_features": r.get("n_features"),
                   "rmse": stats.rmse(y, p)}
            for name in (first, second):
                b = np.array(bench[(target, cutoff, name)]["forecasts"])
                row[f"rmse_{name}"] = stats.rmse(y, b)
                row[f"r2_vs_{name}"] = stats.oos_r2(y, p, b)
                row[f"dm_p_vs_{name}"] = stats.diebold_mariano(y, p, b, h)["p_value"]
                row[f"cw_p_vs_{name}"] = stats.clark_west(y, p, b, h)["p_value"]
                if name == first:
                    for label, (a, z) in PERIODS.items():
                        m = (idx.year >= int(a)) & (idx.year <= int(z))
                        if m.sum() >= 8:
                            row[f"r2_{label}"] = stats.oos_r2(y[m], p[m], b[m])
            rows.append(row)
            forecasts.append(pd.DataFrame({
                "target": target, "cutoff": cutoff, "feature_set": feature_set,
                "model": r["model"], "period": r["periods"], "actual": y, "forecast": p}))
    table = pd.DataFrame(rows).sort_values(["target", "cutoff", "feature_set", "model"])
    table.to_csv(Path(out_dir) / "results.csv", index=False)
    pd.concat(forecasts).to_csv(Path(out_dir) / "forecasts.csv", index=False)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs="*", default=MICHIGAN + SPF)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/SurveyDate")
    ap.add_argument("--cutoffs", nargs="*", type=int, default=None,
                    help="Michigan: day of the survey month (0 = nothing from the month). "
                         "SPF: days before the deadline.")
    ap.add_argument("--feature-sets", nargs="*", default=["pump"] + list(CATEGORIES) + ["all"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tasks = []
    for target in args.targets:
        cutoffs = args.cutoffs if args.cutoffs is not None else ([21] if target in MONTHLY else [0])
        for cutoff in cutoffs:
            own = ("zero", "hist_mean") if target in ERRORS else ("no_change", "ar_direct", "hist_mean")
            for model in own:
                tasks.append((target, cutoff, "own", model))
            for feature_set in args.feature_sets:
                if feature_set == "pump":
                    if target in MONTHLY and cutoff == 0:
                        continue            # no price of the survey month before it starts
                    models = ["ols"]
                elif feature_set == "all":
                    models = ALL_MODELS
                else:
                    models = SMALL_MODELS
                tasks += [(target, cutoff, feature_set, m) for m in models]
    # Slow tasks first so the workers stay busy.
    tasks.sort(key=lambda t: (t[2] != "all", t[3] not in ("gpr_matern25", "tvp", "random_forest")))
    print(f"{len(tasks)} tasks")
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(_task)(*t, args.data_dir, args.out_dir, args.seed) for t in tasks)
    failed = [r for r in results if r.get("error")]
    for r in failed:
        print("FAILED", r["target"], r["cutoff"], r["feature_set"], r["model"], r["error"])
    table = summarise(results, args.out_dir)
    shown = [c for c in table.columns if c.startswith(("r2_vs_", "dm_p_vs_"))]
    print(table[table.model.isin(["ols", "median_of_models"])][
        ["target", "cutoff", "feature_set", "model", "rmse"] + shown].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
