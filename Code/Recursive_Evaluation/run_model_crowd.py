"""Does the gain from the median of forecasters need people? A crowd of models.

    python -m Code.Recursive_Evaluation.run_model_crowd --jobs 4

The median of the professional forecasters is more accurate than a typical
forecaster and than each model of run_inflation_race. This runner builds a
crowd of models of the public record that is as numerous as the forecasters,
each in real time at the survey deadline, and scores its median the same way:

    direct     ridge, elastic net, random forest and boosted trees on consumer
               prices alone, on consumer prices and one other category of
               variables, and on all variables (28 models)
    phillips   the four Phillips curves, one by one
    glide      recent inflation decaying to an anchor: three speeds, headline
               or core, and the last SPF ten-year forecast or the mean
               inflation of the last ten years as the anchor (12)
    var        VARs with a Minnesota prior: two or four variables, three or
               twelve lags, tight or loose prior (8)
    smoothing  exponential smoothing with three fixed gains and with the gain
               chosen on the last ten years (4)
    past       inflation of the past year, headline and core (2)

Writes to Output/InflationRace: model_crowd_forecasts.csv (one column per
model), model_crowd_members.csv (error of each model by period),
model_crowd_curve.csv (median of k models drawn at random, next to the median
of k forecasters) and model_crowd.csv (the medians against the survey).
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
from .run_inflation_race import ML, PERIODS, direct_forecast
from .run_spf_individuals import crowd_curve, individual_panel

FREQ = "Q"
GLIDE_SPEEDS = (0.3, ir.GLIDE_RHO, 0.7)
SMOOTHING_GAINS = (0.04, 0.12, 0.32)
ADDED = {"prices": [], "prices, energy": ["energy"], "prices, labor": ["labor"], "prices, activity": ["activity"],
         "prices, financial": ["financial"], "prices, other survey and news": ["other_survey", "news"]}


def column_sets(columns) -> dict:
    """Consumer prices and food alone, with one other category, and all variables (None)."""
    cat = {c: sd.category_of(c) for c in columns}
    base = [c for c in columns if cat[c] in ("consumer_prices", "food")]
    sets = {name: base + [c for c in columns if cat[c] in extra] for name, extra in ADDED.items()}
    sets["all"] = None
    return sets


def glide(recent: float, anchor: float, rho: float) -> float:
    """Average inflation of the next four quarters when the gap to the anchor decays at `rho` a quarter."""
    return anchor + float(np.mean([rho ** h for h in range(1, 5)])) * (recent - anchor)


def smoothed(x: pd.Series, gain: float) -> float:
    """Exponential smoothing of monthly inflation with a fixed gain."""
    level = x.iloc[:24].mean()
    for v in x.iloc[24:]:
        level += gain * (v - level)
    return float(level)


def rule_forecasts(data_dir: str) -> pd.DataFrame:
    """The models that need no estimation sample of outcomes: glide paths, VARs, smoothing, past inflation."""
    raw = str(Path(data_dir) / "raw")
    feats = sd.spf_features(data_dir)
    deadlines = sd.load_spf_deadlines(raw)["deadline"]
    ten_year = sd.load_spf_levels(raw)["spf_10yr"].shift(1)
    rows = {}
    for t in feats.index[feats.index >= pd.Period("2002Q1", freq="Q")]:
        cpi, d = ir.monthly_data(raw, deadlines[t])
        row = {}
        anchors = {"SPF ten-year": ten_year.get(t, np.nan), "ten-year mean": 100 * (np.exp((cpi.iloc[-1] - cpi.iloc[-121]) / 10) - 1)}
        for rho in GLIDE_SPEEDS:
            for recent in ("cpi_3m_ann", "core_3m_ann"):
                for name, anchor in anchors.items():
                    row[f"glide: {rho:.2f}, {recent.split('_')[0]}, {name}"] = glide(feats.loc[t, recent], anchor, rho)
        for label, cols in (("two", ["infl", "u"]), ("four", ["infl", "u", "ip", "emp"])):
            for lags in (3, 12):
                for lam in (0.1, 0.4):
                    row[f"var: {label} variables, {lags} lags, tightness {lam}"] = ir.year_ahead(cpi, ir.bvar_path(d[cols], 30, lags=lags, lam=lam), t)
        for g in SMOOTHING_GAINS:
            row[f"smoothing: gain {g}"] = ir.year_ahead(cpi, np.repeat(smoothed(d["infl"], g), 30), t)
        row["smoothing: gain chosen"] = ir.year_ahead(cpi, np.repeat(ir.smoothed_level(d["infl"]), 30), t)
        row["past: headline"], row["past: core"] = feats.loc[t, "cpi_yoy"], feats.loc[t, "core_yoy"]
        rows[t] = row
    return pd.DataFrame(rows).T


def mean_pairwise_correlation(errors: pd.DataFrame, min_overlap: int = 20) -> float:
    """Mean correlation of forecast errors over pairs of columns with enough common quarters."""
    c = errors.corr(min_periods=min_overlap).to_numpy()
    upper = c[np.triu_indices_from(c, 1)]
    return float(np.nanmean(upper))


def summarize(F: pd.DataFrame, survey: pd.Series, realized: pd.Series, panel: pd.DataFrame, delay: int = 5, periods=None, subsets=None):
    """Scores of the members, of their median and mean, and the two crowd curves, by period.

    `subsets` names groups of columns whose median is scored next to the median of all (by default the
    models that use no survey and the direct models)."""
    periods = PERIODS if periods is None else periods
    members, summary, curves = [], [], []
    classes = pd.Series({c: c.split(":")[0] for c in F.columns})
    no_survey = [c for c in F.columns if "SPF ten-year" not in c and "other survey" not in c and not c.endswith(", all")]
    if subsets is None:
        subsets = {"median of the models that use no survey": no_survey, "median of the direct models": list(classes.index[classes == "direct"])}
    crowd = pd.DataFrame({"median of the models": F.median(axis=1), "mean of the models": F.mean(axis=1),
                          "median of the class medians": F.T.groupby(classes).median().T.median(axis=1),
                          **{name: F[list(cols)].median(axis=1) for name, cols in subsets.items()}})
    for per, (a, z) in periods.items():
        m = pd.concat([F, crowd, survey.rename("survey"), realized.rename("realized")], axis=1).sort_index()[a:z].dropna()
        y, s = m.realized.to_numpy(), m.survey.to_numpy()
        e_survey = stats.rmse(y, s)
        rm = {c: stats.rmse(y, m[c].to_numpy()) for c in F.columns}
        members += [{"period": per, "model": c, "class": classes[c], "rmse": v, "ratio to survey": v / e_survey,
                     "ratio to median of the models": v / stats.rmse(y, m["median of the models"].to_numpy())} for c, v in rm.items()]
        ind = panel[a:z]
        row = {"period": per, "quarters": len(m), "models": F.shape[1], "rmse survey": e_survey, "bias survey": float((s - y).mean()),
               "bias median of the models": float((m["median of the models"].to_numpy() - y).mean()),
               "median rmse of a model": float(np.median(list(rm.values()))),
               "median rmse of a forecaster": float(np.median([stats.rmse(realized[g.index].to_numpy(), g.to_numpy()) for g in
                                                               (ind[c].dropna()[lambda v: np.isfinite(realized.reindex(v.index))] for c in ind.columns)
                                                               if len(g) >= (12 if per == "2020-2024" else 20)])), "best model": min(rm, key=rm.get), "rmse best model": min(rm.values()),
               "share of models beating the survey": float(np.mean([v < e_survey for v in rm.values()])),
               "share of models beating the median of the models": float(np.mean([v < stats.rmse(y, m["median of the models"].to_numpy()) for v in rm.values()])),
               "error correlation, models": mean_pairwise_correlation(m[F.columns].sub(m.realized, axis=0)),
               "error correlation, forecasters": mean_pairwise_correlation(ind.sub(realized.reindex(ind.index), axis=0), 12 if per == "2020-2024" else 20)}
        for c in crowd.columns:
            p = m[c].to_numpy()
            b, se = ir.newey_west(y - p, np.column_stack([np.ones(len(y)), s - p]), delay - 1)
            row.update({f"rmse {c}": stats.rmse(y, p), f"p {c} beats survey": stats.diebold_mariano(y, p, s, delay)["p_value"],
                        f"p survey beats {c}": stats.diebold_mariano(y, s, p, delay)["p_value"],
                        f"weight on survey next to {c}": float(b[1]), f"t weight zero, {c}": float(b[1] / se[1]),
                        f"t weight one, {c}": float((b[1] - 1) / se[1])})
        summary.append(row)
        sizes = [1, 2, 3, 5, 10, 20, None]
        cm = crowd_curve(F.loc[m.index], m.realized, sizes).rename(columns={"rmse": "rmse models"})
        cf = crowd_curve(ind.loc[ind.index.intersection(m.index)], m.realized, sizes).rename(columns={"rmse": "rmse forecasters"})
        curves.append(cm.merge(cf[["k", "rmse forecasters"]], on="k").assign(period=per))
    return pd.DataFrame(members), pd.DataFrame(summary), pd.concat(curves)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/InflationRace")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = str(Path(args.data_dir) / "raw")
    sets = column_sets(list(sd.spf_features(args.data_dir).columns))
    tasks = [(f"direct: {m}, {name}", m, cols) for name, cols in sets.items() for m in ML]
    tasks += [(f"phillips: {name}", "ols", cols) for name, cols in ir.PHILLIPS.items()]
    direct = Parallel(n_jobs=args.jobs, verbose=5)(delayed(direct_forecast)(args.data_dir, FREQ, m, cols) for _, m, cols in tasks)
    F = pd.concat([pd.DataFrame({name: r for (name, _, _), r in zip(tasks, direct)}), rule_forecasts(args.data_dir)], axis=1)
    F.to_csv(out / "model_crowd_forecasts.csv")
    _, realized = sd.realized_inflation(raw)
    survey = sd.load_spf_levels(raw)["spf_1yr"]
    members, summary, curves = summarize(F, survey, realized, individual_panel(raw))
    members.to_csv(out / "model_crowd_members.csv", index=False)
    summary.to_csv(out / "model_crowd.csv", index=False)
    curves.to_csv(out / "model_crowd_curve.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).T.to_string())
    print(curves.round(3).to_string(index=False))
    print(members.groupby(["period", "class"]).rmse.agg(["count", "min", "median", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
