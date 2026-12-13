"""Run the noise filter on the Michigan survey: next-reading forecasts and the split-sample check.

    python -m Code.Recursive_Evaluation.run_noise_filter --jobs 4

Writes to Output/NoiseFilter: bootstrap_<series>.csv, filter_<series>_<variant>.csv,
scores.csv (forecasts of the next published value) and split_sample.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import noise_filter as nf
from .stats import diebold_mariano
from .survey_date import load_michigan_monthly, michigan_features

PERIODS = {"2002-2007": ("2002-01", "2007-12"), "2008-2014": ("2008-01", "2014-12"),
           "2015-2019": ("2015-01", "2019-12"), "2020-2024": ("2020-01", "2024-12"),
           "2002-2024": ("2002-01", "2024-12"), "2025": ("2025-01", "2025-12")}
VARS = {"michigan_1yr": "PX1", "michigan_5yr": "PX5"}
PUBLISHED = ("median",)   # statistics for which the published series is the target


def _period_index(frame: pd.DataFrame) -> pd.DataFrame:
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    return frame


def bootstrap_all(raw_dir: str, out: Path, draws: int, jobs: int) -> dict:
    micro = nf.load_michigan_micro(raw_dir)
    tasks = [(name, var, stat) for name, var in VARS.items() for stat in nf.STATISTICS]

    def one(name, var, stat):
        path = out / f"bootstrap_{name}_{stat}.csv"
        if path.exists():
            return (name, stat), _period_index(pd.read_csv(path, index_col=0))
        b = nf.bootstrap_monthly(nf.valid_answers(micro, var), stat, draws=draws)
        b.to_csv(path)
        return (name, stat), b

    return dict(Parallel(n_jobs=jobs)(delayed(one)(*t) for t in tasks))


def series_for(name: str, stat: str, boot: pd.DataFrame, published: pd.DataFrame):
    """Target and its measurement variance.  The variance of months after the
    individual answers end is the last one known."""
    if stat in PUBLISHED:
        y = published[name]["1992-01":]
    else:
        y = boot["value"]
    r = nf.trailing_variance(boot["se"]).reindex(y.index).ffill()
    return y, r


def score(y: pd.Series, forecasts: dict) -> list:
    rows = []
    nc = y.shift(1)
    for label, p in forecasts.items():
        row = {"forecast": label}
        for per, (a, b) in PERIODS.items():
            m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "nc"])[a:b].dropna()
            if len(m) < 6:
                continue
            row[f"r2_{per}"] = 1 - ((m.y - m.p) ** 2).sum() / ((m.y - m.nc) ** 2).sum()
        m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "nc"])["2002-01":"2024-12"].dropna()
        row["n"] = len(m)
        row["rmse"] = float(np.sqrt(((m.y - m.p) ** 2).mean()))
        row["dm_p_vs_no_change"] = diebold_mariano(m.y.to_numpy(), m.p.to_numpy(), m.nc.to_numpy())["p_value"]
        for other in ("pump rule", "own past"):
            if other in forecasts and other != label:
                mm = pd.concat([y, p, forecasts[other]], axis=1, keys=["y", "p", "o"])["2002-01":"2024-12"].dropna()
                row[f"dm_p_vs_{other.replace(' ', '_')}"] = diebold_mariano(
                    mm.y.to_numpy(), mm.p.to_numpy(), mm.o.to_numpy())["p_value"]
        rows.append(row)
    return rows


def run_series(name, stat, y, r, pump, out: Path):
    forecasts = {"own past": nf.own_past_rule(y), "pump rule": nf.pump_rule(y, pump)}
    extra = {}
    for variant in nf.VARIANTS:
        f = nf.recursive_filter(y, pump, r, variant)
        f.insert(0, "published", y)
        f.to_csv(out / f"filter_{name}_{stat}_{variant}.csv")
        forecasts[f"filter, {variant}"] = f["forecast"]
        m = f["2002-01":"2024-12"]
        extra[f"filter, {variant}"] = {"mean_gain": m["gain"].mean(), "q_last": m["q"].iloc[-1],
                                       "beta_last": m["beta"].iloc[-1],
                                       "filtered_variance": (m["filtered_sd"] ** 2).mean()}
    rows = score(y, forecasts)
    d = y.diff()["2002-01":"2024-12"]
    noise = (r + r.shift(1))["2002-01":"2024-12"].mean()
    for row in rows:
        row.update({"series": name, "statistic": stat, "noise_share_of_change": noise / (d ** 2).mean()})
        row.update(extra.get(row["forecast"], {}))
    return rows


def split_sample(raw_dir: str, pump: pd.Series, seeds: int, draws: int, jobs: int) -> pd.DataFrame:
    """Is the filtered series closer to the truth?  Split each month's
    respondents into halves A and B.  The median of B is an independent,
    unbiased reading of the same population, so the mean squared distance from
    an estimate built on A alone to the median of B falls one for one with the
    error of that estimate."""
    micro = nf.load_michigan_micro(raw_dir)

    def one(name, var, seed):
        a, b = nf.split_halves(nf.valid_answers(micro, var), seed)
        ba = nf.bootstrap_monthly(a, "median", draws=draws, seed=seed)
        bb = nf.bootstrap_monthly(b, "median", draws=draws, seed=seed + 1000)
        ya, yb = ba["value"], bb["value"]
        ra = nf.trailing_variance(ba["se"])
        rows = []
        for variant in nf.VARIANTS:
            f = nf.recursive_filter(ya, pump, ra, variant, refit_every=12)
            for per in ("2002-2007", "2008-2014", "2015-2019", "2020-2024", "2002-2024"):
                lo, hi = PERIODS[per]
                m = pd.concat([ya, yb, f["filtered"], f["forecast"], f["filtered_sd"], ba["se"], bb["se"]], axis=1,
                              keys=["a", "b", "filt", "fore", "fsd", "sea", "seb"])[lo:hi].dropna()
                rows.append({"series": name, "seed": seed, "variant": variant, "period": per,
                             "mse_raw": ((m.a - m.b) ** 2).mean(),
                             "mse_filtered": ((m.filt - m.b) ** 2).mean(),
                             "mse_forecast": ((m.fore - m.b) ** 2).mean(),
                             "noise_a": (m.sea ** 2).mean(), "noise_b": (m.seb ** 2).mean(),
                             "filter_variance": (m.fsd ** 2).mean()})
        return rows

    tasks = [(name, var, s) for name, var in VARS.items() for s in range(seeds)]
    res = Parallel(n_jobs=jobs)(delayed(one)(*t) for t in tasks)
    return pd.DataFrame([r for rows in res for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/NoiseFilter")
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--split-seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--skip-split", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = f"{args.data_dir}/raw"

    pump_path = out / "pump.csv"
    if pump_path.exists():
        pump = _period_index(pd.read_csv(pump_path, index_col=0))["gas_chg"]
    else:
        pump = michigan_features(args.data_dir)["gas_chg"]
        pump.to_frame().to_csv(pump_path)
    published = load_michigan_monthly(raw)
    boots = bootstrap_all(raw, out, args.draws, args.jobs)

    tasks = []
    for (name, stat), boot in boots.items():
        y, r = series_for(name, stat, boot, published)
        tasks.append((name, stat, y, r, pump, out))
    res = Parallel(n_jobs=args.jobs)(delayed(run_series)(*t) for t in tasks)
    scores = pd.DataFrame([r for rows in res for r in rows])
    lead = ["series", "statistic", "forecast", "n", "rmse"]
    scores = scores[lead + [c for c in scores.columns if c not in lead]]
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.round(3).to_string())

    if not args.skip_split:
        split = split_sample(raw, pump, args.split_seeds, min(args.draws, 200), args.jobs)
        split.to_csv(out / "split_sample.csv", index=False)
        g = split.groupby(["series", "variant", "period"], sort=False).mean(numeric_only=True).drop(columns="seed")
        g["gain_filtered"] = 1 - (g.mse_filtered - g.noise_b) / (g.mse_raw - g.noise_b)
        print(g.round(4).to_string())


if __name__ == "__main__":
    main()
