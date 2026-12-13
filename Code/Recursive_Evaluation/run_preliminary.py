"""Is the revision from the preliminary to the final Michigan reading predictable?

    python -m Code.Recursive_Evaluation.run_preliminary            # test on the parsed readings
    python -m Code.Recursive_Evaluation.run_preliminary --fetch    # first download and parse the reports

    python -m Code.Recursive_Evaluation.run_preliminary --exact    # every forecast dated to the day before the release

Needs the outputs of run_noise_filter (bootstrap standard errors, pump prices,
fixed-variance filters). By default the filters are those of run_noise_filter,
which see pump prices up to day 21. With --exact the filters are run here with
pump prices up to the day before that month's preliminary release and with a
sampling variance from individual answers at least two months old (they are
released with a delay); the table then also scores the filter's forecast made
before the release, against the preliminary and against the final reading. The forecast of the final reading is
preliminary.combine: the preliminary moved toward the filter's forecast by a
weight that the filter and the preliminary's share of the sample imply.
Nothing is estimated on the revisions.

Writes Output/Preliminary/results.csv (one row per target, filter, share and
period) and revisions.csv (month by month).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import noise_filter as nf
from . import preliminary as pre
from . import survey_date as sd
from .stats import diebold_mariano

PERIODS = {"1994-2001": ("1994-01", "2001-12"), "2002-2024": ("2002-01", "2024-12"),
           "2002-2019": ("2002-01", "2019-12"), "2020-2024": ("2020-01", "2024-12"),
           "2025-2026": ("2025-01", "2026-12"), "2002-2026": ("2002-01", "2026-12")}
WEB_FROM = pd.Period("2024-07", freq="M")     # interviews fully on the web; preliminary about 420 of 1,000


def _periods(frame: pd.DataFrame) -> pd.DataFrame:
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    return frame


def shares(index: pd.PeriodIndex) -> dict:
    """The preliminary's share of the month's sample: two constants and one that falls with web interviews."""
    web = pd.Series(np.where(index >= WEB_FROM, 0.42, 0.6), index=index)
    return {"0.6": pd.Series(0.6, index=index), "0.5": pd.Series(0.5, index=index), "0.6, then 0.42 on the web": web}


def within_month_pump(raw: str, index: pd.PeriodIndex) -> pd.Series:
    """Log change of the pump price from the first twelve days of the month to the next fourteen, in percent."""
    gas = sd._eia(raw, "eia_gasoline_regular_weekly.xls")
    out = {}
    for m in index:
        start = m.to_timestamp(how="start") - pd.Timedelta(days=1)
        early = sd._mean_between(gas, start - pd.Timedelta(days=5), start + pd.Timedelta(days=12))
        late = sd._mean_between(gas, start + pd.Timedelta(days=12), start + pd.Timedelta(days=26))
        out[m] = 100 * np.log(late / early)
    return pd.Series(out)


def pump_before_release(raw: str, months: pd.PeriodIndex, release_day: pd.Series, default_day: float = 13.0) -> pd.Series:
    """Change in the pump price from the previous month to the days of this month before the release, in percent."""
    day = release_day.reindex(months).fillna(default_day)
    out = {}
    for m in months:
        first = m.to_timestamp()
        previous_first, previous_last = (m - 1).to_timestamp(), first - pd.Timedelta(days=1)
        asof = first + pd.Timedelta(days=int(day[m]) - 2)
        out[m] = sd.daily_block(raw, previous_last, asof, previous_first - pd.Timedelta(days=1), previous_last,
                                include_now=True)["gas_chg"]
    return pd.Series(out)


def slope(y: np.ndarray, x: np.ndarray, lags: int = 3):
    """Least squares with a constant; slope, its Newey-West t statistic, R squared."""
    X = np.column_stack([np.ones(len(y)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    return float(b[1]), float(b[1] / np.sqrt(V[1, 1])), float(1 - e.var() / y.var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--filter-dir", default="Output/NoiseFilter")
    ap.add_argument("--out-dir", default="Output/Preliminary")
    ap.add_argument("--cache", default="/tmp/prelim", help="where the downloaded reports are kept")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--exact", action="store_true", help="date every forecast to the day before the preliminary release")
    args = ap.parse_args()
    raw = str(Path(args.data_dir) / "raw")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    fdir = Path(args.filter_dir)

    if args.fetch:
        entries = pre.list_reports(args.cache)
        print(len(entries), "reports listed;", pre.download_reports(args.cache, entries), "downloaded")
        pre.parse_all(args.cache, entries).to_csv(Path(raw) / "surveys" / "michigan" / "michigan_preliminary_readings.csv")

    prelim = pre.load_preliminary(raw)
    final = _periods(sd.load_michigan_monthly(raw))
    if args.exact:
        months = final.index[final.index >= pd.Period("1992-01", freq="M")]
        pump = pump_before_release(raw, months, prelim["release_day"])
        out = out / "exact"; out.mkdir(exist_ok=True)
    else:
        pump_file = fdir / "pump_to_2026.csv"
        pump = _periods(pd.read_csv(pump_file if pump_file.exists() else fdir / "pump.csv", index_col=0))["gas_chg"]
    within = within_month_pump(raw, final.index)

    rows, monthly = [], []
    for name, column in (("michigan_1yr", "prelim_1yr"), ("michigan_5yr", "prelim_5yr")):
        y = final[name].dropna()["1992-01":]
        boot = _periods(pd.read_csv(fdir / f"bootstrap_{name}_median.csv", index_col=0))
        filters = {}
        if args.exact:
            r = (boot["se"] ** 2).shift(2).rolling(12, min_periods=3).mean().reindex(y.index).ffill()
            filters["fixed variance, pump"] = nf.recursive_filter(y, pump, r, "pump")
            filters["fixed variance, no pump"] = nf.recursive_filter(y, None, r, "level")
        else:
            r = nf.trailing_variance(boot["se"]).reindex(y.index).ffill()
            for label, variant in (("fixed variance, pump", "pump"), ("fixed variance, no pump", "level")):
                filters[label] = _periods(pd.read_csv(fdir / f"filter_{name}_median_{variant}.csv", index_col=0))
        filters["moving variance, pump"] = nf.ucsv_filter(y, pump, r)
        filters["moving variance, no pump"] = nf.ucsv_filter(y, None, r)
        for label, f in filters.items():
            d = pd.DataFrame({"final": y, "previous": y.shift(1), "preliminary": prelim[column], "r": r, "within": within,
                              "filter": f["forecast"].astype(float), "gain": f["gain"].astype(float)})
            d = d.dropna(subset=["final", "previous", "preliminary", "filter", "gain", "r"])
            d = d[(d["gain"] > 0) & (d["gain"] < 1)]
            d["revision"] = d["final"] - d["preliminary"]
            for share_label, phi in shares(d.index).items():
                d["forecast"], d["weight"] = pre.combine(d["preliminary"], d["filter"], d["gain"], d["r"], phi)
                d["toward_previous"] = d["preliminary"] + d["weight"] * (d["previous"] - d["preliminary"])
                if share_label == "0.6":
                    monthly.append(d.assign(target=name, filter=label))
                for period, (a, b) in PERIODS.items():
                    g = d[a:b]
                    if len(g) < 20:
                        continue
                    s, t, r2 = slope(g["revision"].to_numpy(), (g["filter"] - g["preliminary"]).to_numpy())
                    gw = g.dropna(subset=["within"])
                    sw, tw, _ = slope(gw["revision"].to_numpy(), gw["within"].to_numpy())
                    mse = lambda c, target="final": float(((g[target] - g[c]) ** 2).mean())
                    before = diebold_mariano(g["preliminary"].to_numpy(), g["filter"].to_numpy(), g["previous"].to_numpy())
                    dm = diebold_mariano(g["final"].to_numpy(), g["forecast"].to_numpy(), g["preliminary"].to_numpy())
                    rows.append(dict(target=name, filter=label, share=share_label, period=period, n=len(g),
                                     sd_revision=float(g["revision"].std()), share_zero=float((g["revision"].abs() < 0.05).mean()),
                                     slope=s, t=t, r2=r2, implied_weight=float(g["weight"].mean()),
                                     before_gain_on_preliminary=1 - mse("filter", "preliminary") / mse("previous", "preliminary"),
                                     before_p=before["p_value"],
                                     before_gain_on_final=1 - mse("filter") / mse("previous"),
                                     gain=1 - mse("forecast") / mse("preliminary"), p=dm["p_value"],
                                     gain_toward_previous=1 - mse("toward_previous") / mse("preliminary"),
                                     preliminary_vs_no_change=1 - mse("preliminary") / mse("previous"),
                                     slope_within_month_pump=sw, t_within_month_pump=tw))
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    pd.concat(monthly).to_csv(out / "revisions.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    show = res[res["share"] == "0.6"]
    print(show[["target", "filter", "period", "n", "before_gain_on_preliminary", "before_p", "before_gain_on_final", "slope", "t", "r2",
                "implied_weight", "gain", "p", "gain_toward_previous", "t_within_month_pump"]].round(3).to_string(index=False))
    web = res[(res["share"] != "0.6") & res["period"].isin(["2002-2024", "2025-2026", "2002-2026"])]
    print(web[["target", "filter", "share", "period", "n", "implied_weight", "gain", "p"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
