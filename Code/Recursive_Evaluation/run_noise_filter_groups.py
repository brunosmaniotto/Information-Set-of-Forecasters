"""The noise filter on series it was not designed on: Michigan medians by demographic group, and 2026.

    python -m Code.Recursive_Evaluation.run_noise_filter_groups --jobs 4

The file of group series comes from the survey's subset tool
(data.sca.isr.umich.edu/subset/subset.php; all households, three age groups,
four regions, two sexes, income thirds, three education groups; PX1 and PX5,
all scores).  It was downloaded after the specification of noise_filter.py was
fixed and it runs through October 2026, ten months past the data the
specification was written on.

There are no individual answers by group here, so the sampling variance of a
group's median is scaled from the bootstrap variance for all households:

    r_group,t = r_all,t * (IQR_group,t / IQR_all,t)^2 / share_group

where the interquartile ranges are the published ones and share_group is the
group's share of the sample, estimated once as the weights that make the
group means add up to the all-household mean (least squares within each
partition, 1992 to 2001).  This rule was written before any group result was
computed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls

from . import noise_filter as nf
from .stats import diebold_mariano

PARTITIONS = {"age": ["a1834", "a3554", "a5597"], "region": ["w", "nc", "ne", "s"], "sex": ["m", "f"],
              "income": ["y13", "y23", "y33"], "education": ["ehs", "esc", "ecd"]}
PERIODS = {"2002-2024": ("2002-01", "2024-12"), "2002-2014": ("2002-01", "2014-12"),
           "2015-2019": ("2015-01", "2019-12"), "2020-2024": ("2020-01", "2024-12"),
           "2025": ("2025-01", "2025-12"), "2026": ("2026-01", "2026-12")}
VARS = {"michigan_1yr": "px1", "michigan_5yr": "px5"}


def load_groups(path: str) -> pd.DataFrame:
    x = pd.read_csv(path)
    x.index = pd.PeriodIndex(pd.to_datetime(x["yyyymm"].astype(str), format="%Y%m"), freq="M")
    return x.drop(columns="yyyymm").apply(pd.to_numeric, errors="coerce")


def shares(x: pd.DataFrame, var: str) -> dict:
    """Sample share of each group: non-negative weights, summing to about one,
    that reproduce the all-household mean from the group means, 1992-2001."""
    out = {}
    for groups in PARTITIONS.values():
        d = x.loc["1992-01":"2001-12", [f"{var}_mean_all"] + [f"{var}_mean_{g}" for g in groups]].dropna()
        w, _ = nnls(d.iloc[:, 1:].to_numpy(), d.iloc[:, 0].to_numpy())
        w = w / w.sum()
        out.update(dict(zip(groups, w)))
    return out


def run_one(name, group, y, r, pump, variants):
    rows = []
    nc = y.shift(1)
    forecasts = {"own past": nf.own_past_rule(y), "pump rule": nf.pump_rule(y, pump)}
    gains = {}
    for v in variants:
        f = nf.recursive_filter(y, pump, r, v)
        forecasts[f"filter, {v}"] = f["forecast"]
        gains[f"filter, {v}"] = f["gain"]["2002-01":"2024-12"].mean()
    d = y.diff()
    for label, p in forecasts.items():
        row = {"series": name, "group": group, "forecast": label, "mean_gain": gains.get(label)}
        for per, (a, b) in PERIODS.items():
            m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "nc"])[a:b].dropna()
            if len(m) >= 6:
                row[f"r2_{per}"] = 1 - ((m.y - m.p) ** 2).sum() / ((m.y - m.nc) ** 2).sum()
        m = pd.concat([y, p, nc], axis=1, keys=["y", "p", "nc"])["2002-01":"2024-12"].dropna()
        row["dm_p"] = diebold_mariano(m.y.to_numpy(), m.p.to_numpy(), m.nc.to_numpy())["p_value"]
        row["noise_share_of_change"] = (r + r.shift(1))["2002-01":"2024-12"].mean() / (d["2002-01":"2024-12"] ** 2).mean()
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-file", default="Input/Data/raw/surveys/michigan/michigan_subgroups_2026-12-13.csv")
    ap.add_argument("--noise-dir", default="Output/NoiseFilter")
    ap.add_argument("--out-dir", default="Output/NoiseFilterGroups")
    ap.add_argument("--variants", nargs="*", default=["level", "pump", "pump_jump"])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = load_groups(args.groups_file)["1992-01":]
    pump = pd.read_csv(Path(args.noise_dir) / "pump_to_2026.csv", index_col=0)
    pump.index = pd.PeriodIndex(pump.index, freq="M")
    pump = pump["gas_chg"]

    tasks, info = [], []
    for name, var in VARS.items():
        boot = pd.read_csv(Path(args.noise_dir) / f"bootstrap_{name}_median.csv", index_col=0)
        boot.index = pd.PeriodIndex(boot.index, freq="M")
        r_all = nf.trailing_variance(boot["se"]).reindex(x.index).ffill()
        sh = shares(x, var)
        iqr_all = x[f"{var}_r50_all"]
        for group in ["all"] + [g for gs in PARTITIONS.values() for g in gs]:
            y = x[f"{var}_med_{group}"]
            if group == "all":
                r = r_all
            else:
                ratio = (x[f"{var}_r50_{group}"] / iqr_all) ** 2
                r = r_all * ratio.shift(1).rolling(12, min_periods=3).mean() / sh[group]
            info.append({"series": name, "group": group, "share": sh.get(group, 1.0)})
            tasks.append((name, group, y, r, pump, args.variants))
    res = Parallel(n_jobs=args.jobs)(delayed(run_one)(*t) for t in tasks)
    table = pd.DataFrame([r for rows in res for r in rows]).merge(pd.DataFrame(info), on=["series", "group"])
    table.to_csv(out / "scores.csv", index=False)
    pd.set_option("display.width", 250)
    show = table[table.forecast.isin(["own past", "pump rule"] + [f"filter, {v}" for v in args.variants])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
