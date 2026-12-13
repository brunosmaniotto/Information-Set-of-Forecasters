"""Monthly household data with features dated to the survey month.

The Michigan survey is monthly and its final figure for month m is published
at the end of m. The information set built here is what could be known on
day CUTOFF_DAY of month m, before that release:

  * energy prices observed through CUTOFF_DAY of month m (EIA weekly retail
    gasoline, daily WTI). These are never revised, so they are real time by
    construction;
  * consumer prices and unemployment from the Philadelphia Fed real-time data
    set, using the vintage of month m (data through m - 1 at best);
  * the survey's own past through m - 1.

Raw files are read from Input/Data/raw/monthly (see download notes in the
module docstring of run_monthly).
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .design import TargetData, TargetSpec

CUTOFF_DAY = 21
MONTH_NAMES = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}


def load_michigan_monthly(raw_dir: Path) -> pd.DataFrame:
    """Median expected price change, next year and next five years, by month."""
    path = Path(raw_dir) / "surveys" / "michigan" / "michigan_inflation_expectations.xls"
    sheet = pd.read_excel(path, header=None)
    rows = sheet[sheet[0].isin(MONTH_NAMES)]
    idx = pd.PeriodIndex(
        [pd.Period(year=int(y), month=MONTH_NAMES[m], freq="M") for m, y in zip(rows[0], rows[1])])
    out = pd.DataFrame({
        "michigan_1yr": pd.to_numeric(rows[2], errors="coerce").to_numpy(),
        "michigan_5yr": pd.to_numeric(rows[3], errors="coerce").to_numpy(),
    }, index=idx)
    return out.sort_index()


def _eia_series(path: Path) -> pd.Series:
    sheet = pd.read_excel(path, sheet_name="Data 1", header=None, skiprows=3)
    s = pd.Series(pd.to_numeric(sheet[1], errors="coerce").to_numpy(),
                  index=pd.to_datetime(sheet[0])).dropna()
    return s.sort_index()


def _within_month(series: pd.Series, cutoff_day: int) -> pd.DataFrame:
    """Average through the cutoff day of each month, and the full-month average."""
    frame = pd.DataFrame({"v": series})
    frame["month"] = frame.index.to_period("M")
    early = frame[frame.index.day <= cutoff_day].groupby("month")["v"].mean()
    full = frame.groupby("month")["v"].mean()
    return pd.DataFrame({"early": early, "full": full})


def energy_features(raw_dir: Path, cutoff_day: int = CUTOFF_DAY) -> pd.DataFrame:
    """Energy price features known on the cutoff day of each month."""
    monthly_dir = Path(raw_dir) / "monthly"
    out = {}
    for name, file in (("gas", "eia_gasoline_regular_weekly.xls"), ("wti", "eia_wti_daily.xls")):
        m = _within_month(_eia_series(monthly_dir / file), cutoff_day)
        now, full = np.log(m["early"]), np.log(m["full"])
        out[f"{name}_chg_1m"] = 100 * (now - full.shift(1))          # news since last month
        out[f"{name}_chg_3m"] = 100 * (now - full.shift(3))
        out[f"{name}_chg_12m"] = 100 * (now - full.shift(12))
        out[f"{name}_prev_chg_1m"] = 100 * (full.shift(1) - full.shift(2))
    out["gas_level_real_proxy"] = 100 * (np.log(_within_month(
        _eia_series(monthly_dir / "eia_gasoline_regular_weekly.xls"), cutoff_day)["early"])
        - np.log(_within_month(_eia_series(monthly_dir / "eia_gasoline_regular_weekly.xls"),
                               cutoff_day)["full"]).rolling(36).mean().shift(1))
    return pd.DataFrame(out)


def _vintage_column(columns: List[str], prefix: str, month: pd.Period, quarterly: bool) -> Optional[str]:
    """Name of the vintage available in `month` (the earliest one before the archive starts)."""
    if quarterly:
        # Quarterly vintages are dated mid-quarter: usable from the second month on.
        q = month.asfreq("Q") if month.month % 3 != 1 else month.asfreq("Q") - 1
        name = f"{prefix}{str(q.year)[2:]}Q{q.quarter}"
    else:
        name = f"{prefix}{str(month.year)[2:]}M{month.month}"
    if name in columns:
        return name
    return None


def realtime_features(raw_dir: Path, months: pd.PeriodIndex) -> pd.DataFrame:
    """Consumer price and unemployment features from the vintage of each month.

    Before the vintage archive starts (November 1998 for prices) the first
    vintage is used, which is the usual treatment and matters little for the
    consumer price index.
    """
    monthly_dir = Path(raw_dir) / "monthly"
    specs = [("cpi", "rtdsm_pcpimvmd.xlsx", "PCPI", False),
             ("cpi_core", "rtdsm_pcpixmvmd.xlsx", "PCPIX", False),
             ("unrate", "rtdsm_rucqvmd.xlsx", "RUC", True)]
    out: Dict[str, List[float]] = {}
    for name, file, prefix, quarterly in specs:
        table = pd.read_excel(monthly_dir / file)
        table.index = pd.PeriodIndex(table["DATE"].astype(str).str.replace(":", "-"), freq="M")
        cols = [c for c in table.columns if c != "DATE"]
        first = cols[0]
        feats = {k: [] for k in (
            [f"{name}_yoy", f"{name}_3m_ann", f"{name}_1m", f"{name}_yoy_chg"] if name != "unrate"
            else ["unrate_level", "unrate_chg_3m", "unrate_chg_12m"])}
        for month in months:
            col = _vintage_column(cols, prefix, month, quarterly) or first
            series = table[col].dropna()
            series = series[series.index < month]          # nothing dated in or after the month
            if name == "unrate":
                feats["unrate_level"].append(series.iloc[-1])
                feats["unrate_chg_3m"].append(series.iloc[-1] - series.iloc[-4])
                feats["unrate_chg_12m"].append(series.iloc[-1] - series.iloc[-13])
            else:
                log = np.log(series)
                yoy = 100 * (log.iloc[-1] - log.iloc[-13])
                feats[f"{name}_yoy"].append(yoy)
                feats[f"{name}_3m_ann"].append(400 * (log.iloc[-1] - log.iloc[-4]))
                feats[f"{name}_1m"].append(1200 * (log.iloc[-1] - log.iloc[-2]))
                feats[f"{name}_yoy_chg"].append(yoy - 100 * (log.iloc[-2] - log.iloc[-14]))
        out.update(feats)
    return pd.DataFrame(out, index=months)


MONTHLY_CATEGORIES = {
    "energy": ["gas_", "wti_"],
    "consumer_prices": ["cpi_"],
    "labor": ["unrate_"],
}


def monthly_category(name: str) -> str:
    for category, prefixes in MONTHLY_CATEGORIES.items():
        if any(name.startswith(p) for p in prefixes):
            return category
    return "other"


def build_monthly_target(column: str, data_dir: Path, eval_start: str = "2002-01",
                         sample_start: str = "1992-01", cutoff_day: int = CUTOFF_DAY,
                         categories: Optional[List[str]] = None) -> TargetData:
    """Monthly Michigan target with features known on the cutoff day of the month."""
    raw_dir = Path(data_dir) / "raw"
    survey = load_michigan_monthly(raw_dir)
    y = survey[column].dropna()
    months = y.index[y.index >= pd.Period(sample_start, freq="M")]
    features = energy_features(raw_dir, cutoff_day).reindex(months).join(
        realtime_features(raw_dir, months))
    if categories is not None:
        features = features[[c for c in features.columns if monthly_category(c) in categories]]
    frame = pd.DataFrame({"y": y.reindex(months)})
    frame["own_lag"] = y.shift(1).reindex(months)
    frame["own_lag_change"] = (y.shift(1) - y.shift(2)).reindex(months)
    frame = frame.join(features).dropna(subset=["y", "own_lag", "own_lag_change"])
    names = list(features.columns)
    spec = TargetSpec(f"{column}_monthly", "michigan_inflation_expectations.xls", column, 1, "level")
    return TargetData(
        spec=spec, quarters=frame.index, y=frame["y"].to_numpy(float),
        X=frame[names].to_numpy(float), feature_names=names,
        own=frame[["own_lag", "own_lag_change"]].to_numpy(float),
        own_names=["own_lag", "own_lag_change"],
        base=frame["own_lag"].to_numpy(float), last_known=frame["own_lag"].to_numpy(float),
        eval_start=int(np.searchsorted(frame.index, pd.Period(eval_start, freq="M"))),
    )
