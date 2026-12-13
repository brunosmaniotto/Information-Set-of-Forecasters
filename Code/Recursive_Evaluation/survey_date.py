"""Information sets dated to the day a survey is taken.

The quarterly feature file gives a survey taken in quarter t the data of
quarter t - 1. That is a real-time information set, but an old one: the
Michigan survey interviews households through the month, and the Survey of
Professional Forecasters has a deadline in the middle of the quarter. This
module rebuilds the features as they stood on a given day:

  * prices that are never revised, observed up to that day: retail gasoline
    and diesel (EIA, weekly), crude oil (EIA, daily), Treasury yields (daily);
  * macro releases from the Philadelphia Fed real-time data set, using the
    vintage that existed on that day (monthly vintages show the data as of
    the middle of each month); the unemployment rate is the exception, see
    release_block;
  * two indexes of newspaper content up to that day: economic policy
    uncertainty (Baker, Bloom and Davis) and news sentiment (San Francisco
    Fed). The articles were public on the day; the indexes were built later;
  * the other survey, as last published before that day;
  * the survey's own past.

Two targets are built on it: the Michigan median by month (features on day
`cutoff_day` of the survey month) and the SPF median by quarter (features on
the survey's true deadline date).

Raw files are in Input/Data/raw/monthly. Sources: eia.gov (pet_pri_gnd,
pet_pri_spt), home.treasury.gov (daily Treasury par yield curve rates),
philadelphiafed.org (real-time data set; SPF deadline dates),
policyuncertainty.com (daily index), frbsf.org (daily news sentiment).
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .design import TargetData, TargetSpec

CUTOFF_DAY = 21
VINTAGE_DAY = 15          # monthly vintages show the data as of mid-month
MONTH_NAMES = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}

CATEGORIES = {
    "energy": ["gas_", "wti_", "diesel_"],
    "consumer_prices": ["cpi_", "core_"],
    "labor": ["unrate_", "emp_"],
    "activity": ["ip_", "hstarts_"],
    "financial": ["y10_", "y2_", "y3m_", "slope_"],
    "other_survey": ["spf_", "mich_"],
    "news": ["epu_", "sent_"],
}


def category_of(name: str) -> str:
    for category, prefixes in CATEGORIES.items():
        if any(name.startswith(p) for p in prefixes):
            return category
    return "other"


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_michigan_monthly(raw_dir: str) -> pd.DataFrame:
    """Published medians, next year and next five years, by month."""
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


@lru_cache(maxsize=None)
def _eia(raw_dir: str, file: str) -> pd.Series:
    sheet = pd.read_excel(Path(raw_dir) / "monthly" / file, sheet_name="Data 1",
                          header=None, skiprows=3)
    s = pd.Series(pd.to_numeric(sheet[1], errors="coerce").to_numpy(),
                  index=pd.to_datetime(sheet[0])).dropna()
    return s[s > 0].sort_index()


@lru_cache(maxsize=None)
def _treasury(raw_dir: str) -> pd.DataFrame:
    frames = []
    for path in sorted((Path(raw_dir) / "monthly" / "treasury").glob("*.csv")):
        t = pd.read_csv(path)
        t.index = pd.to_datetime(t["Date"], format="%m/%d/%Y")
        frames.append(t[["3 Mo", "2 Yr", "10 Yr"]].apply(pd.to_numeric, errors="coerce"))
    out = pd.concat(frames).sort_index()
    out.columns = ["y3m", "y2", "y10"]
    return out


@lru_cache(maxsize=None)
def _news(raw_dir: str) -> pd.DataFrame:
    """Daily newspaper indexes: log policy uncertainty and news sentiment."""
    folder = Path(raw_dir) / "monthly"
    epu = pd.read_csv(folder / "epu_daily.csv")
    epu.index = pd.to_datetime(dict(year=epu["year"], month=epu["month"], day=epu["day"]))
    sent = pd.read_excel(folder / "frbsf_news_sentiment.xlsx", sheet_name="Data", engine="calamine")
    sent.index = pd.to_datetime(sent["date"])
    return pd.DataFrame({"epu": np.log(epu["daily_policy_index"].clip(lower=1.0)),
                         "sent": sent["News Sentiment"]}).sort_index()


@lru_cache(maxsize=None)
def _rtdsm(raw_dir: str, file: str) -> pd.DataFrame:
    table = pd.read_excel(Path(raw_dir) / "monthly" / file, engine="calamine")
    table.index = pd.PeriodIndex(table["DATE"].astype(str).str.replace(":", "-"), freq="M")
    return table.drop(columns="DATE").apply(pd.to_numeric, errors="coerce")


@lru_cache(maxsize=None)
def load_spf_levels(raw_dir: str) -> pd.DataFrame:
    """SPF median CPI inflation forecasts by survey quarter.

    spf_1yr is the forecast for the next four quarters (INFCPI1YR) and
    spf_10yr the forecast for the next ten years (INFCPI10YR), both from the
    Philadelphia Fed's inflation file. The processed file survey_levels.csv
    is not used: its column spf_10yr holds INFCPI1YR and its column spf_1yr
    the mean forecast for the single quarter four quarters ahead (CPI6).
    """
    sheet = pd.read_excel(Path(raw_dir) / "surveys" / "spf" / "spf10years.xlsx")
    idx = pd.PeriodIndex([pd.Period(f"{int(y)}Q{int(q)}", freq="Q")
                          for y, q in zip(sheet["YEAR"], sheet["QUARTER"])])
    out = pd.DataFrame({
        "spf_1yr": pd.to_numeric(sheet["INFCPI1YR"], errors="coerce").to_numpy(),
        "spf_10yr": pd.to_numeric(sheet["INFCPI10YR"], errors="coerce").to_numpy(),
    }, index=idx)
    return out.sort_index()


@lru_cache(maxsize=None)
def load_spf_deadlines(raw_dir: str) -> pd.DataFrame:
    """True deadline and release date of each SPF survey, by survey quarter."""
    rows, year = [], None
    for line in (Path(raw_dir) / "monthly" / "spf_release_dates.txt").read_text().splitlines():
        parts = line.replace("*", "").split()
        if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 4 and parts[1].startswith("Q"):
            year, parts = int(parts[0]), parts[1:]
        if year and len(parts) >= 3 and parts[0] in ("Q1", "Q2", "Q3", "Q4") and "/" in parts[1]:
            rows.append((pd.Period(f"{year}{parts[0]}", freq="Q"),
                         pd.to_datetime(parts[1], format="%m/%d/%y"),
                         pd.to_datetime(parts[2], format="%m/%d/%y")))
    out = pd.DataFrame(rows, columns=["quarter", "deadline", "release"]).set_index("quarter")
    return out[~out.index.duplicated()]


# --------------------------------------------------------------------------
# Feature blocks as of a day
# --------------------------------------------------------------------------

def _mean_between(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Mean of the observations dated in (start, end]."""
    window = series[(series.index > start) & (series.index <= end)]
    return float(window.mean()) if len(window) else np.nan


def _vintage(table: pd.DataFrame, prefix: str, asof: pd.Timestamp, quarterly: bool) -> pd.Series:
    """The series as it stood on `asof`.

    Monthly vintages are dated mid-month, so the vintage of the current month
    is used from day VINTAGE_DAY on and the previous one before. Quarterly
    vintages are dated mid-quarter. Before the archive starts the first
    vintage is used (CPI: November 1998), cut at the release lag.
    """
    month = asof.to_period("M")
    if quarterly:
        mid = (month.asfreq("Q").asfreq("M", how="start") + 1).to_timestamp() + pd.Timedelta(days=VINTAGE_DAY - 1)
        q = month.asfreq("Q") if asof >= mid else month.asfreq("Q") - 1
        name = f"{prefix}{str(q.year)[2:]}Q{q.quarter}"
    else:
        m = month if asof.day >= VINTAGE_DAY else month - 1
        name = f"{prefix}{str(m.year)[2:]}M{m.month}"
    if name in table.columns:
        return table[name].dropna()
    first = table[table.columns[0]].dropna()
    lag = 1 if asof.day >= VINTAGE_DAY else 2
    return first[first.index <= month - lag]


def daily_block(raw_dir: str, now_start: pd.Timestamp, now_end: pd.Timestamp,
                ref_start: pd.Timestamp, ref_end: pd.Timestamp,
                include_now: bool = True) -> Dict[str, float]:
    """Unrevised prices and yields.

    `now` is the period the current survey can see (now_start, now_end];
    `ref` is the period the previous survey saw. With include_now False only
    changes up to the reference period are returned.
    """
    out: Dict[str, float] = {}
    year = pd.Timedelta(days=365)
    for name, file in (("gas", "eia_gasoline_regular_weekly.xls"),
                       ("wti", "eia_wti_daily.xls"), ("diesel", "eia_diesel_weekly.xls")):
        s = _eia(raw_dir, file)
        ref = _mean_between(s, ref_start, ref_end)
        before = _mean_between(s, ref_start - (ref_end - ref_start), ref_start)
        out[f"{name}_prev_chg"] = 100 * np.log(ref / before)
        if name == "diesel":
            if include_now:
                out["diesel_chg"] = 100 * np.log(_mean_between(s, now_start, now_end) / ref)
            continue
        end = now_end if include_now else ref_end
        start = now_start if include_now else ref_start
        now = _mean_between(s, start, end)
        if include_now:
            out[f"{name}_chg"] = 100 * np.log(now / ref)
            if name == "gas":
                out["gas_chg_usd"] = now - ref
                out["gas_chg_up"] = max(out["gas_chg"], 0.0)
        out[f"{name}_chg_12m"] = 100 * np.log(now / _mean_between(s, start - year, end - year))
        out[f"{name}_vs_3yr"] = 100 * np.log(now / _mean_between(s, end - 3 * year, end))
    t = _treasury(raw_dir)
    end = now_end if include_now else ref_end
    start = now_start if include_now else ref_start
    for col in ("y10", "y2"):
        now = _mean_between(t[col], start, end)
        out[f"{col}_level"] = now
        if include_now:
            out[f"{col}_chg"] = now - _mean_between(t[col], ref_start, ref_end)
    out["slope_10y_3m"] = out["y10_level"] - _mean_between(t["y3m"], start, end)
    news = _news(raw_dir)
    for col in ("epu", "sent"):
        now = _mean_between(news[col], start, end)
        out[f"{col}_level"] = now
        if include_now:
            out[f"{col}_chg"] = now - _mean_between(news[col], ref_start, ref_end)
    return out


def release_block(raw_dir: str, asof: pd.Timestamp) -> Dict[str, float]:
    """Macro releases as they stood on `asof`."""
    out: Dict[str, float] = {}
    for name, file, prefix in (("cpi", "rtdsm_pcpimvmd.xlsx", "PCPI"),
                               ("core", "rtdsm_pcpixmvmd.xlsx", "PCPIX")):
        log = np.log(_vintage(_rtdsm(raw_dir, file), prefix, asof, False))
        yoy = 100 * (log.iloc[-1] - log.iloc[-13])
        out[f"{name}_yoy"] = yoy
        out[f"{name}_3m_ann"] = 400 * (log.iloc[-1] - log.iloc[-4])
        out[f"{name}_1m_ann"] = 1200 * (log.iloc[-1] - log.iloc[-2])
        out[f"{name}_yoy_chg_1m"] = yoy - 100 * (log.iloc[-2] - log.iloc[-14])
        out[f"{name}_yoy_chg_3m"] = yoy - 100 * (log.iloc[-4] - log.iloc[-16])
    # Unemployment: the archive has quarterly vintages only, which would
    # withhold up to three released months. The rate is revised by a tenth
    # at most (seasonal factors), so the latest vintage is used and cut at
    # the release lag: month m - 1 is known from the second week of month m.
    table = _rtdsm(raw_dir, "rtdsm_rucqvmd.xlsx")
    u = table[table.columns[-1]].dropna()
    u = u[u.index <= asof.to_period("M") - (1 if asof.day >= 8 else 2)]
    out["unrate_level"] = u.iloc[-1]
    out["unrate_chg_3m"] = u.iloc[-1] - u.iloc[-4]
    out["unrate_chg_12m"] = u.iloc[-1] - u.iloc[-13]
    for name, file, prefix in (("emp", "rtdsm_employmvmd.xlsx", "EMPLOY"),
                               ("ip", "rtdsm_iptmvmd.xlsx", "IPT"),
                               ("hstarts", "rtdsm_hstartsmvmd.xlsx", "HSTARTS")):
        log = np.log(_vintage(_rtdsm(raw_dir, file), prefix, asof, False))
        out[f"{name}_3m_ann"] = 400 * (log.iloc[-1] - log.iloc[-4])
        out[f"{name}_yoy"] = 100 * (log.iloc[-1] - log.iloc[-13])
    return out


def _frame(rows: List[Dict[str, float]], index) -> pd.DataFrame:
    return pd.DataFrame(rows, index=index).replace([np.inf, -np.inf], np.nan)


def _target_data(name: str, column: str, y: pd.Series, features: pd.DataFrame,
                 eval_start, categories: Optional[Sequence[str]],
                 columns: Optional[Sequence[str]]) -> TargetData:
    if categories is not None:
        features = features[[c for c in features.columns if category_of(c) in categories]]
    if columns is not None:
        features = features[list(columns)]
    frame = pd.DataFrame({"y": y.reindex(features.index)})
    frame["own_lag"] = y.shift(1).reindex(features.index)
    frame["own_lag_change"] = (y.shift(1) - y.shift(2)).reindex(features.index)
    frame = frame.join(features).dropna(subset=["y", "own_lag", "own_lag_change"])
    steps = np.diff(frame.index.asi8)
    if len(steps) and not np.all(steps == 1):
        raise ValueError(f"{name}: periods are not consecutive")
    names = list(features.columns)
    return TargetData(
        spec=TargetSpec(name, "", column, 1, "level"),
        quarters=frame.index, y=frame["y"].to_numpy(float),
        X=frame[names].to_numpy(float), feature_names=names,
        own=frame[["own_lag", "own_lag_change"]].to_numpy(float),
        own_names=["own_lag", "own_lag_change"],
        base=frame["own_lag"].to_numpy(float), last_known=frame["own_lag"].to_numpy(float),
        eval_start=int(np.searchsorted(frame.index, eval_start)),
    )


# --------------------------------------------------------------------------
# Michigan, by month
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def michigan_features(data_dir: str, cutoff_day: int = CUTOFF_DAY,
                      sample_start: str = "1992-01", sample_end: str = "2025-12") -> pd.DataFrame:
    """Features known on day `cutoff_day` of each survey month.

    cutoff_day 0 is the last day of the month before: nothing from the survey
    month itself is used.
    """
    raw_dir = str(Path(data_dir) / "raw")
    months = pd.period_range(sample_start, sample_end, freq="M")
    spf = load_spf_levels(raw_dir)
    releases = load_spf_deadlines(raw_dir)["release"]
    rows = []
    for month in months:
        first = month.to_timestamp()
        prev_first = (month - 1).to_timestamp()
        prev_last = first - pd.Timedelta(days=1)
        if cutoff_day > 0:
            asof = min(first + pd.Timedelta(days=cutoff_day - 1), month.to_timestamp(how="end").normalize())
        else:
            asof = prev_last
        row = daily_block(raw_dir, prev_last, asof, prev_first - pd.Timedelta(days=1), prev_last,
                          include_now=cutoff_day > 0)
        row.update(release_block(raw_dir, asof))
        known = releases[releases <= asof].index
        known = [q for q in known if q in spf.index and np.isfinite(spf.loc[q, "spf_1yr"])]
        if len(known) >= 2:
            row["spf_1yr_latest"] = spf.loc[known[-1], "spf_1yr"]
            row["spf_1yr_latest_chg"] = spf.loc[known[-1], "spf_1yr"] - spf.loc[known[-2], "spf_1yr"]
            row["spf_10yr_latest"] = spf.loc[known[-1], "spf_10yr"]
        rows.append(row)
    return _frame(rows, months)


def build_michigan_monthly(column: str, data_dir: Path, eval_start: str = "2002-01",
                           sample_start: str = "1992-01", sample_end: str = "2025-12",
                           cutoff_day: int = CUTOFF_DAY,
                           categories: Optional[Sequence[str]] = None,
                           columns: Optional[Sequence[str]] = None) -> TargetData:
    y = load_michigan_monthly(str(Path(data_dir) / "raw"))[column].dropna()
    features = michigan_features(str(data_dir), cutoff_day, sample_start, sample_end)
    return _target_data(f"{column}_monthly", column, y, features,
                        pd.Period(eval_start, freq="M"), categories, columns)


# --------------------------------------------------------------------------
# SPF, by quarter, at the survey deadline
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def spf_features(data_dir: str, sample_start: str = "1992Q1", days_before: int = 0) -> pd.DataFrame:
    """Features known on the true deadline date of each survey.

    The reference period is the two weeks before the previous deadline, the
    current period the two weeks before this one.
    """
    raw_dir = str(Path(data_dir) / "raw")
    deadlines = load_spf_deadlines(raw_dir)["deadline"]
    michigan = load_michigan_monthly(raw_dir)["michigan_1yr"].dropna()
    quarters = [q for q in deadlines.index if q >= pd.Period(sample_start, freq="Q") and (q - 1) in deadlines.index]
    two_weeks = pd.Timedelta(days=14)
    rows = []
    for q in quarters:
        asof = deadlines[q] - pd.Timedelta(days=days_before)
        prev = deadlines[q - 1]
        row = daily_block(raw_dir, asof - two_weeks, asof, prev - two_weeks, prev)
        row.update(release_block(raw_dir, asof))
        # Michigan: final figures of the months that ended before the deadline.
        last = asof.to_period("M") - 1
        at_prev = prev.to_period("M") - 1
        if last in michigan.index and at_prev in michigan.index:
            row["mich_1yr_latest"] = michigan[last]
            row["mich_1yr_chg_since_last_survey"] = michigan[last] - michigan[at_prev]
        rows.append(row)
    return _frame(rows, pd.PeriodIndex(quarters, freq="Q"))


def build_spf_deadline(column: str, data_dir: Path, eval_start: str = "2002Q1",
                       sample_start: str = "1992Q1", days_before: int = 0,
                       categories: Optional[Sequence[str]] = None,
                       columns: Optional[Sequence[str]] = None) -> TargetData:
    y = load_spf_levels(str(Path(data_dir) / "raw"))[column].dropna()
    features = spf_features(str(data_dir), sample_start, days_before)
    features = features[features.index <= y.index[-1]]
    return _target_data(f"{column}_deadline", column, y, features,
                        pd.Period(eval_start, freq="Q"), categories, columns)
