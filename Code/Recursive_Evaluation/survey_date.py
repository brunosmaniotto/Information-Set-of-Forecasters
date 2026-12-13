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
    the middle of each month), and from ALFRED by release date for food
    prices, the consumption deflator, wages, retail sales and unemployment;
  * market prices from FRED up to that day (stock prices, volatility, credit
    spread, the dollar, breakeven inflation from 2003);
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
    "food": ["food_"],
    "consumer_prices": ["cpi_", "core_", "pce_", "pcecore_"],
    "labor": ["unrate_", "emp_", "ahe_"],
    "activity": ["ip_", "hstarts_", "sales_"],
    "financial": ["y10_", "y2_", "y3m_", "slope_", "vix_", "stocks_", "baa_", "dollar_", "be5_", "be10_"],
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
    }, index=idx).sort_index()
    # Later months, from the survey's data site (same numbers where they overlap).
    update = path.with_name("michigan_medians_update.csv")
    if update.exists():
        new = pd.read_csv(update, index_col=0)
        new.index = pd.PeriodIndex(new.index, freq="M")
        out = pd.concat([out, new[new.index > out.index[-1]][out.columns]])
    return out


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
def _alfred(raw_dir: str, series: str) -> pd.DataFrame:
    """All vintages of a series from ALFRED (see fetch_alfred.py)."""
    frame = pd.read_csv(Path(raw_dir) / "monthly" / "alfred" / f"{series}.csv")
    frame["date"] = pd.PeriodIndex(frame["date"], freq="M")
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"])
    frame["realtime_end"] = pd.to_datetime(frame["realtime_end"].replace("9999-12-31", "2200-01-01"))
    return frame


def _alfred_asof(raw_dir: str, series: str, asof: pd.Timestamp) -> pd.Series:
    """The series as published on `asof`, by release date.

    Before the first archived vintage, that vintage is used and cut at the
    release lag of the consumer price index (mid-month for the month before).
    """
    frame = _alfred(raw_dir, series)
    first = frame["realtime_start"].min()
    if asof >= first:
        rows = frame[(frame["realtime_start"] <= asof) & (frame["realtime_end"] >= asof)]
        return pd.Series(rows["value"].to_numpy(), index=pd.PeriodIndex(rows["date"])).sort_index()
    rows = frame[frame["realtime_start"] == first]
    out = pd.Series(rows["value"].to_numpy(), index=pd.PeriodIndex(rows["date"])).sort_index()
    lag = 1 if asof.day >= VINTAGE_DAY else 2
    return out[out.index <= asof.to_period("M") - lag]


@lru_cache(maxsize=None)
def _fred_daily(raw_dir: str) -> pd.DataFrame:
    """Daily market series from FRED, which are not revised."""
    folder = Path(raw_dir) / "monthly" / "fred_daily"
    cols = {}
    for name, series in (("vix", "VIXCLS"), ("stocks", "NASDAQCOM"), ("baa", "BAA10Y"),
                         ("be5", "T5YIE"), ("be10", "T10YIE")):
        t = pd.read_csv(folder / f"{series}.csv", parse_dates=["date"]).set_index("date")["value"]
        cols[name] = t
    old = pd.read_csv(folder / "DTWEXB.csv", parse_dates=["date"]).set_index("date")["value"]
    new = pd.read_csv(folder / "DTWEXBGS.csv", parse_dates=["date"]).set_index("date")["value"]
    # The two broad dollar indexes overlap from 2006 to 2019; only log changes are used.
    cols["dollar_old"], cols["dollar_new"] = old, new
    return pd.DataFrame(cols).sort_index()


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
    folder = Path(raw_dir) / "surveys" / "spf"
    # inflation.xlsx is a later download of the same Philadelphia Fed file.
    newer = folder / "inflation.xlsx"
    sheet = pd.read_excel(newer if newer.exists() else folder / "spf10years.xlsx")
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
    market = _fred_daily(raw_dir)
    for col in ("vix", "baa", "be5", "be10"):
        now = _mean_between(market[col], start, end)
        out[f"{col}_level"] = now
        if include_now:
            out[f"{col}_chg"] = now - _mean_between(market[col], ref_start, ref_end)
    stocks_now = _mean_between(market["stocks"], start, end)
    if include_now:
        out["stocks_chg"] = 100 * np.log(stocks_now / _mean_between(market["stocks"], ref_start, ref_end))
        dollar = "dollar_new" if start >= pd.Timestamp("2006-06-01") else "dollar_old"
        out["dollar_chg"] = 100 * np.log(_mean_between(market[dollar], start, end)
                                         / _mean_between(market[dollar], ref_start, ref_end))
    out["stocks_chg_12m"] = 100 * np.log(stocks_now / _mean_between(market["stocks"], start - year, end - year))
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
    if (Path(raw_dir) / "monthly" / "alfred" / "UNRATE.csv").exists():
        u = _alfred_asof(raw_dir, "UNRATE", asof)
        for name, series in (("food", "CPIUFDSL"), ("pce", "PCEPI"), ("pcecore", "PCEPILFE"),
                             ("ahe", "AHETPI"), ("sales", "RSAFS")):
            log = np.log(_alfred_asof(raw_dir, series, asof))
            if len(log) < 14:
                continue
            out[f"{name}_yoy"] = 100 * (log.iloc[-1] - log.iloc[-13])
            out[f"{name}_3m_ann"] = 400 * (log.iloc[-1] - log.iloc[-4])
            if name == "food":
                out["food_1m_ann"] = 1200 * (log.iloc[-1] - log.iloc[-2])
                out["food_yoy_chg_3m"] = out["food_yoy"] - 100 * (log.iloc[-4] - log.iloc[-16])
    else:
        # Without the ALFRED files: the Philadelphia Fed archive has quarterly
        # vintages of the unemployment rate only. It is revised by a tenth at
        # most, so the latest vintage is used and cut at the release lag.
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

BEFORE_RELEASE = -1          # cutoff_day code: the day before the preliminary release
DEFAULT_RELEASE_DAY = 13     # for the few months whose report does not give its date


def load_release_days(raw_dir: str) -> pd.Series:
    """Day of the month on which each preliminary report was released, as read from the reports."""
    file = Path(raw_dir) / "surveys" / "michigan" / "michigan_preliminary_readings.csv"
    if not file.exists():
        raise FileNotFoundError(f"{file}: run run_preliminary --fetch to build it from the survey's reports")
    d = pd.read_csv(file, index_col=0)["release_day"]
    d.index = pd.PeriodIndex(d.index, freq="M")
    return d


@lru_cache(maxsize=None)
def michigan_features(data_dir: str, cutoff_day: int = CUTOFF_DAY,
                      sample_start: str = "1992-01", sample_end: str = "2025-12") -> pd.DataFrame:
    """Features known on day `cutoff_day` of each survey month.

    cutoff_day 0 is the last day of the month before: nothing from the survey
    month itself is used. cutoff_day BEFORE_RELEASE (-1) is the day before the
    survey's preliminary release of that month, a date that differs by month.
    """
    raw_dir = str(Path(data_dir) / "raw")
    months = pd.period_range(sample_start, sample_end, freq="M")
    release_day = load_release_days(raw_dir).reindex(months).fillna(DEFAULT_RELEASE_DAY) if cutoff_day == BEFORE_RELEASE else None
    spf = load_spf_levels(raw_dir)
    releases = load_spf_deadlines(raw_dir)["release"]
    rows = []
    for month in months:
        first = month.to_timestamp()
        prev_first = (month - 1).to_timestamp()
        prev_last = first - pd.Timedelta(days=1)
        if cutoff_day == BEFORE_RELEASE:
            asof = first + pd.Timedelta(days=int(release_day[month]) - 2)
        elif cutoff_day > 0:
            asof = min(first + pd.Timedelta(days=cutoff_day - 1), month.to_timestamp(how="end").normalize())
        else:
            asof = prev_last
        row = daily_block(raw_dir, prev_last, asof, prev_first - pd.Timedelta(days=1), prev_last,
                          include_now=cutoff_day != 0)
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
                           sample_start: str = "1992-01", sample_end: Optional[str] = None,
                           cutoff_day: int = CUTOFF_DAY,
                           categories: Optional[Sequence[str]] = None,
                           columns: Optional[Sequence[str]] = None) -> TargetData:
    y = load_michigan_monthly(str(Path(data_dir) / "raw"))[column].dropna()
    features = michigan_features(str(data_dir), cutoff_day, sample_start, sample_end or str(y.index[-1]))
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


# --------------------------------------------------------------------------
# Forecast errors, dated at the survey
# --------------------------------------------------------------------------

def realized_inflation(raw_dir: str, first_release: bool = False):
    """CPI inflation over the year after each month, and after each quarter.

    Monthly: the twelve-month change from month m to m + 12. Quarterly: the
    change in the quarterly average from quarter q to q + 4, which is what the
    SPF one-year forecast (the average of the four quarters after the survey
    quarter) refers to.

    By default both ends come from the latest vintage of the consumer price
    index. With first_release they come from the first monthly vintage that
    holds the last month of the year in question, so the realized figure is
    the one known when the year ended (months before the archive starts in
    November 1998 use its first vintage).
    """
    table = _rtdsm(raw_dir, "rtdsm_pcpimvmd.xlsx")

    def complete(col: pd.Series) -> pd.Series:
        """A vintage on consecutive months. A month that was never published
        (October 2025) is filled by interpolating the log index."""
        col = col.dropna()
        full = col.reindex(pd.period_range(col.index[0], col.index[-1], freq="M"))
        return np.exp(np.log(full).interpolate(limit_area="inside"))

    latest = complete(table[table.columns[-1]])
    if not first_release:
        monthly = 100 * (latest.shift(-12) / latest - 1)
        by_quarter = latest.groupby(latest.index.asfreq("Q"))
        quarterly_level = by_quarter.mean()[by_quarter.count() == 3]
        quarterly = 100 * (quarterly_level.shift(-4) / quarterly_level - 1)
        return monthly.dropna(), quarterly.dropna()

    def as_first_known(last_month: pd.Period) -> Optional[pd.Series]:
        if last_month + 1 < pd.Period("1998-11", freq="M"):
            col = complete(table[table.columns[0]])
            return col if last_month in col.index else None
        # Normally the vintage of the following month. When that vintage does
        # not hold the month (October 2025 was never published, and the later
        # vintages bracket it), the first of the next three that does.
        for ahead in range(1, 5):
            vintage = last_month + ahead
            name = f"PCPI{str(vintage.year)[2:]}M{vintage.month}"
            if name in table.columns:
                col = complete(table[name])
                if last_month in col.index:
                    return col
        return None

    monthly, quarterly = {}, {}
    for m in latest.index:
        col = as_first_known(m + 12)
        if col is not None and m in col.index:
            monthly[m] = 100 * (col[m + 12] / col[m] - 1)
    for q in sorted(set(latest.index.asfreq("Q"))):
        end = (q + 4).asfreq("M", how="end")
        col = as_first_known(end)
        if col is None:
            continue
        months_now = pd.period_range(q.asfreq("M", how="start"), q.asfreq("M", how="end"), freq="M")
        months_then = pd.period_range((q + 4).asfreq("M", how="start"), end, freq="M")
        now, then = col.reindex(months_now), col.reindex(months_then)
        if now.notna().all() and then.notna().all():     # a month can be missing (October 2025)
            quarterly[q] = 100 * (then.mean() / now.mean() - 1)
    return (pd.Series(monthly).sort_index(), pd.Series(quarterly).sort_index())


def _error_target_data(name: str, column: str, forecast: pd.Series, realized: pd.Series,
                       features: pd.DataFrame, delay: int, eval_start,
                       categories: Optional[Sequence[str]],
                       columns: Optional[Sequence[str]]) -> TargetData:
    """Error = survey forecast minus realized inflation, known `delay` periods later."""
    if categories is not None:
        features = features[[c for c in features.columns if category_of(c) in categories]]
    if columns is not None:
        features = features[list(columns)]
    error = (forecast - realized).dropna()
    frame = pd.DataFrame({"y": error.reindex(features.index)})
    frame["own_last_error"] = error.shift(delay).reindex(features.index)
    frame["own_survey_forecast"] = forecast.reindex(features.index)
    frame["own_survey_revision"] = (forecast - forecast.shift(1)).reindex(features.index)
    own_names = ["own_last_error", "own_survey_forecast", "own_survey_revision"]
    frame = frame.join(features).dropna(subset=["y"] + own_names)
    steps = np.diff(frame.index.asi8)
    if len(steps) and not np.all(steps == 1):
        raise ValueError(f"{name}: periods are not consecutive")
    names = list(features.columns)
    return TargetData(
        spec=TargetSpec(name, "", column, delay, "error", column),
        quarters=frame.index, y=frame["y"].to_numpy(float),
        X=frame[names].to_numpy(float), feature_names=names,
        own=frame[own_names].to_numpy(float), own_names=own_names,
        base=np.zeros(len(frame)), last_known=frame["own_last_error"].to_numpy(float),
        eval_start=int(np.searchsorted(frame.index, eval_start)),
    )


def build_michigan_error_monthly(data_dir: Path, eval_start: str = "2002-01",
                                 cutoff_day: int = CUTOFF_DAY,
                                 categories: Optional[Sequence[str]] = None,
                                 columns: Optional[Sequence[str]] = None,
                                 first_release: bool = False) -> TargetData:
    """Error of the Michigan one-year median, by survey month (known 13 months later)."""
    raw_dir = str(Path(data_dir) / "raw")
    forecast = load_michigan_monthly(raw_dir)["michigan_1yr"].dropna()
    realized, _ = realized_inflation(raw_dir, first_release)
    features = michigan_features(str(data_dir), cutoff_day)
    return _error_target_data("michigan_1yr_error_monthly", "michigan_1yr", forecast, realized,
                              features, 13, pd.Period(eval_start, freq="M"), categories, columns)


def build_spf_error_deadline(data_dir: Path, eval_start: str = "2002Q1", days_before: int = 0,
                             categories: Optional[Sequence[str]] = None,
                             columns: Optional[Sequence[str]] = None,
                             first_release: bool = False) -> TargetData:
    """Error of the SPF one-year median, by survey quarter (known 5 quarters later)."""
    raw_dir = str(Path(data_dir) / "raw")
    forecast = load_spf_levels(raw_dir)["spf_1yr"].dropna()
    _, realized = realized_inflation(raw_dir, first_release)
    features = spf_features(str(data_dir), "1992Q1", days_before)
    return _error_target_data("spf_1yr_error_deadline", "spf_1yr", forecast, realized,
                              features, 5, pd.Period(eval_start, freq="Q"), categories, columns)
