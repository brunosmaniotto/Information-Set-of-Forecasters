"""Tests for the information set dated to the survey day."""

import numpy as np
import pandas as pd
import pytest

from Code.Recursive_Evaluation import survey_date as sd
from Code.Recursive_Evaluation.engine import LeastSquares


def _daily(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2000-01-01", "2010-12-31", freq="D")
    return pd.Series(np.exp(np.cumsum(rng.normal(scale=0.01, size=len(days)))), index=days)


def _vintage_table(prefix, seed=0):
    """Monthly vintages 2003M1..2010M12 of a series that is revised each month."""
    rng = np.random.default_rng(seed)
    obs = pd.period_range("1995-01", "2010-12", freq="M")
    base = np.exp(np.cumsum(rng.normal(0.002, 0.003, len(obs))))
    table = {}
    for v in pd.period_range("2003-01", "2010-12", freq="M"):
        col = base * (1 + rng.normal(scale=1e-3, size=len(obs)))
        col[obs >= v] = np.nan                     # vintage v holds data through v - 1
        table[f"{prefix}{str(v.year)[2:]}M{v.month}"] = col
    return pd.DataFrame(table, index=obs)


@pytest.fixture
def fake_sources(monkeypatch):
    prices = {"eia_gasoline_regular_weekly.xls": _daily(1), "eia_wti_daily.xls": _daily(2),
              "eia_diesel_weekly.xls": _daily(3)}
    yields = pd.DataFrame({"y3m": _daily(4), "y2": _daily(5), "y10": _daily(6)})
    tables = {"rtdsm_pcpimvmd.xlsx": _vintage_table("PCPI", 1),
              "rtdsm_pcpixmvmd.xlsx": _vintage_table("PCPIX", 2),
              "rtdsm_rucqvmd.xlsx": _vintage_table("RUC", 3),
              "rtdsm_employmvmd.xlsx": _vintage_table("EMPLOY", 4),
              "rtdsm_iptmvmd.xlsx": _vintage_table("IPT", 5),
              "rtdsm_hstartsmvmd.xlsx": _vintage_table("HSTARTS", 6)}
    monkeypatch.setattr(sd, "_eia", lambda raw_dir, file: prices[file])
    monkeypatch.setattr(sd, "_treasury", lambda raw_dir: yields)
    news = pd.DataFrame({"epu": np.log(_daily(7)), "sent": np.log(_daily(8))})
    market = pd.DataFrame({k: _daily(20 + i) for i, k in enumerate(
        ["vix", "stocks", "baa", "be5", "be10", "dollar_old", "dollar_new"])})
    monkeypatch.setattr(sd, "_fred_daily", lambda raw_dir: market)
    monkeypatch.setattr(sd, "_news", lambda raw_dir: news)
    monkeypatch.setattr(sd, "_rtdsm", lambda raw_dir, file: tables[file])
    return prices, [yields, news, market], tables


def test_mean_between_is_open_at_the_start_and_closed_at_the_end():
    s = pd.Series([1.0, 2.0, 4.0], index=pd.to_datetime(["2005-01-01", "2005-01-02", "2005-01-03"]))
    assert sd._mean_between(s, pd.Timestamp("2005-01-01"), pd.Timestamp("2005-01-03")) == 3.0
    assert np.isnan(sd._mean_between(s, pd.Timestamp("2005-01-03"), pd.Timestamp("2005-01-09")))


def test_vintage_of_the_month_is_used_from_mid_month_only():
    table = _vintage_table("PCPI")
    early = sd._vintage(table, "PCPI", pd.Timestamp("2006-05-14"), False)
    late = sd._vintage(table, "PCPI", pd.Timestamp("2006-05-15"), False)
    assert early.index[-1] == pd.Period("2006-03", freq="M")      # April vintage
    assert late.index[-1] == pd.Period("2006-04", freq="M")       # May vintage
    assert late.iloc[-2] == table["PCPI06M5"].dropna().iloc[-2]


def test_before_the_archive_the_first_vintage_is_cut_at_the_release_lag():
    table = _vintage_table("PCPI")
    series = sd._vintage(table, "PCPI", pd.Timestamp("2001-07-20"), False)
    assert series.index[-1] == pd.Period("2001-06", freq="M")
    series = sd._vintage(table, "PCPI", pd.Timestamp("2001-07-10"), False)
    assert series.index[-1] == pd.Period("2001-05", freq="M")


def test_daily_block_ignores_everything_after_the_cutoff(fake_sources):
    prices, daily_frames, _ = fake_sources
    asof = pd.Timestamp("2006-05-21")
    args = ("raw", pd.Timestamp("2006-04-30"), asof, pd.Timestamp("2006-03-31"), pd.Timestamp("2006-04-30"))
    before = sd.daily_block(*args)
    for s in prices.values():
        s[s.index > asof] *= 5.0
    for frame in daily_frames:
        frame[frame.index > asof] += 3.0
    after = sd.daily_block(*args)
    assert before == after
    prices["eia_gasoline_regular_weekly.xls"][asof] *= 2.0
    assert sd.daily_block(*args)["gas_chg"] != before["gas_chg"]


def test_daily_block_measures_the_change_from_the_reference_period(fake_sources):
    prices, _, _ = fake_sources
    gas = prices["eia_gasoline_regular_weekly.xls"]
    gas[:] = 2.0
    gas[gas.index > pd.Timestamp("2006-04-30")] = 2.2
    block = sd.daily_block("raw", pd.Timestamp("2006-04-30"), pd.Timestamp("2006-05-21"),
                           pd.Timestamp("2006-03-31"), pd.Timestamp("2006-04-30"))
    assert block["gas_chg"] == pytest.approx(100 * np.log(1.1))
    assert block["gas_chg_usd"] == pytest.approx(0.2)
    assert block["gas_prev_chg"] == pytest.approx(0.0)


def test_release_block_ignores_later_vintages_and_later_data(fake_sources):
    _, _, tables = fake_sources
    asof = pd.Timestamp("2006-05-21")
    before = sd.release_block("raw", asof)
    for name, table in tables.items():
        if name == "rtdsm_rucqvmd.xlsx":
            # Latest vintage is used for unemployment: change the months not yet released.
            table.loc[table.index >= pd.Period("2006-05", freq="M")] = 99.0
        else:
            current = [i for i, c in enumerate(table.columns) if c.endswith("06M5")][0]
            table.iloc[:, current + 1:] = 99.0
    assert sd.release_block("raw", asof) == before


def test_spf_deadlines_are_read_by_survey_quarter(tmp_path):
    (tmp_path / "monthly").mkdir()
    (tmp_path / "monthly" / "spf_release_dates.txt").write_text(
        "Survey   True Deadline Date   News Release Date\n\n"
        "2008 Q3             8/7/08              8/12/08\n"
        "     Q4             11/10/08**          11/17/08**\n\n"
        "2009 Q1             2/10/09             2/13/09\n")
    sd.load_spf_deadlines.cache_clear()
    table = sd.load_spf_deadlines(str(tmp_path))
    assert table.loc[pd.Period("2008Q4", freq="Q"), "deadline"] == pd.Timestamp("2008-11-10")
    assert table.loc[pd.Period("2009Q1", freq="Q"), "release"] == pd.Timestamp("2009-02-13")
    assert len(table) == 3


def test_ten_year_loader_takes_the_ten_year_column(tmp_path):
    from Code.Data_Pipeline.process_targets import load_spf_10yr
    folder = tmp_path / "surveys" / "spf"
    folder.mkdir(parents=True)
    pd.DataFrame({"YEAR": [2008, 2008], "QUARTER": [3, 4], "INFPGDP1YR": [2.2, 1.9],
                  "INFCPI1YR": [2.5, 1.8], "INFCPI10YR": [2.5, 2.5]}).to_excel(
        folder / "spf10years.xlsx", index=False)
    out = load_spf_10yr(tmp_path)
    assert list(out["spf_10yr"]) == [2.5, 2.5]


def test_least_squares_recovers_a_known_line():
    x = np.arange(10.0).reshape(-1, 1)
    model = LeastSquares().fit(x, 1.5 + 2.0 * x[:, 0])
    assert model.predict(np.array([[20.0]]))[0] == pytest.approx(41.5)


def test_alfred_series_is_read_as_of_the_release_date(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "date": pd.PeriodIndex(["2006-03", "2006-04", "2006-03", "2006-04", "2006-05"], freq="M"),
        "realtime_start": pd.to_datetime(["2006-05-17", "2006-05-17", "2006-06-14", "2006-06-14", "2006-06-14"]),
        "realtime_end": pd.to_datetime(["2006-06-13", "2006-06-13", "2200-01-01", "2200-01-01", "2200-01-01"]),
        "value": [100.0, 101.0, 100.5, 101.5, 102.0]})
    monkeypatch.setattr(sd, "_alfred", lambda raw_dir, series: frame)
    before = sd._alfred_asof("raw", "X", pd.Timestamp("2006-06-13"))
    after = sd._alfred_asof("raw", "X", pd.Timestamp("2006-06-14"))
    assert list(before) == [100.0, 101.0]
    assert list(after) == [100.5, 101.5, 102.0]
    early = sd._alfred_asof("raw", "X", pd.Timestamp("2006-05-01"))    # before the archive
    assert list(early) == [100.0]


def test_first_release_inflation_uses_the_vintage_of_the_year_end(monkeypatch):
    obs = pd.period_range("1997-01", "2005-12", freq="M")
    table = {}
    for v in pd.period_range("1998-11", "2006-01", freq="M"):
        col = pd.Series(100.0 + np.arange(len(obs)), index=obs)
        col[obs >= v] = np.nan
        if v > pd.Period("2003-06", freq="M"):
            col = col * 2.0 + 7.0            # a later rebasing and revision
        table[f"PCPI{str(v.year)[2:]}M{v.month}"] = col
    monkeypatch.setattr(sd, "_rtdsm", lambda raw_dir, file: pd.DataFrame(table, index=obs))
    monthly, quarterly = sd.realized_inflation("unused", first_release=True)
    m = pd.Period("2001-03", freq="M")
    first = table["PCPI02M4"]                 # first vintage that holds March 2002
    assert monthly[m] == pytest.approx(100 * (first[m + 12] / first[m] - 1))
    latest, _ = sd.realized_inflation("unused")
    assert monthly[m] != pytest.approx(latest[m])
    q = pd.Period("2001Q1", freq="Q")
    months = lambda qq: pd.period_range(qq.asfreq("M", how="start"), qq.asfreq("M", how="end"), freq="M")
    vint = table["PCPI02M4"]
    assert quarterly[q] == pytest.approx(100 * (vint[months(q + 4)].mean() / vint[months(q)].mean() - 1))
    assert monthly.index[-1] == pd.Period("2004-12", freq="M")      # needs the vintage of January 2006


def test_realized_inflation_keeps_its_dates_when_a_month_was_never_published(monkeypatch):
    obs = pd.period_range("2020-01", "2026-10", freq="M")
    level = pd.Series(100.0 * 1.002 ** np.arange(len(obs)), index=obs)
    with_gap = level.copy()
    with_gap[pd.Period("2025-10", freq="M")] = np.nan
    monkeypatch.setattr(sd, "_rtdsm", lambda raw_dir, file: pd.DataFrame({"PCPI26M11": with_gap}))
    monthly, quarterly = sd.realized_inflation("unused")
    assert np.allclose(monthly, 100 * (1.002 ** 12 - 1))          # twelve months everywhere, never thirteen
    assert monthly.index[-1] == pd.Period("2025-10", freq="M")
    assert np.allclose(quarterly, 100 * (1.002 ** 12 - 1))


def test_first_release_inflation_has_no_hole_at_a_month_never_published(monkeypatch):
    obs = pd.period_range("2023-01", "2026-10", freq="M")
    level = pd.Series(100.0 * 1.002 ** np.arange(len(obs)), index=obs)
    table = {}
    for vintage in pd.period_range("2024-02", "2026-11", freq="M"):
        col = level.where(obs < vintage)                  # a vintage holds the months before it
        col[pd.Period("2025-10", freq="M")] = np.nan     # this month is in no vintage
        table[f"PCPI{str(vintage.year)[2:]}M{vintage.month}"] = col
    monkeypatch.setattr(sd, "_rtdsm", lambda raw_dir, file: pd.DataFrame(table, index=obs))
    monthly, _ = sd.realized_inflation("unused", first_release=True)
    assert pd.Period("2024-10", freq="M") in monthly.index           # the year that ends in October 2025
    wanted = pd.period_range(monthly.index[0], monthly.index[-1], freq="M")
    assert list(monthly.index) == list(wanted)
    assert np.allclose(monthly, 100 * (1.002 ** 12 - 1))


def test_release_days_are_read_by_month(tmp_path):
    folder = tmp_path / "surveys" / "michigan"
    folder.mkdir(parents=True)
    (folder / "michigan_preliminary_readings.csv").write_text(
        "month,docid,release_day,prelim_1yr,prelim_5yr\n2005-03,1,11,3.0,2.9\n2005-04,2,,3.1,2.9\n")
    days = sd.load_release_days(str(tmp_path))
    assert days[pd.Period("2005-03", freq="M")] == 11 and np.isnan(days[pd.Period("2005-04", freq="M")])


def test_before_release_cutoff_is_the_day_before_each_months_release(fake_sources, monkeypatch):
    months = pd.period_range("2005-01", "2005-06", freq="M")
    days = pd.Series([14.0, 11.0, np.nan, 5.0, 21.0, 14.0], index=months)
    quarters = pd.period_range("2003Q1", "2005Q2", freq="Q")
    monkeypatch.setattr(sd, "load_release_days", lambda raw_dir: days)
    monkeypatch.setattr(sd, "load_spf_levels", lambda raw_dir: pd.DataFrame(
        {"spf_1yr": np.linspace(2, 3, len(quarters)), "spf_10yr": 2.5}, index=quarters))
    monkeypatch.setattr(sd, "load_spf_deadlines", lambda raw_dir: pd.DataFrame(
        {"release": [q.to_timestamp() + pd.Timedelta(days=45) for q in quarters]}, index=quarters))
    sd.michigan_features.cache_clear()
    exact = sd.michigan_features("unused", sd.BEFORE_RELEASE, "2005-01", "2005-06")
    for month, day in zip(months, days.fillna(sd.DEFAULT_RELEASE_DAY)):
        fixed = sd.michigan_features("unused", int(day) - 1, "2005-01", "2005-06")
        pd.testing.assert_series_equal(exact.loc[month], fixed.loc[month])
    sd.michigan_features.cache_clear()
