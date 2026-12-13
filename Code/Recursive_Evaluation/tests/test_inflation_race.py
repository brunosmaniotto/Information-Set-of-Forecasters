"""Tests for the model benchmarks of year-ahead inflation."""

import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import inflation_race as ir


def test_year_ahead_monthly_and_quarterly_from_a_constant_rate():
    months = pd.period_range("2000-01", "2004-12", freq="M")
    log = pd.Series(np.log(100) + 0.03 / 12 * np.arange(len(months)), index=months)   # 3 percent a year in logs
    expected = 100 * (np.exp(0.03) - 1)
    forecast = np.repeat(3.0, 30)
    assert abs(ir.year_ahead(log, forecast, pd.Period("2005-01", freq="M")) - expected) < 1e-9
    assert abs(ir.year_ahead(log, forecast, pd.Period("2004Q4", freq="Q")) - expected) < 1e-9


def test_year_ahead_uses_known_prices_where_they_exist():
    months = pd.period_range("2000-01", "2004-12", freq="M")
    log = pd.Series(np.log(100) + 0.02 / 12 * np.arange(len(months)), index=months)
    value = ir.year_ahead(log, np.repeat(50.0, 30), pd.Period("2003-06", freq="M"))   # both ends are known
    assert abs(value - 100 * (np.exp(0.02) - 1)) < 1e-9


def test_smoothed_level_of_a_constant_series_is_the_constant():
    x = pd.Series(np.repeat(2.5, 200))
    assert abs(ir.smoothed_level(x) - 2.5) < 1e-12


def test_glide_path_lies_between_the_anchor_and_the_last_reading():
    assert ir.glide_path(2.0, 2.0) == 2.0
    assert 2.0 < ir.glide_path(6.0, 2.0) < 6.0
    assert abs(ir.GLIDE_WEIGHT - (0.46 + 0.46 ** 2 + 0.46 ** 3 + 0.46 ** 4) / 4) < 1e-12


def test_bvar_forecasts_revert_to_the_mean_of_a_stationary_series():
    rng = np.random.default_rng(0)
    n = 600
    a, u = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        a[t] = 2.0 * 0.5 + 0.5 * a[t - 1] + rng.normal(scale=0.5)          # mean 2
        u[t] = 0.25 + 0.95 * u[t - 1] + rng.normal(scale=0.1)              # mean 5, persistent
    d = pd.DataFrame({"infl": a, "u": u, "ip": rng.normal(size=n), "emp": rng.normal(size=n)})
    path = ir.bvar_path(d, 24)
    assert abs(path[-1] - 2.0) < 0.4 and np.all(np.isfinite(path))


def test_trailing_bias_uses_only_errors_already_known():
    idx = pd.period_range("2000-01", periods=40, freq="M")
    survey = pd.Series(3.0, index=idx)
    realized = pd.Series(2.0, index=idx)
    realized.iloc[-5:] = 10.0                                   # outcomes not yet known at the end
    bias = ir.trailing_bias(survey, realized, delay=13, window=12)
    assert abs(bias.iloc[-1] - 1.0) < 1e-12 and np.isnan(bias.iloc[20])


def test_newey_west_recovers_a_slope():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    y = 1.0 + 2.0 * x + rng.normal(scale=0.1, size=500)
    b, se = ir.newey_west(y, np.column_stack([np.ones(500), x]), 4)
    assert abs(b[1] - 2.0) < 0.05 and se[1] < 0.05
