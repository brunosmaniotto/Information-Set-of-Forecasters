"""Tests for the sampling-noise measurement and the noise filter."""

import numpy as np
import pandas as pd
import pytest

from Code.Recursive_Evaluation import noise_filter as nf


def _simulate(n=420, q=0.02, r=0.03, beta=0.03, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1992-01", periods=n, freq="M")
    g = pd.Series(rng.normal(scale=5.0, size=n), index=idx)
    signal = 3.0 + np.cumsum(beta * g.to_numpy() + rng.normal(scale=np.sqrt(q), size=n))
    y = pd.Series(signal + rng.normal(scale=np.sqrt(r), size=n), index=idx)
    return y, g, pd.Series(r, index=idx), pd.Series(signal, index=idx)


def test_weighted_quantile_interpolates_within_the_answer():
    assert nf.weighted_quantile(np.array([3.0, 3.0, 3.0]), np.ones(3)) == pytest.approx(3.0)
    assert nf.weighted_quantile(np.array([2.0, 3.0]), np.ones(2)) == pytest.approx(2.5)
    # one quarter of the weight sits at 1, so the 25th percentile is the top of that answer
    x, w = np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4)
    assert nf.weighted_quantile(x, w, 0.25) == pytest.approx(1.5)
    assert nf.weighted_quantile(x, np.array([3.0, 1.0, 1.0, 1.0]), 0.5) == pytest.approx(1.5)


def test_shares_and_trimmed_mean():
    x, w = np.array([-2.0, 0.0, 2.0, 7.0, 30.0]), np.ones(5)
    assert nf.STATISTICS["share_no_rise"](x, w) == pytest.approx(40.0)
    assert nf.STATISTICS["share_1_to_3"](x, w) == pytest.approx(20.0)
    assert nf.STATISTICS["share_6_up"](x, w) == pytest.approx(40.0)
    assert nf.STATISTICS["trimmed_mean"](x, w) == pytest.approx(np.mean([-2, 0, 2, 7]))


def test_bootstrap_standard_error_of_a_share_matches_the_binomial_formula():
    rng = np.random.default_rng(1)
    n = 500
    answers = pd.DataFrame({"month": pd.Period("2000-01", freq="M"),
                            "w": 1.0, "x": np.where(rng.random(n) < 0.2, 0.0, 3.0)})
    b = nf.bootstrap_monthly(answers, "share_no_rise", draws=2000, seed=2)
    p = b["value"].iloc[0] / 100
    assert b["se"].iloc[0] == pytest.approx(100 * np.sqrt(p * (1 - p) / n), rel=0.08)


def test_split_halves_partitions_each_month():
    rng = np.random.default_rng(3)
    months = pd.period_range("2000-01", periods=5, freq="M").repeat([101, 200, 33, 400, 57])
    answers = pd.DataFrame({"month": months, "w": 1.0, "x": rng.integers(0, 10, len(months)).astype(float)})
    a, b = nf.split_halves(answers, seed=4)
    assert len(a) + len(b) == len(answers)
    assert set(a.index).isdisjoint(b.index)
    diff = (a.groupby("month").size() - b.groupby("month").size()).abs()
    assert diff.max() <= 1


def test_trailing_variance_does_not_use_the_current_month():
    se = pd.Series(np.arange(1.0, 25.0), index=pd.period_range("2000-01", periods=24, freq="M"))
    v = nf.trailing_variance(se)
    assert v.iloc[12] == pytest.approx(np.mean(np.arange(1.0, 13.0) ** 2))
    changed = se.copy()
    changed.iloc[12] = 99.0
    assert nf.trailing_variance(changed).iloc[12] == pytest.approx(v.iloc[12])


def test_no_noise_means_no_filtering():
    y, g, r, _ = _simulate(r=1e-12)
    pred, filt, fvar, gain, beta, ll = nf._run(y.to_numpy(), g.to_numpy(), r.to_numpy(), 0.02, 0.0, False, len(y))
    assert np.allclose(filt, y.to_numpy(), atol=1e-6)
    assert np.allclose(gain[20:], 1.0, atol=1e-6)


def test_gain_converges_to_the_local_level_steady_state():
    y, g, r, _ = _simulate()
    q, rr = 0.02, 0.03
    gain = nf._run(y.to_numpy(), g.to_numpy(), r.to_numpy(), q, 0.0, False, len(y))[3]
    # with a drift estimated from a diffuse start the gain on the level tends to the
    # local-level value: P solves P = P r / (P + r) + q
    p = (q + np.sqrt(q * q + 4 * q * rr)) / 2
    assert gain[-1] == pytest.approx(p / (p + rr), abs=0.01)


def test_maximum_likelihood_recovers_the_signal_variance_and_the_pump_response():
    y, g, r, _ = _simulate(n=2000, seed=5)
    q, _ = nf.estimate(y.to_numpy(), g.to_numpy(), r.to_numpy(), "pump", len(y))
    assert q == pytest.approx(0.02, rel=0.25)
    beta = nf._run(y.to_numpy(), g.to_numpy(), r.to_numpy(), q, 0.0, True, len(y))[4]
    assert beta[-1] == pytest.approx(0.03, abs=0.004)


def test_filtered_series_is_closer_to_the_signal_than_the_published_one():
    y, g, r, signal = _simulate(seed=6)
    f = nf.recursive_filter(y, g, r, "pump", first_forecast="2002-01", refit_every=12)
    m = f["filtered"].dropna().index
    assert ((f["filtered"][m] - signal[m]) ** 2).mean() < 0.8 * ((y[m] - signal[m]) ** 2).mean()
    # the reported variance of the filtered signal is about right
    assert ((f["filtered"][m] - signal[m]) ** 2).mean() == pytest.approx((f["filtered_sd"][m] ** 2).mean(), rel=0.3)


@pytest.mark.parametrize("variant", nf.VARIANTS)
def test_forecast_uses_no_later_data(variant):
    y, g, r, _ = _simulate(n=160, seed=7)
    first = "2003-01"
    base = nf.recursive_filter(y, g, r, variant, first_forecast=first, refit_every=6)
    cut = y.index.get_loc(pd.Period("2004-01", freq="M"))
    y2, g2, r2 = y.copy(), g.copy(), r.copy()
    y2.iloc[cut:] += 5.0
    g2.iloc[cut + 1:] = 0.0
    r2.iloc[cut + 1:] *= 3.0
    other = nf.recursive_filter(y2, g2, r2, variant, first_forecast=first, refit_every=6)
    # the forecast for month `cut` is made before month `cut` is seen
    assert np.allclose(base["forecast"].iloc[: cut + 1].dropna(), other["forecast"].iloc[: cut + 1].dropna())
    assert np.allclose(base["filtered"].iloc[:cut].dropna(), other["filtered"].iloc[:cut].dropna())


def test_rules_use_no_later_data():
    y, g, _, _ = _simulate(n=160, seed=8)
    cut = 140
    y2 = y.copy()
    y2.iloc[cut:] += 3.0
    for rule in (lambda s: nf.pump_rule(s, g, "2002-01"), lambda s: nf.own_past_rule(s, "2002-01")):
        assert np.allclose(rule(y).iloc[: cut + 1].dropna(), rule(y2).iloc[: cut + 1].dropna())


def test_mixture_with_one_component_is_the_plain_filter():
    y, g, r, _ = _simulate(seed=9)
    a = nf._run(y.to_numpy(), g.to_numpy(), r.to_numpy(), 0.02, 0.0, True, len(y))
    b = nf._run_mix(y.to_numpy(), g.to_numpy(), r.to_numpy(), 0.02, 1.0, 0.1, len(y))
    for k in range(5):
        assert np.allclose(a[k], b[k], equal_nan=True)
    assert a[5] == pytest.approx(b[5])


def test_mixture_follows_a_level_shift_faster():
    y, g, r, signal = _simulate(n=300, q=0.002, r=0.03, seed=10)
    y2 = y.copy()
    y2.iloc[200:] += 2.0
    plain = nf._run(y2.to_numpy(), g.to_numpy(), r.to_numpy(), 0.002, 0.0, True, len(y))
    mix = nf._run_mix(y2.to_numpy(), g.to_numpy(), r.to_numpy(), 0.002, 200.0, 0.02, len(y))
    truth = signal.to_numpy() + np.r_[np.zeros(200), 2.0 * np.ones(100)]
    assert abs(mix[1][201] - truth[201]) < abs(plain[1][201] - truth[201])
    assert mix[6][200] > 0.9                    # the shift is recognised as a large shock
    assert np.nanmedian(mix[6][50:200]) < 0.1   # ordinary months are not


def test_persistent_error_filter_with_zero_persistence_is_the_plain_filter():
    y, g, r, _ = _simulate(seed=11)
    a = nf._run(y.to_numpy(), g.to_numpy(), r.to_numpy(), 0.02, 0.0, True, len(y))
    b = nf._run_ar(y.to_numpy(), g.to_numpy(), r.to_numpy(), 0.0, 0.02, True, len(y))
    for k in (0, 1, 2, 4):
        assert np.allclose(a[k][5:], b[k][5:], equal_nan=True, atol=1e-8)
    assert a[5] == pytest.approx(b[5], rel=1e-6)


def test_persistent_error_is_better_filtered_when_modelled():
    rng = np.random.default_rng(12)
    n, q, r, rho = 3000, 0.01, 0.03, 0.6
    idx = pd.period_range("1800-01", periods=n, freq="M")
    signal = 3.0 + np.cumsum(rng.normal(scale=np.sqrt(q), size=n))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal(scale=np.sqrt(r * (1 - rho ** 2)))
    y, g, rr = signal + e, np.zeros(n), np.full(n, r)
    plain = nf._run(y, g, rr, q, 0.0, False, n)[1]
    panel = nf._run_ar(y, g, rr, rho, q, False, n)[1]
    assert ((panel - signal)[100:] ** 2).mean() < ((plain - signal)[100:] ** 2).mean()
    # and the reported variance of the filtered signal is right
    assert ((panel - signal)[100:] ** 2).mean() == pytest.approx(nf._run_ar(y, g, rr, rho, q, False, n)[2][100:].mean(), rel=0.15)


def test_without_drift_the_forecast_is_the_filtered_level():
    y, g, r, _ = _simulate(seed=13)
    f = nf.recursive_filter(y, None, r, "level", first_forecast="2002-01", refit_every=10 ** 6, drift=False)
    assert np.allclose(f["forecast"].dropna().to_numpy()[1:], f["filtered"].dropna().to_numpy()[:-1])


def test_moving_variance_filter_tracks_a_change_in_volatility():
    rng = np.random.default_rng(14)
    n = 600
    idx = pd.period_range("1960-01", periods=n, freq="M")
    q = np.r_[np.full(300, 0.001), np.full(300, 0.05)]
    signal = 3.0 + np.cumsum(rng.normal(size=n) * np.sqrt(q))
    r = 0.02
    y = pd.Series(signal + rng.normal(scale=np.sqrt(r), size=n), index=idx)
    f = nf.ucsv_filter(y, None, pd.Series(r, index=idx), n_particles=2000, seed=1)
    assert f["gain"].iloc[250:300].mean() < 0.4 < 0.6 < f["gain"].iloc[550:].mean()
    assert f["signal_variance"].iloc[250:300].mean() < 0.01 < 0.02 < f["signal_variance"].iloc[550:].mean()
    err = (f["filtered"] - signal) ** 2
    assert err.iloc[100:].mean() < 0.75 * r
    # reported variance about right
    assert err.iloc[100:].mean() == pytest.approx((f["filtered_sd"] ** 2).iloc[100:].mean(), rel=0.3)


def test_moving_variance_filter_uses_no_later_data():
    y, g, r, _ = _simulate(n=200, seed=15)
    a = nf.ucsv_filter(y, g, r, n_particles=500, seed=3)
    y2 = y.copy()
    y2.iloc[150:] += 4.0
    b = nf.ucsv_filter(y2, g, r, n_particles=500, seed=3)
    assert np.allclose(a["forecast"].iloc[13:151].to_numpy(), b["forecast"].iloc[13:151].to_numpy())
    assert np.allclose(a["filtered"].iloc[13:150].to_numpy(), b["filtered"].iloc[13:150].to_numpy())
