"""Tests for the individual-forecaster comparisons."""

import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import run_spf_individuals as ri


def _panel(seed=0, quarters=60, forecasters=30, skilled=()):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000Q1", periods=quarters, freq="Q")
    truth = pd.Series(2 + rng.normal(size=quarters), index=idx)
    noise = rng.normal(size=(quarters, forecasters))
    for j in skilled:
        noise[:, j] *= 0.1
    return pd.DataFrame(truth.to_numpy()[:, None] + noise, index=idx, columns=range(forecasters)), truth


def test_crowd_error_falls_with_the_number_of_forecasters():
    panel, truth = _panel()
    c = ri.crowd_curve(panel, truth, [1, 5, None], draws=200).set_index("k")["rmse"]
    assert c[1] > c[5] > c["all"] and abs(c[1] - 1.0) < 0.15


def test_individual_scores_use_only_the_quarters_answered():
    panel, truth = _panel()
    panel.iloc[:30, 0] = np.nan
    other = pd.DataFrame({"flat": pd.Series(2.0, index=panel.index)})
    s = ri.individual_scores(panel, other, truth, min_answers=20).set_index("id")
    assert s.loc[0, "n"] == 30 and s.loc[1, "n"] == 60
    e = (panel[0] - truth).iloc[30:]
    assert abs(s.loc[0, "rmse"] - np.sqrt((e ** 2).mean())) < 1e-12


def test_past_top_median_finds_forecasters_whose_skill_persists():
    panel, truth = _panel(skilled=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))
    top = ri.past_top_median(panel, truth)
    late = top.dropna().index
    err_top = ((top[late] - truth[late]) ** 2).mean()
    err_all = ((panel.median(axis=1)[late] - truth[late]) ** 2).mean()
    assert len(late) > 20 and err_top < 0.5 * err_all


def test_past_top_median_uses_no_outcome_before_it_is_known():
    panel, truth = _panel()
    a = ri.past_top_median(panel, truth)
    changed = truth.copy()
    changed.iloc[-5:] += 100.0                       # outcomes of the last five quarters are not yet known
    b = ri.past_top_median(panel, changed)
    assert np.allclose(a.dropna().to_numpy(), b.dropna().to_numpy())


def test_pooled_weight_against_interchangeable_answers():
    rng = np.random.default_rng(3)
    idx = pd.period_range("1990Q1", periods=120, freq="Q")
    common = pd.Series(rng.normal(size=120), index=idx)
    noise = rng.normal(size=(120, 30))
    noisy = pd.DataFrame(common.to_numpy()[:, None] + noise, index=idx, columns=range(30))
    truth = common + rng.normal(scale=0.2, size=120)
    # interchangeable answers: a small positive weight, equal to its value under reassignment
    b = ri.pooled_weight(noisy, None, truth, draws=200)
    assert 0.02 < b["weight"] < 0.08 and abs(b["weight"] - b["null"]) < 0.02 and 0.02 < b["p_null"] < 0.98
    # five forecasters see large news that the others do not: the weight is above that value
    # (the test has little power when the informed are many or their news small)
    news = rng.normal(scale=3.0, size=120)
    informed = noisy.copy()
    informed.iloc[:, :5] = (common.to_numpy() + news)[:, None] + rng.normal(scale=0.2, size=(120, 5))
    a = ri.pooled_weight(informed, None, common + news, draws=200)
    assert a["weight"] > a["null"] + 0.05 and a["p_null"] < 0.02
    # next to a fixed forecast the weight is the share of the answer that is signal
    c = ri.pooled_weight(noisy, pd.Series(0.0, index=idx), common)
    assert 0.3 < c["weight"] < 0.7 and c["quarters"] == 120 and "null" not in c


def test_leave_one_out_median_matches_the_direct_computation():
    rng = np.random.default_rng(0)
    for n in (3, 4, 9, 10):
        v = rng.normal(size=n).round(1)               # ties included
        direct = np.array([np.median(np.delete(v, j)) for j in range(n)])
        assert np.allclose(ri.leave_one_out_median(v), direct)
