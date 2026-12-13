"""Known-answer and no-look-ahead tests for the recursive engine."""

import numpy as np
import pandas as pd
import pytest

from Code.Recursive_Evaluation.design import TargetData, TargetSpec, impute_block
from Code.Recursive_Evaluation.engine import models_for, recursive_predict, tune
from Code.Recursive_Evaluation import stats


def _synthetic(delay=1, n=120, k=12, seed=0, kind="level"):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = np.cumsum(rng.normal(scale=0.3, size=n)) + 0.8 * X[:, 0]
    last_known = np.concatenate([np.full(delay, np.nan), y[:-delay]])
    prev = np.concatenate([np.full(delay + 1, np.nan), y[:-delay - 1]])
    own = np.column_stack([last_known, last_known - prev])
    ok = slice(delay + 1, n)
    spec = TargetSpec("synthetic", "none.csv", "y", delay, kind)
    return TargetData(
        spec=spec,
        quarters=pd.period_range("1990Q1", periods=n - delay - 1, freq="Q"),
        y=y[ok], X=X[ok], feature_names=[f"x{j}" for j in range(k)],
        own=own[ok], own_names=["own_lag", "own_lag_change"],
        base=last_known[ok], last_known=last_known[ok],
        eval_start=80,
    )


def _perturbed(data, from_row):
    """Copy of the data with the target changed from `from_row` on."""
    d = data.spec.delay
    y = data.y.copy()
    y[from_row:] += 3.0
    last_known = data.last_known.copy()
    last_known[from_row + d:] += 3.0
    own = data.own.copy()
    own[from_row + d:, 0] += 3.0
    own[from_row + d, 1] += 3.0
    return TargetData(data.spec, data.quarters, y, data.X, data.feature_names,
                      own, data.own_names, last_known.copy(), last_known, data.eval_start)


FAST = {
    "own": ["no_change", "hist_mean", "ar_direct", "local_level"],
    "macro": ["ridge", "lightgbm", "rolling_enet", "markov_switching"],
    "macro_own": ["ridge", "lightgbm", "bsts", "ucm", "llt", "markov_switching"],
}


@pytest.mark.parametrize("delay", [1, 5])
@pytest.mark.parametrize("info_set", ["own", "macro", "macro_own"])
def test_forecasts_do_not_use_values_that_were_not_yet_known(delay, info_set):
    """Changing the target from row r on must leave forecasts before r + delay unchanged."""
    data = _synthetic(delay=delay)
    r = 95
    changed = _perturbed(data, r)
    for model in FAST[info_set]:
        base = recursive_predict(data, info_set, model, refit_every=4)
        new = recursive_predict(changed, info_set, model, refit_every=4)
        cut = r + delay - data.eval_start
        np.testing.assert_allclose(
            base[:cut], new[:cut], rtol=1e-6, atol=1e-6,
            err_msg=f"{info_set}/{model} used values from the future")


def test_no_change_is_the_last_known_value():
    data = _synthetic(delay=5)
    p = recursive_predict(data, "own", "no_change", refit_every=1)
    np.testing.assert_allclose(p, data.y[data.eval_start - 5: len(data.y) - 5])


def test_expanding_mean_uses_only_known_values():
    data = _synthetic(delay=5)
    p = recursive_predict(data, "own", "hist_mean", refit_every=1)
    t = data.eval_start + 3
    assert p[3] == pytest.approx(data.y[: t - 5 + 1].mean())


def test_macro_own_model_that_learns_nothing_is_the_no_change_forecast():
    """With a huge penalty the change forecast is zero, so the forecast is the last known value."""
    data = _synthetic(delay=1)
    p = recursive_predict(data, "macro_own", "lasso", params={"alpha": 1e6})
    change_mean = np.array([
        np.mean((data.y - data.base)[: t0])
        for t0 in range(data.eval_start, len(data.y), 4) for _ in range(4)
    ])[: len(p)]
    np.testing.assert_allclose(p, data.last_known[data.eval_start:] + change_mean, atol=1e-8)


def test_tuning_uses_the_training_window_only():
    data = _synthetic(delay=1)
    changed = _perturbed(data, data.eval_start)
    a = tune(data, "macro", "ridge", n_trials=5)
    b = tune(changed, "macro", "ridge", n_trials=5)
    assert a == b


def test_models_for_information_sets():
    assert "no_change" in models_for("own", "level")
    assert "zero" not in models_for("own", "level")
    assert "zero" in models_for("own", "error")
    assert "bsts" not in models_for("macro", "level")
    assert "bsts" in models_for("macro_own", "level")


def test_impute_block_uses_training_rows_only():
    Xtr = np.array([[1.0, np.nan, 5.0], [3.0, np.nan, 5.0], [np.nan, 2.0, 5.0], [5.0, 4.0, 5.0], [7.0, 6.0, 5.0]])
    Xte = np.array([[np.nan, 100.0, 5.0]])
    a, b, keep = impute_block(Xtr, Xte, min_share=0.8)
    assert list(keep) == [0]                 # column 1 too sparse, column 2 constant
    assert a[2, 0] == pytest.approx(4.0)     # training mean of 1, 3, 5, 7
    assert b[0, 0] == pytest.approx(4.0)


def test_statistics_known_answers():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert stats.rmse(y, y + 1) == pytest.approx(1.0)
    assert stats.oos_r2(y, y + 1, y + 2) == pytest.approx(0.75)
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    good = y + rng.normal(scale=0.1, size=200)
    bad = y + rng.normal(scale=1.0, size=200)
    assert stats.diebold_mariano(y, good, bad)["p_value"] < 0.01
    assert stats.diebold_mariano(y, bad, good)["p_value"] > 0.99
    assert stats.clark_west(y, good, bad)["p_value"] < 0.01
