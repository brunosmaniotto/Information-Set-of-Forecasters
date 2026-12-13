"""Tests that compare forecasts with answers known in advance.

The smoke tests check that models run and return the right shapes. These tests
check that the forecasts are the right numbers, and that a forecast never uses
information from after its own origin.
"""

import numpy as np
import pytest

from Code.Forecasting_Pipeline.models.naive import RandomWalk, AR1
from Code.Forecasting_Pipeline.models.statespace import (
    UCM,
    LocalLinearTrend,
    BSTS,
    MarkovSwitching,
)


def _random_walk_data(n=140, k=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = np.cumsum(rng.normal(scale=0.3, size=n)) + 0.5 * X[:, 0]
    return X, y


class TestNaiveBenchmarks:
    def test_random_walk_is_last_realized_value(self):
        X, y = _random_walk_data()
        model = RandomWalk().fit(X[:100], y[:100])
        preds = model.predict(X[100:], y_eval=y[100:])
        np.testing.assert_allclose(preds, y[99:-1])

    def test_random_walk_without_realized_values_repeats_last_training_value(self):
        X, y = _random_walk_data()
        model = RandomWalk().fit(X[:100], y[:100])
        np.testing.assert_allclose(model.predict(X[100:]), y[99])

    def test_ar1_one_step_uses_previous_realized_value(self):
        X, y = _random_walk_data()
        model = AR1().fit(X[:100], y[:100])
        preds = model.predict(X[100:], y_eval=y[100:])
        expected = model._c + model._phi * y[99:-1]
        np.testing.assert_allclose(preds, expected)


class TestMarkovSwitching:
    def test_recovers_a_linear_relation(self):
        """With one true regime the forecast must track the regression line."""
        rng = np.random.default_rng(1)
        n = 240
        X = rng.normal(size=(n, 3))
        y = 2.0 + 1.5 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(scale=0.3, size=n)
        model = MarkovSwitching(n_exog=3, switching_variance=False)
        model.fit(X[:180], y[:180])
        preds = model.predict(X[180:])
        rmse = np.sqrt(np.mean((preds - y[180:]) ** 2))
        assert rmse < 0.6, f"RMSE {rmse:.2f} against noise sd 0.3 and target sd {y.std():.2f}"

    def test_uses_regime_constants(self):
        """Two persistent regimes with different levels must both be forecast."""
        rng = np.random.default_rng(5)
        n = 300
        regime = np.zeros(n, dtype=int)
        for t in range(1, n):
            stay = 0.95
            regime[t] = regime[t - 1] if rng.random() < stay else 1 - regime[t - 1]
        X = rng.normal(size=(n, 2))
        y = np.where(regime == 1, 5.0, 0.0) + 0.5 * X[:, 0] + rng.normal(scale=0.3, size=n)
        model = MarkovSwitching(n_exog=2, switching_variance=False)
        model.fit(X[:220], y[:220])
        if model.model_fit is None:
            pytest.skip("Markov regression did not converge on this draw")
        const, _ = model._regime_parameters()
        np.testing.assert_allclose(np.sort(const), [0.0, 5.0], atol=0.3)
        preds = model.predict(X[220:], y_eval=y[220:])
        rmse = np.sqrt(np.mean((preds - y[220:]) ** 2))
        # A forecast that ignores regimes has RMSE near the target sd (about 2.5).
        assert rmse < 0.6 * y[220:].std()

    def test_parameters_are_read_by_name(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 2))
        y = 1.0 + 2.0 * X[:, 0] + rng.normal(scale=0.2, size=200)
        model = MarkovSwitching(n_exog=2, switching_variance=False).fit(X, y)
        if model.model_fit is None:
            pytest.skip("Markov regression did not converge on this draw")
        const, beta = model._regime_parameters()
        assert const.shape == (2,)
        assert beta.shape == (2, 2)
        # Transition probabilities lie in [0, 1]; slopes on the scaled x of 2.0 do not.
        assert np.max(np.abs(beta)) > 1.0


@pytest.mark.parametrize("model_class", [UCM, LocalLinearTrend, BSTS])
class TestNoLookAhead:
    def test_one_step_forecast_ignores_current_and_future_values(self, model_class):
        X, y = _random_walk_data()
        model = model_class().fit(X[:100], y[:100])
        base = model.predict(X[100:], y_eval=y[100:])
        y_changed = y[100:].copy()
        y_changed[10:] += 5.0
        changed = model.predict(X[100:], y_eval=y_changed)
        # Forecasts through row 10 use values through row 9 only.
        np.testing.assert_allclose(base[:11], changed[:11], rtol=1e-6, atol=1e-6)
        assert not np.allclose(base[11:], changed[11:])

    def test_steps_ahead_forecast_ignores_the_last_steps_values(self, model_class):
        X, y = _random_walk_data()
        steps = 5
        model = model_class().fit(X[:100], y[:100])
        base = model.predict(X[100:], y_eval=y[100:], steps=steps)
        y_changed = y[100:].copy()
        y_changed[10:] += 5.0
        changed = model.predict(X[100:], y_eval=y_changed, steps=steps)
        # Row i uses values through row i - steps, so rows up to 10 + steps - 1 are unchanged.
        np.testing.assert_allclose(
            base[: 10 + steps], changed[: 10 + steps], rtol=1e-6, atol=1e-6
        )
        assert not np.allclose(base[10 + steps:], changed[10 + steps:])

    def test_one_step_is_more_accurate_than_five_step(self, model_class):
        X, y = _random_walk_data()
        model = model_class().fit(X[:100], y[:100])
        one = model.predict(X[100:], y_eval=y[100:])
        five = model.predict(X[100:], y_eval=y[100:], steps=5)
        rmse = lambda p: np.sqrt(np.mean((p - y[100:]) ** 2))
        assert rmse(one) < rmse(five)
