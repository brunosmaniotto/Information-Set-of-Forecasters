"""Tests for Dynamics Pipeline."""

import numpy as np
import pandas as pd
import pytest

from Code.Dynamics_Pipeline.methods.tvp import RollingOLS, KalmanTVP
from Code.Dynamics_Pipeline.methods.memory import DistributedLag, ImpulseResponse
from Code.Dynamics_Pipeline.methods.persistence import ARPersistence, compare_persistence


@pytest.fixture
def sample_data():
    """Create sample time series data."""
    np.random.seed(42)
    T = 100
    K = 5

    X = np.random.randn(T, K)

    # Create target with known dynamics
    y = np.zeros(T)
    y[0] = np.random.randn()
    for t in range(1, T):
        y[t] = 0.7 * y[t-1] + 0.5 * X[t, 0] + 0.3 * X[t, 1] + np.random.randn() * 0.5

    dates = pd.date_range('2000-01-01', periods=T, freq='QS')
    feature_names = [f"x{i}" for i in range(K)]

    return X, y, dates, feature_names


class TestRollingOLS:
    """Tests for Rolling OLS TVP."""

    def test_fit(self, sample_data):
        """Rolling OLS fits successfully."""
        X, y, dates, names = sample_data

        rolling = RollingOLS(window_size=30)
        rolling.fit(X, y, dates=dates, feature_names=names)

        assert rolling.coef_history_ is not None
        assert len(rolling.coef_history_) == len(y)

    def test_coefficient_path(self, sample_data):
        """Coefficient path is extractable."""
        X, y, dates, names = sample_data

        rolling = RollingOLS(window_size=30, min_periods=20)
        rolling.fit(X, y, dates=dates, feature_names=names)

        path = rolling.get_coefficient_path()
        assert len(path) > 0

        # Single feature
        x0_path = rolling.get_coefficient_path('x0')
        assert isinstance(x0_path, pd.Series)

    def test_summary(self, sample_data):
        """Summary returns expected keys."""
        X, y, dates, names = sample_data

        rolling = RollingOLS(window_size=30)
        rolling.fit(X, y, dates=dates, feature_names=names)

        summary = rolling.summary()
        assert 'n_periods' in summary
        assert 'mean_coefs' in summary


class TestKalmanTVP:
    """Tests for Kalman Filter TVP."""

    def test_fit(self, sample_data):
        """Kalman TVP fits successfully."""
        X, y, dates, names = sample_data

        kalman = KalmanTVP(state_var=0.01)
        kalman.fit(X, y, dates=dates, feature_names=names)

        assert kalman.coef_history_ is not None
        assert len(kalman.coef_history_) == len(y)

    def test_coefficient_evolution(self, sample_data):
        """Coefficients evolve over time."""
        X, y, dates, names = sample_data

        kalman = KalmanTVP(state_var=0.01)
        kalman.fit(X, y, dates=dates, feature_names=names)

        path = kalman.get_coefficient_path()

        # Coefficients should vary
        std = path.std()
        assert std.mean() > 0

    def test_confidence_bands(self, sample_data):
        """Confidence bands are computed correctly."""
        X, y, dates, names = sample_data

        kalman = KalmanTVP(state_var=0.01)
        kalman.fit(X, y, dates=dates, feature_names=names)

        lower, upper = kalman.get_confidence_bands('x0', alpha=0.05)

        # Upper should be above lower
        assert (upper >= lower).all()


class TestDistributedLag:
    """Tests for Distributed Lag model."""

    def test_fit(self, sample_data):
        """Distributed lag fits successfully."""
        X, y, _, names = sample_data

        dl = DistributedLag(max_lags=4)
        dl.fit(X, y, feature_names=names)

        assert dl.lag_coefs_ is not None
        assert len(dl.lag_coefs_) == len(names)

    def test_lag_structure(self, sample_data):
        """Lag structure is extractable."""
        X, y, _, names = sample_data

        dl = DistributedLag(max_lags=4)
        dl.fit(X, y, feature_names=names)

        lag_struct = dl.get_lag_structure('x0')
        assert len(lag_struct) == 5  # lag_0 to lag_4

    def test_cumulative_effect(self, sample_data):
        """Cumulative effect is computed."""
        X, y, _, names = sample_data

        dl = DistributedLag(max_lags=4)
        dl.fit(X, y, feature_names=names)

        assert dl.cumulative_effect_ is not None
        assert 'x0' in dl.cumulative_effect_

    def test_half_life(self, sample_data):
        """Half-life is computed."""
        X, y, _, names = sample_data

        dl = DistributedLag(max_lags=4)
        dl.fit(X, y, feature_names=names)

        half_life = dl.get_half_life('x0')
        assert isinstance(half_life, float)


class TestImpulseResponse:
    """Tests for Impulse Response Functions."""

    def test_fit(self, sample_data):
        """IRF fits successfully."""
        X, y, _, names = sample_data

        irf = ImpulseResponse(max_horizon=8, n_lags=2)
        irf.fit(X, y, feature_names=names)

        assert irf.irf_ is not None
        assert len(irf.irf_) == len(names)

    def test_get_irf(self, sample_data):
        """IRF is extractable."""
        X, y, _, names = sample_data

        irf = ImpulseResponse(max_horizon=8, n_lags=2)
        irf.fit(X, y, feature_names=names)

        x0_irf = irf.get_irf('x0')
        assert len(x0_irf) == 9  # 0 to 8

    def test_cumulative_irf(self, sample_data):
        """Cumulative IRF is computed."""
        X, y, _, names = sample_data

        irf = ImpulseResponse(max_horizon=8, n_lags=2)
        irf.fit(X, y, feature_names=names)

        cum_irf = irf.get_cumulative_irf('x0')
        assert len(cum_irf) == 9


class TestARPersistence:
    """Tests for AR Persistence analysis."""

    def test_fit(self, sample_data):
        """AR persistence fits successfully."""
        _, y, _, _ = sample_data

        ar = ARPersistence(max_lag=4, criterion='bic')
        ar.fit(y)

        assert ar.selected_lag_ is not None
        assert ar.ar_coefs_ is not None
        assert ar.persistence_ is not None

    def test_lag_selection(self, sample_data):
        """Lag is selected via information criterion."""
        _, y, _, _ = sample_data

        ar = ARPersistence(max_lag=8, criterion='bic')
        ar.fit(y)

        assert 1 <= ar.selected_lag_ <= 8
        assert ar.ic_values_ is not None

    def test_persistence_measure(self, sample_data):
        """Persistence is computed correctly."""
        _, y, _, _ = sample_data

        ar = ARPersistence(max_lag=4)
        ar.fit(y)

        # Persistence should be sum of AR coefficients
        assert ar.persistence_ == pytest.approx(
            sum(ar.ar_coefs_), rel=1e-10
        )

    def test_half_life(self, sample_data):
        """Half-life is computed correctly."""
        _, y, _, _ = sample_data

        ar = ARPersistence(max_lag=4)
        ar.fit(y)

        # Known persistence ~0.7 should give half-life ~2
        assert ar.half_life_ > 0

    def test_impulse_response(self, sample_data):
        """AR impulse response is computed."""
        _, y, _, _ = sample_data

        ar = ARPersistence(max_lag=4)
        ar.fit(y)

        irf = ar.get_impulse_response(horizon=10)
        assert len(irf) == 11
        assert irf[0] == 1.0  # Unit shock

    def test_unit_root_test(self, sample_data):
        """Unit root test returns expected structure."""
        _, y, _, _ = sample_data

        ar = ARPersistence(max_lag=4)
        ar.fit(y)

        test_result = ar.test_unit_root()
        assert 'persistence' in test_result
        assert 'stationary' in test_result

    def test_compare_persistence(self, sample_data):
        """compare_persistence works correctly."""
        X, y, _, names = sample_data

        series_dict = {'target': y}
        for i in range(2):
            series_dict[names[i]] = X[:, i]

        comparison = compare_persistence(series_dict)

        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 3
        assert 'persistence' in comparison.columns


class TestDynamicsIntegration:
    """Integration tests for dynamics pipeline."""

    def test_full_pipeline(self, sample_data):
        """Full dynamics pipeline runs successfully."""
        X, y, dates, names = sample_data

        # TVP
        rolling = RollingOLS(window_size=30)
        rolling.fit(X, y, dates=dates, feature_names=names)
        assert rolling.coef_history_ is not None

        # Memory
        dl = DistributedLag(max_lags=4)
        dl.fit(X, y, feature_names=names)
        assert dl.lag_coefs_ is not None

        # Persistence
        ar = ARPersistence(max_lag=4)
        ar.fit(y)
        assert ar.persistence_ is not None
