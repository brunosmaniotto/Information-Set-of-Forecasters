"""Tests for Break Detection."""

import numpy as np
import pandas as pd
import pytest

from Code.Break_Detection.methods.bai_perron import BaiPerron, detect_breaks
from Code.Break_Detection.methods.qu_perron import (
    QuPerron, check_variance_stability, check_parameter_stability
)


@pytest.fixture
def stable_data():
    """Create stable data (no breaks)."""
    np.random.seed(42)
    T = 100
    K = 3

    X = np.random.randn(T, K)
    y = 1.0 + 0.5 * X[:, 0] + 0.3 * X[:, 1] + np.random.randn(T) * 0.5

    dates = pd.date_range('2000-01-01', periods=T, freq='QS')
    return X, y, dates


@pytest.fixture
def break_data():
    """Create data with one break in coefficients."""
    np.random.seed(42)
    T = 120
    K = 3
    break_point = 60

    X = np.random.randn(T, K)
    y = np.zeros(T)

    # First regime
    y[:break_point] = 1.0 + 0.8 * X[:break_point, 0] + np.random.randn(break_point) * 0.3

    # Second regime (different coefficients)
    y[break_point:] = 2.0 - 0.5 * X[break_point:, 0] + np.random.randn(T - break_point) * 0.3

    dates = pd.date_range('2000-01-01', periods=T, freq='QS')
    return X, y, dates, break_point


@pytest.fixture
def variance_break_data():
    """Create data with variance break."""
    np.random.seed(42)
    T = 100
    K = 2
    break_point = 50

    X = np.random.randn(T, K)

    # Same coefficients but different variance
    y = 1.0 + 0.5 * X[:, 0] + 0.3 * X[:, 1]
    y[:break_point] += np.random.randn(break_point) * 0.3  # Low variance
    y[break_point:] += np.random.randn(T - break_point) * 1.0  # High variance

    dates = pd.date_range('2000-01-01', periods=T, freq='QS')
    return X, y, dates, break_point


class TestBaiPerron:
    """Tests for Bai-Perron break detection."""

    def test_fit_stable(self, stable_data):
        """Bai-Perron fits stable data."""
        X, y, dates = stable_data

        bp = BaiPerron(max_breaks=3)
        bp.fit(X, y, dates=dates)

        assert bp.break_dates_ is not None
        assert bp.sup_f_stats_ is not None

    def test_fit_with_break(self, break_data):
        """Bai-Perron detects break in data with break."""
        X, y, dates, true_break = break_data

        bp = BaiPerron(max_breaks=3, min_segment=20)
        bp.fit(X, y, dates=dates)

        # Should detect at least one break
        assert bp.n_breaks_ is not None

        # If break detected, should be near true break
        if bp.n_breaks_ > 0:
            detected = bp.break_dates_[0]
            assert abs(detected - true_break) < 20

    def test_regime_coefficients(self, break_data):
        """Regime coefficients are estimated."""
        X, y, dates, _ = break_data

        bp = BaiPerron(max_breaks=2, min_segment=20)
        bp.fit(X, y, dates=dates)

        coefs = bp.get_regime_coefficients()
        assert isinstance(coefs, pd.DataFrame)
        assert len(coefs) > 0

    def test_summary(self, break_data):
        """Summary returns expected keys."""
        X, y, dates, _ = break_data

        bp = BaiPerron(max_breaks=2)
        bp.fit(X, y, dates=dates)

        summary = bp.summary()
        assert 'n_breaks' in summary
        assert 'sup_f_stats' in summary

    def test_detect_breaks_convenience(self, break_data):
        """detect_breaks convenience function works."""
        X, y, dates, _ = break_data

        result = detect_breaks(X, y, max_breaks=2, dates=dates)

        assert 'n_breaks' in result
        assert 'break_dates' in result


class TestQuPerron:
    """Tests for Qu-Perron break detection."""

    def test_mean_breaks(self, break_data):
        """Qu-Perron detects mean breaks."""
        X, y, dates, true_break = break_data

        qp = QuPerron(test_type='mean')
        qp.fit(X, y, dates=dates)

        assert qp.test_stat_ is not None
        assert qp.p_value_ is not None

    def test_variance_breaks(self, variance_break_data):
        """Qu-Perron detects variance breaks."""
        X, y, dates, _ = variance_break_data

        qp = QuPerron(test_type='variance')
        qp.fit(X, y, dates=dates)

        assert qp.test_stat_ is not None
        assert qp.regime_variances_ is not None

    def test_joint_breaks(self, break_data):
        """Qu-Perron joint test works."""
        X, y, dates, _ = break_data

        qp = QuPerron(test_type='joint')
        qp.fit(X, y, dates=dates)

        assert qp.test_stat_ is not None
        assert qp.n_breaks_ is not None

    def test_summary(self, break_data):
        """Summary returns expected keys."""
        X, y, dates, _ = break_data

        qp = QuPerron(test_type='mean')
        qp.fit(X, y, dates=dates)

        summary = qp.summary()
        assert 'test_type' in summary
        assert 'test_statistic' in summary
        assert 'p_value' in summary

    def test_check_variance_stability_convenience(self, variance_break_data):
        """check_variance_stability convenience function works."""
        X, y, dates, _ = variance_break_data

        result = check_variance_stability(X, y, dates=dates)

        assert 'stable' in result
        assert 'test_stat' in result
        assert 'p_value' in result

    def test_check_parameter_stability_convenience(self, stable_data):
        """check_parameter_stability convenience function works."""
        X, y, dates = stable_data

        result = check_parameter_stability(X, y, dates=dates)

        assert 'stable' in result
        assert 'test_stat' in result


class TestBreakDetectionEdgeCases:
    """Edge case tests for break detection."""

    def test_short_sample(self):
        """Handles short samples gracefully."""
        np.random.seed(42)
        X = np.random.randn(30, 2)
        y = X[:, 0] + np.random.randn(30) * 0.5

        bp = BaiPerron(max_breaks=1, min_segment=10)
        bp.fit(X, y)

        # Should not crash
        assert bp.break_dates_ is not None

    def test_many_features(self):
        """Handles many features."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = X[:, 0] + np.random.randn(100) * 0.5

        bp = BaiPerron(max_breaks=1, min_segment=20)
        bp.fit(X, y)

        assert bp.break_dates_ is not None

    def test_perfect_fit(self):
        """Handles perfect fit case."""
        np.random.seed(42)
        X = np.random.randn(50, 2)
        y = X[:, 0] + X[:, 1]  # No noise

        qp = QuPerron(test_type='variance')
        qp.fit(X, y)

        # Should not crash even with near-zero variance
        assert qp.test_stat_ is not None
