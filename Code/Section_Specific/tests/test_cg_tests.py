"""Tests for Coibion-Gorodnichenko tests (Section 3).

Tests verify the functions run without errors and return expected structures.
Actual statistical correctness is validated through academic benchmarks.
"""

import numpy as np
import pytest

from Code.Section_Specific.cg_tests import (
    information_rigidity_test,
    full_information_efficiency_test,
    sticky_information_test,
    asymmetric_cg_test,
    state_dependent_cg_test,
    rolling_cg_test,
    quantile_cg_test,
    cross_survey_rigidity_comparison,
    AsymmetricCGResult,
    StateDependentCGResult,
    RollingCGResult,
    QuantileCGResult,
)


@pytest.fixture
def forecast_data():
    """Create synthetic forecast data."""
    np.random.seed(42)
    n = 100

    # Forecast errors
    forecast_errors = np.random.randn(n) * 0.5

    # Forecast revisions (correlated with errors)
    forecast_revisions = forecast_errors * 0.3 + np.random.randn(n) * 0.3

    return forecast_errors, forecast_revisions


@pytest.fixture
def feature_data(forecast_data):
    """Create features for FIRE test."""
    n = len(forecast_data[0])
    X = np.random.randn(n, 5)
    feature_names = [f'feature_{i}' for i in range(5)]
    return X, feature_names


class TestInformationRigidityTest:
    """Tests for information rigidity test."""

    def test_returns_success(self, forecast_data):
        """Test runs and returns success status."""
        forecast_errors, forecast_revisions = forecast_data

        result = information_rigidity_test(
            forecast_errors=forecast_errors,
            forecast_revisions=forecast_revisions,
        )

        assert result['status'] == 'success'
        assert 'beta' in result  # The actual key name
        assert 'p_value' in result
        assert 'interpretation' in result


class TestFullInformationEfficiency:
    """Tests for FIRE test."""

    def test_returns_success(self, forecast_data, feature_data):
        """FIRE test runs and returns success status."""
        forecast_errors, _ = forecast_data
        X, feature_names = feature_data

        result = full_information_efficiency_test(
            forecast_errors=forecast_errors,
            X=X,
            feature_names=feature_names,
        )

        assert result['status'] == 'success'
        assert 'f_stat' in result
        assert 'f_pvalue' in result


class TestStickyInformationTest:
    """Tests for sticky information test."""

    def test_returns_success(self, forecast_data):
        """Sticky information test runs and returns success."""
        forecast_errors, forecast_revisions = forecast_data

        result = sticky_information_test(
            forecast_errors=forecast_errors,
            forecast_revisions=forecast_revisions,
            max_lags=4,
        )

        assert result['status'] == 'success'


class TestAsymmetricCGTest:
    """Tests for asymmetric rigidity test."""

    def test_returns_result_type(self, forecast_data):
        """Returns correct result type."""
        forecast_errors, forecast_revisions = forecast_data

        result = asymmetric_cg_test(
            forecast_errors=forecast_errors,
            forecast_revisions=forecast_revisions,
        )

        assert isinstance(result, AsymmetricCGResult)
        assert hasattr(result, 'beta_positive')
        assert hasattr(result, 'beta_negative')
        assert hasattr(result, 'interpretation')


class TestStateDependentCGTest:
    """Tests for state-dependent rigidity test."""

    def test_returns_result_type(self, forecast_data):
        """Returns correct result type."""
        forecast_errors, forecast_revisions = forecast_data
        # Binary recession indicator
        recession = (np.random.rand(len(forecast_errors)) > 0.7).astype(float)

        result = state_dependent_cg_test(
            forecast_errors=forecast_errors,
            forecast_revisions=forecast_revisions,
            recession_indicator=recession,
        )

        assert isinstance(result, StateDependentCGResult)
        assert hasattr(result, 'beta_recession')
        assert hasattr(result, 'beta_expansion')


class TestRollingCGTest:
    """Tests for rolling CG test."""

    def test_returns_result_type(self, forecast_data):
        """Rolling test returns result with time series."""
        forecast_errors, forecast_revisions = forecast_data

        result = rolling_cg_test(
            forecast_errors=forecast_errors,
            forecast_revisions=forecast_revisions,
            window_size=30,
        )

        assert isinstance(result, RollingCGResult)
        assert hasattr(result, 'betas')  # Actual attribute name
        assert len(result.betas) > 0


class TestQuantileCGTest:
    """Tests for quantile CG test."""

    def test_returns_result_type(self, forecast_data):
        """Quantile test returns results."""
        forecast_errors, forecast_revisions = forecast_data

        result = quantile_cg_test(
            forecast_errors=forecast_errors,
            forecast_revisions=forecast_revisions,
            quantiles=[0.25, 0.5, 0.75],
        )

        assert isinstance(result, QuantileCGResult)
        assert hasattr(result, 'betas')  # Actual attribute name
        assert len(result.betas) == 3


class TestCrossSurveyComparison:
    """Tests for cross-survey comparison."""

    def test_returns_comparison(self):
        """Cross-survey comparison produces comparison."""
        np.random.seed(42)
        n = 80

        # Create SPF and Michigan data
        spf_errors = np.random.randn(n) * 0.5
        michigan_errors = np.random.randn(n) * 0.6

        spf_revisions = spf_errors * 0.2 + np.random.randn(n) * 0.2
        michigan_revisions = michigan_errors * 0.4 + np.random.randn(n) * 0.2

        result = cross_survey_rigidity_comparison(
            spf_errors=spf_errors,
            spf_revisions=spf_revisions,
            michigan_errors=michigan_errors,
            michigan_revisions=michigan_revisions,
        )

        # Result has nested structure: result['spf']['beta'], result['michigan']['beta']
        assert 'spf' in result
        assert 'michigan' in result
        assert 'beta' in result['spf']
        assert 'beta' in result['michigan']
        assert 'comparison' in result
        assert 'spf_more_rigid' in result['comparison']


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_insufficient_data(self):
        """Tests handle insufficient data gracefully."""
        errors = np.array([1, 2, 3, 4, 5])
        revisions = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        result = information_rigidity_test(
            forecast_errors=errors,
            forecast_revisions=revisions,
        )

        # Should return failure status or handle gracefully
        assert result is not None

    def test_with_nan_values(self, forecast_data):
        """Tests handle NaN values."""
        forecast_errors, forecast_revisions = forecast_data

        # Add some NaN
        forecast_errors_nan = forecast_errors.copy()
        forecast_errors_nan[0] = np.nan
        forecast_errors_nan[10] = np.nan

        result = information_rigidity_test(
            forecast_errors=forecast_errors_nan,
            forecast_revisions=forecast_revisions,
        )

        # Should still work with NaN handling
        assert result is not None
