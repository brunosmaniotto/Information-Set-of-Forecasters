"""Tests for Private Information tests (Section 4)."""

from unittest.mock import patch

import numpy as np
import pytest

from Code.Section_Specific.private_info import (
    gap_predictability_test,
    marginal_information_test,
    encompassing_test,
    hln_encompassing_test,
    constrained_forecast_combination,
    orthogonalized_private_info_test,
    cross_survey_information_ranking,
    HLNEncompassingResult,
    ConstrainedCombinationResult,
    OrthogonalizedResult,
)
from Code.Section_Specific.private_info.pipeline_tests import (
    run_single_model_comparison,
    survey_value_test,
)


class TestHorizonThreading:
    """h_quarters must flow from the entry point into diebold_mariano_test."""

    def test_run_single_model_comparison_passes_horizon(self):
        """run_single_model_comparison must call DM with h=h_quarters."""
        rng = np.random.default_rng(0)
        n = 60
        X = rng.standard_normal((n, 3))
        y = X[:, 0] + rng.standard_normal(n)
        feature_names = ["a", "b", "c"]

        with patch(
            "Code.Section_Specific.private_info.pipeline_tests.diebold_mariano_test",
            return_value=(0.0, 1.0),
        ) as mock_dm:
            run_single_model_comparison(
                model_name="ridge",
                X_without=X,
                X_with=X,
                y=y,
                feature_names_without=feature_names,
                feature_names_with=feature_names,
                survey_feature_name="a",
                h_quarters=4,
            )
            assert mock_dm.called
            kwargs = mock_dm.call_args.kwargs
            args = mock_dm.call_args.args
            h_passed = kwargs.get("h", args[2] if len(args) >= 3 else None)
            assert h_passed == 4, f"expected h=4 passed to DM, got {h_passed}"

    def test_survey_value_test_threads_horizon(self):
        """survey_value_test passes h_quarters down to DM."""
        rng = np.random.default_rng(1)
        n = 60
        X = rng.standard_normal((n, 3))
        y = X[:, 0] + rng.standard_normal(n)
        survey = X[:, 0] + rng.standard_normal(n) * 0.5

        with patch(
            "Code.Section_Specific.private_info.pipeline_tests.diebold_mariano_test",
            return_value=(0.0, 1.0),
        ) as mock_dm:
            survey_value_test(
                X=X,
                y_realized=y,
                survey_forecast=survey,
                feature_names=["a", "b", "c"],
                survey_name="s",
                models=["ridge"],
                h_quarters=20,
            )
            assert mock_dm.called
            kwargs = mock_dm.call_args.kwargs
            args = mock_dm.call_args.args
            h_passed = kwargs.get("h", args[2] if len(args) >= 3 else None)
            assert h_passed == 20


@pytest.fixture
def forecast_gap_data():
    """Create data with gap between survey and benchmark."""
    np.random.seed(42)
    n = 100

    # Realized values
    realized = np.cumsum(np.random.randn(n) * 0.5) + 2

    # Benchmark forecast (AR-like)
    benchmark = np.roll(realized, 1)
    benchmark[0] = realized[0]
    benchmark += np.random.randn(n) * 0.2

    # Survey forecast (has some private info)
    private_signal = np.random.randn(n) * 0.3
    survey = benchmark + 0.3 * private_signal + 0.2 * (realized - benchmark)

    # Gap
    gap = survey - benchmark

    # Features (public info)
    X = np.random.randn(n, 10)
    feature_names = [f'feature_{i}' for i in range(10)]

    return realized, survey, benchmark, gap, X, feature_names


@pytest.fixture
def multi_forecast_data():
    """Create data with multiple forecasts."""
    np.random.seed(42)
    n = 80

    realized = np.cumsum(np.random.randn(n) * 0.5) + 2

    forecasts = {
        'forecast_a': realized + np.random.randn(n) * 0.3,
        'forecast_b': realized + np.random.randn(n) * 0.5,
        'forecast_c': realized + np.random.randn(n) * 0.4,
    }

    benchmark = realized + np.random.randn(n) * 0.35

    return realized, forecasts, benchmark


class TestGapPredictabilityTest:
    """Tests for gap predictability test."""

    def test_basic_test(self, forecast_gap_data):
        """Gap predictability test runs correctly."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = gap_predictability_test(
            gap=gap,
            X=X,
            feature_names=feature_names,
            n_features=5,
        )

        assert result['status'] == 'success'
        assert 'r_squared' in result
        assert 'f_stat' in result
        assert 'f_pvalue' in result

    def test_predictability_interpretation(self, forecast_gap_data):
        """Test provides interpretation."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = gap_predictability_test(
            gap=gap,
            X=X,
            feature_names=feature_names,
        )

        assert 'interpretation' in result
        assert 'private_info_likely' in result


class TestMarginalInformationTest:
    """Tests for marginal information test (Mincer-Zarnowitz style)."""

    def test_marginal_info(self, forecast_gap_data):
        """Marginal information test runs correctly."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = marginal_information_test(
            realized=realized,
            benchmark_forecast=benchmark,
            survey_forecast=survey,
        )

        assert result['status'] == 'success'
        assert 'beta_benchmark' in result
        assert 'beta_survey' in result
        assert 'has_marginal_info' in result


class TestEncompassingTest:
    """Tests for Fair-Shiller encompassing test."""

    def test_encompassing(self, forecast_gap_data):
        """Encompassing test runs correctly."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = encompassing_test(
            realized=realized,
            forecast_A=benchmark,
            forecast_B=survey,
            name_A='Benchmark',
            name_B='Survey',
        )

        assert result['status'] == 'success'
        assert 'beta_Benchmark' in result
        assert 'beta_Survey' in result
        assert 'Benchmark_encompasses_Survey' in result
        assert 'Survey_encompasses_Benchmark' in result


class TestHLNEncompassingTest:
    """Tests for Harvey-Leybourne-Newbold encompassing test."""

    def test_hln_result_type(self, forecast_gap_data):
        """Returns correct result type."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = hln_encompassing_test(
            realized=realized,
            forecast_a=benchmark,
            forecast_b=survey,
            name_a='Benchmark',
            name_b='Survey',
        )

        assert isinstance(result, HLNEncompassingResult)
        assert hasattr(result, 'a_encompasses_b')
        assert hasattr(result, 'b_encompasses_a')
        assert hasattr(result, 'dm_statistic')
        assert hasattr(result, 'interpretation')

    def test_hln_statistics(self, forecast_gap_data):
        """HLN provides valid statistics."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = hln_encompassing_test(
            realized=realized,
            forecast_a=benchmark,
            forecast_b=survey,
        )

        assert np.isfinite(result.a_encompasses_b_stat)
        assert 0 <= result.a_encompasses_b_pvalue <= 1
        assert np.isfinite(result.dm_statistic)


class TestConstrainedForecastCombination:
    """Tests for constrained forecast combination."""

    def test_constrained_result_type(self, multi_forecast_data):
        """Returns correct result type."""
        realized, forecasts, _ = multi_forecast_data

        result = constrained_forecast_combination(
            realized=realized,
            forecasts=forecasts,
            constraint='sum_to_one',
        )

        assert isinstance(result, ConstrainedCombinationResult)
        assert hasattr(result, 'unconstrained_weights')
        assert hasattr(result, 'constrained_weights')
        assert hasattr(result, 'constraint_f_stat')

    def test_weights_sum_to_one(self, multi_forecast_data):
        """Constrained weights sum to one."""
        realized, forecasts, _ = multi_forecast_data

        result = constrained_forecast_combination(
            realized=realized,
            forecasts=forecasts,
            constraint='sum_to_one',
        )

        weight_sum = sum(result.constrained_weights.values())
        assert abs(weight_sum - 1.0) < 0.01

    def test_positive_constraint(self, multi_forecast_data):
        """Positive constraint produces non-negative weights."""
        realized, forecasts, _ = multi_forecast_data

        result = constrained_forecast_combination(
            realized=realized,
            forecasts=forecasts,
            constraint='both',  # sum to one AND positive
        )

        assert all(w >= -0.01 for w in result.constrained_weights.values())


class TestOrthogonalizedPrivateInfoTest:
    """Tests for orthogonalized private info test."""

    def test_orthogonalized_result_type(self, forecast_gap_data):
        """Returns correct result type."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = orthogonalized_private_info_test(
            realized=realized,
            survey_forecast=survey,
            benchmark_forecast=benchmark,
            public_features=X,
        )

        assert isinstance(result, OrthogonalizedResult)
        assert hasattr(result, 'gamma')
        assert hasattr(result, 'gamma_pvalue')
        assert hasattr(result, 'orthog_r_squared')
        assert hasattr(result, 'incremental_r_squared')
        assert hasattr(result, 'has_private_info')

    def test_orthogonalization_works(self, forecast_gap_data):
        """Orthogonalization removes public info component."""
        realized, survey, benchmark, gap, X, feature_names = forecast_gap_data

        result = orthogonalized_private_info_test(
            realized=realized,
            survey_forecast=survey,
            benchmark_forecast=benchmark,
            public_features=X,
        )

        # Orthog R-squared shows how much gap is explained by public
        assert 0 <= result.orthog_r_squared <= 1


class TestCrossSurveyInformationRanking:
    """Tests for cross-survey information ranking."""

    def test_ranking_output(self, multi_forecast_data):
        """Ranking produces expected output."""
        realized, forecasts, benchmark = multi_forecast_data

        result = cross_survey_information_ranking(
            realized=realized,
            survey_forecasts=forecasts,
            benchmark_forecast=benchmark,
        )

        assert 'ranking' in result
        assert 'top_survey' in result
        assert 'surveys_with_private_info' in result
        assert len(result['ranking']) == len(forecasts)

    def test_ranking_sorted(self, multi_forecast_data):
        """Surveys are sorted by information content."""
        realized, forecasts, benchmark = multi_forecast_data

        result = cross_survey_information_ranking(
            realized=realized,
            survey_forecasts=forecasts,
            benchmark_forecast=benchmark,
        )

        # Check ranking is sorted by beta_survey (descending)
        betas = [r['beta_survey'] for r in result['ranking']]
        assert betas == sorted(betas, reverse=True)


class TestInsufficientData:
    """Tests for handling insufficient data."""

    def test_hln_insufficient_data(self):
        """HLN handles insufficient data gracefully."""
        realized = np.array([1, 2, 3, 4, 5])
        forecast_a = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        forecast_b = np.array([1.2, 2.2, 3.2, 4.2, 5.2])

        result = hln_encompassing_test(realized, forecast_a, forecast_b)

        assert result.interpretation == "Insufficient data"

    def test_constrained_insufficient_data(self):
        """Constrained combination handles insufficient data."""
        realized = np.array([1, 2, 3, 4, 5])
        forecasts = {'a': realized + 0.1, 'b': realized + 0.2}

        result = constrained_forecast_combination(realized, forecasts)

        assert result.interpretation == "Insufficient data"

    def test_orthogonalized_insufficient_data(self):
        """Orthogonalized test handles insufficient data."""
        n = 10  # Too few
        realized = np.random.randn(n)
        survey = realized + 0.1
        benchmark = realized + 0.2
        public = np.random.randn(n, 3)

        result = orthogonalized_private_info_test(
            realized, survey, benchmark, public
        )

        assert result.interpretation == "Insufficient data"
