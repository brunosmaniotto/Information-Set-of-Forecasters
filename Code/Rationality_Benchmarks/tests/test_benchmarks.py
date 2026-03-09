"""Tests for Rationality Benchmarks (PC-BMA and BVAR)."""

import numpy as np
import pandas as pd
import pytest

from Code.Rationality_Benchmarks.phillips_curve import (
    PhillipsCurveBMA,
    construct_slack_measures,
    get_inflation_measures,
)


@pytest.fixture
def sample_macro_data():
    """Create sample macroeconomic data."""
    np.random.seed(42)
    n = 120
    dates = pd.date_range('2000-01-01', periods=n, freq='QS')

    df = pd.DataFrame({
        'cpi_headline_yoy': 2 + np.cumsum(np.random.randn(n) * 0.3),
        'cpi_core_yoy': 2 + np.cumsum(np.random.randn(n) * 0.2),
        'pce_core_yoy': 2 + np.cumsum(np.random.randn(n) * 0.2),
        'gdp_growth': 2 + np.random.randn(n) * 1,
        'unemployment_rate': 5 + np.cumsum(np.random.randn(n) * 0.2),
        'natural_rate': np.full(n, 4.5),
        'ffr': 3 + np.cumsum(np.random.randn(n) * 0.3).clip(0, 10),
        'capacity_utilization': 80 + np.random.randn(n) * 2,
        'spf_1yr': 2.5 + np.cumsum(np.random.randn(n) * 0.1),
    }, index=dates)

    return df


class TestPhillipsCurveBMA:
    """Tests for Phillips Curve BMA benchmark."""

    def test_construct_slack_measures(self, sample_macro_data):
        """Slack measures are constructed correctly."""
        slack = construct_slack_measures(sample_macro_data)

        assert 'unemployment_gap' in slack.columns
        assert len(slack) == len(sample_macro_data)
        assert not slack['unemployment_gap'].isna().all()

    def test_get_inflation_measures(self, sample_macro_data):
        """Inflation measures are extracted correctly."""
        inflation = get_inflation_measures(sample_macro_data)

        assert 'cpi_headline_yoy' in inflation.columns
        assert 'cpi_core_yoy' in inflation.columns

    def test_pc_bma_fit(self, sample_macro_data):
        """Phillips Curve BMA fits successfully."""
        pc_bma = PhillipsCurveBMA(horizon_quarters=4)
        pc_bma.fit(sample_macro_data)

        assert pc_bma.is_fitted_
        assert len(pc_bma.models_) > 0
        assert pc_bma.bma_weights_ is not None

    def test_pc_bma_predict(self, sample_macro_data):
        """Phillips Curve BMA generates predictions."""
        pc_bma = PhillipsCurveBMA(horizon_quarters=4)
        pc_bma.fit(sample_macro_data)

        forecast = pc_bma.predict(sample_macro_data)

        assert isinstance(forecast, pd.Series)
        assert len(forecast) > 0
        assert not forecast.isna().all()

    def test_pc_bma_weights_sum_to_one(self, sample_macro_data):
        """BMA weights sum to 1."""
        pc_bma = PhillipsCurveBMA(horizon_quarters=4)
        pc_bma.fit(sample_macro_data)

        weights = pc_bma.get_weights()
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_pc_bma_different_horizons(self, sample_macro_data):
        """PC BMA works with different horizons."""
        for h in [1, 4, 8]:
            pc_bma = PhillipsCurveBMA(horizon_quarters=h)
            pc_bma.fit(sample_macro_data)
            assert pc_bma.is_fitted_

    def test_pc_bma_summary(self, sample_macro_data):
        """PC BMA summary works."""
        pc_bma = PhillipsCurveBMA(horizon_quarters=4)
        pc_bma.fit(sample_macro_data)

        summary = pc_bma.summary()
        assert "Phillips Curve" in summary
        assert "Specification Weights" in summary


