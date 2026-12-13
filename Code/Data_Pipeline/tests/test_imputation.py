"""Tests for imputation module."""

import numpy as np
import pandas as pd
import pytest

from Code.Data_Pipeline.imputation import (
    forward_fill,
    linear_interpolate,
    mean_impute,
    get_imputation_strategy,
    impute_features,
)


class TestForwardFill:
    """Tests for forward fill."""

    def test_basic_ffill(self):
        """Basic forward fill."""
        series = pd.Series([1.0, np.nan, np.nan, 4.0])
        result = forward_fill(series)

        assert result.iloc[1] == 1.0
        assert result.iloc[2] == 1.0
        assert result.iloc[3] == 4.0

    def test_ffill_with_limit(self):
        """Forward fill respects limit."""
        series = pd.Series([1.0, np.nan, np.nan, np.nan, np.nan, np.nan, 7.0])
        result = forward_fill(series, limit=2)

        assert result.iloc[1] == 1.0
        assert result.iloc[2] == 1.0
        assert pd.isna(result.iloc[3])  # Exceeded limit
        assert pd.isna(result.iloc[4])


class TestLinearInterpolate:
    """Tests for linear interpolation."""

    def test_basic_interpolation(self):
        """Basic linear interpolation."""
        series = pd.Series([1.0, np.nan, np.nan, 4.0])
        result = linear_interpolate(series)

        assert result.iloc[1] == pytest.approx(2.0)
        assert result.iloc[2] == pytest.approx(3.0)

    def test_interpolate_respects_limit(self):
        """Interpolation respects limit."""
        series = pd.Series([0.0, np.nan, np.nan, np.nan, np.nan, np.nan, 6.0])
        result = linear_interpolate(series, limit=2)

        # Only first 2 after start and last 2 before end get interpolated
        assert result.iloc[1] == pytest.approx(1.0)
        assert result.iloc[2] == pytest.approx(2.0)
        # Middle should still be NaN
        assert pd.isna(result.iloc[3])


class TestMeanImpute:
    """Tests for mean imputation."""

    def test_mean_impute(self):
        """Mean imputation fills with series mean."""
        series = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
        result = mean_impute(series)

        # Mean = (1+2+4+5)/4 = 3
        assert result.iloc[2] == pytest.approx(3.0)


class TestStrategySelection:
    """Tests for imputation strategy selection."""

    def test_level_series_get_ffill(self):
        """Level series should use forward fill."""
        assert get_imputation_strategy("unrate") == "ffill"
        assert get_imputation_strategy("fed_funds") == "ffill"
        assert get_imputation_strategy("treasury_10y") == "ffill"
        assert get_imputation_strategy("vix") == "ffill"

    def test_growth_series_get_interpolate(self):
        """Growth series should use interpolation."""
        assert get_imputation_strategy("gdp_yoy") == "interpolate"
        assert get_imputation_strategy("cpi_qoq") == "interpolate"
        assert get_imputation_strategy("yield_curve_10y_2y") == "interpolate"

    def test_unknown_get_mean(self):
        """Unknown series default to mean."""
        assert get_imputation_strategy("some_random_column") == "mean"


class TestImputeFeatures:
    """Tests for full imputation pipeline."""

    def test_impute_removes_all_nans(self):
        """Imputation should remove all NaN values."""
        df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=10, freq="QE"),
            "unrate": [4.0, 4.1, np.nan, 4.3, 4.4, 4.5, np.nan, 4.7, 4.8, 4.9],
            "gdp_yoy": [2.0, np.nan, np.nan, 2.6, 2.8, 3.0, 3.2, np.nan, 3.6, 3.8],
        })

        result = impute_features(df)

        assert result.isna().sum().sum() == 0

    def test_impute_preserves_non_missing(self):
        """Imputation should not modify non-missing values."""
        df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=5, freq="QE"),
            "col": [1.0, 2.0, np.nan, 4.0, 5.0],
        })

        result = impute_features(df)

        assert result["col"].iloc[0] == 1.0
        assert result["col"].iloc[1] == 2.0
        assert result["col"].iloc[3] == 4.0
        assert result["col"].iloc[4] == 5.0
