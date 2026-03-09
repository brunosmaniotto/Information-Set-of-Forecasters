"""Tests for build_features module."""

import numpy as np
import pandas as pd
import pytest

from Code.Data_Pipeline.build_features import (
    apply_yoy_pct,
    apply_qoq_pct,
    apply_qoq_diff,
    apply_mom_change,
    create_lag,
    compute_rolling_zscore,
    compute_rolling_ma,
    compute_rolling_volatility,
    convert_to_quarterly,
)


class TestTransformations:
    """Tests for feature transformations."""

    def test_apply_yoy_pct(self):
        """Year-over-year percent change calculation."""
        # Create 24 months of data
        dates = pd.date_range("2020-01-01", periods=24, freq="ME")
        values = [100 + i for i in range(24)]  # Linear increase
        df = pd.DataFrame({"date": dates, "col": values})

        result = apply_yoy_pct(df, "col")

        # YoY should be ~12% after 12 months (12/100)
        assert pd.isna(result.iloc[:12]).all()  # First 12 should be NaN
        assert result.iloc[12] == pytest.approx(12.0, rel=0.01)

    def test_apply_qoq_pct(self):
        """Quarter-over-quarter percent change calculation."""
        dates = pd.date_range("2020-01-01", periods=12, freq="ME")
        values = [100, 100, 100, 110, 110, 110, 121, 121, 121, 133.1, 133.1, 133.1]
        df = pd.DataFrame({"date": dates, "col": values})

        result = apply_qoq_pct(df, "col")

        assert pd.isna(result.iloc[:3]).all()
        assert result.iloc[3] == pytest.approx(10.0, rel=0.01)

    def test_apply_qoq_diff(self):
        """Quarter-over-quarter difference calculation."""
        dates = pd.date_range("2020-01-01", periods=6, freq="ME")
        values = [1.0, 1.0, 1.0, 1.5, 1.5, 1.5]
        df = pd.DataFrame({"date": dates, "col": values})

        result = apply_qoq_diff(df, "col")

        assert pd.isna(result.iloc[:3]).all()
        assert result.iloc[3] == pytest.approx(0.5, rel=0.01)

    def test_apply_mom_change(self):
        """Month-over-month change calculation."""
        dates = pd.date_range("2020-01-01", periods=4, freq="ME")
        values = [100, 105, 110, 120]
        df = pd.DataFrame({"date": dates, "col": values})

        result = apply_mom_change(df, "col")

        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == pytest.approx(5.0)
        assert result.iloc[2] == pytest.approx(5.0)
        assert result.iloc[3] == pytest.approx(10.0)


class TestLags:
    """Tests for lag creation."""

    def test_create_lag_1q(self):
        """Create 1-quarter lag (3 months)."""
        values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9])
        result = create_lag(values, lag=1)

        # Should shift by 3 months
        assert pd.isna(result.iloc[:3]).all()
        assert result.iloc[3] == 1
        assert result.iloc[6] == 4

    def test_create_lag_4q(self):
        """Create 4-quarter lag (12 months)."""
        values = pd.Series(range(15))
        result = create_lag(values, lag=4)

        assert pd.isna(result.iloc[:12]).all()
        assert result.iloc[12] == 0
        assert result.iloc[14] == 2


class TestRollingTransforms:
    """Tests for rolling transformations."""

    def test_rolling_zscore(self):
        """Rolling z-score calculation."""
        np.random.seed(42)
        values = pd.Series(np.random.normal(0, 1, 100))

        result = compute_rolling_zscore(values, window=60)

        # After warm-up, z-scores should be roughly standard normal
        valid = result.iloc[60:]
        assert valid.mean() == pytest.approx(0, abs=0.5)
        assert valid.std() == pytest.approx(1, abs=0.5)

    def test_rolling_ma(self):
        """Rolling moving average calculation."""
        values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

        result = compute_rolling_ma(values, window=3)

        # MA at position 2 = (1+2+3)/3 = 2
        assert result.iloc[2] == pytest.approx(2.0)
        # MA at position 11 = (10+11+12)/3 = 11
        assert result.iloc[11] == pytest.approx(11.0)

    def test_rolling_volatility(self):
        """Rolling volatility calculation."""
        # Constant series has zero volatility
        values = pd.Series([5.0] * 20)
        result = compute_rolling_volatility(values, window=5)

        assert result.iloc[-1] == pytest.approx(0.0)


class TestQuarterly:
    """Tests for quarterly conversion."""

    def test_convert_to_quarterly(self):
        """Monthly to quarterly conversion."""
        dates = pd.date_range("2020-01-01", periods=12, freq="ME")
        values = list(range(12))
        df = pd.DataFrame({"date": dates, "val": values})

        result = convert_to_quarterly(df)

        # Should have 4 quarters
        assert len(result) == 4

        # Last value of each quarter
        assert result["val"].iloc[0] == 2   # Jan-Mar, last is Mar (idx 2)
        assert result["val"].iloc[1] == 5   # Apr-Jun, last is Jun (idx 5)
        assert result["val"].iloc[2] == 8   # Jul-Sep, last is Sep (idx 8)
        assert result["val"].iloc[3] == 11  # Oct-Dec, last is Dec (idx 11)
