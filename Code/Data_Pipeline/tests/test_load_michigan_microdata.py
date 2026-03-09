"""Tests for Michigan microdata loading module."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from Code.Data_Pipeline.load_michigan_microdata import (
    weighted_median,
    load_michigan_individual,
    compute_michigan_quarterly_stats,
    compute_michigan_disagreement,
)


class TestWeightedMedian:
    """Tests for weighted median calculation."""

    def test_equal_weights(self):
        """Equal weights should give regular median."""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        result = weighted_median(values, weights)
        assert result == pytest.approx(3.0)

    def test_unequal_weights(self):
        """Unequal weights should shift median."""
        values = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, 1.0, 10.0])  # Heavy weight on 3
        result = weighted_median(values, weights)
        assert result == pytest.approx(3.0)

    def test_single_value(self):
        """Single value should return that value."""
        values = np.array([5.0])
        weights = np.array([1.0])
        result = weighted_median(values, weights)
        assert result == pytest.approx(5.0)

    def test_all_nan(self):
        """All NaN should return NaN."""
        values = np.array([np.nan, np.nan])
        weights = np.array([1.0, 1.0])
        result = weighted_median(values, weights)
        assert np.isnan(result)

    def test_some_nan(self):
        """NaN values should be excluded."""
        values = np.array([1.0, np.nan, 3.0])
        weights = np.array([1.0, 1.0, 1.0])
        result = weighted_median(values, weights)
        # After NaN removal, we have [1, 3] - median is at boundary
        assert result in [1.0, 3.0]

    def test_two_values(self):
        """Two values with equal weight."""
        values = np.array([2.0, 4.0])
        weights = np.array([1.0, 1.0])
        result = weighted_median(values, weights)
        # Should return the value at or just above 50% cumulative weight
        assert result in [2.0, 4.0]


class TestLoadMichiganIndividual:
    """Tests for individual data loading."""

    @pytest.fixture
    def mock_csv_data(self, tmp_path):
        """Create mock CSV data."""
        data = pd.DataFrame({
            "YYYYMM": [202303, 202303, 202306, 202306, 202309],
            "CASEID": [1, 2, 3, 4, 5],
            "WT": [1.0, 1.5, 1.0, 1.2, 1.0],
            "PX1": [3.0, 4.0, 2.5, 3.5, 5.0],
            "PX5": [2.5, 3.0, 2.0, 2.5, 3.0],
        })

        # Create directory and file
        michigan_dir = tmp_path / "surveys" / "michigan"
        michigan_dir.mkdir(parents=True)
        csv_path = michigan_dir / "michigan_individual.csv"
        data.to_csv(csv_path, index=False)

        return tmp_path

    def test_load_basic(self, mock_csv_data):
        """Test basic loading functionality."""
        with patch("Code.Data_Pipeline.load_michigan_microdata.DATA_RAW", mock_csv_data):
            with patch("Code.Data_Pipeline.load_michigan_microdata.SAMPLE_START", "1990-01-01"):
                df = load_michigan_individual()

        assert len(df) == 5
        assert "date" in df.columns
        assert "inflation_1yr" in df.columns
        assert "inflation_5yr" in df.columns
        assert "is_end_of_quarter" in df.columns

    def test_end_of_quarter_flag(self, mock_csv_data):
        """Test end-of-quarter flag is set correctly."""
        with patch("Code.Data_Pipeline.load_michigan_microdata.DATA_RAW", mock_csv_data):
            with patch("Code.Data_Pipeline.load_michigan_microdata.SAMPLE_START", "1990-01-01"):
                df = load_michigan_individual()

        # March and June should be end-of-quarter, September is also
        # In our mock data: March (2 obs), June (2 obs), September (1 obs)
        assert df["is_end_of_quarter"].sum() == 5  # All are end-of-quarter months

    def test_missing_code_cleaning(self, tmp_path):
        """Test that missing codes are converted to NaN."""
        data = pd.DataFrame({
            "YYYYMM": [202303, 202303, 202303],
            "CASEID": [1, 2, 3],
            "WT": [1.0, 1.0, 1.0],
            "PX1": [3.0, -97, 98],  # -97 and 98 are missing codes
            "PX5": [2.5, 96, 99],  # 96+ are missing codes
        })

        michigan_dir = tmp_path / "surveys" / "michigan"
        michigan_dir.mkdir(parents=True)
        csv_path = michigan_dir / "michigan_individual.csv"
        data.to_csv(csv_path, index=False)

        with patch("Code.Data_Pipeline.load_michigan_microdata.DATA_RAW", tmp_path):
            with patch("Code.Data_Pipeline.load_michigan_microdata.SAMPLE_START", "1990-01-01"):
                df = load_michigan_individual(clean=True)

        # Should have 1 valid PX1 and 1 valid PX5
        assert df["inflation_1yr"].notna().sum() == 1
        assert df["inflation_5yr"].notna().sum() == 1

    def test_file_not_found(self, tmp_path):
        """Test error when file doesn't exist."""
        with patch("Code.Data_Pipeline.load_michigan_microdata.DATA_RAW", tmp_path):
            with pytest.raises(FileNotFoundError):
                load_michigan_individual()


class TestComputeMichiganQuarterlyStats:
    """Tests for quarterly statistics computation."""

    @pytest.fixture
    def sample_individual_data(self):
        """Create sample individual data."""
        np.random.seed(42)
        # All in Q1 2023 (March only - 31 days)
        dates = pd.date_range("2023-03-01", periods=100, freq="h")[:100]  # Stay within March
        quarters = pd.to_datetime(dates).to_period("Q")

        return pd.DataFrame({
            "date": dates,
            "month": 3,
            "quarter": pd.Period("2023Q1", freq="Q"),  # Force single quarter
            "caseid": range(100),
            "weight": np.random.uniform(0.5, 2.0, 100),
            "inflation_1yr": np.random.normal(3.0, 1.5, 100),
            "inflation_5yr": np.random.normal(2.5, 1.0, 100),
            "is_end_of_quarter": True,
        })

    def test_compute_stats_basic(self, sample_individual_data):
        """Test basic stats computation."""
        stats = compute_michigan_quarterly_stats(
            sample_individual_data,
            use_end_of_quarter_only=False,  # We only have one month
            min_respondents=10,
        )

        assert len(stats) == 1  # One quarter
        assert "michigan_1yr_iqr" in stats.columns
        assert "michigan_1yr_std" in stats.columns
        assert "michigan_1yr_median" in stats.columns
        assert "michigan_5yr_iqr" in stats.columns

    def test_stats_values_reasonable(self, sample_individual_data):
        """Test that computed stats are reasonable."""
        stats = compute_michigan_quarterly_stats(
            sample_individual_data,
            use_end_of_quarter_only=False,
            min_respondents=10,
        )

        # IQR should be positive
        assert stats["michigan_1yr_iqr"].iloc[0] > 0
        assert stats["michigan_5yr_iqr"].iloc[0] > 0

        # STD should be close to what we generated (1.5 for 1yr, 1.0 for 5yr)
        assert 0.5 < stats["michigan_1yr_std"].iloc[0] < 3.0
        assert 0.3 < stats["michigan_5yr_std"].iloc[0] < 2.0

    def test_min_respondents_filter(self):
        """Test minimum respondents filtering."""
        df = pd.DataFrame({
            "date": pd.date_range("2023-03-01", periods=10),
            "month": 3,
            "quarter": pd.Period("2023Q1", freq="Q"),
            "caseid": range(10),
            "weight": 1.0,
            "inflation_1yr": [2.0] * 10,
            "inflation_5yr": [2.5] * 10,
            "is_end_of_quarter": True,
        })

        # With min_respondents=20, should get NaN
        stats = compute_michigan_quarterly_stats(
            df,
            use_end_of_quarter_only=False,
            min_respondents=20,
        )

        assert np.isnan(stats["michigan_1yr_iqr"].iloc[0])


class TestComputeMichiganDisagreement:
    """Tests for disagreement computation."""

    @pytest.fixture
    def sample_data_multi_quarter(self):
        """Create data spanning multiple quarters."""
        records = []

        # Q1 2023 (March) - 50 obs
        for i in range(50):
            records.append({
                "date": pd.Timestamp("2023-03-15"),
                "month": 3,
                "quarter": pd.Period("2023Q1", freq="Q"),
                "caseid": i,
                "weight": 1.0,
                "inflation_1yr": 2.0 + np.random.normal(0, 1),
                "inflation_5yr": 2.5 + np.random.normal(0, 0.5),
                "is_end_of_quarter": True,
            })

        # Q2 2023 (June) - 60 obs
        for i in range(60):
            records.append({
                "date": pd.Timestamp("2023-06-15"),
                "month": 6,
                "quarter": pd.Period("2023Q2", freq="Q"),
                "caseid": 100 + i,
                "weight": 1.0,
                "inflation_1yr": 3.0 + np.random.normal(0, 1.5),
                "inflation_5yr": 2.8 + np.random.normal(0, 0.7),
                "is_end_of_quarter": True,
            })

        return pd.DataFrame(records)

    def test_disagreement_1yr(self, sample_data_multi_quarter):
        """Test 1-year disagreement computation."""
        result = compute_michigan_disagreement(
            horizon="1yr",
            df=sample_data_multi_quarter,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert len(result) == 2  # Two quarters
        assert "michigan_1yr_iqr" in result.columns
        assert "michigan_1yr_std" in result.columns
        assert all(result["michigan_1yr_iqr"] > 0)

    def test_disagreement_5yr(self, sample_data_multi_quarter):
        """Test 5-year disagreement computation."""
        result = compute_michigan_disagreement(
            horizon="5yr",
            df=sample_data_multi_quarter,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert len(result) == 2
        assert "michigan_5yr_iqr" in result.columns
        # 5yr should have lower dispersion than 1yr (per our mock data)

    def test_sample_count(self, sample_data_multi_quarter):
        """Test that sample count is recorded."""
        result = compute_michigan_disagreement(
            horizon="1yr",
            df=sample_data_multi_quarter,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert "michigan_1yr_n" in result.columns
        assert result["michigan_1yr_n"].iloc[0] == 50  # Q1
        assert result["michigan_1yr_n"].iloc[1] == 60  # Q2
