"""Tests for disagreement computation module."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from Code.Data_Pipeline.compute_disagreement import (
    load_spf_individual,
    compute_spf_level_disagreement,
    compute_michigan_level_disagreement,
    compute_spf_error_disagreement,
    compute_michigan_error_disagreement,
    compute_spf_gap_disagreement,
    compute_michigan_gap_disagreement,
)


class TestLoadSPFIndividual:
    """Tests for SPF individual forecast loading."""

    @pytest.fixture
    def mock_spf_csv(self, tmp_path):
        """Create mock SPF individual data."""
        spf_dir = tmp_path / "surveys" / "spf"
        spf_dir.mkdir(parents=True)

        data = pd.DataFrame({
            "YEAR": [2020, 2020, 2020, 2020, 2021, 2021],
            "QUARTER": [1, 1, 1, 2, 1, 1],
            "ID": [1, 2, 3, 1, 1, 2],
            "CPI6": [2.0, 2.5, 3.0, 2.2, 2.8, 3.1],
        })
        data.to_csv(spf_dir / "spf_cpi_individual.csv", index=False)

        return tmp_path

    def test_load_basic(self, mock_spf_csv):
        """Test basic loading."""
        with patch("Code.Data_Pipeline.compute_disagreement.DATA_RAW", mock_spf_csv):
            df = load_spf_individual()

        assert len(df) == 6
        assert "date" in df.columns
        assert "id" in df.columns
        assert "forecast" in df.columns

    def test_date_parsing(self, mock_spf_csv):
        """Test date is parsed correctly."""
        with patch("Code.Data_Pipeline.compute_disagreement.DATA_RAW", mock_spf_csv):
            df = load_spf_individual()

        # Check Q1 2020 date
        q1_2020 = df[df["date"].dt.year == 2020]["date"].iloc[0]
        assert q1_2020.month == 3  # End of Q1
        assert q1_2020.year == 2020


class TestComputeSPFLevelDisagreement:
    """Tests for SPF level disagreement computation."""

    @pytest.fixture
    def sample_spf_forecasts(self):
        """Create sample SPF forecasts."""
        records = []
        np.random.seed(42)

        # Q1 2023 - 20 forecasters
        for i in range(20):
            records.append({
                "date": pd.Timestamp("2023-03-31"),
                "id": i,
                "forecast": 2.5 + np.random.normal(0, 0.5),
            })

        # Q2 2023 - 25 forecasters
        for i in range(25):
            records.append({
                "date": pd.Timestamp("2023-06-30"),
                "id": i,
                "forecast": 3.0 + np.random.normal(0, 0.8),
            })

        return pd.DataFrame(records)

    def test_compute_level_basic(self, sample_spf_forecasts):
        """Test basic level disagreement computation."""
        result = compute_spf_level_disagreement(
            sample_spf_forecasts,
            min_forecasters=5,
            verbose=False,
        )

        assert len(result) == 2  # Two quarters
        assert "spf_1yr_iqr" in result.columns
        assert "spf_1yr_std" in result.columns
        assert "spf_1yr_n" in result.columns

    def test_iqr_positive(self, sample_spf_forecasts):
        """Test IQR is positive."""
        result = compute_spf_level_disagreement(
            sample_spf_forecasts,
            min_forecasters=5,
            verbose=False,
        )

        assert all(result["spf_1yr_iqr"] > 0)

    def test_min_forecasters_filter(self, sample_spf_forecasts):
        """Test minimum forecasters filter."""
        result = compute_spf_level_disagreement(
            sample_spf_forecasts,
            min_forecasters=30,  # Higher than either quarter
            verbose=False,
        )

        assert len(result) == 0  # No quarters pass filter


class TestComputeMichiganLevelDisagreement:
    """Tests for Michigan level disagreement computation."""

    @pytest.fixture
    def sample_michigan_data(self):
        """Create sample Michigan individual data."""
        np.random.seed(42)
        records = []

        # Q1 2023 - 100 respondents
        for i in range(100):
            records.append({
                "date": pd.Timestamp("2023-03-15"),
                "quarter": pd.Period("2023Q1", freq="Q"),
                "caseid": i,
                "weight": np.random.uniform(0.5, 2.0),
                "inflation_1yr": 3.0 + np.random.normal(0, 2.0),
                "inflation_5yr": 2.5 + np.random.normal(0, 1.0),
                "is_end_of_quarter": True,
            })

        # Q2 2023 - 80 respondents
        for i in range(80):
            records.append({
                "date": pd.Timestamp("2023-06-15"),
                "quarter": pd.Period("2023Q2", freq="Q"),
                "caseid": 100 + i,
                "weight": np.random.uniform(0.5, 2.0),
                "inflation_1yr": 3.5 + np.random.normal(0, 2.5),
                "inflation_5yr": 2.8 + np.random.normal(0, 1.2),
                "is_end_of_quarter": True,
            })

        return pd.DataFrame(records)

    def test_compute_level_basic(self, sample_michigan_data):
        """Test basic level disagreement computation."""
        result = compute_michigan_level_disagreement(
            df=sample_michigan_data,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert len(result) == 2  # Two quarters
        assert "michigan_1yr_iqr" in result.columns
        assert "michigan_5yr_iqr" in result.columns
        assert "michigan_1yr_std" in result.columns
        assert "michigan_5yr_std" in result.columns

    def test_both_horizons_computed(self, sample_michigan_data):
        """Test both 1yr and 5yr are computed."""
        result = compute_michigan_level_disagreement(
            df=sample_michigan_data,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        # Both should have valid values
        assert result["michigan_1yr_iqr"].notna().all()
        assert result["michigan_5yr_iqr"].notna().all()

    def test_household_higher_disagreement(self, sample_michigan_data):
        """Test that 1yr has higher disagreement than 5yr (per our mock data)."""
        result = compute_michigan_level_disagreement(
            df=sample_michigan_data,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        # 1yr should have higher IQR than 5yr (we set std=2.0 vs 1.0)
        assert result["michigan_1yr_iqr"].mean() > result["michigan_5yr_iqr"].mean()


class TestComputeErrorDisagreement:
    """Tests for error disagreement computation."""

    @pytest.fixture
    def sample_realized(self):
        """Create sample realized inflation."""
        return pd.DataFrame({
            "date": [pd.Timestamp("2023-03-31"), pd.Timestamp("2023-06-30")],
            "realized_1yr": [3.5, 4.0],
            "realized_5yr": [2.5, 2.8],
        })

    @pytest.fixture
    def sample_spf_for_error(self):
        """Create sample SPF forecasts."""
        np.random.seed(42)
        records = []

        for i in range(15):
            records.append({
                "date": pd.Timestamp("2023-03-31"),
                "id": i,
                "forecast": 2.5 + np.random.normal(0, 0.5),
            })

        return pd.DataFrame(records)

    def test_spf_error_disagreement(self, sample_spf_for_error, sample_realized):
        """Test SPF error disagreement computation."""
        result = compute_spf_error_disagreement(
            sample_spf_for_error,
            sample_realized,
            min_forecasters=5,
            verbose=False,
        )

        assert len(result) == 1  # One quarter
        assert "spf_error_1yr_iqr" in result.columns
        assert "spf_error_1yr_mean" in result.columns

    @pytest.fixture
    def sample_michigan_for_error(self):
        """Create sample Michigan data for error testing."""
        np.random.seed(42)
        records = []

        for i in range(50):
            records.append({
                "date": pd.Timestamp("2023-03-15"),
                "quarter": pd.Period("2023Q1", freq="Q"),
                "caseid": i,
                "weight": 1.0,
                "inflation_1yr": 3.0 + np.random.normal(0, 1.5),
                "inflation_5yr": 2.5 + np.random.normal(0, 0.8),
                "is_end_of_quarter": True,
            })

        return pd.DataFrame(records)

    def test_michigan_error_disagreement(self, sample_michigan_for_error, sample_realized):
        """Test Michigan error disagreement computation."""
        result = compute_michigan_error_disagreement(
            df=sample_michigan_for_error,
            realized=sample_realized,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert len(result) == 1  # One quarter
        assert "michigan_error_1yr_iqr" in result.columns
        assert "michigan_error_5yr_iqr" in result.columns


class TestComputeGapDisagreement:
    """Tests for gap disagreement computation."""

    @pytest.fixture
    def sample_benchmark(self):
        """Create sample benchmark forecasts."""
        return pd.DataFrame({
            "date": [pd.Timestamp("2023-03-31"), pd.Timestamp("2023-06-30")],
            "forecast": [2.5, 2.8],
        })

    @pytest.fixture
    def sample_spf_for_gap(self):
        """Create sample SPF forecasts for gap testing."""
        np.random.seed(42)
        records = []

        for i in range(20):
            records.append({
                "date": pd.Timestamp("2023-03-31"),
                "id": i,
                "forecast": 2.5 + np.random.normal(0, 0.5),
            })

        return pd.DataFrame(records)

    def test_spf_gap_disagreement(self, sample_spf_for_gap, sample_benchmark):
        """Test SPF gap disagreement computation."""
        result = compute_spf_gap_disagreement(
            sample_spf_for_gap,
            sample_benchmark,
            benchmark_name="bvar",
            min_forecasters=5,
            verbose=False,
        )

        assert len(result) == 1
        assert "spf_gap_bvar_1yr_iqr" in result.columns
        assert "spf_gap_bvar_1yr_std" in result.columns

    @pytest.fixture
    def sample_michigan_for_gap(self):
        """Create sample Michigan data for gap testing."""
        np.random.seed(42)
        records = []

        for i in range(60):
            records.append({
                "date": pd.Timestamp("2023-03-15"),
                "quarter": pd.Period("2023Q1", freq="Q"),
                "caseid": i,
                "weight": 1.0,
                "inflation_1yr": 3.0 + np.random.normal(0, 1.5),
                "inflation_5yr": 2.5 + np.random.normal(0, 0.8),
                "is_end_of_quarter": True,
            })

        return pd.DataFrame(records)

    def test_michigan_gap_disagreement_1yr(self, sample_michigan_for_gap, sample_benchmark):
        """Test Michigan 1yr gap disagreement computation."""
        result = compute_michigan_gap_disagreement(
            sample_benchmark,
            benchmark_name="pcbma",
            horizon="1yr",
            df=sample_michigan_for_gap,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert len(result) == 1
        assert "michigan_gap_pcbma_1yr_iqr" in result.columns
        assert "michigan_gap_pcbma_1yr_std" in result.columns

    def test_michigan_gap_disagreement_5yr(self, sample_michigan_for_gap, sample_benchmark):
        """Test Michigan 5yr gap disagreement computation."""
        result = compute_michigan_gap_disagreement(
            sample_benchmark,
            benchmark_name="oracle",
            horizon="5yr",
            df=sample_michigan_for_gap,
            use_end_of_quarter_only=False,
            min_respondents=30,
            verbose=False,
        )

        assert len(result) == 1
        assert "michigan_gap_oracle_5yr_iqr" in result.columns


class TestDisagreementRelationships:
    """Tests for relationships between disagreement measures."""

    def test_michigan_higher_than_spf(self):
        """Test that Michigan disagreement is typically higher than SPF.

        This is a key finding: households disagree more than professionals.
        """
        np.random.seed(42)

        # Create SPF forecasts (professional, low dispersion)
        spf_forecasts = pd.DataFrame({
            "date": [pd.Timestamp("2023-03-31")] * 30,
            "id": range(30),
            "forecast": 2.5 + np.random.normal(0, 0.3, 30),  # Low std
        })

        # Create Michigan data (household, high dispersion)
        michigan_records = []
        for i in range(100):
            michigan_records.append({
                "date": pd.Timestamp("2023-03-15"),
                "quarter": pd.Period("2023Q1", freq="Q"),
                "caseid": i,
                "weight": 1.0,
                "inflation_1yr": 3.0 + np.random.normal(0, 2.0, 1)[0],  # High std
                "inflation_5yr": 2.5 + np.random.normal(0, 1.0, 1)[0],
                "is_end_of_quarter": True,
            })
        michigan_df = pd.DataFrame(michigan_records)

        # Compute disagreement
        spf_disagree = compute_spf_level_disagreement(
            spf_forecasts, min_forecasters=5, verbose=False
        )
        michigan_disagree = compute_michigan_level_disagreement(
            df=michigan_df, use_end_of_quarter_only=False, min_respondents=30, verbose=False
        )

        # Michigan should have higher IQR
        assert michigan_disagree["michigan_1yr_iqr"].iloc[0] > spf_disagree["spf_1yr_iqr"].iloc[0]

    def test_iqr_std_relationship(self):
        """Test that IQR and STD are related (IQR ~1.35*STD for normal)."""
        np.random.seed(42)

        # Create normally distributed data
        michigan_records = []
        for i in range(200):
            michigan_records.append({
                "date": pd.Timestamp("2023-03-15"),
                "quarter": pd.Period("2023Q1", freq="Q"),
                "caseid": i,
                "weight": 1.0,
                "inflation_1yr": np.random.normal(3.0, 1.5),
                "inflation_5yr": np.random.normal(2.5, 1.0),
                "is_end_of_quarter": True,
            })
        michigan_df = pd.DataFrame(michigan_records)

        result = compute_michigan_level_disagreement(
            df=michigan_df, use_end_of_quarter_only=False, min_respondents=30, verbose=False
        )

        # For normal distribution, IQR should be approximately 1.35 * STD
        ratio = result["michigan_1yr_iqr"].iloc[0] / result["michigan_1yr_std"].iloc[0]
        assert 1.0 < ratio < 1.7  # Allow some tolerance
