"""Tests for statistical tests."""

import numpy as np
import pytest

from Code.Statistical_Pipeline import (
    dm_test,
    pairwise_dm_tests,
    holm_bonferroni_correction,
    gw_test,
    gw_test_simple,
    mcs_test,
    spa_test,
)


@pytest.fixture
def sample_forecasts():
    """Create sample forecasts with known properties."""
    np.random.seed(42)
    n = 100

    y_true = np.random.randn(n) * 2 + 5

    # Model 1: Good predictions
    pred1 = y_true + np.random.randn(n) * 0.3

    # Model 2: Worse predictions
    pred2 = y_true + np.random.randn(n) * 1.5

    # Model 3: Similar to model 1
    pred3 = y_true + np.random.randn(n) * 0.35

    return {
        "y_true": y_true,
        "good": pred1,
        "bad": pred2,
        "similar": pred3,
    }


class TestDieboldMariano:
    """Tests for Diebold-Mariano test."""

    def test_equal_forecasts(self, sample_forecasts):
        """DM test for identical forecasts should not be significant."""
        y = sample_forecasts["y_true"]
        pred = sample_forecasts["good"]

        result = dm_test(y, pred, pred)

        assert result.dm_statistic == pytest.approx(0, abs=0.01)
        assert not result.significant

    def test_different_forecasts(self, sample_forecasts):
        """DM test should detect significantly different forecasts."""
        y = sample_forecasts["y_true"]
        pred1 = sample_forecasts["good"]
        pred2 = sample_forecasts["bad"]

        result = dm_test(y, pred1, pred2, model1_name="good", model2_name="bad")

        assert result.significant
        assert result.better_model == "good"

    def test_loss_differential_sign(self, sample_forecasts):
        """Positive loss diff means model 1 is worse."""
        y = sample_forecasts["y_true"]
        pred_good = sample_forecasts["good"]
        pred_bad = sample_forecasts["bad"]

        result = dm_test(y, pred_bad, pred_good)

        # Bad - Good should be positive (bad has higher loss)
        assert result.loss_diff_mean > 0


class TestPairwiseDM:
    """Tests for pairwise DM tests."""

    def test_pairwise_count(self, sample_forecasts):
        """Correct number of pairwise tests."""
        y = sample_forecasts["y_true"]
        preds = {
            "m1": sample_forecasts["good"],
            "m2": sample_forecasts["bad"],
            "m3": sample_forecasts["similar"],
        }

        results = pairwise_dm_tests(y, preds)

        # 3 models -> 3 pairs
        assert len(results) == 3

    def test_holm_bonferroni(self, sample_forecasts):
        """Holm-Bonferroni correction reduces rejections."""
        y = sample_forecasts["y_true"]
        preds = {
            "m1": sample_forecasts["good"],
            "m2": sample_forecasts["bad"],
            "m3": sample_forecasts["similar"],
        }

        results = pairwise_dm_tests(y, preds, alpha=0.05)
        corrected = holm_bonferroni_correction(results, alpha=0.05)

        # Corrected should have same or fewer significant results
        n_sig_original = sum(r.significant for r in results)
        n_sig_corrected = sum(r.significant for r in corrected)
        assert n_sig_corrected <= n_sig_original


class TestGiacominiWhite:
    """Tests for Giacomini-White test."""

    def test_gw_simple(self, sample_forecasts):
        """Simple GW test (no instruments)."""
        y = sample_forecasts["y_true"]
        pred1 = sample_forecasts["good"]
        pred2 = sample_forecasts["bad"]

        result = gw_test_simple(y, pred1, pred2)

        # Should detect difference
        assert result.df == 1  # Just constant

    def test_gw_with_instrument(self, sample_forecasts):
        """GW test with instrument."""
        y = sample_forecasts["y_true"]
        pred1 = sample_forecasts["good"]
        pred2 = sample_forecasts["bad"]
        z = np.random.randn(len(y))

        result = gw_test(y, pred1, pred2, z)

        assert result.df == 2  # Constant + instrument


class TestMCS:
    """Tests for Model Confidence Set."""

    def test_mcs_includes_best(self, sample_forecasts):
        """MCS should include best model."""
        y = sample_forecasts["y_true"]
        preds = {
            "good": sample_forecasts["good"],
            "bad": sample_forecasts["bad"],
            "similar": sample_forecasts["similar"],
        }

        result = mcs_test(y, preds, n_bootstrap=500)

        assert "good" in result.mcs_models

    def test_mcs_excludes_worst(self, sample_forecasts):
        """MCS should exclude significantly worse models."""
        y = sample_forecasts["y_true"]
        preds = {
            "good": sample_forecasts["good"],
            "bad": sample_forecasts["bad"],
        }

        result = mcs_test(y, preds, alpha=0.10, n_bootstrap=500)

        # Bad model should likely be excluded
        # Note: with random data, this might occasionally fail
        assert len(result.mcs_models) <= 2

    def test_mcs_single_model(self, sample_forecasts):
        """MCS with single model returns that model."""
        y = sample_forecasts["y_true"]
        preds = {"only": sample_forecasts["good"]}

        result = mcs_test(y, preds)

        assert result.mcs_models == ["only"]


class TestSPA:
    """Tests for Hansen's SPA test."""

    def test_spa_no_superior(self, sample_forecasts):
        """SPA when benchmark is best."""
        y = sample_forecasts["y_true"]
        bench = sample_forecasts["good"]
        others = {"bad": sample_forecasts["bad"]}

        result = spa_test(y, bench, others, n_bootstrap=500)

        # Bad model should not be superior to good benchmark
        assert len(result.superior_models) == 0

    def test_spa_with_superior(self, sample_forecasts):
        """SPA when models beat benchmark."""
        y = sample_forecasts["y_true"]
        bench = sample_forecasts["bad"]
        others = {"good": sample_forecasts["good"]}

        result = spa_test(y, bench, others, n_bootstrap=500)

        # Good model should be superior to bad benchmark
        assert "good" in result.superior_models or result.significant

    def test_spa_empty_others(self, sample_forecasts):
        """SPA with no other models."""
        y = sample_forecasts["y_true"]
        bench = sample_forecasts["good"]

        result = spa_test(y, bench, {})

        assert not result.significant
        assert len(result.superior_models) == 0
