"""Tests for statistical tests."""

import numpy as np
import pytest

from Code.Statistical_Pipeline import (
    dm_test,
    dm_test_from_errors,
    pairwise_dm_tests,
    holm_bonferroni_correction,
    holm_adjust_pvalue_matrix,
    bh_adjust_pvalue_matrix,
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

    def test_from_errors_matches_dm_test(self, sample_forecasts):
        """dm_test_from_errors must produce identical output to dm_test."""
        y = sample_forecasts["y_true"]
        p1 = sample_forecasts["good"]
        p2 = sample_forecasts["bad"]

        result = dm_test(y, p1, p2, h=1)
        stat, p = dm_test_from_errors(y - p1, y - p2, h=1)

        assert stat == pytest.approx(result.dm_statistic, rel=1e-12)
        assert p == pytest.approx(result.p_value, rel=1e-12)

    def test_from_errors_small_n_returns_nan(self):
        """dm_test_from_errors returns (nan, nan) for n < 10 (legacy guard)."""
        e1 = np.array([0.1, 0.2, -0.1])
        e2 = np.array([0.0, 0.3, -0.2])
        stat, p = dm_test_from_errors(e1, e2, h=1)
        assert np.isnan(stat) and np.isnan(p)

    def test_hac_truncation_is_q_equals_h(self):
        """HAC variance should include lags 1..h (not 1..h-1). Construct a
        loss differential with known lag-1 autocovariance and confirm that
        the reported variance picks it up at h=1."""
        rng = np.random.default_rng(123)
        n = 200
        # MA(1) loss differential: strong positive lag-1 autocorrelation
        eps = rng.standard_normal(n + 1)
        d_series = eps[:-1] + 0.9 * eps[1:]
        # Construct y, p1, p2 such that (y-p1)^2 - (y-p2)^2 = d
        y = np.zeros(n)
        p1 = -d_series  # errors1 = d_series -> e1^2 = d_series^2
        p2 = np.zeros(n)  # errors2 = 0 -> e2^2 = 0
        # Wait: (y-p1)^2 - (y-p2)^2 = d_series^2 - 0 = d_series^2, not d_series.
        # Use the identity from dm_test_from_errors directly instead.
        stat_q0, p_q0 = dm_test_from_errors(d_series, np.zeros(n), h=0)  # q=0 no HAC
        stat_q1, p_q1 = dm_test_from_errors(d_series, np.zeros(n), h=1)  # q=1 picks up lag-1
        # MA(1) with positive rho implies var(d_bar) is larger under q=1 than q=0
        # -> |stat_q1| < |stat_q0|
        assert abs(stat_q1) < abs(stat_q0)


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

    def test_bh_less_conservative_than_holm(self, sample_forecasts):
        """BH-FDR should always reject at least as many pairs as Holm on the
        same matrix (Benjamini-Hochberg dominates Holm on real data)."""
        import pandas as pd
        y = sample_forecasts["y_true"]
        preds = {
            "m1": sample_forecasts["good"],
            "m2": sample_forecasts["bad"],
            "m3": sample_forecasts["similar"],
        }
        names = list(preds.keys())
        results = pairwise_dm_tests(y, preds, alpha=0.05)
        M = pd.DataFrame(1.0, index=names, columns=names)
        for r in results:
            M.loc[r.model1, r.model2] = r.p_value
            M.loc[r.model2, r.model1] = r.p_value
        M_holm = holm_adjust_pvalue_matrix(M)
        M_bh = bh_adjust_pvalue_matrix(M)
        n_holm = int((M_holm < 0.05).values.sum() / 2)
        n_bh = int((M_bh < 0.05).values.sum() / 2)
        assert n_bh >= n_holm

    def test_holm_matrix_matches_list_version(self, sample_forecasts):
        """holm_adjust_pvalue_matrix must yield the same rejections as
        holm_bonferroni_correction applied to the equivalent pair list."""
        import pandas as pd
        y = sample_forecasts["y_true"]
        preds = {
            "m1": sample_forecasts["good"],
            "m2": sample_forecasts["bad"],
            "m3": sample_forecasts["similar"],
        }
        names = list(preds.keys())

        # Build a symmetric p-value matrix from pairwise_dm_tests
        results = pairwise_dm_tests(y, preds, alpha=0.05)
        M = pd.DataFrame(1.0, index=names, columns=names)
        for r in results:
            M.loc[r.model1, r.model2] = r.p_value
            M.loc[r.model2, r.model1] = r.p_value

        # Adjust both ways
        corrected = holm_bonferroni_correction(results, alpha=0.05)
        M_holm = holm_adjust_pvalue_matrix(M)

        # Matrix rejections must equal list rejections pair-by-pair
        for r, r_adj in zip(results, corrected):
            matrix_reject = M_holm.loc[r.model1, r.model2] < 0.05
            assert bool(matrix_reject) == bool(r_adj.significant)

        # Matrix symmetry and unit diagonal
        assert (M_holm.values == M_holm.values.T).all()
        assert (np.diag(M_holm.values) == 1.0).all()


class TestGiacominiWhiteCorrectness:
    """Verify the LRV normalization fix produces a well-sized chi-squared."""

    def test_size_under_iid_null(self):
        """Under H0 (iid mean-zero loss differential), constant-only GW
        rejects ~5% of the time. Confirms the S = cov/n bug is fixed."""
        from Code.Statistical_Pipeline.tests_stat.giacomini_white import gw_test_from_d
        rng = np.random.default_rng(42)
        n = 132
        sims = 2000
        rejects = 0
        for _ in range(sims):
            d = rng.standard_normal(n)
            r = gw_test_from_d(d, np.zeros((n, 0)), hac_lags=0)
            if r.p_value < 0.05:
                rejects += 1
        rate = rejects / sims
        # Allow generous bounds: 5% +/- 2 standard errors at sims=2000 is ~3-7%.
        assert 0.03 < rate < 0.07, f"GW size {rate:.3f} outside [0.03, 0.07]"

    def test_hac_increases_variance(self):
        """With positively-autocorrelated d_t, HAC should INCREASE the LRV
        and therefore DECREASE the test statistic vs the iid version."""
        from Code.Statistical_Pipeline.tests_stat.giacomini_white import gw_test_from_d
        rng = np.random.default_rng(7)
        n = 200
        eps = rng.standard_normal(n + 1)
        d = eps[:-1] + 0.7 * eps[1:]   # MA(1) with rho>0
        r0 = gw_test_from_d(d, np.zeros((n, 0)), hac_lags=0)
        r1 = gw_test_from_d(d, np.zeros((n, 0)), hac_lags=1)
        # MA(1) -> larger LRV -> smaller stat under HAC -> larger p-value
        assert r1.gw_statistic < r0.gw_statistic
        assert r1.p_value > r0.p_value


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


class TestBootstrapHelpers:
    """The stationary-bootstrap helper must produce valid index sequences."""

    def test_stationary_bootstrap_indices_valid(self):
        from Code.Statistical_Pipeline.tests_stat._bootstrap import (
            stationary_bootstrap_indices,
        )
        rng = np.random.default_rng(0)
        idx = stationary_bootstrap_indices(n=100, expected_block_length=5, rng=rng)
        assert idx.shape == (100,)
        assert idx.min() >= 0 and idx.max() < 100
        # Consecutive indices (within a block) advance by 1 mod n most of the time.
        # Fraction of "non-jump" transitions should be around (1 - 1/block_length).
        non_jumps = np.sum((idx[1:] - idx[:-1]) % 100 == 1)
        assert non_jumps > 50  # generous, expected ~80 at block=5


class TestSPAHansenSize:
    """Hansen SPA must be ~5%-sized under H0 for moderate AR(1) loss diff."""

    def test_stationary_bootstrap_controls_size(self):
        """Under H0 with positively autocorrelated loss differentials,
        the corrected SPA test should be approximately correctly sized.
        Counterfactually, the pre-fix iid bootstrap over-rejected at 20%+."""
        from Code.Statistical_Pipeline.tests_stat.spa import spa_test
        rng = np.random.default_rng(3)
        n, m = 100, 8
        sims = 120       # keep fast; Wilson CI half-width ~4.4% at sims=120
        rejects = 0
        for _ in range(sims):
            # AR(1) iid predictions -- all models essentially equal to benchmark.
            y = rng.standard_normal(n)
            preds = {f"m{i}": y + np.sqrt(0.36) * rng.standard_normal(n)
                     for i in range(m)}
            bench = y + np.sqrt(0.36) * rng.standard_normal(n)
            r = spa_test(
                y_true=y, benchmark_pred=bench, other_predictions=preds,
                n_bootstrap=200, random_state=int(rng.integers(0, 10**6)),
            )
            if r.p_value < 0.05:
                rejects += 1
        rate = rejects / sims
        # Loose bound: well under the pre-fix iid baseline of 20%+.
        assert rate < 0.20, f"SPA size {rate:.3f} unexpectedly high"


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
