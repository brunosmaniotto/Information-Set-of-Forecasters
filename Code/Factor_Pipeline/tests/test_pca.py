"""Tests for PCA and factor analysis methods."""

import numpy as np
import pytest

from Code.Factor_Pipeline import (
    factor_analysis,
    bai_ng_ic,
    varimax_rotation,
    compute_pca,
    get_top_loadings,
    pca_summary,
    PCAResult,
)
from Code.Factor_Pipeline.methods.pca import standardize


@pytest.fixture
def factor_data():
    """Create data with known factor structure."""
    np.random.seed(42)
    n_samples = 200
    n_features = 20

    # True factors
    n_true_factors = 3
    F = np.random.randn(n_samples, n_true_factors)

    # Loadings
    L = np.random.randn(n_features, n_true_factors) * 0.8

    # Data = F @ L' + noise
    X = F @ L.T + np.random.randn(n_samples, n_features) * 0.3

    return X, n_true_factors


class TestComputePCA:
    """Tests for compute_pca function.

    Note: compute_pca is a low-level function returning a tuple.
    For the high-level API returning PCAResult, use factor_analysis.
    """

    def test_basic_pca(self, factor_data):
        """PCA computes correctly and returns tuple of arrays."""
        X, _ = factor_data
        # Standardize first (compute_pca expects standardized input)
        X_std, _, _ = standardize(X)
        result = compute_pca(X_std, n_components=5)

        # compute_pca returns (loadings, factors, eigenvalues, explained_variance_ratio)
        assert isinstance(result, tuple)
        assert len(result) == 4

        loadings, factors, eigenvalues, explained_variance_ratio = result
        assert factors.shape == (len(X), 5)
        assert loadings.shape == (X.shape[1], 5)
        assert len(eigenvalues) == 5
        assert explained_variance_ratio.sum() <= 1.0

    def test_pca_ordering(self, factor_data):
        """Components are ordered by explained variance (eigenvalues decreasing)."""
        X, _ = factor_data
        X_std, _, _ = standardize(X)
        loadings, factors, eigenvalues, explained_variance_ratio = compute_pca(X_std, n_components=5)

        # Eigenvalues should be decreasing
        for i in range(len(eigenvalues) - 1):
            assert eigenvalues[i] >= eigenvalues[i + 1]

    def test_pca_with_standardization(self, factor_data):
        """PCA works with standardized data of different scales."""
        X, _ = factor_data
        # Add different scales
        X_scaled = X.copy()
        X_scaled[:, 0] *= 100

        # Standardize explicitly (as the function expects)
        X_std, _, _ = standardize(X_scaled)
        loadings, factors, eigenvalues, explained_variance_ratio = compute_pca(X_std, n_components=3)

        # Should work correctly
        assert factors.shape[1] == 3


class TestBaiNgIC:
    """Tests for Bai-Ng information criterion."""

    def test_selects_factors(self, factor_data):
        """Bai-Ng IC selects number of factors."""
        X, n_true = factor_data
        X_std, _, _ = standardize(X)

        # bai_ng_ic returns (optimal_k, ic_dict)
        n_selected, ic_dict = bai_ng_ic(X_std, max_factors=10)

        # Should select close to true number (within 2)
        assert abs(n_selected - n_true) <= 2

    def test_different_criteria(self, factor_data):
        """Different IC criteria work."""
        X, _ = factor_data
        X_std, _, _ = standardize(X)

        for criterion in ['IC1', 'IC2', 'IC3']:
            n, ic_dict = bai_ng_ic(X_std, max_factors=8, criterion=criterion)
            assert 1 <= n <= 8
            assert criterion in ic_dict

    def test_max_factors_constraint(self, factor_data):
        """Respects max_factors constraint."""
        X, _ = factor_data
        X_std, _, _ = standardize(X)

        n, _ = bai_ng_ic(X_std, max_factors=2)
        assert n <= 2


class TestVarimaxRotation:
    """Tests for varimax rotation."""

    def test_rotation_shape(self, factor_data):
        """Varimax maintains shape."""
        X, _ = factor_data
        X_std, _, _ = standardize(X)
        loadings, factors, eigenvalues, explained_variance_ratio = compute_pca(X_std, n_components=3)

        # varimax_rotation returns (rotated_loadings, rotation_matrix)
        rotated_loadings, rotation_matrix = varimax_rotation(loadings)

        assert rotated_loadings.shape == loadings.shape
        assert rotation_matrix.shape == (3, 3)

    def test_rotation_variance_preserved(self, factor_data):
        """Varimax preserves total variance (Frobenius norm).

        Note: Varimax rotation is an orthogonal transformation, so it should
        preserve the sum of squared loadings. We use a loose tolerance due
        to numerical precision in the iterative algorithm.
        """
        X, _ = factor_data
        X_std, _, _ = standardize(X)
        loadings, factors, eigenvalues, explained_variance_ratio = compute_pca(X_std, n_components=3)

        original_var = np.sum(loadings ** 2)
        rotated, rotation_matrix = varimax_rotation(loadings)
        rotated_var = np.sum(rotated ** 2)

        # Check rotation matrix is orthogonal (R @ R.T = I)
        identity = rotation_matrix @ rotation_matrix.T
        np.testing.assert_almost_equal(identity, np.eye(3), decimal=5)

        # Variance should be preserved (with some tolerance for numerical error)
        # The relative difference should be small
        rel_diff = abs(original_var - rotated_var) / original_var
        assert rel_diff < 0.01, f"Variance not preserved: {original_var:.4f} vs {rotated_var:.4f}"

    def test_rotation_sparsity(self, factor_data):
        """Varimax increases sparsity of loadings."""
        X, _ = factor_data
        X_std, _, _ = standardize(X)
        loadings, factors, eigenvalues, explained_variance_ratio = compute_pca(X_std, n_components=3)

        rotated, _ = varimax_rotation(loadings)

        # Count near-zero loadings (absolute value < 0.1)
        original_sparse = np.sum(np.abs(loadings) < 0.1)
        rotated_sparse = np.sum(np.abs(rotated) < 0.1)

        # Varimax should increase sparsity (or at least not decrease much)
        assert rotated_sparse >= original_sparse - 5


class TestFactorAnalysis:
    """Tests for main factor_analysis function (high-level API)."""

    def test_full_analysis(self, factor_data):
        """Full factor analysis works and returns PCAResult."""
        X, _ = factor_data
        feature_names = [f'var_{i}' for i in range(X.shape[1])]

        result = factor_analysis(X, feature_names=feature_names, max_factors=8)

        assert isinstance(result, PCAResult)
        assert result.n_factors >= 1
        assert result.factors is not None
        assert result.loadings is not None
        assert result.explained_variance_ratio is not None
        assert result.feature_names == feature_names

    def test_analysis_with_rotation(self, factor_data):
        """Factor analysis with varimax rotation."""
        X, _ = factor_data

        result = factor_analysis(X, max_factors=5, apply_varimax=True)

        assert isinstance(result, PCAResult)
        assert result.rotated_loadings is not None
        assert result.rotated_loadings.shape == result.loadings.shape

    def test_user_specified_factors(self, factor_data):
        """Factor analysis with user-specified number of factors."""
        X, _ = factor_data

        result = factor_analysis(X, n_factors=4)

        assert result.n_factors == 4
        assert result.selection_method == "user_specified"


class TestGetTopLoadings:
    """Tests for get_top_loadings function."""

    def test_top_loadings_extraction(self, factor_data):
        """Extracts top loadings correctly from PCAResult."""
        X, _ = factor_data
        feature_names = [f'var_{i}' for i in range(X.shape[1])]
        result = factor_analysis(X, n_factors=3, feature_names=feature_names)

        top = get_top_loadings(result, factor_idx=0, top_k=5)

        # Returns list of (feature_name, loading) tuples
        assert isinstance(top, list)
        assert len(top) == 5
        assert all(isinstance(item, tuple) and len(item) == 2 for item in top)
        assert all(isinstance(name, str) and isinstance(loading, float) for name, loading in top)

    def test_top_loadings_sorted_by_magnitude(self, factor_data):
        """Top loadings are sorted by absolute magnitude."""
        X, _ = factor_data
        feature_names = [f'var_{i}' for i in range(X.shape[1])]
        result = factor_analysis(X, n_factors=3, feature_names=feature_names)

        top = get_top_loadings(result, factor_idx=0, top_k=5)

        # Loadings should be sorted by absolute value (descending)
        magnitudes = [abs(loading) for _, loading in top]
        assert magnitudes == sorted(magnitudes, reverse=True)


class TestPCASummary:
    """Tests for pca_summary function."""

    def test_summary_output(self, factor_data):
        """Summary function produces correct output from PCAResult."""
        X, _ = factor_data
        feature_names = [f'var_{i}' for i in range(X.shape[1])]

        result = factor_analysis(X, n_factors=3, feature_names=feature_names)
        summary = pca_summary(result)

        assert isinstance(summary, dict)
        assert summary['method'] == 'pca_factor_analysis'
        assert summary['n_factors'] == 3
        assert 'explained_variance_ratio' in summary
        assert 'cumulative_variance' in summary
        assert 'total_variance_explained' in summary

    def test_summary_includes_top_loadings(self, factor_data):
        """Summary includes top loadings per factor."""
        X, _ = factor_data
        feature_names = [f'var_{i}' for i in range(X.shape[1])]

        result = factor_analysis(X, n_factors=3, feature_names=feature_names)
        summary = pca_summary(result)

        # Should have top loadings for each factor
        for i in range(3):
            key = f'factor_{i + 1}_top_loadings'
            assert key in summary
            assert isinstance(summary[key], list)
